# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Utilities to convert Chronos-2 PyTorch weights to MLX safetensors format."""

import json
from pathlib import Path
from typing import Dict

import mlx.core as mx
import numpy as np


def convert_chronos2_state_dict(torch_state_dict: dict) -> Dict[str, mx.array]:
    """Convert a PyTorch Chronos-2 state dict to MLX format.

    The key mapping is straightforward since Chronos-2 uses Linear layers
    (no convolutions requiring transposition).

    Parameters
    ----------
    torch_state_dict : dict
        PyTorch state dict with torch.Tensor values

    Returns
    -------
    Dict[str, mx.array]
        MLX state dict
    """
    mlx_state_dict = {}

    for key, value in torch_state_dict.items():
        # Convert tensor to numpy
        if hasattr(value, "cpu"):
            np_array = value.cpu().numpy()
        else:
            np_array = np.array(value)

        # Map PyTorch key names to MLX key names
        mlx_key = _map_key(key)
        if mlx_key is not None:
            mlx_state_dict[mlx_key] = mx.array(np_array)

    return mlx_state_dict


def _map_key(key: str) -> str | None:
    """Map a PyTorch parameter key to the corresponding MLX key.

    Returns None if the key should be skipped.
    """
    # Skip non-parameter entries
    skip_patterns = ["inv_freq", "quantiles"]
    for pat in skip_patterns:
        if pat in key:
            return None

    # Encoder block mapping:
    # PyTorch: encoder.block.{i}.layer.{0,1,2}.*
    # MLX: encoder.block.{i}.{time_self_attn,group_self_attn,feed_forward}.*
    key = key.replace(".layer.0.", ".time_self_attn.")
    key = key.replace(".layer.1.", ".group_self_attn.")
    key = key.replace(".layer.2.", ".feed_forward.")

    # Chronos2LayerNorm weight -> weight (same name)
    # InstanceNorm has no learnable params
    # Activation functions mapped via ACT2FN

    # Map _act_fn if present (not a parameter, skip)
    if "_act_fn" in key or "act" in key.split(".")[-1]:
        return None

    return key


def convert_from_huggingface(
    model_name: str,
    output_dir: str | Path | None = None,
) -> Path:
    """Download and convert a Chronos-2 model from HuggingFace.

    Parameters
    ----------
    model_name : str
        HuggingFace model name (e.g., "amazon/chronos-t5-small")
    output_dir : str or Path, optional
        Output directory. Defaults to "weights/"

    Returns
    -------
    Path
        Path to the saved MLX weights file
    """
    try:
        import torch
        from huggingface_hub import snapshot_download
    except ImportError:
        raise ImportError("torch and huggingface_hub are required for conversion. Install with: pip install torch huggingface-hub")

    output_dir = Path(output_dir or "weights")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Download model
    model_dir = snapshot_download(model_name)
    model_dir = Path(model_dir)

    # Load config
    config_path = model_dir / "config.json"
    with open(config_path) as f:
        config = json.load(f)

    # Load PyTorch weights
    import glob

    safetensors_files = glob.glob(str(model_dir / "*.safetensors"))
    if safetensors_files:
        from safetensors.torch import load_file

        torch_state_dict = {}
        for sf in safetensors_files:
            torch_state_dict.update(load_file(sf))
    else:
        bin_files = glob.glob(str(model_dir / "*.bin"))
        torch_state_dict = {}
        for bf in bin_files:
            torch_state_dict.update(torch.load(bf, map_location="cpu"))

    # Convert
    mlx_state_dict = convert_chronos2_state_dict(torch_state_dict)

    # Save
    safe_name = model_name.replace("/", "_")
    output_path = output_dir / f"{safe_name}_mlx.safetensors"
    mx.save_safetensors(str(output_path), mlx_state_dict)

    # Save config alongside
    config_output = output_dir / f"{safe_name}_config.json"
    with open(config_output, "w") as f:
        json.dump(config, f, indent=2)

    return output_path


def load_mlx_model(weights_path: str | Path, config_path: str | Path | None = None):
    """Load an MLX Chronos-2 model from saved weights.

    Parameters
    ----------
    weights_path : str or Path
        Path to .safetensors weights file
    config_path : str or Path, optional
        Path to config.json. If None, tries to find alongside weights.

    Returns
    -------
    Chronos2Model
        Loaded MLX model
    """
    from .config import Chronos2CoreConfig, Chronos2ForecastingConfig
    from .model import Chronos2Model

    weights_path = Path(weights_path)

    if config_path is None:
        config_path = weights_path.parent / weights_path.name.replace("_mlx.safetensors", "_config.json")

    with open(config_path) as f:
        config_dict = json.load(f)

    # Build configs
    chronos_config_dict = config_dict.get("chronos_config", {})
    core_config = Chronos2CoreConfig(
        d_model=config_dict.get("d_model", 512),
        d_kv=config_dict.get("d_kv", 64),
        d_ff=config_dict.get("d_ff", 2048),
        num_layers=config_dict.get("num_layers", 6),
        num_heads=config_dict.get("num_heads", 8),
        dropout_rate=0.0,
        layer_norm_epsilon=config_dict.get("layer_norm_epsilon", 1e-6),
        feed_forward_proj=config_dict.get("feed_forward_proj", "relu"),
        rope_theta=config_dict.get("rope_theta", 10000.0),
    )

    forecasting_config = Chronos2ForecastingConfig(**chronos_config_dict)

    model = Chronos2Model(core_config, forecasting_config)

    # Load weights
    weights = mx.load(str(weights_path))
    model.update(weights)
    mx.eval(model.parameters())

    return model
