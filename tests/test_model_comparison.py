"""
End-to-end model comparison tests between PyTorch Chronos-2 and MLX implementation.

Tests the full encoder block, full encoder, and full model forward pass
to verify numerical equivalence.
"""

import copy
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
import torch

# Add chronos-forecasting to path
chronos_paths = [
    Path("/tmp/chronos-forecasting/src"),
    Path(__file__).parent.parent.parent / "chronos-forecasting" / "src",
]
for p in chronos_paths:
    if p.exists():
        sys.path.insert(0, str(p))
        break

from chronos2_mlx.config import Chronos2CoreConfig, Chronos2ForecastingConfig
from chronos2_mlx.model import Chronos2Encoder, Chronos2EncoderBlock, Chronos2Model


def _get_small_torch_config():
    """Create a small PyTorch Chronos2 config for testing."""
    from chronos.chronos2.config import Chronos2CoreConfig as TorchConfig

    config = TorchConfig(
        d_model=64,
        d_kv=16,
        d_ff=128,
        num_layers=2,
        num_heads=4,
        dropout_rate=0.0,
        layer_norm_epsilon=1e-6,
        feed_forward_proj="relu",
        rope_theta=10000.0,
        attn_implementation="eager",
    )
    return config


def _get_small_mlx_config():
    return Chronos2CoreConfig(
        d_model=64,
        d_kv=16,
        d_ff=128,
        num_layers=2,
        num_heads=4,
        dropout_rate=0.0,
        layer_norm_epsilon=1e-6,
        feed_forward_proj="relu",
        rope_theta=10000.0,
    )


def _copy_encoder_block_weights(torch_block, mlx_block):
    """Copy weights from a PyTorch encoder block to an MLX encoder block."""
    # TimeSelfAttention (layer[0] -> time_self_attn)
    torch_tsa = torch_block.layer[0]
    mlx_block.time_self_attn.layer_norm.weight = mx.array(torch_tsa.layer_norm.weight.detach().numpy())
    mlx_block.time_self_attn.self_attention.q.weight = mx.array(torch_tsa.self_attention.q.weight.detach().numpy())
    mlx_block.time_self_attn.self_attention.k.weight = mx.array(torch_tsa.self_attention.k.weight.detach().numpy())
    mlx_block.time_self_attn.self_attention.v.weight = mx.array(torch_tsa.self_attention.v.weight.detach().numpy())
    mlx_block.time_self_attn.self_attention.o.weight = mx.array(torch_tsa.self_attention.o.weight.detach().numpy())

    # GroupSelfAttention (layer[1] -> group_self_attn)
    torch_gsa = torch_block.layer[1]
    mlx_block.group_self_attn.layer_norm.weight = mx.array(torch_gsa.layer_norm.weight.detach().numpy())
    mlx_block.group_self_attn.self_attention.q.weight = mx.array(torch_gsa.self_attention.q.weight.detach().numpy())
    mlx_block.group_self_attn.self_attention.k.weight = mx.array(torch_gsa.self_attention.k.weight.detach().numpy())
    mlx_block.group_self_attn.self_attention.v.weight = mx.array(torch_gsa.self_attention.v.weight.detach().numpy())
    mlx_block.group_self_attn.self_attention.o.weight = mx.array(torch_gsa.self_attention.o.weight.detach().numpy())

    # FeedForward (layer[2] -> feed_forward)
    torch_ff = torch_block.layer[2]
    mlx_block.feed_forward.layer_norm.weight = mx.array(torch_ff.layer_norm.weight.detach().numpy())
    mlx_block.feed_forward.mlp.wi.weight = mx.array(torch_ff.mlp.wi.weight.detach().numpy())
    mlx_block.feed_forward.mlp.wo.weight = mx.array(torch_ff.mlp.wo.weight.detach().numpy())


def _copy_encoder_weights(torch_encoder, mlx_encoder):
    """Copy weights from a PyTorch encoder to an MLX encoder."""
    for i, (torch_block, mlx_block) in enumerate(zip(torch_encoder.block, mlx_encoder.block)):
        _copy_encoder_block_weights(torch_block, mlx_block)
    mlx_encoder.final_layer_norm.weight = mx.array(torch_encoder.final_layer_norm.weight.detach().numpy())


def _copy_residual_block_weights(torch_rb, mlx_rb):
    """Copy weights from a PyTorch ResidualBlock to an MLX ResidualBlock."""
    mlx_rb.hidden_layer.weight = mx.array(torch_rb.hidden_layer.weight.detach().numpy())
    mlx_rb.hidden_layer.bias = mx.array(torch_rb.hidden_layer.bias.detach().numpy())
    mlx_rb.output_layer.weight = mx.array(torch_rb.output_layer.weight.detach().numpy())
    mlx_rb.output_layer.bias = mx.array(torch_rb.output_layer.bias.detach().numpy())
    mlx_rb.residual_layer.weight = mx.array(torch_rb.residual_layer.weight.detach().numpy())
    mlx_rb.residual_layer.bias = mx.array(torch_rb.residual_layer.bias.detach().numpy())


def _compare(torch_out, mlx_out, name, mae_tol=1e-4, cos_tol=0.999):
    """Compare PyTorch and MLX outputs."""
    if isinstance(torch_out, torch.Tensor):
        torch_np = torch_out.detach().numpy()
    else:
        torch_np = np.array(torch_out)
    mlx_np = np.array(mlx_out)

    mae = np.abs(torch_np - mlx_np).mean()
    flat_t = torch_np.flatten()
    flat_m = mlx_np.flatten()
    norm_t = np.linalg.norm(flat_t)
    norm_m = np.linalg.norm(flat_m)
    cos = np.dot(flat_t, flat_m) / (norm_t * norm_m + 1e-12) if norm_t > 0 and norm_m > 0 else 1.0

    print(f"\n{name} comparison:")
    print(f"  MAE: {mae:.8f}")
    print(f"  Cosine similarity: {cos:.8f}")
    print(f"  PyTorch shape: {torch_np.shape}, mean={torch_np.mean():.6f}, std={torch_np.std():.6f}")
    print(f"  MLX shape: {mlx_np.shape}, mean={mlx_np.mean():.6f}, std={mlx_np.std():.6f}")

    assert mae < mae_tol, f"{name} MAE too high: {mae}"
    assert cos > cos_tol, f"{name} cosine similarity too low: {cos}"


def test_encoder_block():
    """Test a single Chronos2EncoderBlock."""
    from chronos.chronos2.model import Chronos2EncoderBlock as TorchBlock

    torch_config = _get_small_torch_config()
    torch_config.is_decoder = False
    mlx_config = _get_small_mlx_config()

    np.random.seed(42)
    B, S, D = 3, 12, 64
    x_np = np.random.randn(B, S, D).astype(np.float32)
    pos_ids = np.broadcast_to(np.arange(S).reshape(1, S), (B, S))
    attn_mask = np.zeros((B, 1, 1, S), dtype=np.float32)

    group_ids_np = np.array([0, 0, 1])
    group_mask = (group_ids_np[:, None] == group_ids_np[None, :]).astype(np.float32)
    time_mask = np.ones((B, S), dtype=np.float32)
    group_time_mask = np.einsum("qb,bt->qbt", group_mask, time_mask)
    group_time_mask = group_time_mask.transpose(2, 0, 1)[:, None, :, :]
    group_time_mask = (1.0 - group_time_mask) * -1e9

    # PyTorch
    torch_block = TorchBlock(torch_config)
    torch_block.eval()
    with torch.no_grad():
        out_torch = torch_block(
            torch.from_numpy(x_np),
            position_ids=torch.from_numpy(pos_ids).long(),
            attention_mask=torch.from_numpy(attn_mask),
            group_time_mask=torch.from_numpy(group_time_mask),
        )

    # MLX
    mlx_block = Chronos2EncoderBlock(mlx_config)
    _copy_encoder_block_weights(torch_block, mlx_block)
    out_mlx, _, _ = mlx_block(
        mx.array(x_np),
        position_ids=mx.array(pos_ids),
        attention_mask=mx.array(attn_mask),
        group_time_mask=mx.array(group_time_mask),
    )

    _compare(out_torch.hidden_states, out_mlx, "EncoderBlock", mae_tol=1e-4)


def test_encoder():
    """Test the full Chronos2Encoder."""
    from chronos.chronos2.model import Chronos2Encoder as TorchEncoder

    torch_config = _get_small_torch_config()
    torch_config.is_decoder = False
    mlx_config = _get_small_mlx_config()

    np.random.seed(42)
    B, S, D = 3, 12, 64
    x_np = np.random.randn(B, S, D).astype(np.float32)
    group_ids_np = np.array([0, 0, 1])
    attn_mask_np = np.ones((B, S), dtype=np.float32)

    # PyTorch
    torch_encoder = TorchEncoder(torch_config)
    torch_encoder.eval()
    with torch.no_grad():
        out_torch = torch_encoder(
            torch.from_numpy(x_np),
            group_ids=torch.from_numpy(group_ids_np).long(),
            attention_mask=torch.from_numpy(attn_mask_np),
        )

    # MLX
    mlx_encoder = Chronos2Encoder(mlx_config)
    _copy_encoder_weights(torch_encoder, mlx_encoder)
    out_mlx, _, _ = mlx_encoder(
        mx.array(x_np),
        group_ids=mx.array(group_ids_np),
        attention_mask=mx.array(attn_mask_np),
    )

    _compare(out_torch.last_hidden_state, out_mlx, "Full Encoder", mae_tol=1e-3)


def test_full_model():
    """Test the full Chronos2Model forward pass."""
    from chronos.chronos2.config import Chronos2CoreConfig as TorchCoreConfig
    from chronos.chronos2.model import Chronos2Model as TorchModel

    patch_size = 8
    context_length = 64
    num_quantiles = 9
    quantiles = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    chronos_config_dict = {
        "context_length": context_length,
        "input_patch_size": patch_size,
        "input_patch_stride": patch_size,
        "output_patch_size": patch_size,
        "quantiles": quantiles,
        "use_reg_token": True,
        "use_arcsinh": False,
        "max_output_patches": 1,
        "time_encoding_scale": context_length,
    }

    torch_config = TorchCoreConfig(
        d_model=64,
        d_kv=16,
        d_ff=128,
        num_layers=2,
        num_heads=4,
        dropout_rate=0.0,
        layer_norm_epsilon=1e-6,
        feed_forward_proj="relu",
        rope_theta=10000.0,
        attn_implementation="eager",
        chronos_config=chronos_config_dict,
    )

    mlx_core_config = Chronos2CoreConfig(
        d_model=64,
        d_kv=16,
        d_ff=128,
        num_layers=2,
        num_heads=4,
        dropout_rate=0.0,
        layer_norm_epsilon=1e-6,
        feed_forward_proj="relu",
        rope_theta=10000.0,
        reg_token_id=1,
    )
    mlx_forecast_config = Chronos2ForecastingConfig(**chronos_config_dict)

    np.random.seed(42)
    B = 3
    context_np = np.random.randn(B, context_length).astype(np.float32)

    # PyTorch
    torch_model = TorchModel(torch_config)
    torch_model.eval()

    with torch.no_grad():
        torch_out = torch_model(
            torch.from_numpy(context_np),
            num_output_patches=1,
        )

    # MLX
    mlx_model = Chronos2Model(mlx_core_config, mlx_forecast_config)

    # Copy all weights
    _copy_residual_block_weights(torch_model.input_patch_embedding, mlx_model.input_patch_embedding)
    _copy_residual_block_weights(torch_model.output_patch_embedding, mlx_model.output_patch_embedding)
    _copy_encoder_weights(torch_model.encoder, mlx_model.encoder)
    mlx_model.shared.weight = mx.array(torch_model.shared.weight.detach().numpy())

    loss, quantile_preds = mlx_model(
        mx.array(context_np),
        num_output_patches=1,
    )

    _compare(torch_out.quantile_preds, quantile_preds, "Full Model quantile_preds", mae_tol=0.1, cos_tol=0.95)


def test_model_consistency():
    """Test that running the model twice with the same input gives identical results."""
    mlx_core_config = _get_small_mlx_config()
    patch_size = 8
    mlx_forecast_config = Chronos2ForecastingConfig(
        context_length=64,
        input_patch_size=patch_size,
        input_patch_stride=patch_size,
        output_patch_size=patch_size,
        quantiles=[0.1, 0.5, 0.9],
        use_reg_token=True,
        time_encoding_scale=64,
    )

    model = Chronos2Model(mlx_core_config, mlx_forecast_config)

    np.random.seed(42)
    context = mx.array(np.random.randn(2, 64).astype(np.float32))

    _, preds1 = model(context, num_output_patches=1)
    _, preds2 = model(context, num_output_patches=1)

    diff = np.abs(np.array(preds1) - np.array(preds2)).max()
    print(f"\nConsistency check: max diff = {diff}")
    assert diff == 0.0, f"Model is not deterministic: max diff = {diff}"


def test_model_output_shapes():
    """Test that the model produces outputs with correct shapes."""
    mlx_core_config = _get_small_mlx_config()
    patch_size = 8
    num_quantiles = 5
    mlx_forecast_config = Chronos2ForecastingConfig(
        context_length=64,
        input_patch_size=patch_size,
        input_patch_stride=patch_size,
        output_patch_size=patch_size,
        quantiles=[0.1, 0.3, 0.5, 0.7, 0.9],
        use_reg_token=True,
        time_encoding_scale=64,
    )

    model = Chronos2Model(mlx_core_config, mlx_forecast_config)

    B = 4
    context = mx.array(np.random.randn(B, 64).astype(np.float32))

    # Single output patch
    _, preds = model(context, num_output_patches=1)
    assert preds.shape == (B, num_quantiles, patch_size), f"Expected ({B}, {num_quantiles}, {patch_size}), got {preds.shape}"

    # Multiple output patches
    _, preds2 = model(context, num_output_patches=2)
    assert preds2.shape == (B, num_quantiles, patch_size * 2), f"Expected ({B}, {num_quantiles}, {patch_size * 2}), got {preds2.shape}"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
