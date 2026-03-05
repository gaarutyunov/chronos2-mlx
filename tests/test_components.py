"""
Test individual model components to verify numerical equivalence between
PyTorch (Chronos-2) and MLX implementations.

Each test:
1. Creates matching PyTorch and MLX modules
2. Copies weights from PyTorch to MLX
3. Runs forward pass with identical input
4. Compares outputs using MAE and cosine similarity
"""

import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as mlx_nn
import numpy as np
import pytest
import torch
import torch.nn as torch_nn

# Add chronos-forecasting to path
chronos_paths = [
    Path("/tmp/chronos-forecasting/src"),
    Path(__file__).parent.parent.parent / "chronos-forecasting" / "src",
]
for p in chronos_paths:
    if p.exists():
        sys.path.insert(0, str(p))
        break

from chronos2_mlx.config import Chronos2CoreConfig
from chronos2_mlx.layers import (
    Chronos2LayerNorm,
    FeedForward,
    InstanceNorm,
    MHA,
    MLP,
    Patch,
    ResidualBlock,
    RoPE,
)


def _get_torch_config():
    """Create a PyTorch Chronos2CoreConfig for testing."""
    from chronos.chronos2.config import Chronos2CoreConfig as TorchConfig

    return TorchConfig(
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


def _get_mlx_config():
    """Create a matching MLX config."""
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


def _compare(torch_out, mlx_out, name, mae_tol=1e-5, cos_tol=0.9999):
    """Compare PyTorch and MLX outputs."""
    if isinstance(torch_out, torch.Tensor):
        torch_np = torch_out.detach().numpy()
    else:
        torch_np = np.array(torch_out)

    mlx_np = np.array(mlx_out)

    mae = np.abs(torch_np - mlx_np).mean()
    flat_t = torch_np.flatten()
    flat_m = mlx_np.flatten()
    cos = np.dot(flat_t, flat_m) / (np.linalg.norm(flat_t) * np.linalg.norm(flat_m) + 1e-12)

    print(f"\n{name} comparison:")
    print(f"  MAE: {mae:.10f}")
    print(f"  Cosine similarity: {cos:.10f}")
    print(f"  PyTorch: mean={torch_np.mean():.6f}, std={torch_np.std():.6f}")
    print(f"  MLX: mean={mlx_np.mean():.6f}, std={mlx_np.std():.6f}")

    assert mae < mae_tol, f"{name} MAE too high: {mae}"
    assert cos > cos_tol, f"{name} cosine similarity too low: {cos}"

    return mae, cos


def test_chronos2_layer_norm():
    """Test Chronos2LayerNorm (T5-style: no bias, no mean subtraction)."""
    from chronos.chronos2.layers import Chronos2LayerNorm as TorchLN

    dim = 64
    np.random.seed(42)
    x_np = np.random.randn(2, 10, dim).astype(np.float32)

    # PyTorch
    torch_ln = TorchLN(dim, eps=1e-6)
    with torch.no_grad():
        out_torch = torch_ln(torch.from_numpy(x_np))

    # MLX
    mlx_ln = Chronos2LayerNorm(dim, eps=1e-6)
    mlx_ln.weight = mx.array(torch_ln.weight.detach().numpy())
    out_mlx = mlx_ln(mx.array(x_np))

    _compare(out_torch, out_mlx, "Chronos2LayerNorm", mae_tol=1e-6)


def test_mlp():
    """Test MLP module."""
    from chronos.chronos2.layers import MLP as TorchMLP

    torch_config = _get_torch_config()
    mlx_config = _get_mlx_config()
    np.random.seed(42)
    x_np = np.random.randn(2, 10, 64).astype(np.float32)

    # PyTorch
    torch_mlp = TorchMLP(torch_config)
    torch_mlp.eval()
    with torch.no_grad():
        out_torch = torch_mlp(torch.from_numpy(x_np))

    # MLX
    mlx_mlp = MLP(mlx_config)
    mlx_mlp.wi.weight = mx.array(torch_mlp.wi.weight.detach().numpy())
    mlx_mlp.wo.weight = mx.array(torch_mlp.wo.weight.detach().numpy())
    out_mlx = mlx_mlp(mx.array(x_np))

    _compare(out_torch, out_mlx, "MLP", mae_tol=1e-5)


def test_feed_forward():
    """Test FeedForward block (LayerNorm + MLP + residual)."""
    from chronos.chronos2.layers import FeedForward as TorchFF

    torch_config = _get_torch_config()
    mlx_config = _get_mlx_config()
    np.random.seed(42)
    x_np = np.random.randn(2, 10, 64).astype(np.float32)

    # PyTorch
    torch_ff = TorchFF(torch_config)
    torch_ff.eval()
    with torch.no_grad():
        out_torch = torch_ff(torch.from_numpy(x_np))

    # MLX
    mlx_ff = FeedForward(mlx_config)
    mlx_ff.layer_norm.weight = mx.array(torch_ff.layer_norm.weight.detach().numpy())
    mlx_ff.mlp.wi.weight = mx.array(torch_ff.mlp.wi.weight.detach().numpy())
    mlx_ff.mlp.wo.weight = mx.array(torch_ff.mlp.wo.weight.detach().numpy())
    out_mlx = mlx_ff(mx.array(x_np))

    _compare(out_torch, out_mlx, "FeedForward", mae_tol=1e-5)


def test_rope():
    """Test RoPE implementation."""
    from chronos.chronos2.layers import RoPE as TorchRoPE

    dim = 16
    np.random.seed(42)
    x_np = np.random.randn(2, 4, 10, dim).astype(np.float32)
    pos_ids = np.arange(10).reshape(1, 10).repeat(2, axis=0)

    # PyTorch
    torch_rope = TorchRoPE(dim=dim, base=10000.0)
    x_torch = torch.from_numpy(x_np)
    pos_torch = torch.from_numpy(pos_ids).long()
    with torch.no_grad():
        cos_t, sin_t = torch_rope(x_torch, pos_torch)

    # MLX
    mlx_rope = RoPE(dim=dim, base=10000.0)
    x_mlx = mx.array(x_np)
    pos_mlx = mx.array(pos_ids)
    cos_m, sin_m = mlx_rope(x_mlx, pos_mlx)

    _compare(cos_t, cos_m, "RoPE cos", mae_tol=1e-6)
    _compare(sin_t, sin_m, "RoPE sin", mae_tol=1e-6)


def test_rope_apply_rotary():
    """Test that apply_rotary_pos_emb produces the same results."""
    from chronos.chronos2.layers import RoPE as TorchRoPE

    dim = 16
    np.random.seed(42)
    q_np = np.random.randn(2, 4, 10, dim).astype(np.float32)
    k_np = np.random.randn(2, 4, 10, dim).astype(np.float32)
    pos_ids = np.arange(10).reshape(1, 10).repeat(2, axis=0)

    # PyTorch
    torch_rope = TorchRoPE(dim=dim)
    cos_t, sin_t = torch_rope(torch.from_numpy(q_np), torch.from_numpy(pos_ids).long())
    q_rot_t, k_rot_t = TorchRoPE.apply_rotary_pos_emb(
        torch.from_numpy(q_np), torch.from_numpy(k_np), cos_t, sin_t
    )

    # MLX
    mlx_rope = RoPE(dim=dim)
    cos_m, sin_m = mlx_rope(mx.array(q_np), mx.array(pos_ids))
    q_rot_m, k_rot_m = RoPE.apply_rotary_pos_emb(mx.array(q_np), mx.array(k_np), cos_m, sin_m)

    _compare(q_rot_t, q_rot_m, "RoPE rotated Q", mae_tol=1e-5)
    _compare(k_rot_t, k_rot_m, "RoPE rotated K", mae_tol=1e-5)


def test_mha_self_attention():
    """Test Multi-Head Attention (self-attention with RoPE)."""
    from chronos.chronos2.layers import MHA as TorchMHA

    torch_config = _get_torch_config()
    mlx_config = _get_mlx_config()
    np.random.seed(42)

    B, S, D = 2, 10, 64
    x_np = np.random.randn(B, S, D).astype(np.float32)
    mask_np = np.zeros((B, 1, 1, S), dtype=np.float32)  # No masking
    pos_ids = np.arange(S).reshape(1, S).repeat(B, axis=0)

    # PyTorch
    torch_mha = TorchMHA(torch_config, use_rope=True)
    torch_mha.eval()
    with torch.no_grad():
        out_torch = torch_mha(
            torch.from_numpy(x_np),
            mask=torch.from_numpy(mask_np),
            position_ids=torch.from_numpy(pos_ids).long(),
        )

    # MLX
    mlx_mha = MHA(mlx_config, use_rope=True)
    mlx_mha.q.weight = mx.array(torch_mha.q.weight.detach().numpy())
    mlx_mha.k.weight = mx.array(torch_mha.k.weight.detach().numpy())
    mlx_mha.v.weight = mx.array(torch_mha.v.weight.detach().numpy())
    mlx_mha.o.weight = mx.array(torch_mha.o.weight.detach().numpy())

    out_mlx, _ = mlx_mha(
        mx.array(x_np),
        mask=mx.array(mask_np),
        position_ids=mx.array(pos_ids),
    )

    _compare(out_torch.hidden_states, out_mlx, "MHA self-attention", mae_tol=1e-4)


def test_mha_no_rope():
    """Test Multi-Head Attention without RoPE (used in group attention)."""
    from chronos.chronos2.layers import MHA as TorchMHA

    torch_config = _get_torch_config()
    mlx_config = _get_mlx_config()
    np.random.seed(42)

    B, S, D = 4, 10, 64
    x_np = np.random.randn(B, S, D).astype(np.float32)
    mask_np = np.zeros((B, 1, S, S), dtype=np.float32)

    # PyTorch
    torch_mha = TorchMHA(torch_config, use_rope=False)
    torch_mha.eval()
    with torch.no_grad():
        out_torch = torch_mha(torch.from_numpy(x_np), mask=torch.from_numpy(mask_np))

    # MLX
    mlx_mha = MHA(mlx_config, use_rope=False)
    mlx_mha.q.weight = mx.array(torch_mha.q.weight.detach().numpy())
    mlx_mha.k.weight = mx.array(torch_mha.k.weight.detach().numpy())
    mlx_mha.v.weight = mx.array(torch_mha.v.weight.detach().numpy())
    mlx_mha.o.weight = mx.array(torch_mha.o.weight.detach().numpy())

    out_mlx, _ = mlx_mha(mx.array(x_np), mask=mx.array(mask_np))

    _compare(out_torch.hidden_states, out_mlx, "MHA no-RoPE", mae_tol=1e-4)


def test_residual_block():
    """Test ResidualBlock."""
    from chronos.chronos2.layers import ResidualBlock as TorchRB

    np.random.seed(42)
    in_dim, h_dim, out_dim = 48, 128, 64
    x_np = np.random.randn(2, 10, in_dim).astype(np.float32)

    # PyTorch
    torch_rb = TorchRB(in_dim, h_dim, out_dim, act_fn_name="relu", dropout_p=0.0)
    torch_rb.eval()
    with torch.no_grad():
        out_torch = torch_rb(torch.from_numpy(x_np))

    # MLX
    mlx_rb = ResidualBlock(in_dim, h_dim, out_dim, act_fn_name="relu", dropout_p=0.0)
    mlx_rb.hidden_layer.weight = mx.array(torch_rb.hidden_layer.weight.detach().numpy())
    mlx_rb.hidden_layer.bias = mx.array(torch_rb.hidden_layer.bias.detach().numpy())
    mlx_rb.output_layer.weight = mx.array(torch_rb.output_layer.weight.detach().numpy())
    mlx_rb.output_layer.bias = mx.array(torch_rb.output_layer.bias.detach().numpy())
    mlx_rb.residual_layer.weight = mx.array(torch_rb.residual_layer.weight.detach().numpy())
    mlx_rb.residual_layer.bias = mx.array(torch_rb.residual_layer.bias.detach().numpy())
    out_mlx = mlx_rb(mx.array(x_np))

    _compare(out_torch, out_mlx, "ResidualBlock", mae_tol=1e-5)


def test_patch():
    """Test Patch layer."""
    from chronos.chronos_bolt import Patch as TorchPatch

    np.random.seed(42)
    patch_size = 8
    patch_stride = 8

    # Test with length that's a multiple of patch_size
    x_np = np.random.randn(2, 32).astype(np.float32)

    torch_patch = TorchPatch(patch_size, patch_stride)
    mlx_patch = Patch(patch_size, patch_stride)

    with torch.no_grad():
        out_torch = torch_patch(torch.from_numpy(x_np))
    out_mlx = mlx_patch(mx.array(x_np))

    _compare(out_torch, out_mlx, "Patch (aligned)", mae_tol=1e-6)

    # Test with length that's NOT a multiple of patch_size
    x_np2 = np.random.randn(2, 35).astype(np.float32)
    with torch.no_grad():
        out_torch2 = torch_patch(torch.from_numpy(x_np2))
    out_mlx2 = mlx_patch(mx.array(x_np2))

    # Compare non-NaN parts
    torch_np2 = out_torch2.detach().numpy()
    mlx_np2 = np.array(out_mlx2)

    # The first patch may have NaN padding - check shapes match
    assert torch_np2.shape == mlx_np2.shape, f"Shape mismatch: {torch_np2.shape} vs {mlx_np2.shape}"

    # Compare non-NaN values
    valid = ~np.isnan(torch_np2)
    if valid.any():
        mae = np.abs(torch_np2[valid] - mlx_np2[valid]).mean()
        print(f"\nPatch (unaligned) MAE on valid values: {mae:.10f}")
        assert mae < 1e-6, f"Patch unaligned MAE too high: {mae}"


def test_instance_norm():
    """Test InstanceNorm."""
    from chronos.chronos_bolt import InstanceNorm as TorchIN

    np.random.seed(42)
    x_np = np.random.randn(4, 100).astype(np.float32)
    # Add some NaN values
    x_np[0, 10:15] = np.nan
    x_np[2, 50:60] = np.nan

    # PyTorch
    torch_in = TorchIN(eps=1e-5, use_arcsinh=False)
    with torch.no_grad():
        out_torch, (loc_t, scale_t) = torch_in(torch.from_numpy(x_np))

    # MLX
    mlx_in = InstanceNorm(eps=1e-5, use_arcsinh=False)
    out_mlx, (loc_m, scale_m) = mlx_in(mx.array(x_np))

    _compare(loc_t, loc_m, "InstanceNorm loc", mae_tol=1e-5)
    _compare(scale_t, scale_m, "InstanceNorm scale", mae_tol=1e-5)

    # Compare only non-NaN values (PyTorch preserves NaN at NaN positions, MLX zeros them)
    torch_np = out_torch.detach().numpy()
    mlx_np = np.array(out_mlx)
    valid = ~np.isnan(torch_np)
    mae = np.abs(torch_np[valid] - mlx_np[valid]).mean()
    print(f"\nInstanceNorm output (valid only):")
    print(f"  MAE: {mae:.10f}")
    assert mae < 1e-4, f"InstanceNorm output MAE too high: {mae}"


def test_instance_norm_arcsinh():
    """Test InstanceNorm with arcsinh transformation."""
    from chronos.chronos_bolt import InstanceNorm as TorchIN

    np.random.seed(42)
    x_np = np.random.randn(4, 100).astype(np.float32)

    # PyTorch
    torch_in = TorchIN(eps=1e-5, use_arcsinh=True)
    with torch.no_grad():
        out_torch, (loc_t, scale_t) = torch_in(torch.from_numpy(x_np))

    # MLX
    mlx_in = InstanceNorm(eps=1e-5, use_arcsinh=True)
    out_mlx, (loc_m, scale_m) = mlx_in(mx.array(x_np))

    _compare(out_torch, out_mlx, "InstanceNorm arcsinh", mae_tol=1e-4)


def test_instance_norm_inverse():
    """Test InstanceNorm inverse operation."""
    from chronos.chronos_bolt import InstanceNorm as TorchIN

    np.random.seed(42)
    x_np = np.random.randn(4, 100).astype(np.float32)

    # Forward
    torch_in = TorchIN(eps=1e-5, use_arcsinh=False)
    with torch.no_grad():
        normalized_torch, (loc_t, scale_t) = torch_in(torch.from_numpy(x_np))
        reconstructed_torch = torch_in.inverse(normalized_torch, (loc_t, scale_t))

    mlx_in = InstanceNorm(eps=1e-5, use_arcsinh=False)
    normalized_mlx, (loc_m, scale_m) = mlx_in(mx.array(x_np))
    reconstructed_mlx = mlx_in.inverse(normalized_mlx, (loc_m, scale_m))

    _compare(reconstructed_torch, reconstructed_mlx, "InstanceNorm inverse", mae_tol=1e-4)


def test_relu_activation():
    """Test ReLU activation matches between frameworks."""
    np.random.seed(42)
    x_np = np.random.randn(100, 64).astype(np.float32)

    out_torch = torch.nn.functional.relu(torch.from_numpy(x_np))
    out_mlx = mlx_nn.relu(mx.array(x_np))

    _compare(out_torch, out_mlx, "ReLU", mae_tol=1e-7)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
