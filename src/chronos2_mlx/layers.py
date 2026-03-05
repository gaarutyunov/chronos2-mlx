# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import math
from typing import Tuple

import mlx.core as mx
import mlx.nn as nn

from .config import Chronos2CoreConfig

# Activation function mapping
ACT2FN = {
    "relu": nn.relu,
    "gelu": nn.gelu,
    "silu": nn.silu,
    "tanh": mx.tanh,
}


class Patch(nn.Module):
    """Patches a 1D time series into fixed-size segments."""

    def __init__(self, patch_size: int, patch_stride: int) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.patch_stride = patch_stride

    def __call__(self, x: mx.array) -> mx.array:
        length = x.shape[-1]

        # Pad with NaN at the front if length is not divisible by patch_size
        if length % self.patch_size != 0:
            pad_size = self.patch_size - (length % self.patch_size)
            pad_shape = (*x.shape[:-1], pad_size)
            padding = mx.full(pad_shape, float("nan"), dtype=x.dtype)
            x = mx.concatenate([padding, x], axis=-1)

        # Unfold into patches using reshape when stride == patch_size
        new_length = x.shape[-1]
        num_patches = (new_length - self.patch_size) // self.patch_stride + 1

        if x.ndim == 1:
            indices = mx.arange(self.patch_size)[None, :] + mx.arange(num_patches)[:, None] * self.patch_stride
            return x[indices]
        else:
            # Batch case: (batch, length) -> (batch, num_patches, patch_size)
            batch_size = x.shape[0]
            indices = mx.arange(self.patch_size)[None, :] + mx.arange(num_patches)[:, None] * self.patch_stride
            # Gather along last dim
            result = mx.zeros((batch_size, num_patches, self.patch_size), dtype=x.dtype)
            patches = []
            for i in range(num_patches):
                start = i * self.patch_stride
                end = start + self.patch_size
                patches.append(x[..., start:end])
            return mx.stack(patches, axis=-2)


class InstanceNorm(nn.Module):
    """Apply standardization along the last dimension, optionally with arcsinh."""

    def __init__(self, eps: float = 1e-5, use_arcsinh: bool = False) -> None:
        super().__init__()
        self.eps = eps
        self.use_arcsinh = use_arcsinh

    def __call__(
        self, x: mx.array, loc_scale: Tuple[mx.array, mx.array] | None = None
    ) -> Tuple[mx.array, Tuple[mx.array, mx.array]]:
        if loc_scale is None:
            # Compute mean ignoring NaN
            is_valid = mx.where(mx.isnan(x), mx.zeros_like(x), mx.ones_like(x))
            x_clean = mx.where(mx.isnan(x), mx.zeros_like(x), x)
            count = mx.maximum(is_valid.sum(axis=-1, keepdims=True), mx.array(1.0))
            loc = x_clean.sum(axis=-1, keepdims=True) / count

            # Compute std ignoring NaN
            diff = mx.where(mx.isnan(x), mx.zeros_like(x), x - loc)
            var = (diff * diff).sum(axis=-1, keepdims=True) / count
            scale = mx.sqrt(var)
            scale = mx.where(scale == 0, mx.array(self.eps), scale)
        else:
            loc, scale = loc_scale

        scaled_x = (mx.where(mx.isnan(x), mx.zeros_like(x), x) - loc) / scale

        if self.use_arcsinh:
            scaled_x = mx.arcsinh(scaled_x)

        return scaled_x, (loc, scale)

    def inverse(self, x: mx.array, loc_scale: Tuple[mx.array, mx.array]) -> mx.array:
        loc, scale = loc_scale

        if self.use_arcsinh:
            x = mx.sinh(x)

        x = x * scale + loc
        return x


class RoPE(nn.Module):
    """Rotary Position Embedding.

    Applies rotary position embeddings (RoPE) to input tensors.
    """

    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.base = base
        inv_freq = 1.0 / (self.base ** (mx.arange(0, self.dim, 2).astype(mx.float32) / self.dim))
        self._inv_freq = inv_freq

    def __call__(self, x: mx.array, position_ids: mx.array) -> Tuple[mx.array, mx.array]:
        # x: [bs, num_attention_heads, seq_len, head_size]
        # position_ids: [bs, seq_len]
        inv_freq_expanded = self._inv_freq[None, :, None]  # (1, dim//2, 1)
        position_ids_expanded = position_ids[:, None, :].astype(mx.float32)  # (bs, 1, seq_len)

        freqs = inv_freq_expanded * position_ids_expanded  # (bs, dim//2, seq_len)
        freqs = mx.transpose(freqs, axes=(0, 2, 1))  # (bs, seq_len, dim//2)
        emb = mx.concatenate([freqs, freqs], axis=-1)  # (bs, seq_len, dim)
        cos = mx.cos(emb)
        sin = mx.sin(emb)
        return cos.astype(x.dtype), sin.astype(x.dtype)

    @staticmethod
    def rotate_half(x: mx.array) -> mx.array:
        """Rotates half the hidden dims of the input."""
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return mx.concatenate([-x2, x1], axis=-1)

    @staticmethod
    def apply_rotary_pos_emb(
        q: mx.array, k: mx.array, cos: mx.array, sin: mx.array, unsqueeze_dim: int = 1
    ) -> Tuple[mx.array, mx.array]:
        """Applies Rotary Position Embedding to the query and key tensors."""
        cos = mx.expand_dims(cos, axis=unsqueeze_dim)
        sin = mx.expand_dims(sin, axis=unsqueeze_dim)
        q_embed = (q * cos) + (RoPE.rotate_half(q) * sin)
        k_embed = (k * cos) + (RoPE.rotate_half(k) * sin)
        return q_embed, k_embed


class Chronos2LayerNorm(nn.Module):
    """T5-style layer norm: no bias, no mean subtraction."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = mx.ones((hidden_size,))
        self.variance_epsilon = eps

    def __call__(self, hidden_states: mx.array) -> mx.array:
        # Compute in float32
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.astype(mx.float32)
        variance = (hidden_states * hidden_states).mean(axis=-1, keepdims=True)
        hidden_states = hidden_states * mx.rsqrt(variance + self.variance_epsilon)
        return (self.weight * hidden_states).astype(input_dtype)


class MLP(nn.Module):
    """Feed-forward MLP layer."""

    def __init__(self, config: Chronos2CoreConfig):
        super().__init__()
        self.wi = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.wo = nn.Linear(config.d_ff, config.d_model, bias=False)
        self._act_fn = ACT2FN[config.dense_act_fn]

    def __call__(self, hidden_states: mx.array) -> mx.array:
        hidden_states = self.wi(hidden_states)
        hidden_states = self._act_fn(hidden_states)
        hidden_states = self.wo(hidden_states)
        return hidden_states


class FeedForward(nn.Module):
    """Feed-forward block with layer norm and residual connection."""

    def __init__(self, config: Chronos2CoreConfig):
        super().__init__()
        self.mlp = MLP(config)
        self.layer_norm = Chronos2LayerNorm(config.d_model, eps=config.layer_norm_epsilon)

    def __call__(self, hidden_states: mx.array) -> mx.array:
        forwarded_states = self.layer_norm(hidden_states)
        forwarded_states = self.mlp(forwarded_states)
        hidden_states = hidden_states + forwarded_states
        return hidden_states


class MHA(nn.Module):
    """Multi-head Attention Layer."""

    def __init__(self, config: Chronos2CoreConfig, use_rope: bool = True):
        super().__init__()
        self.d_model = config.d_model
        self.kv_proj_dim = config.d_kv
        self.n_heads = config.num_heads
        self.inner_dim = self.n_heads * self.kv_proj_dim

        self.q = nn.Linear(self.d_model, self.inner_dim, bias=False)
        self.k = nn.Linear(self.d_model, self.inner_dim, bias=False)
        self.v = nn.Linear(self.d_model, self.inner_dim, bias=False)
        self.o = nn.Linear(self.inner_dim, self.d_model, bias=False)

        self.use_rope = use_rope
        if use_rope:
            self.rope_embed = RoPE(dim=self.kv_proj_dim, base=config.rope_theta)

    def __call__(
        self,
        hidden_states: mx.array,
        mask: mx.array,
        encoder_states: mx.array | None = None,
        position_ids: mx.array | None = None,
    ) -> Tuple[mx.array, mx.array | None]:
        if self.use_rope:
            assert position_ids is not None, "position_ids must be provided when use_rope=True"

        batch_size = hidden_states.shape[0]
        seq_length = hidden_states.shape[1]

        # Project Q, K, V
        query_states = self.q(hidden_states).reshape(batch_size, seq_length, self.n_heads, self.kv_proj_dim)
        query_states = query_states.transpose(0, 2, 1, 3)  # (B, H, S, D)

        kv_input = encoder_states if encoder_states is not None else hidden_states
        kv_seq_length = kv_input.shape[1]

        key_states = self.k(kv_input).reshape(batch_size, kv_seq_length, self.n_heads, self.kv_proj_dim)
        key_states = key_states.transpose(0, 2, 1, 3)

        value_states = self.v(kv_input).reshape(batch_size, kv_seq_length, self.n_heads, self.kv_proj_dim)
        value_states = value_states.transpose(0, 2, 1, 3)

        # Apply RoPE for self-attention only
        if encoder_states is None and self.use_rope:
            cos, sin = self.rope_embed(value_states, position_ids)
            query_states, key_states = RoPE.apply_rotary_pos_emb(query_states, key_states, cos, sin)

        # Compute attention scores (no scaling - matches Chronos-2 implementation)
        scores = query_states @ key_states.transpose(0, 1, 3, 2)  # (B, H, Q, K)
        scores = scores + mask
        attn_weights = mx.softmax(scores.astype(mx.float32), axis=-1).astype(scores.dtype)
        attn_output = attn_weights @ value_states

        # Reshape and project
        attn_output = attn_output.transpose(0, 2, 1, 3).reshape(batch_size, seq_length, self.inner_dim)
        attn_output = self.o(attn_output)

        return attn_output, attn_weights


class TimeSelfAttention(nn.Module):
    """Self-attention along the time dimension with RoPE."""

    def __init__(self, config: Chronos2CoreConfig):
        super().__init__()
        self.self_attention = MHA(config, use_rope=True)
        self.layer_norm = Chronos2LayerNorm(config.d_model, eps=config.layer_norm_epsilon)

    def __call__(
        self,
        hidden_states: mx.array,
        attention_mask: mx.array,
        position_ids: mx.array,
    ) -> Tuple[mx.array, mx.array | None]:
        normed_hidden_states = self.layer_norm(hidden_states)
        attn_output, attn_weights = self.self_attention(
            normed_hidden_states, position_ids=position_ids, mask=attention_mask
        )
        hidden_states = hidden_states + attn_output
        return hidden_states, attn_weights


class GroupSelfAttention(nn.Module):
    """Self-attention along the batch axis, masked by group IDs."""

    def __init__(self, config: Chronos2CoreConfig):
        super().__init__()
        self.self_attention = MHA(config, use_rope=False)
        self.layer_norm = Chronos2LayerNorm(config.d_model, eps=config.layer_norm_epsilon)

    def __call__(
        self,
        hidden_states: mx.array,
        attention_mask: mx.array,
    ) -> Tuple[mx.array, mx.array | None]:
        # Flip time and batch axes: (batch, time, d) -> (time, batch, d)
        hidden_states = hidden_states.transpose(1, 0, 2)
        normed_hidden_states = self.layer_norm(hidden_states)
        attn_output, attn_weights = self.self_attention(normed_hidden_states, mask=attention_mask)
        hidden_states = hidden_states + attn_output
        # Flip back: (time, batch, d) -> (batch, time, d)
        hidden_states = hidden_states.transpose(1, 0, 2)
        return hidden_states, attn_weights


class ResidualBlock(nn.Module):
    """A generic residual block for input and output embedding layers."""

    def __init__(
        self,
        in_dim: int,
        h_dim: int,
        out_dim: int,
        act_fn_name: str,
        dropout_p: float = 0.0,
        use_layer_norm: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_layer = nn.Linear(in_dim, h_dim)
        self._act_fn = ACT2FN[act_fn_name]
        self.output_layer = nn.Linear(h_dim, out_dim)
        self.residual_layer = nn.Linear(in_dim, out_dim)
        self.use_layer_norm = use_layer_norm
        if use_layer_norm:
            self.layer_norm = Chronos2LayerNorm(out_dim)

    def __call__(self, x: mx.array) -> mx.array:
        hid = self._act_fn(self.hidden_layer(x))
        out = self.output_layer(hid)
        res = self.residual_layer(x)

        out = out + res

        if self.use_layer_norm:
            return self.layer_norm(out)
        return out
