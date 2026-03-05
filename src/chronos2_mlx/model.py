# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
from dataclasses import dataclass
from typing import Tuple

import mlx.core as mx
import mlx.nn as nn

from .config import Chronos2CoreConfig, Chronos2ForecastingConfig
from .layers import (
    Chronos2LayerNorm,
    FeedForward,
    GroupSelfAttention,
    InstanceNorm,
    Patch,
    ResidualBlock,
    TimeSelfAttention,
)


class Chronos2EncoderBlock(nn.Module):
    """A single encoder block with time self-attention, group self-attention, and feed-forward."""

    def __init__(self, config: Chronos2CoreConfig):
        super().__init__()
        self.time_self_attn = TimeSelfAttention(config)
        self.group_self_attn = GroupSelfAttention(config)
        self.feed_forward = FeedForward(config)

    def __call__(
        self,
        hidden_states: mx.array,
        *,
        position_ids: mx.array,
        attention_mask: mx.array,
        group_time_mask: mx.array,
    ) -> Tuple[mx.array, mx.array | None, mx.array | None]:
        # Time self-attention
        hidden_states, time_attn_weights = self.time_self_attn(
            hidden_states, position_ids=position_ids, attention_mask=attention_mask
        )

        # Group self-attention
        hidden_states, group_attn_weights = self.group_self_attn(hidden_states, attention_mask=group_time_mask)

        # Feed-forward
        hidden_states = self.feed_forward(hidden_states)

        return hidden_states, time_attn_weights, group_attn_weights


class Chronos2Encoder(nn.Module):
    """Full encoder with N blocks, final layer norm."""

    def __init__(self, config: Chronos2CoreConfig):
        super().__init__()
        self.block = [Chronos2EncoderBlock(config) for _ in range(config.num_layers)]
        self.final_layer_norm = Chronos2LayerNorm(config.d_model, eps=config.layer_norm_epsilon)

    @staticmethod
    def _expand_and_invert_time_attention_mask(attention_mask: mx.array) -> mx.array:
        """Expand attention mask to (batch, 1, 1, seq_len) and invert for additive masking."""
        attention_mask = attention_mask[:, None, None, :]  # (B, 1, 1, S)
        attention_mask = (1.0 - attention_mask) * -1e9
        return attention_mask

    @staticmethod
    def _construct_and_invert_group_time_mask(group_ids: mx.array, attention_mask: mx.array) -> mx.array:
        """Construct combined group+time mask for group attention."""
        # group_mask: (batch, batch) - True if same group
        group_mask = (group_ids[:, None] == group_ids[None, :]).astype(mx.float32)
        # outer product of group_mask and attention_mask
        # group_time_mask: (q_batch, kv_batch, time)
        group_time_mask = mx.einsum("qb,bt->qbt", group_mask, attention_mask)

        # reshape to (time, 1, q_batch, kv_batch)
        group_time_mask = group_time_mask.transpose(2, 0, 1)[:, None, :, :]  # (T, 1, Q, B)
        group_time_mask = (1.0 - group_time_mask) * -1e9
        return group_time_mask

    def __call__(
        self,
        inputs_embeds: mx.array,
        *,
        group_ids: mx.array,
        attention_mask: mx.array | None = None,
        position_ids: mx.array | None = None,
    ) -> Tuple[mx.array, list, list]:
        batch_size, seq_length = inputs_embeds.shape[:2]

        if position_ids is None:
            position_ids = mx.broadcast_to(mx.arange(seq_length)[None, :], (batch_size, seq_length))

        if attention_mask is None:
            attention_mask = mx.ones((batch_size, seq_length))

        # Expand time attention mask
        extended_attention_mask = self._expand_and_invert_time_attention_mask(attention_mask)

        # Construct group time mask
        group_time_mask = self._construct_and_invert_group_time_mask(group_ids, attention_mask)

        hidden_states = inputs_embeds

        all_time_attn_weights = []
        all_group_attn_weights = []

        for layer_module in self.block:
            hidden_states, time_attn_w, group_attn_w = layer_module(
                hidden_states,
                position_ids=position_ids,
                attention_mask=extended_attention_mask,
                group_time_mask=group_time_mask,
            )
            all_time_attn_weights.append(time_attn_w)
            all_group_attn_weights.append(group_attn_w)

        hidden_states = self.final_layer_norm(hidden_states)

        return hidden_states, all_time_attn_weights, all_group_attn_weights


class Chronos2Model(nn.Module):
    """Full Chronos-2 model: encoder-only with patching, instance normalization, and quantile predictions."""

    def __init__(self, config: Chronos2CoreConfig, chronos_config: Chronos2ForecastingConfig):
        super().__init__()
        self.config = config
        self.chronos_config = chronos_config
        self.model_dim = config.d_model

        if chronos_config.time_encoding_scale is None:
            chronos_config.time_encoding_scale = chronos_config.context_length

        # Embedding for special tokens ([PAD] and optionally [REG])
        vocab_size = 2 if chronos_config.use_reg_token else 1
        self.shared = nn.Embedding(vocab_size, config.d_model)

        # Input patch embedding: takes [time_enc, patch, mask] concatenated
        self.input_patch_embedding = ResidualBlock(
            in_dim=chronos_config.input_patch_size * 3,
            h_dim=config.d_ff,
            out_dim=config.d_model,
            act_fn_name=config.dense_act_fn,
            dropout_p=0.0,
        )

        # Patching layer
        self.patch = Patch(
            patch_size=chronos_config.input_patch_size,
            patch_stride=chronos_config.input_patch_stride,
        )

        # Instance normalization
        self.instance_norm = InstanceNorm(use_arcsinh=chronos_config.use_arcsinh)

        # Encoder
        encoder_config = copy.copy(config)
        encoder_config.is_decoder = False
        self.encoder = Chronos2Encoder(encoder_config)

        # Quantiles
        self.num_quantiles = len(chronos_config.quantiles)
        self._quantiles = mx.array(chronos_config.quantiles)

        # Output patch embedding
        self.output_patch_embedding = ResidualBlock(
            in_dim=config.d_model,
            h_dim=config.d_ff,
            out_dim=self.num_quantiles * chronos_config.output_patch_size,
            act_fn_name=config.dense_act_fn,
            dropout_p=0.0,
        )

    def _prepare_patched_context(
        self, context: mx.array, context_mask: mx.array | None = None
    ) -> Tuple[mx.array, mx.array, Tuple[mx.array, mx.array]]:
        if context_mask is None:
            context_mask = (~mx.isnan(context)).astype(mx.float32)
        else:
            context_mask = context_mask.astype(mx.float32)

        batch_size, context_length = context.shape

        # Truncate to model's context length
        if context_length > self.chronos_config.context_length:
            context = context[..., -self.chronos_config.context_length :]
            context_mask = context_mask[..., -self.chronos_config.context_length :]

        # Instance normalization
        context, loc_scale = self.instance_norm(context)

        # Patching
        patched_context = self.patch(context)
        patched_mask = self.patch(context_mask)
        # Replace NaN with 0 in mask
        patched_mask = mx.where(mx.isnan(patched_mask), mx.zeros_like(patched_mask), patched_mask)
        patched_context = mx.where(patched_mask > 0.0, patched_context, mx.zeros_like(patched_context))

        # Attention mask: 1 if at least one item in patch is observed
        attention_mask = (patched_mask.sum(axis=-1) > 0).astype(mx.float32)  # (batch, num_patches)
        num_context_patches = attention_mask.shape[-1]

        # Context time encoding
        final_context_length = num_context_patches * self.chronos_config.input_patch_size
        time_values = mx.arange(-final_context_length, 0).astype(mx.float32)
        # Reshape to (num_patches, patch_size)
        context_time_enc = time_values.reshape(num_context_patches, self.chronos_config.input_patch_size)
        # Broadcast to batch: (batch, num_patches, patch_size)
        context_time_enc = mx.broadcast_to(
            context_time_enc[None, :, :], (batch_size, num_context_patches, self.chronos_config.input_patch_size)
        )
        context_time_enc = context_time_enc / self.chronos_config.time_encoding_scale

        # Concatenate [time_enc, context, mask]
        patched_context = mx.concatenate([context_time_enc, patched_context, patched_mask], axis=-1)

        return patched_context, attention_mask, loc_scale

    def _prepare_patched_future(
        self,
        future_covariates: mx.array | None,
        future_covariates_mask: mx.array | None,
        loc_scale: Tuple[mx.array, mx.array],
        num_output_patches: int,
        batch_size: int,
    ) -> Tuple[mx.array, mx.array]:
        output_patch_size = self.chronos_config.output_patch_size

        if future_covariates is not None:
            future_covariates, _ = self.instance_norm(future_covariates, loc_scale)

            if future_covariates_mask is None:
                future_covariates_mask = (~mx.isnan(future_covariates)).astype(mx.float32)

            future_covariates = mx.where(future_covariates_mask > 0.0, future_covariates, mx.zeros_like(future_covariates))

            # Pad if needed
            total_len = num_output_patches * output_patch_size
            if total_len > future_covariates.shape[-1]:
                pad_len = total_len - future_covariates.shape[-1]
                pad_shape = (*future_covariates.shape[:-1], pad_len)
                future_covariates = mx.concatenate(
                    [future_covariates, mx.zeros(pad_shape, dtype=future_covariates.dtype)], axis=-1
                )
                future_covariates_mask = mx.concatenate(
                    [future_covariates_mask, mx.zeros(pad_shape, dtype=future_covariates_mask.dtype)], axis=-1
                )

            # Reshape to patches
            patched_future_covariates = future_covariates.reshape(batch_size, num_output_patches, output_patch_size)
            patched_future_covariates_mask = future_covariates_mask.reshape(
                batch_size, num_output_patches, output_patch_size
            )
        else:
            patched_future_covariates = mx.zeros((batch_size, num_output_patches, output_patch_size))
            patched_future_covariates_mask = mx.zeros((batch_size, num_output_patches, output_patch_size))

        # Future time encoding
        final_future_length = num_output_patches * output_patch_size
        future_time_values = mx.arange(0, final_future_length).astype(mx.float32)
        future_time_enc = future_time_values.reshape(num_output_patches, output_patch_size)
        future_time_enc = mx.broadcast_to(
            future_time_enc[None, :, :], (batch_size, num_output_patches, output_patch_size)
        )
        future_time_enc = future_time_enc / self.chronos_config.time_encoding_scale

        patched_future = mx.concatenate(
            [future_time_enc, patched_future_covariates, patched_future_covariates_mask], axis=-1
        )

        return patched_future, patched_future_covariates_mask

    def _compute_loss(
        self,
        quantile_preds: mx.array,
        future_target: mx.array,
        future_target_mask: mx.array | None,
        patched_future_covariates_mask: mx.array,
        loc_scale: Tuple[mx.array, mx.array],
        num_output_patches: int,
    ) -> mx.array:
        batch_size = future_target.shape[0]
        output_patch_size = self.chronos_config.output_patch_size

        # Normalize target
        future_target, _ = self.instance_norm(future_target, loc_scale)
        future_target = mx.expand_dims(future_target, axis=1)  # (B, 1, H)

        if future_target_mask is not None:
            future_target_mask = mx.expand_dims(future_target_mask, axis=1)
        else:
            future_target_mask = (~mx.isnan(future_target)).astype(mx.float32)

        future_target = mx.where(future_target_mask > 0.0, future_target, mx.zeros_like(future_target))

        # Pad if needed
        if quantile_preds.shape[-1] > future_target.shape[-1]:
            pad_len = quantile_preds.shape[-1] - future_target.shape[-1]
            pad_shape = (*future_target.shape[:-1], pad_len)
            future_target = mx.concatenate([future_target, mx.zeros(pad_shape)], axis=-1)
            future_target_mask = mx.concatenate([future_target_mask, mx.zeros(pad_shape)], axis=-1)

        # Quantile loss
        quantiles = self._quantiles.reshape(1, self.num_quantiles, 1)
        quantile_loss = 2 * mx.abs(
            (future_target - quantile_preds) * ((future_target <= quantile_preds).astype(mx.float32) - quantiles)
        )

        # Mask
        inv_future_covariate_mask = 1 - patched_future_covariates_mask.reshape(
            batch_size, 1, num_output_patches * output_patch_size
        )
        loss_mask = future_target_mask.astype(mx.float32) * inv_future_covariate_mask
        loss = quantile_loss * loss_mask

        # mean over horizon, sum over quantiles, mean over batch
        loss = loss.mean(axis=-1).sum(axis=-1).mean()
        return loss

    def encode(
        self,
        context: mx.array,
        context_mask: mx.array | None = None,
        group_ids: mx.array | None = None,
        future_covariates: mx.array | None = None,
        future_covariates_mask: mx.array | None = None,
        num_output_patches: int = 1,
    ) -> Tuple[mx.array, Tuple[mx.array, mx.array], mx.array, int]:
        batch_size = context.shape[0]

        patched_context, attention_mask, loc_scale = self._prepare_patched_context(
            context=context, context_mask=context_mask
        )
        num_context_patches = attention_mask.shape[-1]

        # Input embeddings
        input_embeds = self.input_patch_embedding(patched_context)

        # Append [REG] token if needed
        if self.chronos_config.use_reg_token:
            reg_input_ids = mx.full((batch_size, 1), self.config.reg_token_id, dtype=mx.int32)
            reg_embeds = self.shared(reg_input_ids)
            input_embeds = mx.concatenate([input_embeds, reg_embeds], axis=1)
            attention_mask = mx.concatenate(
                [attention_mask, mx.ones((batch_size, 1))], axis=-1
            )

        # Future embeddings
        patched_future, patched_future_covariates_mask = self._prepare_patched_future(
            future_covariates=future_covariates,
            future_covariates_mask=future_covariates_mask,
            loc_scale=loc_scale,
            num_output_patches=num_output_patches,
            batch_size=batch_size,
        )
        future_attention_mask = mx.ones((batch_size, num_output_patches))
        future_embeds = self.input_patch_embedding(patched_future)

        # Concatenate context and future
        input_embeds = mx.concatenate([input_embeds, future_embeds], axis=1)
        attention_mask = mx.concatenate([attention_mask, future_attention_mask], axis=-1)

        if group_ids is None:
            group_ids = mx.arange(batch_size)

        encoder_outputs, time_attn_w, group_attn_w = self.encoder(
            attention_mask=attention_mask,
            inputs_embeds=input_embeds,
            group_ids=group_ids,
        )

        return encoder_outputs, loc_scale, patched_future_covariates_mask, num_context_patches

    def __call__(
        self,
        context: mx.array,
        context_mask: mx.array | None = None,
        group_ids: mx.array | None = None,
        future_covariates: mx.array | None = None,
        future_covariates_mask: mx.array | None = None,
        num_output_patches: int = 1,
        future_target: mx.array | None = None,
        future_target_mask: mx.array | None = None,
    ) -> Tuple[mx.array | None, mx.array]:
        """Forward pass.

        Returns
        -------
        Tuple of (loss, quantile_preds)
        - loss: scalar if future_target provided, else None
        - quantile_preds: (batch, num_quantiles, prediction_length)
        """
        batch_size = context.shape[0]

        encoder_outputs, loc_scale, patched_future_covariates_mask, num_context_patches = self.encode(
            context=context,
            context_mask=context_mask,
            group_ids=group_ids,
            future_covariates=future_covariates,
            future_covariates_mask=future_covariates_mask,
            num_output_patches=num_output_patches,
        )

        hidden_states = encoder_outputs

        # Extract last num_output_patches hidden states
        forecast_embeds = hidden_states[:, -num_output_patches:]
        quantile_preds = self.output_patch_embedding(forecast_embeds)

        # Reshape: (B, N, Q*P) -> (B, Q, N*P)
        output_patch_size = self.chronos_config.output_patch_size
        quantile_preds = quantile_preds.reshape(
            batch_size, num_output_patches, self.num_quantiles, output_patch_size
        )
        quantile_preds = quantile_preds.transpose(0, 2, 1, 3).reshape(
            batch_size, self.num_quantiles, num_output_patches * output_patch_size
        )

        # Compute loss if target provided
        loss = None
        if future_target is not None:
            loss = self._compute_loss(
                quantile_preds=quantile_preds,
                future_target=future_target,
                future_target_mask=future_target_mask,
                patched_future_covariates_mask=patched_future_covariates_mask,
                loc_scale=loc_scale,
                num_output_patches=num_output_patches,
            )

        # Unscale predictions
        pred_h = num_output_patches * output_patch_size
        quantile_preds_flat = quantile_preds.reshape(batch_size, self.num_quantiles * pred_h)
        quantile_preds_flat = self.instance_norm.inverse(quantile_preds_flat, loc_scale)
        quantile_preds = quantile_preds_flat.reshape(batch_size, self.num_quantiles, pred_h)

        return loss, quantile_preds
