# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, field
from typing import List, Literal


@dataclass
class Chronos2CoreConfig:
    """Core T5-like configuration for Chronos-2."""

    d_model: int = 512
    d_kv: int = 64
    d_ff: int = 2048
    num_layers: int = 6
    num_heads: int = 8
    dropout_rate: float = 0.0
    layer_norm_epsilon: float = 1e-6
    initializer_factor: float = 0.05
    feed_forward_proj: str = "relu"
    vocab_size: int = 2
    pad_token_id: int = 0
    rope_theta: float = 10000.0
    is_decoder: bool = False

    # Derived fields
    chronos_config: dict = field(default_factory=dict)
    reg_token_id: int = 1

    @property
    def dense_act_fn(self) -> str:
        act_info = self.feed_forward_proj.split("-")
        return act_info[-1]

    @property
    def is_gated_act(self) -> bool:
        act_info = self.feed_forward_proj.split("-")
        return act_info[0] == "gated"


@dataclass
class Chronos2ForecastingConfig:
    """Forecasting-specific configuration for Chronos-2."""

    context_length: int = 2048
    output_patch_size: int = 64
    input_patch_size: int = 64
    input_patch_stride: int = 64
    quantiles: List[float] = field(default_factory=lambda: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    use_reg_token: bool = False
    use_arcsinh: bool = False
    max_output_patches: int = 1
    time_encoding_scale: int | None = None
