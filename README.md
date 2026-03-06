# Chronos-2 MLX

MLX implementation of [Chronos-2](https://github.com/amazon-science/chronos-forecasting) time series forecasting for Apple Silicon.

Chronos-2 is a pretrained encoder-only transformer that produces quantile forecasts directly from raw time series data. This package provides an efficient MLX port with weight conversion utilities for running inference on Apple Silicon (M1/M2/M3/M4).

## Installation

```bash
pip install -e .
```

For notebook examples:

```bash
pip install -e ".[notebook]"
```

## Quick Start

### 1. Convert Pretrained Weights

Download a Chronos-2 model from HuggingFace and convert to MLX format:

```python
from chronos2_mlx.convert_weights import convert_from_huggingface

weights_path = convert_from_huggingface(
    "amazon/chronos-bolt-small",
    output_dir="weights/",
)
```

### 2. Load and Run Inference

```python
import numpy as np
import mlx.core as mx
from chronos2_mlx.convert_weights import load_mlx_model

model = load_mlx_model(weights_path)

# AirPassengers dataset (or any 1D time series)
context = mx.array(np.array([112, 118, 132, 129, 121, ...], dtype=np.float32).reshape(1, -1))

loss, quantile_preds = model(context, num_output_patches=1)
# quantile_preds shape: (batch, num_quantiles, prediction_length)

median = np.array(quantile_preds)[0, 4, :]  # 0.5 quantile
```

## Notebook

See [`notebooks/validation.ipynb`](notebooks/validation.ipynb) for a complete end-to-end example that:

1. Downloads and converts pretrained weights from HuggingFace
2. Loads the MLX model
3. Forecasts the classic AirPassengers dataset
4. Visualizes quantile predictions with confidence intervals
5. Evaluates forecast accuracy against held-out ground truth

## Architecture

Chronos-2 is an encoder-only transformer with:

- **Instance normalization** for input preprocessing
- **Patching** to segment time series into fixed-size patches
- **Time self-attention** with rotary position embeddings (RoPE)
- **Group self-attention** for cross-series attention within batches
- **Quantile prediction heads** producing calibrated prediction intervals

| Component | Description |
|-----------|-------------|
| `Chronos2Model` | Full model with patching, normalization, encoder, and quantile heads |
| `Chronos2Encoder` | Multi-layer encoder with time and group attention |
| `convert_from_huggingface` | Download and convert HuggingFace models to MLX |
| `load_mlx_model` | Load converted weights into an MLX model |

## Testing

Tests validate numerical equivalence against the original PyTorch implementation:

```bash
pip install -r requirements-test.txt
pytest
```

## Requirements

- Python >= 3.11
- MLX >= 0.20.0
- Apple Silicon (M1/M2/M3/M4)

## License

Apache-2.0. See [LICENSE](LICENSE).

## Acknowledgments

Based on [Chronos: Pretrained Models for Time Series Forecasting](https://github.com/amazon-science/chronos-forecasting) by Amazon Science.
