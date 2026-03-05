#!/bin/bash
# Run tests in a Docker container to match CI environment
set -e

echo "Building Docker test image..."
docker run --rm -it -v "$(pwd)":/workspace -w /workspace python:3.12-slim bash -c '
    apt-get update && apt-get install -y cmake ninja-build libblas-dev liblapack-dev liblapacke-dev libopenblas-dev gfortran git
    pip install --upgrade pip
    cd /tmp && git clone https://github.com/ml-explore/mlx.git && cd mlx && pip install .
    cd /workspace
    pip install -r requirements.txt
    pip install -r requirements-test.txt
    pip install -e .
    cd /tmp && git clone https://github.com/amazon-science/chronos-forecasting.git
    cd chronos-forecasting
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install -e ".[dev]"
    cd /workspace
    pytest tests/ -v -s --tb=short
'
