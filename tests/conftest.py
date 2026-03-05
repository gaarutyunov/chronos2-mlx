"""Pytest configuration and shared fixtures."""

import pytest


def pytest_collection_modifyitems(config, items):
    """Auto-mark tests that require specific dependencies."""
    for item in items:
        if "torch_model" in item.fixturenames or "chronos_torch" in item.fixturenames:
            item.add_marker(pytest.mark.requires_torch)
        if "model_weights" in item.fixturenames:
            item.add_marker(pytest.mark.requires_weights)
