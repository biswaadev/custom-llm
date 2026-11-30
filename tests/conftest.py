"""Pytest configuration: fixed seeds for reproducible CPU tests."""

import torch

SEED = 42


def pytest_configure(config):
    torch.manual_seed(SEED)