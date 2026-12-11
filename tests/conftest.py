"""Configuration fixture for the learned-model tests."""

from pathlib import Path

import pytest
import torch

from graph_partitioning.data.preprocess import load_config


@pytest.fixture(scope="session")
def phase4_settings():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield load_config(Path(__file__).resolve().parents[1] / "configs" / "train_dqn.yaml")
    finally:
        torch.set_num_threads(previous)
