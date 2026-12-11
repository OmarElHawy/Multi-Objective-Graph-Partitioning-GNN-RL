"""Uniform random selection over actions allowed by the environment."""

from collections.abc import Mapping
from typing import Any

import numpy as np

from graph_partitioning.evaluation.metrics import PartitionGraph

from .common import MethodOutcome, PartitionConfig, rollout


def select_random_action(mask: np.ndarray, rng: np.random.Generator) -> int:
    """Sample uniformly from the valid partition indices."""
    valid = np.flatnonzero(mask)
    if not len(valid):
        raise ValueError("No valid actions are available")
    return int(rng.choice(valid))


def random_feasible(graph: PartitionGraph, config: PartitionConfig, seed: int,
                    settings: Mapping[str, Any]) -> MethodOutcome:
    rng = np.random.default_rng(seed)
    return rollout(graph, config, seed, lambda obs: select_random_action(obs["action_mask"], rng))
