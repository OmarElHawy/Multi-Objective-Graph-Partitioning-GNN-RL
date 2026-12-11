"""A marginal-cut and projected-load heuristic for masked node assignment."""

from collections.abc import Mapping
from math import fsum, isfinite
from typing import Any

import numpy as np

from graph_partitioning.evaluation.metrics import PartitionGraph, normalize_cut, partition_capacity

from .common import MethodOutcome, PartitionConfig, rollout


def greedy_action_scores(graph: PartitionGraph, obs: dict[str, Any],
                         coefficient: float, target_load: float) -> dict[int, float]:
    """Score allowed actions by delta cut / W + coefficient * projected load / B."""
    if not isfinite(coefficient) or coefficient < 0 or not isfinite(target_load) or target_load <= 0:
        raise ValueError("Greedy coefficient must be nonnegative and target load must be positive")
    allowed = np.flatnonzero(obs["action_mask"])
    if not len(allowed):
        raise ValueError("No valid greedy action is available")
    node = int(obs["current_node"])
    assignment = obs["assignment"]
    scores = {}
    for action in map(int, allowed):
        cut = fsum(weight for neighbor, weight in graph.adjacency[node]
                   if assignment[neighbor] >= 0 and assignment[neighbor] != action)
        projected = int(obs["partition_loads"][action]) + graph.node_loads[node]
        scores[action] = normalize_cut(cut, graph.total_edge_weight) + coefficient * projected / target_load
    return scores


def select_greedy_action(graph: PartitionGraph, obs: dict[str, Any],
                         coefficient: float, target_load: float) -> int:
    """Return the valid minimum-score action. Equal scores prefer the lower index."""
    scores = greedy_action_scores(graph, obs, coefficient, target_load)
    return min(scores, key=lambda action: (scores[action], action))


def greedy(graph: PartitionGraph, config: PartitionConfig, seed: int,
           settings: Mapping[str, Any]) -> MethodOutcome:
    coefficient = float(settings["coefficient"])
    target, _ = partition_capacity(graph.total_node_load, config.partitions, config.tolerance)
    return rollout(graph, config, seed, lambda obs: select_greedy_action(graph, obs, coefficient, target))
