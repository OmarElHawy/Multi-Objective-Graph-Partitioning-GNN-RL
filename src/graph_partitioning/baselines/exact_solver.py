"""Exhaustive feasible bipartition optimization for graphs up to 16 nodes."""

from collections.abc import Mapping
from typing import Any

import numpy as np

from graph_partitioning.evaluation.metrics import (
    PartitionGraph, load_imbalance, normalize_cut, partition_capacity,
)

from .common import MethodOutcome, PartitionConfig, integer_edge_units

EXACT_SIZE_LIMIT = 16
INT64_MAX = int(np.iinfo(np.int64).max)


def exact_solver(graph: PartitionGraph, config: PartitionConfig, seed: int,
                 settings: Mapping[str, Any]) -> MethodOutcome:
    """Enumerate the full symmetry-reduced space and certify the feasible optimum."""
    if config.partitions != 2:
        raise ValueError("The exact solver supports K=2 only")
    nodes = len(graph.node_loads)
    if nodes > EXACT_SIZE_LIMIT:
        return MethodOutcome(status="unavailable", error=f"Exact solver is limited to n <= {EXACT_SIZE_LIMIT}",
                             metadata={"size_limit": EXACT_SIZE_LIMIT})
    _, capacity = partition_capacity(graph.total_node_load, config.partitions, config.tolerance)
    candidates = 1 << (nodes - 1)
    labels = np.zeros((candidates, nodes), dtype=np.bool_)
    if nodes > 1:
        codes = np.arange(candidates, dtype=np.uint32)[:, None]
        shifts = np.arange(nodes - 2, -1, -1, dtype=np.int64)
        labels[:, 1:] = (codes >> shifts) & 1

    dtype = np.int64 if graph.total_node_load <= INT64_MAX else object
    partition_one = labels @ np.asarray(graph.node_loads, dtype=dtype)
    partition_zero = graph.total_node_load - partition_one
    feasible = (partition_one > 0) & (partition_zero > 0)
    feasible &= (partition_one <= capacity) & (partition_zero <= capacity)
    choices = labels[feasible]
    metadata = {"candidates_considered": candidates, "feasible_assignments": len(choices),
                "size_limit": EXACT_SIZE_LIMIT, "tie_break": "lexicographic_assignment"}
    if not len(choices):
        return MethodOutcome(status="infeasible", metadata=metadata,
                             error="No nonempty assignment satisfies both capacities")

    # Integer accumulation preserves all binary edge weights until one final rounding.
    units, denominator = integer_edge_units(graph)
    cut_dtype = np.int64 if sum(units) <= INT64_MAX else object
    cut_units = np.zeros(len(choices), dtype=cut_dtype)
    for (u, v, _), units_for_edge in zip(graph.edges, units, strict=True):
        cut_units[choices[:, u] != choices[:, v]] += units_for_edge

    max_loads = np.maximum(partition_zero[feasible], partition_one[feasible])
    best = float("inf")
    best_index = 0
    for index, (integer_cut, max_load) in enumerate(zip(cut_units, max_loads, strict=True)):
        cut = normalize_cut(int(integer_cut) / denominator, graph.total_edge_weight)
        imbalance = load_imbalance(int(max_load), graph.total_node_load, config.partitions)
        objective = config.weights.score(cut, imbalance, 0.0)
        if objective < best:
            best, best_index = objective, index
    assignment = tuple(map(int, choices[best_index]))
    return MethodOutcome(assignment, metadata={**metadata, "optimal_objective": best})
