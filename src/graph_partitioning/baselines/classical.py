"""The NetworkX weighted Kernighan–Lin bipartition baseline."""

from collections.abc import Mapping
from typing import Any

import networkx as nx

from graph_partitioning.evaluation.metrics import PartitionGraph

from .common import MethodOutcome, PartitionConfig, canonical_assignment, networkx_graph


def kernighan_lin(graph: PartitionGraph, config: PartitionConfig, seed: int,
                  settings: Mapping[str, Any]) -> MethodOutcome:
    """Rank prespecified restarts by common feasibility, objective, and labels."""
    restarts, max_iter = settings["restarts"], settings["max_iter"]
    if type(restarts) is not int or type(max_iter) is not int or min(restarts, max_iter) < 1:
        raise ValueError("Kernighan–Lin restarts and max_iter must be positive integers")
    native = networkx_graph(graph)
    if len(native) < 2:
        return MethodOutcome(status="infeasible", error="Two nonempty partitions require two nodes")
    candidates = []
    for offset in range(restarts):
        left, right = nx.community.kernighan_lin_bisection(
            native, partition=None, weight="weight", max_iter=max_iter, seed=seed + offset,
        )
        if left & right or left | right != set(native):
            raise ValueError("Kernighan–Lin did not partition every node exactly once")
        assignment = canonical_assignment(tuple(int(node in right) for node in native), len(native))
        metrics = config.score(graph, assignment)
        candidates.append((not metrics.feasible, metrics.objective, assignment, offset))
    _, _, winner, offset = min(candidates)
    return MethodOutcome(winner, metadata={"restarts": restarts, "max_iter": max_iter,
                                          "selected_restart_seed": seed + offset,
                                          "initialization": "seeded_balanced_cardinality"})
