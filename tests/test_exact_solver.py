"""Cross-check the exact solver against full independent brute force."""

from itertools import product
from math import ceil, floor, fsum

import networkx as nx
import pytest

from graph_partitioning.baselines.common import PartitionConfig, run_method
from graph_partitioning.baselines.exact_solver import exact_solver
from graph_partitioning.evaluation.metrics import PartitionGraph, evaluate_partition
from graph_partitioning.evaluation.objective import ObjectiveWeights, optimality_gap


def brute_force(graph, cfg):
    loads = [graph.nodes[i].get("load", 1) for i in range(len(graph))]
    total = sum(loads)
    target = total / 2
    cap = max(ceil(target), floor(target * (1 + cfg.tolerance)))
    edge_total = fsum(float(data.get("weight", 1)) for _, _, data in graph.edges(data=True))
    feasible = []
    for labels in product((0, 1), repeat=len(graph)):
        part_loads = [sum(load for node, load in enumerate(loads) if labels[node] == p) for p in (0, 1)]
        if not min(part_loads) or max(part_loads) > cap:
            continue
        cut = fsum(float(data.get("weight", 1)) for u, v, data in graph.edges(data=True) if labels[u] != labels[v])
        value = cfg.weights.lambda_cut * (cut / edge_total if edge_total else 0)
        value += cfg.weights.lambda_balance * (max(part_loads) / target - 1)
        feasible.append((value, labels))
    return len(feasible), min(feasible) if feasible else None


@pytest.mark.parametrize("graph,objective", [
    (nx.path_graph(4), 1 / 6), (nx.complete_graph(4), 1 / 3), (nx.empty_graph(4), 0),
    (nx.disjoint_union(nx.path_graph(2), nx.path_graph(2)), 0),
    (nx.disjoint_union(nx.path_graph(2), nx.empty_graph(3)), 0.1),
    (nx.path_graph(5), 0.225),
])
def test_hand_fixtures_and_symmetry_reduction(graph, objective) -> None:
    config = PartitionConfig()
    prepared = PartitionGraph.from_networkx(graph)
    result = run_method("exact", exact_solver, prepared, config, 60000, {})
    count, expected = brute_force(graph, config)
    assert result.status == "ok" and result.metrics.feasible and result.assignment[0] == 0
    assert result.metrics.objective == pytest.approx(objective)
    assert result.metrics.objective == pytest.approx(expected[0])
    assert result.assignment == expected[1]
    assert result.metadata["feasible_assignments"] * 2 == count
    assert result.metadata["candidates_considered"] * 2 == 2**len(graph)


def test_weighted_objective_and_large_binary_denominator() -> None:
    graph = nx.path_graph(6)
    nx.set_node_attributes(graph, dict(enumerate([1, 2, 3, 1, 2, 3])), "load")
    nx.set_edge_attributes(graph, dict(zip(graph.edges, [0.1, 0.0, 1.125, 0.2, 1e-40])), "weight")
    config = PartitionConfig(weights=ObjectiveWeights(0.2, 0.8, 10))
    result = run_method("exact", exact_solver, PartitionGraph.from_networkx(graph), config, 11, {})
    count, expected = brute_force(graph, config)
    assert result.status == "ok" and result.metrics.feasible
    assert result.metrics.objective == pytest.approx(expected[0])
    assert result.metadata["feasible_assignments"] * 2 == count


def test_native_integer_loads_beyond_int64_are_not_overflowed() -> None:
    graph = nx.empty_graph(4)
    nx.set_node_attributes(graph, dict(enumerate([2**64, 2**64, 1, 1])), "load")
    config = PartitionConfig(tolerance=0)
    result = run_method("exact", exact_solver, PartitionGraph.from_networkx(graph), config, 11, {})
    assert result.status == "ok" and result.metrics.partition_loads == (2**64 + 1, 2**64 + 1)


def test_infeasible_and_over_size_statuses_are_distinct() -> None:
    graph = nx.empty_graph(3)
    nx.set_node_attributes(graph, {0: 4, 1: 4, 2: 2}, "load")
    bad = run_method("exact", exact_solver, PartitionGraph.from_networkx(graph), PartitionConfig(), 0, {})
    assert bad.status == "infeasible" and bad.metadata["feasible_assignments"] == 0
    assert bad.assignment is None and bad.metrics is None
    large = run_method("exact", exact_solver, PartitionGraph.from_networkx(nx.path_graph(17)), PartitionConfig(), 0, {})
    assert large.status == "unavailable" and large.assignment is None


def test_optimality_gap_uses_shared_verified_scores() -> None:
    graph = nx.path_graph(4)
    result = run_method("exact", exact_solver, PartitionGraph.from_networkx(graph), PartitionConfig(), 0, {})
    alternating = evaluate_partition(graph, [0, 1, 0, 1])
    gap = optimality_gap(alternating.objective, result.metrics.objective)
    assert gap.status == "relative" and gap.value == pytest.approx(200)
    assert optimality_gap(0.25, 0).value == pytest.approx(0.25)
