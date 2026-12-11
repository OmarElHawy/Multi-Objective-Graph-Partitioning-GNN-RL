"""Verify the partition metrics against hand-computed weighted and unit cases."""

import networkx as nx
import pytest

from graph_partitioning.evaluation.metrics import evaluate_partition, partition_capacity


def test_four_node_path() -> None:
    metrics = evaluate_partition(nx.path_graph(4), [0, 0, 1, 1])
    assert metrics.edge_cut == 1
    assert metrics.total_edge_weight == 3
    assert metrics.cut_ratio == pytest.approx(1 / 3)
    assert metrics.partition_loads == (2, 2)
    assert (metrics.target_load, metrics.capacity) == (2, 2)
    assert (metrics.imbalance, metrics.normalized_violation) == (0, 0)
    assert metrics.feasible and metrics.complete
    assert metrics.objective == pytest.approx(1 / 6)


def test_odd_edgeless_graph_preserves_isolated_nodes() -> None:
    metrics = evaluate_partition(nx.empty_graph(5), [0, 0, 1, 1, 1])
    assert metrics.assigned_nodes == 5
    assert metrics.edge_cut == metrics.total_edge_weight == metrics.cut_ratio == 0
    assert metrics.partition_loads == (2, 3)
    assert (metrics.target_load, metrics.capacity) == (2.5, 3)
    assert metrics.imbalance == pytest.approx(0.2)
    assert metrics.feasible
    assert metrics.objective == pytest.approx(0.1)


def test_weighted_edges_variable_loads_and_disconnected_graph() -> None:
    graph = nx.Graph()
    graph.add_nodes_from((node, {"load": load}) for node, load in enumerate([3, 1, 3, 1, 2]))
    graph.add_weighted_edges_from([(1, 0, 2.5), (1, 2, 1.5), (2, 3, 0.5), (3, 0, 0.0)])
    metrics = evaluate_partition(graph, [0, 1, 1, 0, 0])
    assert nx.number_connected_components(graph) == 2
    assert metrics.total_node_load == 10
    assert metrics.total_edge_weight == 4.5
    assert metrics.edge_cut == 3.0
    assert metrics.cut_ratio == pytest.approx(2 / 3)
    assert metrics.partition_loads == (6, 4)
    assert metrics.capacity == 5
    assert metrics.overloaded_partitions == 1
    assert metrics.total_overload == 1
    assert metrics.imbalance == metrics.normalized_violation * 2 == pytest.approx(0.2)
    assert metrics.objective == pytest.approx(1 / 3 + 0.1 + 1)
    assert metrics.complete and not metrics.feasible


def test_empty_partition_and_overload_are_distinct_violations() -> None:
    default = evaluate_partition(nx.path_graph(4), [0, 0, 0, 0])
    assert default.partition_loads == (4, 0)
    assert default.empty_partitions == default.overloaded_partitions == 1
    assert default.total_overload == 2
    assert default.normalized_violation == pytest.approx(0.75)
    assert default.objective == pytest.approx(8)
    assert default.complete and not default.feasible

    relaxed = evaluate_partition(nx.path_graph(4), [0, 0, 0, 0], tolerance=1)
    assert relaxed.capacity == 4
    assert relaxed.empty_partitions == 1 and relaxed.overloaded_partitions == 0
    assert relaxed.total_overload == 0 and relaxed.normalized_violation == pytest.approx(0.25)
    assert relaxed.objective == pytest.approx(3)
    assert not relaxed.feasible


def test_partial_assignment_reports_progress_without_a_final_objective() -> None:
    partial = evaluate_partition(nx.path_graph(4), [0, 1, -1, -1])
    assert partial.assigned_nodes == 2
    assert partial.partition_loads == (1, 1)
    assert partial.edge_cut == 1 and partial.cut_ratio == pytest.approx(1 / 3)
    assert not partial.complete and not partial.feasible
    assert partial.imbalance is None and partial.objective is None


@pytest.mark.parametrize("assignment", [[0, 0, 1], [0, 0, 2, 1], [0, 0, -2, 1], [0, 1.0, 0, 1],
                                       [0, True, 0, 1], {0: 0, 1: 0, 2: 1, 3: 1}, "0011"])
def test_malformed_assignment_is_rejected(assignment) -> None:
    with pytest.raises(ValueError, match="Assignment|partition ID"):
        evaluate_partition(nx.path_graph(4), assignment)


def test_capacity_uses_ceil_and_decimal_floor_at_the_boundary() -> None:
    assert partition_capacity(5, 2) == (2.5, 3)
    assert partition_capacity(40, 2) == (20, 21)
    assert partition_capacity(100, 2, 0.14) == (50, 57)
    assert partition_capacity(11, 3, 0) == (11 / 3, 4)
    with pytest.raises(ValueError, match="tolerance"):
        partition_capacity(10, 2, float("nan"))


@pytest.mark.parametrize("graph", [nx.DiGraph([(0, 1)]), nx.MultiGraph([(0, 1)]),
                                  nx.Graph([(0, 0)]), nx.empty_graph(0), nx.Graph([(0, 2)])])
def test_malformed_graph_is_rejected(graph: nx.Graph) -> None:
    with pytest.raises(ValueError, match="graph"):
        evaluate_partition(graph, [0, 1])


@pytest.mark.parametrize("load", [0, -1, 2.0, True])
def test_invalid_node_load_is_rejected(load) -> None:
    graph = nx.path_graph(2)
    graph.nodes[0]["load"] = load
    with pytest.raises(ValueError, match="positive integer load"):
        evaluate_partition(graph, [0, 1])


@pytest.mark.parametrize("weight", [-0.1, float("nan"), float("inf"), "1"])
def test_invalid_edge_weight_is_rejected(weight) -> None:
    graph = nx.path_graph(2)
    graph[0][1]["weight"] = weight
    with pytest.raises(ValueError, match="finite nonnegative weight"):
        evaluate_partition(graph, [0, 1])
