"""Check classical baseline contracts and masked decision rules."""

import importlib
from collections import Counter
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest

from graph_partitioning.baselines import METHODS
from graph_partitioning.baselines.common import MethodOutcome, PartitionConfig, run_method
from graph_partitioning.baselines.greedy import greedy_action_scores, select_greedy_action
from graph_partitioning.baselines.metis import metis_adjacency
from graph_partitioning.baselines.random_policy import select_random_action
from graph_partitioning.env.partition_env import GraphPartitionEnv
from graph_partitioning.evaluation.metrics import PartitionGraph, evaluate_partition

OPTIONS = {"random_feasible": {}, "greedy": {"coefficient": 0.05},
           "kernighan_lin": {"restarts": 3, "max_iter": 10}, "metis": {"ncuts": 1, "niter": 10}}


def test_random_chooses_uniformly_and_never_chooses_masked_actions() -> None:
    rng = np.random.default_rng(60000)
    counts = Counter(select_random_action(np.array([1, 1], dtype=np.int8), rng) for _ in range(4000))
    assert 0.47 < counts[0] / 4000 < 0.53
    assert set(counts) == {0, 1}
    assert {select_random_action(np.array([0, 1]), rng) for _ in range(50)} == {1}
    with pytest.raises(ValueError, match="No valid"):
        select_random_action(np.array([0, 0]), rng)


def test_greedy_score_ties_and_capacity_mask() -> None:
    graph = PartitionGraph.from_networkx(nx.path_graph(4))
    env = GraphPartitionEnv(graph)
    obs, _ = env.reset()
    assert greedy_action_scores(graph, obs, 0.2, target_load=2) == {0: 0.1, 1: 0.1}
    assert select_greedy_action(graph, obs, 0.2, target_load=2) == 0
    obs, *_ = env.step(0)
    scores = greedy_action_scores(graph, obs, 0.2, target_load=2)
    assert scores[0] == pytest.approx(0.2)
    assert scores[1] == pytest.approx(1 / 3 + 0.1)
    obs, *_ = env.step(0)
    assert obs["action_mask"].tolist() == [0, 1]
    assert select_greedy_action(graph, obs, 0.0, target_load=2) == 1


@pytest.mark.parametrize("method", ["random_feasible", "greedy", "kernighan_lin"])
@pytest.mark.parametrize("edgeless", [False, True])
def test_complete_reproducible_baselines_preserve_isolates(method, edgeless) -> None:
    graph = nx.empty_graph(7)
    if not edgeless:
        graph.add_weighted_edges_from([(0, 1, 4), (1, 2, 2), (3, 4, 1)])
    prepared = PartitionGraph.from_networkx(graph)
    config = PartitionConfig(node_order="shuffled")
    first = run_method(method, METHODS[method], prepared, config, 60001, OPTIONS[method])
    second = run_method(method, METHODS[method], prepared, config, 60001, OPTIONS[method])
    assert first.status == second.status == "ok"
    assert first.assignment == second.assignment and len(first.assignment) == 7
    assert first.metadata == second.metadata
    assert first.inference_seconds > 0
    assert first.metrics == evaluate_partition(graph, first.assignment)
    assert first.metrics.feasible
    if method != "kernighan_lin":
        assert first.fallback_count == 0
        assert sorted(first.metadata["node_order"]) == list(range(7))
    if edgeless:
        assert first.metrics.cut_ratio == 0


def test_kl_preserves_weighted_load_violation_without_repair() -> None:
    graph = nx.path_graph(4)
    nx.set_node_attributes(graph, dict(enumerate([4, 1, 1, 1])), "load")
    result = run_method("kernighan_lin", METHODS["kernighan_lin"], PartitionGraph.from_networkx(graph),
                        PartitionConfig(), 60000, OPTIONS["kernighan_lin"])
    assert result.status == "ok" and result.metrics.complete
    assert not result.feasible and result.metrics.total_overload == 1
    assert result.metadata["restarts"] == 3 and result.metadata["max_iter"] == 10


def _incomplete(_graph, _config, _seed, _settings):
    return MethodOutcome((0, -1))


def test_success_is_independently_verified() -> None:
    result = run_method("bad", _incomplete, PartitionGraph.from_networkx(nx.path_graph(2)),
                        PartitionConfig(), 60000, {})
    assert result.status == "error" and "incomplete" in result.error
    assert result.assignment is None and result.metrics is None and result.feasible is None


def test_metis_csr_preserves_isolates_and_exact_weight_ratios() -> None:
    graph = nx.empty_graph(5)
    graph.add_weighted_edges_from([(0, 2, 0.5), (2, 4, 0.75), (1, 4, 0)])
    starts, neighbors, weights, loads = metis_adjacency(PartitionGraph.from_networkx(graph), np.dtype(np.int32))
    assert starts.tolist() == [0, 1, 1, 3, 3, 4]
    assert neighbors.tolist() == [2, 0, 4, 2]
    assert weights.tolist() == [2, 2, 3, 3]
    assert loads.tolist() == [1] * 5


def test_metis_missing_backend_and_failed_native_execution(monkeypatch) -> None:
    module = importlib.import_module("graph_partitioning.baselines.metis")
    graph = PartitionGraph.from_networkx(nx.path_graph(4))

    def missing(_name):
        raise ModuleNotFoundError("fixture missing backend")

    monkeypatch.setattr(module, "import_module", missing)
    unavailable = run_method("metis", module.metis, graph, PartitionConfig(), 60000, OPTIONS["metis"])
    assert unavailable.status == "unavailable" and "fixture missing backend" in unavailable.error
    assert unavailable.metrics is None

    def native_failure(*_args, **_kwargs):
        raise RuntimeError("fixture native solver error")

    backend = SimpleNamespace(zero_copy_dtype=lambda: np.dtype(np.int32), CSRAdjacency=lambda *x: x,
                              Options=lambda **kwargs: kwargs, part_graph=native_failure)
    monkeypatch.setattr(module, "import_module", lambda _: backend)
    monkeypatch.setattr(module, "version", lambda _: "fixture-version")
    failed = run_method("metis", module.metis, graph, PartitionConfig(), 60000, OPTIONS["metis"])
    assert failed.status == "unavailable" and "native solver error" in failed.error
    assert failed.metadata["options"]["seed"] == 60000
    backend.part_graph = lambda *_args, **_kwargs: SimpleNamespace(vertex_part=[1, 1, 0, 0])
    ok = run_method("metis", module.metis, graph, PartitionConfig(), 60000, OPTIONS["metis"])
    assert ok.status == "ok" and ok.assignment == (0, 0, 1, 1) and ok.metrics.edge_cut == 1


def test_native_metis_adapter_if_installed() -> None:
    pytest.importorskip("pymetis")
    graph = PartitionGraph.from_networkx(nx.path_graph(8))
    result = run_method("metis", METHODS["metis"], graph, PartitionConfig(), 60000, OPTIONS["metis"])
    assert result.status == "ok" and len(result.assignment) == 8
    assert result.metrics.complete and result.metadata["version"]
