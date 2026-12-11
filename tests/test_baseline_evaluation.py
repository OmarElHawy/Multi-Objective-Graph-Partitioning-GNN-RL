"""Exercise Phase 3 split guards, deadlines, result rows, and aggregation."""

import json
import time
from pathlib import Path

import networkx as nx
import pytest

from graph_partitioning.baselines import CLASSICAL_METHODS
from graph_partitioning.baselines.common import BaselineResult, PartitionConfig
from graph_partitioning.data.serialization import json_bytes
from graph_partitioning.evaluation.metrics import PartitionGraph, evaluate_partition
from graph_partitioning.evaluation.runner import (
    PHASE3_SPLITS, MethodJob, TimedWorker, evaluation_row, existing_bundle,
    inference_cap, publish_bundle, select_records,
)
from graph_partitioning.evaluation.statistics import rank_greedy_candidates, summarize


def _slow(_graph, _config, _seed, _settings):
    time.sleep(3)
    raise AssertionError("Deadline did not stop the fixture")


def _fails(_graph, _config, _seed, _settings):
    raise RuntimeError("fixture solver failure")


def _record(graph_id: str = "validate-01", split: str = "validation") -> dict:
    return {"graph_id": graph_id, "split": split, "family": "er", "nodes": 4, "edges": 3, "seed": 20000}


def test_windows_spawn_timeout_kills_inflight_method_and_worker_recovers() -> None:
    graph = PartitionGraph.from_networkx(nx.path_graph(4))
    cfg = PartitionConfig()
    with TimedWorker() as worker:
        timeout = worker.run(MethodJob("exact", _slow, graph, cfg, 60000, {}), 0.10)
        assert timeout.status == "timeout" and timeout.assignment is None and timeout.metrics is None
        assert 0.08 < timeout.inference_seconds < 1.5
        row = evaluation_row(_record(), timeout, cfg, 60000, {}, 0.10)
        assert row["exact_status"] == "timeout" and row["J_opt"] is None and row["objective"] is None
        after = worker.run(MethodJob("random_feasible", CLASSICAL_METHODS["random_feasible"], graph, cfg,
                                     60000, {}), 3)
        assert after.status == "ok" and after.metrics.feasible
        failed = worker.run(MethodJob("failing", _fails, graph, cfg, 60000, {}), 3)
        assert failed.status == "error" and "fixture solver failure" in failed.error
        assert failed.metrics is None


def test_split_and_runtime_guards_apply_before_graph_loading(tmp_path: Path) -> None:
    for split in ("test", "exact", "size_generalization", "external"):
        with pytest.raises(ValueError, match="reserved"):
            select_records(tmp_path / "missing", split, allowed_splits=PHASE3_SPLITS)
    caps = {"synthetic_per_graph": 60, "snap_full_graph": 600}
    assert inference_cap(_record(), caps) == 60
    assert inference_cap({**_record(split="external"), "nodes": 1005, "family": "snap_email_eu_core"}, caps) == 600
    with pytest.raises(ValueError, match="No approved inference cap"):
        inference_cap({**_record(), "nodes": 300}, caps)


def test_worker_startup_failure_has_no_inference_duration(monkeypatch) -> None:
    def fail_start():
        raise RuntimeError("worker startup fixture")

    graph = PartitionGraph.from_networkx(nx.path_graph(4))
    cfg = PartitionConfig()
    with TimedWorker() as worker:
        monkeypatch.setattr(worker, "_start", fail_start)
        failed = worker.run(MethodJob("greedy", _fails, graph, cfg, 60000, {}), 60)
    row = evaluation_row(_record(), failed, cfg, 60000, {}, 60)
    assert row["status"] == "error" and row["inference_seconds"] is None


def test_row_config_hash_and_atomic_result_serialization(tmp_path: Path) -> None:
    cfg = PartitionConfig()
    result = BaselineResult("metis", "unavailable", 0.001, error="fixture missing wheel")
    row = evaluation_row(_record(), result, cfg, 60000, {"ncuts": 1, "niter": 10}, 60)
    ordered = evaluation_row(_record(), result, cfg, 60000, {"niter": 10, "ncuts": 1}, 60)
    changed = evaluation_row(_record(), result, cfg, 60000, {"niter": 20, "ncuts": 1}, 60)
    assert row["config_hash"] == ordered["config_hash"] != changed["config_hash"]
    assert row["status"] == "unavailable" and row["error"] == "fixture missing wheel"
    assert all(row[key] is None for key in ("feasible", "loads", "objective", "training_seconds", "J_opt"))
    target = tmp_path / "results"
    publish_bundle(target, {"split": "validation"}, {"rows.jsonl": json_bytes(row)})
    assert json.loads((target / "rows.jsonl").read_bytes()) == row
    assert existing_bundle(target, {"split": "validation"})
    with pytest.raises(ValueError, match="incompatible"):
        existing_bundle(target, {"split": "train"})
    (target / "rows.jsonl").write_text("invalid", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        existing_bundle(target, {"split": "validation"})


def test_meaningfully_negative_gap_is_a_correctness_error() -> None:
    graph = nx.path_graph(4)
    better = evaluate_partition(graph, (0, 0, 1, 1))
    worse = evaluate_partition(graph, (0, 1, 0, 1))
    result = BaselineResult("greedy", "ok", 0.001, (0, 0, 1, 1), better)
    invalid_reference = BaselineResult("exact", "ok", 0.001, (0, 1, 0, 1), worse)
    with pytest.raises(ValueError, match="meaningfully below"):
        evaluation_row(_record(), result, PartitionConfig(), 60000, {}, 60, exact=invalid_reference)


def _row(graph: str, seed: int, objective: float | None, *, feasible: bool = True,
         status: str = "ok", coefficient: float = 0.05) -> dict:
    return {"graph_id": graph, "eval_seed": seed, "train_seed": None, "method": "greedy", "split": "validation",
            "status": status, "feasible": feasible, "config_hash": str(coefficient),
            "objective": objective, "cut_ratio": objective, "imbalance": objective,
            "inference_seconds": 0.001, "method_settings": {"coefficient": coefficient}}


def test_summaries_separate_graph_spread_seed_spread_and_feasible_only_counts() -> None:
    rows = [_row("g1", 60000, 0.1), _row("g1", 60001, 0.3),
            _row("g2", 60000, 0.7, feasible=False), _row("g2", 60001, None, status="timeout", feasible=False)]
    stats = summarize(rows)["greedy"]
    assert (stats["attempted"], stats["successful"], stats["feasible"], stats["timed_out"]) == (4, 3, 2, 1)
    assert stats["feasibility_rate"] == 0.5 and stats["feasible_graphs"] == 1
    common = stats["successful_metrics"]["objective"]
    assert common["across_graphs"]["n"] == 2
    assert common["across_graphs"]["mean"] == pytest.approx(0.45)
    assert common["across_graphs"]["sd"] == pytest.approx(2**0.5 / 4)
    assert common["across_seed_means"]["n"] == 2 and common["seed_comparison_graphs"] == 1
    assert common["across_seed_means"]["mean"] == pytest.approx(0.2)
    feasible = stats["feasible_only_metrics"]["objective"]["across_graphs"]
    assert feasible["n"] == 1 and feasible["sd"] is None
    assert feasible["mean"] == pytest.approx(0.2)


def test_greedy_validation_ranking_prioritizes_feasibility_and_deterministic_ties() -> None:
    rows = [_row("g1", 60000, 0.01, coefficient=0.0, feasible=False),
            _row("g1", 60000, 0.25, coefficient=0.2), _row("g1", 60000, 0.25, coefficient=0.05)]
    assert [row["coefficient"] for row in rank_greedy_candidates(rows)] == [0.05, 0.2, 0.0]
    with pytest.raises(ValueError, match="validation split"):
        rank_greedy_candidates([{**rows[0], "split": "test"}])
