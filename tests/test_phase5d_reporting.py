"""Reporting-pipeline regression coverage using isolated synthetic artifacts."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import phase5d_evaluate
import phase5d_analyze
import phase5d_run_matrix
from graph_partitioning.agents.phase5d import (aggregate_seed_rows, paired_seed_differences,
                                               select_phase5d_checkpoint)
from graph_partitioning.agents.phase5d_reporting import (build_review_archive, verify_review_archive,
                                                         collect_review_files, write_phase5d_figures)
from graph_partitioning.data.serialization import json_bytes
from graph_partitioning.models.checkpoint import save_checkpoint
from graph_partitioning.models.q_network import ModelSpec, build_model
from graph_partitioning.evaluation.phase5d import aggregate_graph_rows, summarize_checkpoint
from phase5d_diagnostics import objective_from_episode, summarize_q_calibration


def _synthetic_run(tmp_path: Path) -> dict:
    run_root = tmp_path / "experiments/phase5d/runs/no_overload_mask/seed-11/attempt-01/run"
    checkpoint_dir = run_root / "checkpoints"
    checkpoint_dir.mkdir(parents=True)
    spec = ModelSpec("graphsage_dqn", hidden_channels=64, dropout=0.1,
                     layers=2, aggregation="mean", activation="relu")
    model = build_model(spec)
    model_spec = asdict(spec)
    weights = {"lambda_cut": 0.5, "lambda_balance": 0.5, "lambda_violation": 10.0}
    points = [0, 5000, 10000, 15000, 20000, 25000, 30000]
    history = []
    protocol_hash = "synthetic-protocol-sha"
    source_hash = "synthetic-source-sha"
    for point in points:
        checkpoint = checkpoint_dir / f"{point:06d}.pt"
        updates = max(0, (point - 1000) // 4)
        digest = save_checkpoint(checkpoint, {
            "model_spec": model_spec, "online": model.state_dict(), "environment_steps": point,
            "learner_updates": updates, "training_seed": 11, "training_seconds": 0.1,
            "run_id": "synthetic-run", "protocol_sha256": protocol_hash,
            "source_inventory_sha256": source_hash, "phase5d_variant": "no_overload_mask",
            "training_reward_weights": weights, "mask_overload": False,
            "common_evaluation_weights": weights, "checkpoint_point": point,
        })
        relative = checkpoint.relative_to(tmp_path).as_posix()
        history.append({"point": point, "checkpoint": relative, "sha256": digest})
    summary = {"status": "completed", "preset": "phase5d", "protocol_sha256": protocol_hash,
               "phase5d_variant": "no_overload_mask", "seed": 11,
               "environment_steps": 30000, "learner_updates": 7250,
               "expected_learner_updates": 7250, "training_graph_pool_size": 900,
               "target_syncs": list(range(500, 7251, 500)), "validation_points": 7,
               "mask_overload": False, "parameters": sum(parameter.numel() for parameter in model.parameters()),
               "config_sha256": "synthetic-config", "source_inventory_sha256": source_hash,
               "training_seconds": 1.0, "initial_parameter_sha256": "synthetic-init",
               "run_id": "synthetic-run", "graph_sampling_sequence_sha256": "synthetic-graph-stream"}
    (run_root / "summary.json").write_bytes(json_bytes(summary))
    (run_root / "validation.jsonl").write_bytes(b"".join(json_bytes(row) for row in history))
    return {"run_root": run_root, "protocol": {"protocol_sha256": protocol_hash,
            "source_inventory": {"sha256": source_hash},
            "run_matrix": [{"variant": "no_overload_mask", "seed": 11}],
            "initial_model_hashes": {"11": "synthetic-init"},
            "variant_configurations": {"no_overload_mask": {"mask_overload": False,
              "training_reward_weights": weights}},
            "common_evaluation_weights": weights,
            "dqn": {"checkpoint_steps": points}}}


def test_checkpoint_discovery_verifies_every_content_hash_and_counter(tmp_path, monkeypatch):
    fixture = _synthetic_run(tmp_path)
    monkeypatch.setattr(phase5d_evaluate, "ROOT", tmp_path)
    monkeypatch.setattr(phase5d_evaluate, "EXPERIMENTS", tmp_path / "experiments/phase5d")
    candidates = phase5d_evaluate.candidates_for_runs(fixture["protocol"])
    assert len(candidates) == 7
    assert [row["point"] for row in candidates] == [0, 5000, 10000, 15000, 20000, 25000, 30000]
    assert all(row["checkpoint_identity_verified"] for row in candidates)
    assert all(row["mask_overload"] is False for row in candidates)


def test_progress_callback_and_interrupted_attempt_recovery_are_isolated(tmp_path, monkeypatch):
    results = tmp_path / "results/phase5d"
    experiments = tmp_path / "experiments/phase5d"
    handoff = tmp_path / "PHASE5D_HANDOFF.md"
    monkeypatch.setattr(phase5d_run_matrix, "RESULTS", results)
    monkeypatch.setattr(phase5d_run_matrix, "EXPERIMENTS", experiments)
    monkeypatch.setattr(phase5d_run_matrix, "LEDGER", results / "compute-ledger.jsonl")
    monkeypatch.setattr(phase5d_run_matrix, "HANDOFF", handoff)
    protocol = {"protocol_sha256": "synthetic", "run_matrix": [
        {"variant": "no_overload_mask", "seed": 11}],
        "compute_caps": {"aggregate_training_seconds": 86400}}
    run_root = experiments / "runs/no_overload_mask/seed-11"
    (run_root / "attempt-01/incomplete-run").mkdir(parents=True)
    summary = {"preset": "phase5d", "protocol_sha256": "synthetic",
               "phase5d_variant": "no_overload_mask", "seed": 11,
               "status": "timeout", "environment_steps": 5000, "learner_updates": 1000,
               "training_seconds": 60.0}
    (run_root / "attempt-01/incomplete-run/summary.json").write_bytes(json_bytes(summary))
    assert phase5d_run_matrix.next_attempt("no_overload_mask", 11) == 2
    phase5d_run_matrix.write_handoff(protocol, "synthetic status", "restart from original seed")
    assert handoff.exists()
    state = json.loads((results / "handoff-state.json").read_bytes())
    assert state["pending_run_ids"] == ["no_overload_mask-seed-11"]
    matrix = (results / "run-matrix.csv").read_text(encoding="utf-8")
    assert "timeout" in matrix

    original = phase5d_run_matrix.matrix_rows
    monkeypatch.setattr(phase5d_run_matrix, "matrix_rows", lambda _protocol: (_ for _ in ()).throw(RuntimeError("synthetic callback error")))
    phase5d_run_matrix.write_handoff(protocol, "callback fault", "continue safely")
    ledger = (results / "compute-ledger.jsonl").read_text(encoding="utf-8")
    assert "progress_callback_error" in ledger
    assert original is not None


def test_synthetic_figures_and_archive_manifest_are_separate_from_measured_data(tmp_path):
    rows = []
    for variant, objective in (("no_overload_mask", 0.4), ("sensitivity_02", 0.25)):
        for seed in (11, 22):
            for point in (0, 30000):
                rows.append({"variant": variant, "seed": seed, "point": point,
                             "status": "completed_feasible", "common_objective": objective,
                             "training_objective": objective, "raw_cut_ratio": 0.3,
                             "raw_imbalance": 0.2, "normalized_violation": 0.0,
                             "total_overload": 0, "genuine_two_action_decisions": 10,
                             "forced_nonempty_preserving_decisions": 2})
    figures = tmp_path / "synthetic-figures"
    artifacts = write_phase5d_figures(figures, rows, baseline_rows=[
        {"method": "synthetic learned", "seed": 11, "mean_common_objective": 0.3},
        {"method": "METIS unavailable", "seed": None, "mean_common_objective": None},
    ], synthetic=True)
    assert artifacts and all(item["synthetic"] for item in artifacts)
    assert all((figures / item["figure"]).is_file() and (figures / item["data"]).is_file()
               for item in artifacts)

    review_root = tmp_path / "review-root"
    (review_root / "src").mkdir(parents=True)
    (review_root / "src/graph_partitioning/data").mkdir(parents=True)
    (review_root / "results/phase5d").mkdir(parents=True)
    (review_root / "results/phase5b").mkdir(parents=True)
    (review_root / "results/phase5c").mkdir(parents=True)
    (review_root / "data/raw").mkdir(parents=True)
    (review_root / "src/module.py").write_text("value = 1\n", encoding="utf-8")
    (review_root / "src/graph_partitioning/data/preprocess.py").write_text("source = True\n", encoding="utf-8")
    (review_root / "README.md").write_text("Synthetic package fixture only.\n", encoding="utf-8")
    (review_root / "results/phase5d/smoke.json").write_text('{"synthetic":true}\n', encoding="utf-8")
    (review_root / "results/phase5b/protocol.json").write_text('{"phase":"5b"}\n', encoding="utf-8")
    (review_root / "results/phase5c/evaluation-code-attestation.json").write_text(
        '{"phase":"5c"}\n', encoding="utf-8")
    (review_root / "data/raw/graph.jsonl").write_text("raw dataset\n", encoding="utf-8")
    review_paths = {path.relative_to(review_root).as_posix() for path in
                    collect_review_files(review_root, include_experiments=False)}
    assert "src/graph_partitioning/data/preprocess.py" in review_paths
    assert "data/raw/graph.jsonl" not in review_paths
    assert "results/phase5b/protocol.json" in review_paths
    assert "results/phase5c/evaluation-code-attestation.json" in review_paths
    archive = tmp_path / "synthetic-review.zip"
    result = build_review_archive(review_root, archive, include_experiments=False,
                                  require_project_files=False)
    verified = verify_review_archive(archive)
    assert result["crc_verified"] and result["sha256_manifest_verified"]
    assert verified["manifest_file_count"] == 6
    assert result["size_bytes"] == archive.stat().st_size


def test_checkpoint_selection_rejects_synthetic_partial_missing_null_and_timeout():
    partial = {"point": 0, "evaluation_complete": False, "expected_graphs": 180,
               "attempted": 179, "completed_feasible": 179, "completed_infeasible": 0,
               "mean_common_objective": 0.1, "feasibility_rate": 179 / 180}
    with pytest.raises(ValueError, match="complete evaluation coverage"):
        select_phase5d_checkpoint([partial], objective_field="mean_common_objective")


def test_common_and_variant_objective_selection_and_graph_seed_aggregation():
    common_choice = {"point": 0, "evaluation_complete": True, "expected_graphs": 180,
                     "attempted": 180, "completed_feasible": 180, "completed_infeasible": 0,
                     "feasibility_rate": 1.0, "mean_common_objective": 0.1,
                     "mean_training_objective": 0.3}
    preference_choice = {**common_choice, "point": 5000, "mean_common_objective": 0.2,
                         "mean_training_objective": 0.1}
    assert select_phase5d_checkpoint([common_choice, preference_choice],
                                     objective_field="mean_common_objective")["point"] == 0
    assert select_phase5d_checkpoint([common_choice, preference_choice],
                                     objective_field="mean_training_objective")["point"] == 5000
    seed_aggregate = aggregate_seed_rows([{"score": 0.2}, {"score": 0.4}], ("score",))
    assert seed_aggregate["score_mean_across_seeds"] == pytest.approx(0.3)
    assert seed_aggregate["score_sample_sd_across_seeds"] > 0
    pairs = paired_seed_differences({11: 0.2, 22: 0.3}, {11: 0.1, 22: 0.2})
    assert pairs["mean_difference"] == pytest.approx(0.1)
    graph_rows = []
    for family, nodes in (("er", 20), ("ba", 50)):
        graph_rows.append({"variant": "sensitivity_02", "seed": "11", "point": "0",
                           "family": family, "nodes": str(nodes),
                           "status": "completed_infeasible", "common_objective": "1.2",
                           "training_objective": "1.5", "raw_cut_ratio": "0.2",
                           "raw_imbalance": "0.4", "normalized_violation": "0.1",
                           "total_overload": "1"})
    by_family = aggregate_graph_rows(graph_rows, group_field="family")
    by_size = aggregate_graph_rows(graph_rows, group_field="nodes")
    assert len(by_family) == len(by_size) == 2
    assert by_family[0]["mean_common_objective"] == pytest.approx(1.2)
    assert all(row["feasibility_rate_over_completed"] == 0 for row in by_size)


def test_checkpoint_reconciliation_coerces_csv_numeric_fields():
    rows = [{"graph_id": "a", "status": "completed_infeasible", "common_objective": "1.2",
             "training_objective": "1.5", "raw_cut_ratio": "0.2", "raw_imbalance": "0.4",
             "normalized_violation": "0.1", "total_overload": "2", "overloaded_partitions": "1",
             "empty_partitions": "0", "inference_seconds": "0.02",
             "genuine_two_action_decisions": "7", "forced_nonempty_preserving_decisions": "3"},
            {"graph_id": "b", "status": "completed_feasible", "common_objective": "0.3",
             "training_objective": "0.4", "raw_cut_ratio": "0.1", "raw_imbalance": "0.2",
             "normalized_violation": "0", "total_overload": "0", "overloaded_partitions": "0",
             "empty_partitions": "0", "inference_seconds": "0.01",
             "genuine_two_action_decisions": "5", "forced_nonempty_preserving_decisions": "2"}]
    result = summarize_checkpoint(rows, {"variant": "synthetic", "seed": 11, "point": 0}, ["a", "b"])
    assert result["evaluation_complete"] is True
    assert result["completed_feasible"] == 1
    assert result["completed_infeasible"] == 1
    assert result["mean_common_objective"] == pytest.approx(0.75)
    assert result["maximum_total_overload"] == pytest.approx(2.0)
    assert result["genuine_two_action_decisions"] == 12
    assert result["forced_nonempty_preserving_decisions"] == 5


def test_figures_accept_csv_strings_and_preserve_infeasible_outcomes(tmp_path):
    rows = [{"variant": "no_overload_mask", "seed": "11", "point": "0",
             "status": "completed_infeasible", "common_objective": "1.2",
             "training_objective": "1.5", "raw_cut_ratio": "0.2", "raw_imbalance": "0.4",
             "normalized_violation": "0.1", "total_overload": "2",
             "genuine_two_action_decisions": "7", "forced_nonempty_preserving_decisions": "3"}]
    artifacts = write_phase5d_figures(tmp_path, rows)
    trajectory = next(row for row in artifacts if row["figure"] == "mean_common_objective.png")
    import csv
    with (tmp_path / trajectory["data"]).open(newline="", encoding="utf-8") as stream:
        saved = next(csv.DictReader(stream))
    assert saved["maximum_overload"] == "2.0"
    assert saved["genuine_decisions"] == "7"
    assert saved["forced_decisions"] == "3"


def test_phase5d_diagnostic_objective_and_q_calibration_summary():
    episode = {"cut_ratio": 0.2, "imbalance": 0.4, "normalized_violation": 0.1}
    assert objective_from_episode(episode, {"lambda_cut": 1.0, "lambda_balance": 0.0,
                                             "lambda_violation": 10.0}) == pytest.approx(1.2)
    rows = [{"variant": "sensitivity_02", "seed": 11, "point": 0, "family": "er",
             "nodes": 20, "remaining_bin": 0.75, "predicted_q": 0.4,
             "realized_policy_continuation_return": -0.2, "signed_calibration_error": 0.6},
            {"variant": "sensitivity_02", "seed": 11, "point": 0, "family": "er",
             "nodes": 20, "remaining_bin": 0.75, "predicted_q": -0.3,
             "realized_policy_continuation_return": -0.4, "signed_calibration_error": 0.1}]
    result = summarize_q_calibration(rows)
    assert len(result) == 1
    assert result[0]["positive_q_fraction"] == pytest.approx(0.5)
    assert result[0]["mean_absolute_calibration_error"] == pytest.approx(0.35)
    assert result[0]["continuation_return_is_policy_specific"] is True


def test_variant_registry_method_does_not_collapse_ablation_aggregates():
    registry_row = {"method": "graphsage_dqn", "variant": "sensitivity_08", "seed": 55,
                    "point": 30000, "mean_common_objective": 0.2}
    result = phase5d_analyze.variant_summary_row(registry_row, "selected_primary")
    assert result["method"] == "sensitivity_08"
    assert result["variant"] == "sensitivity_08"
    assert result["checkpoint_role"] == "selected_primary"
