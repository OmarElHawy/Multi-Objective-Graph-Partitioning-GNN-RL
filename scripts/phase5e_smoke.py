"""Exercise the complete Phase 5E reporting path on labeled synthetic fixtures only."""

from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import time
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import torch

from _dataset_cli import ROOT
from graph_partitioning.baselines import METHODS
from graph_partitioning.baselines.common import PartitionConfig
from graph_partitioning.data.serialization import json_bytes, topology_hash, write_graph
from graph_partitioning.evaluation.learned import learned_method
from graph_partitioning.evaluation.metrics import PartitionGraph
from graph_partitioning.evaluation.objective import ObjectiveWeights
from graph_partitioning.evaluation.phase5e import (
    evaluation_matrix, gap_fields, outcome_status, score_assignment,
    select_validation_checkpoint, summarize_outcomes, validate_evaluation_group,
)
from graph_partitioning.evaluation.runner import MethodJob, TimedWorker


OUT = ROOT / "results/phase5e/smoke"


def _atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(data)
    temp.replace(path)


def _atomic_json(path: Path, value: dict) -> None:
    _atomic(path, json_bytes(value))


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _synthetic_archive_smoke(work: Path) -> dict:
    payload = b"synthetic-only-fixture\n"
    from phase5e_package_review import MANIFEST_NAME, verify as verify_review_archive

    manifest = {"scope": "smoke_only_synthetic_fixture_not_measured", "files": [
        {"path": "fixture.txt", "size_bytes": len(payload), "sha256": _sha(payload)}]}
    archive_path = work / "synthetic-review-smoke.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("fixture.txt", payload)
        archive.writestr(MANIFEST_NAME, json.dumps(manifest, sort_keys=True).encode())
    with zipfile.ZipFile(archive_path) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise RuntimeError(f"Synthetic archive CRC failure: {bad}")
        entry = archive.read("fixture.txt")
        manifest_roundtrip = json.loads(archive.read(MANIFEST_NAME))
        if (len(entry) != manifest_roundtrip["files"][0]["size_bytes"]
                or _sha(entry) != manifest_roundtrip["files"][0]["sha256"]):
            raise RuntimeError("Synthetic archive manifest verification failed")
    verified = verify_review_archive(archive_path)
    if verified["status"] != "passed" or verified["checked_file_count"] != 1:
        raise RuntimeError("Actual review archive verifier rejected synthetic fixture archive")
    return {"crc_verified": True, "manifest_verified": True, "archive_sha256": _sha(archive_path.read_bytes()),
            "archive_size_bytes": archive_path.stat().st_size, "actual_archive_verifier": verified}


def _reporting_pipeline_smoke(work: Path) -> dict:
    """Run the actual Phase 5E figure/representative-data renderer on a private synthetic graph."""
    import phase5e_analyze as analyzer

    graph = nx.path_graph(4)
    nx.set_node_attributes(graph, 1, "load")
    nx.set_edge_attributes(graph, 1, "weight")
    graph_id = "synthetic-reporting-only-path4"
    dataset = work / "reporting-dataset"
    graph_rel = "graphs/test/synthetic-reporting-only-path4.json"
    write_graph(dataset / graph_rel, graph)
    graph_hash = topology_hash(graph)
    manifest_row = {"graph_id": graph_id, "split": "test", "family": "synthetic",
                    "nodes": 4, "edges": 3, "seed": 123, "topology_sha256": graph_hash,
                    "path": graph_rel}
    dataset.mkdir(parents=True, exist_ok=True)
    (dataset / "graphs.jsonl").write_bytes(json_bytes(manifest_row))
    candidate = {"evaluation_id": "synthetic-eval", "method": "graphsage_dqn", "phase": "phase5b",
                 "training_seed": 11, "checkpoint_point": 0, "checkpoint_sha256": "synthetic-checkpoint-sha",
                 "validation_mean_common_objective": 0.2, "model_spec": {"method": "graphsage_dqn"}}
    selection = {"evaluation_id": "synthetic-eval", "method_key": "graphsage_dqn",
                 "method_label": "GraphSAGE-DQN (synthetic smoke)", "selection_id": "synthetic-selection",
                 "training_seed": 11, "is_alias": False, "selection_rule": "synthetic-only"}
    assignment = [0, 0, 1, 1]
    scored = score_assignment(PartitionGraph.from_networkx(graph), assignment,
                              tolerance=0.05, training_weights=ObjectiveWeights())
    test_rows = [{"graph_id": graph_id, "candidate_id": "synthetic-eval", "method": "learned",
                  "phase": "phase5b", "method_spec": {"method": "graphsage_dqn"},
                  "method_key": "graphsage_dqn", "training_seed": 11,
                  "checkpoint_sha256": "synthetic-checkpoint-sha", "status": "completed_feasible",
                  "assignment": assignment, **scored}]
    aggregate_rows = [
        {"cohort": "test", "method_key": "graphsage_dqn", "method_label": "GraphSAGE-DQN (synthetic smoke)",
         "training_seeds": [11], "common_objective_mean_across_seeds": scored["common_objective"],
         "common_objective_sample_sd_across_seeds": None, "feasibility_rate_mean_across_seeds": 1.0,
         "feasibility_rate_sample_sd_across_seeds": None, "raw_cut_ratio_mean_across_seeds": scored["raw_cut_ratio"],
         "raw_cut_ratio_sample_sd_across_seeds": None, "raw_imbalance_mean_across_seeds": scored["raw_imbalance"],
         "raw_imbalance_sample_sd_across_seeds": None},
        {"cohort": "size_generalization", "method_key": "graphsage_dqn", "method_label": "GraphSAGE-DQN (synthetic smoke)",
         "training_seeds": [11], "common_objective_mean_across_seeds": scored["common_objective"]},
    ]
    exact_rows = [{**test_rows[0], "absolute_gap": 0.1, "exact_status": "optimal"}]
    exact_summary = [{"method_key": "graphsage_dqn", "method_label": "GraphSAGE-DQN (synthetic smoke)",
                      "training_seed": 11, "optimal_solution_rate_all_expected": 0.0}]
    family = [{"cohort": "test", "method_key": "graphsage_dqn", "method_label": "GraphSAGE-DQN (synthetic smoke)",
               "family": "ER", "common_objective_mean_across_seeds": scored["common_objective"]}]
    size_rows = [{"cohort": "test", "method_key": "graphsage_dqn", "method_label": "GraphSAGE-DQN (synthetic smoke)",
                  "nodes": 4, "common_objective_mean_across_seeds": scored["common_objective"]}]
    performance = [{"method_key": "graphsage_dqn", "method_label": "GraphSAGE-DQN (synthetic smoke)",
                    "mean_inference_seconds": 0.01}]
    order = [{"method_key": "graphsage_dqn", "training_seed": 11, "evaluation_seed": 60000,
              "mean_delta_common_objective": 0.0}]
    protocol = {"dataset": {"bundle": dataset.relative_to(ROOT).as_posix(),
                             "cohorts": {"test": {"graph_ids": [graph_id],
                                                   "records": [{"graph_id": graph_id, "topology_sha256": graph_hash}]},
                                         "snap": {"graph_ids": ["synthetic-snap"]}}}}
    registry = {"candidates": [candidate], "selections": [selection]}
    old_results, old_figures = analyzer.RESULTS, analyzer.FIGURES
    output = work / "reporting-pipeline"
    analyzer.RESULTS = output
    analyzer.FIGURES = output / "figures"
    try:
        plots = analyzer._write_figures(protocol, registry, test_rows, exact_rows, [], [], order,
                                       aggregate_rows, family, size_rows, performance, exact_summary)
    finally:
        analyzer.RESULTS, analyzer.FIGURES = old_results, old_figures
    expected_files = [output / "figures" / "main-objective.png",
                      output / "figures" / "main-objective.csv",
                      output / "figures" / "representative-partition.png",
                      output / "representative-example" / "node-assignments.csv",
                      output / "representative-example" / "edge-list.csv"]
    if not plots or any(not path.is_file() for path in expected_files):
        raise RuntimeError("Synthetic reporting renderer did not produce the expected figure/data bundle")
    if any(graph_id in path.read_text(encoding="utf-8", errors="ignore")
           for path in (output / "representative-example" / "metadata.json",)
           for graph_id in ("test-er-", "test-ba-", "test-sbm-")):
        raise RuntimeError("Synthetic reporting smoke unexpectedly referenced a held-out graph ID")
    return {"status": "passed", "scope": "synthetic-only; no reserved graph IDs", "figure_count": len(plots),
            "figure_data_files": len(list((output / "figures").glob("*.csv"))),
            "representative_graph_id": graph_id,
            "representative_edge_and_assignment_data": True,
            "outputs": [path.relative_to(ROOT).as_posix() for path in expected_files]}


def smoke() -> dict:
    torch.set_num_threads(2)
    registry_path = ROOT / "results/phase5e/frozen-checkpoint-registry.json"
    if not registry_path.is_file():
        raise RuntimeError("Run phase5e_freeze.py without --freeze to prepare registry before smoke")
    registry = json.loads(registry_path.read_bytes())
    candidates = registry["candidates"]
    full = next(row for row in candidates if row["phase"] == "phase5b"
                and row["method"] == "graphsage_dqn" and row["training_seed"] == 11)
    no_mask = next(row for row in candidates if row["phase"] == "phase5d"
                    and row["variant"] == "no_overload_mask" and row["training_seed"] == 11)
    graph = PartitionGraph.from_networkx(nx.path_graph(4))
    graph_id = "synthetic-smoke-path4"
    rows = []
    with TimedWorker() as worker:
        for candidate in (full, no_mask):
            config = PartitionConfig(partitions=2, tolerance=candidate["capacity_tolerance"],
                                     weights=ObjectiveWeights(), node_order=(0, 1, 2, 3),
                                     mask_overload=candidate["mask_overload"])
            settings = {"checkpoint_path": str((ROOT / candidate["checkpoint"]).resolve()),
                        "checkpoint_sha256": candidate["checkpoint_sha256"],
                        "parameter_sha256": candidate["parameter_sha256"],
                        "model_spec": candidate["model_spec"], "device": "cpu", "cpu_threads": 2}
            result = worker.run(MethodJob("phase5e_smoke_learned", learned_method, graph,
                                          config, 60000, settings), 60.0)
            if result.status != "ok" or result.assignment is None:
                raise RuntimeError(f"Synthetic learned checkpoint did not produce a complete assignment: {result.status}: {result.error}")
            normalized = outcome_status(result.status, result.feasible)
            row = {"graph_id": graph_id, "status": normalized, "method": candidate["method"],
                   "variant": candidate["variant"], "training_seed": candidate["training_seed"],
                   "checkpoint_sha256": candidate["checkpoint_sha256"],
                   "mask_overload": candidate["mask_overload"], "error": result.error,
                   "inference_seconds": result.inference_seconds}
            if result.assignment is not None:
                row.update(score_assignment(graph, result.assignment, tolerance=0.05,
                                            training_weights=ObjectiveWeights(**candidate["training_reward_weights"])))
                row["assignment"] = list(result.assignment)
            rows.append(row)

        # Verify a successful exact result and baseline result through the same process boundary.
        cfg = PartitionConfig(node_order=(0, 1, 2, 3))
        exact = worker.run(MethodJob("exact", METHODS["exact"], graph, cfg, 60000, {}), 60.0)
        greedy = worker.run(MethodJob("greedy", METHODS["greedy"], graph, cfg, 60000,
                                      {"coefficient": 0.05}), 60.0)
        metis = worker.run(MethodJob("metis", METHODS["metis"], graph, cfg, 60000,
                                     {"ncuts": 1, "niter": 10}), 60.0)

    if exact.status != "ok" or exact.metrics is None or not exact.metrics.feasible:
        raise RuntimeError(f"Synthetic exact solver smoke failed: {exact.status}: {exact.error}")
    exact_row = {"graph_id": graph_id, "status": outcome_status(exact.status, exact.feasible),
                 "method": "exact", "common_objective": exact.metrics.objective,
                 "raw_cut_ratio": exact.metrics.cut_ratio, "raw_imbalance": exact.metrics.imbalance,
                 "normalized_violation": exact.metrics.normalized_violation,
                 "total_overload": exact.metrics.total_overload}
    for row in rows:
        if row.get("common_objective") is not None:
            row.update(gap_fields(row["common_objective"], exact.metrics.objective,
                                  method_feasible=row["feasible"], exact_status="optimal"))
    rows.append(exact_row)
    rows.append({"graph_id": graph_id, "status": outcome_status(greedy.status, greedy.feasible),
                 "method": "greedy", "common_objective": greedy.metrics.objective if greedy.metrics else None})
    rows.append({"graph_id": graph_id, "status": outcome_status(metis.status, metis.feasible),
                 "method": "metis", "common_objective": metis.metrics.objective if metis.metrics else None,
                 "error": metis.error})
    # Deliberately inject timeout/error/missing rows into synthetic denominator checks.
    rows.extend([{"graph_id": "synthetic-timeout", "status": "timeout"},
                 {"graph_id": "synthetic-error", "status": "execution_error"}])
    aggregation_fixture = [
        {"graph_id": "synthetic-feasible", "status": "completed_feasible", "common_objective": 0.2,
         "training_objective": 0.2, "raw_cut_ratio": 0.4, "raw_imbalance": 0.0,
         "normalized_violation": 0.0, "total_overload": 0},
        {"graph_id": "synthetic-infeasible", "status": "completed_infeasible", "common_objective": 3.0,
         "training_objective": 3.0, "raw_cut_ratio": 0.2, "raw_imbalance": 0.5,
         "normalized_violation": 0.25, "total_overload": 1},
        {"graph_id": "synthetic-unavailable", "status": "backend_unavailable"},
    ]
    summary = summarize_outcomes(aggregation_fixture,
                                 ["synthetic-feasible", "synthetic-infeasible", "synthetic-unavailable", "synthetic-missing"])
    if summary["completed"] != 2 or summary["backend_unavailable"] != 1 or summary["missing"] != 1:
        raise RuntimeError("Synthetic group aggregation dropped a completed feasible/infeasible result")
    exact_zero = gap_fields(0.1, 0.0, method_feasible=True, exact_status="optimal")
    if exact_zero["relative_gap_percent"] is not None or exact_zero["gap_type"] != "absolute":
        raise RuntimeError("Zero-optimum gap path failed")
    selection_rows = [
        {"point": 100, "expected_graphs": 1, "attempted": 1, "evaluation_complete": True,
         "completed_feasible": 1, "completed_infeasible": 0, "feasibility_rate": 1.0,
         "mean_common_objective": 0.2, "mean_training_objective": 0.4},
        {"point": 200, "expected_graphs": 1, "attempted": 1, "evaluation_complete": True,
         "completed_feasible": 1, "completed_infeasible": 0, "feasibility_rate": 1.0,
         "mean_common_objective": 0.3, "mean_training_objective": 0.1},
    ]
    common_selected = select_validation_checkpoint(selection_rows, objective_field="mean_common_objective",
                                                    expected_graphs=1)
    preference_selected = select_validation_checkpoint(selection_rows, objective_field="mean_training_objective",
                                                         expected_graphs=1)
    if common_selected["point"] == preference_selected["point"]:
        raise RuntimeError("Common and preference-specific checkpoint selection smoke failed to separate")

    matrix = evaluation_matrix(candidates, {"test": 225, "exact": 90,
                                             "size_generalization": 150, "snap": 1})
    expected_matrix_rows = len(candidates) * 4 + 33 + sum(
        candidate.get("phase") == "phase5b" and candidate.get("method") in {"graphsage_dqn", "mlp_dqn", "imitation"}
        for candidate in candidates) + 4
    if len(matrix) != expected_matrix_rows:
        raise RuntimeError(f"Run matrix generation mismatch: {len(matrix)} rows")
    group = {"protocol_sha256": "synthetic-smoke", "evaluation_id": full["evaluation_id"],
             "checkpoint_sha256": full["checkpoint_sha256"], "rows": [{"graph_id": "a"}, {"graph_id": "b"}]}
    validate_evaluation_group(group, protocol_sha256="synthetic-smoke", evaluation_id=full["evaluation_id"],
                              checkpoint_sha256=full["checkpoint_sha256"], expected_graph_ids=["a", "b"])

    work = OUT / "synthetic-fixtures"
    work.mkdir(parents=True, exist_ok=True)
    reporting_smoke = _reporting_pipeline_smoke(work)
    # Exercise the actual atomic group cache boundary used after interrupted evaluation.
    import phase5e_evaluate as evaluator
    cached_group = {"schema_version": 1, "protocol_sha256": "synthetic-smoke",
                    "evaluation_id": full["evaluation_id"], "checkpoint_sha256": full["checkpoint_sha256"],
                    "summary": {"expected": 2, "attempted": 2, "completed": 2},
                    "rows": [{"graph_id": "a", "status": "completed_feasible"},
                             {"graph_id": "b", "status": "completed_infeasible"}]}
    cache_path = work / "cache" / "synthetic-cached-group.json"
    evaluator._save_group(cache_path, cached_group)
    restored, cache_info = evaluator._load_group(cache_path, protocol={"protocol_sha256": "synthetic-smoke"},
                                                   evaluation_id=full["evaluation_id"],
                                                   checkpoint_sha256=full["checkpoint_sha256"],
                                                   graph_ids=["a", "b"])
    if restored["rows"] != cached_group["rows"] or cache_info["sha256"] != _sha(cache_path.read_bytes()):
        raise RuntimeError("Synthetic interrupted-run cache recovery mismatch")
    # Progress callback smoke: repeated per-group updates must be idempotent, atomic, and scoped to the test path.
    old_state_path, old_handoff_path = evaluator.STATE_PATH, evaluator.HANDOFF_PATH
    evaluator.STATE_PATH = work / "callback-state.json"
    evaluator.HANDOFF_PATH = work / "callback-handoff.md"
    callback_handoff_path = evaluator.HANDOFF_PATH
    callback_state = {"protocol_sha256": "synthetic-smoke", "started_epoch": time.time(),
                      "completed_groups": {"synthetic-group": {"attempted": 2}},
                      "attempted_outcomes": 2, "failures": []}
    evaluator._update_handoff(callback_state, ["synthetic-next"], "synthetic group complete")
    first_callback = json.loads(evaluator.STATE_PATH.read_bytes())
    evaluator._update_handoff(callback_state, ["synthetic-next"], "synthetic group complete")
    second_callback = json.loads(evaluator.STATE_PATH.read_bytes())
    evaluator.STATE_PATH, evaluator.HANDOFF_PATH = old_state_path, old_handoff_path
    if (first_callback["completed_groups"] != second_callback["completed_groups"]
            or first_callback["attempted_outcomes"] != second_callback["attempted_outcomes"]
            or "synthetic group complete" not in callback_handoff_path.read_text(encoding="utf-8")):
        raise RuntimeError("Progress callback smoke failed idempotency or path isolation")
    _atomic_json(work / "synthetic-outcomes.json", {"scope": "smoke_only", "rows": rows})
    with (work / "synthetic-matrix.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(matrix[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerow(matrix[0])
    fig, ax = plt.subplots(figsize=(4.5, 3.0))
    ax.scatter([0.2, 0.3], [0.4, 0.1], label="Synthetic smoke fixtures")
    ax.set_xlabel("Common objective J (smoke only)")
    ax.set_ylabel("Training-specific objective (smoke only)")
    ax.legend()
    fig.tight_layout()
    figure_path = work / "synthetic-smoke-figure.png"
    fig.savefig(figure_path, dpi=100)
    plt.close(fig)
    (work / "handoff-smoke.md").write_text("Synthetic handoff rendering smoke only.\n", encoding="utf-8")
    archive_check = _synthetic_archive_smoke(work)
    # Smoke files are isolated from every measured evaluation folder and all are clearly labeled synthetic.
    measured_root = ROOT / "results/phase5e/evaluation-groups"
    if measured_root.exists():
        raise RuntimeError("Measured evaluation group directory exists before protocol freeze/smoke completion")
    record = {"schema_version": 1, "status": "passed", "scope": "development_only_synthetic_fixtures",
              "synthetic_data_excluded": True, "heldout_inference_started": False,
              "checkpoint_discovery_count": len(candidates), "unique_checkpoint_count": registry["unique_evaluation_checkpoint_count"],
              "run_matrix_rows": len(matrix), "fixture_graph_id": graph_id,
              "learned_fixture_outcomes": [{"method": row["method"], "variant": row["variant"],
                                             "seed": row["training_seed"], "status": row["status"],
                                             "common_objective": row.get("common_objective"),
                                             "feasible": row.get("feasible")} for row in rows[:2]],
              "exact_solver_status": exact.status, "greedy_status": greedy.status,
              "metis_status": metis.status, "metis_error": metis.error,
              "failure_and_missing_denominators_exercised": {"summary": summary,
                                                               "synthetic_timeout": True,
                                                               "synthetic_execution_error": True},
              "common_and_preference_selection_exercised": True,
              "cache_identity_and_full_cohort_validation_exercised": True,
              "interrupted_group_cache_restore_exercised": True,
              "progress_callback_idempotency_exercised": True,
              "checkpoint_identity_and_training_counters_discovered": [
                  {"evaluation_id": row["evaluation_id"], "training_seed": row["training_seed"],
                   "checkpoint_point": row["checkpoint_point"], "environment_steps": row.get("environment_steps"),
                   "training_updates": row.get("training_updates"), "checkpoint_sha256": row["checkpoint_sha256"]}
                  for row in (full, no_mask)],
              "checkpoint_sha256_reverified": True, "objective_and_zero_optimum_gap_exercised": True,
              "figure_generation_smoke": {"path": str(figure_path.relative_to(ROOT).as_posix()),
                                           "bytes": figure_path.stat().st_size},
              "actual_analysis_renderer_smoke": reporting_smoke,
              "handoff_generation_smoke": True, "archive_manifest_crc_smoke": archive_check,
              "matrix_scope": "pending expected-outcome matrix; no held-out records present"}
    _atomic_json(OUT / "pipeline-smoke.json", record)
    print(json.dumps(record, indent=2))
    return record


if __name__ == "__main__":
    smoke()
