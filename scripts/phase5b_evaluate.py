"""Evaluate every Phase 5B checkpoint on the complete validation split."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import time
from collections import Counter
from pathlib import Path

import torch

from _dataset_cli import ROOT
from graph_partitioning.agents.phase5b import (
    checked_cohorts,
    phase5b_run_matrix,
    read_phase5b_config,
    require_validation_only,
    parameter_sha256,
    select_checkpoint,
    validate_checkpoint_schedule,
    verify_protocol,
)
from graph_partitioning.data.preprocess import load_config
from graph_partitioning.data.serialization import json_bytes
from graph_partitioning.evaluation.learned import learned_method
from graph_partitioning.evaluation.runner import (
    TimedWorker,
    evaluate_records,
    jsonl_bytes,
    read_jsonl,
    select_records,
)
from graph_partitioning.models.checkpoint import read_checkpoint
from graph_partitioning.models.q_network import ModelSpec
from graph_partitioning.agents.training import model_config
from phase5b_run_matrix import update_handoff


PHASE5B = ROOT / "results/phase5b"
EXPERIMENTS = ROOT / "experiments/phase5b"
METHODS = ("graphsage_dqn", "mlp_dqn", "imitation")
POINTS_BY_METHOD = {
    "graphsage_dqn": [0, 5000, 10000, 15000, 20000, 25000, 30000],
    "mlp_dqn": [0, 5000, 10000, 15000, 20000, 25000, 30000],
    "imitation": [0, 533, 1067, 1600, 2133, 2667, 3200],
}


def csv_bytes(rows: list[dict]) -> bytes:
    if not rows:
        return b""
    stream = io.StringIO(newline="")
    columns = sorted(set().union(*(row.keys() for row in rows)))
    writer = csv.DictWriter(stream, columns, lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(rows: list[dict], **identity) -> dict:
    good = [row for row in rows if row["status"] == "ok"]
    failed = Counter(row["status"] for row in rows)
    result = {**identity, "attempted": len(rows), "successful": len(good),
              "expected_graphs": len(rows), "feasible": sum(bool(row["feasible"]) for row in good),
              "infeasible": sum(not bool(row["feasible"]) for row in good),
              "unavailable": failed["unavailable"], "errors": failed["error"],
              "timeouts": failed["timeout"]}
    for source, target in (("objective", "mean_common_objective"), ("cut_ratio", "cut_ratio"),
                           ("imbalance", "imbalance"), ("normalized_violation", "normalized_violation"),
                           ("fallback_count", "fallback_count"),
                           ("inference_seconds", "inference_seconds")):
        values = [row[source] for row in good if row.get(source) is not None]
        result[target] = sum(values) / len(values) if values else None
    result["steady_state_inference_seconds_total"] = sum(float(row["inference_seconds"]) for row in good
                                                            if row.get("inference_seconds") is not None)
    result["model_initialization_load_seconds_total"] = sum(
        float(row["model_initialization_load_seconds"]) for row in good
        if row.get("model_initialization_load_seconds") is not None)
    result["checkpoint_hash_seconds_total"] = sum(float(row["checkpoint_hash_seconds"]) for row in good
                                                   if row.get("checkpoint_hash_seconds") is not None)
    result["feasibility_rate"] = (result["feasible"] / len(good)) if good else None
    return result


def candidate_runs(protocol: dict) -> list[dict]:
    candidates = []
    expected = {(method, seed) for method in METHODS for seed in protocol["training_seeds"]}
    found = Counter()
    for method, seed in sorted(expected):
        run_root = EXPERIMENTS / "runs" / f"{method}-seed-{seed}"
        summaries = []
        if run_root.exists():
            for summary_path in run_root.rglob("summary.json"):
                summary = json.loads(summary_path.read_bytes())
                if (summary.get("preset") == "phase5b" and summary.get("protocol_sha256") ==
                        protocol["protocol_sha256"] and summary.get("method") == method
                        and int(summary.get("seed", -1)) == seed):
                    summaries.append((summary_path, summary))
        completed = [(path, row) for path, row in summaries if row.get("status") == "completed"]
        if len(completed) != 1:
            raise RuntimeError(f"Expected exactly one completed run for {method}/seed{seed}; found {len(completed)}")
        summary_path, summary = completed[0]
        history = read_jsonl(summary_path.parent / "validation.jsonl")
        validate_checkpoint_schedule(method, [row["point"] for row in history], read_phase5b_config(ROOT))
        if len(history) != 7:
            raise RuntimeError(f"Incomplete candidate checkpoint schedule: {summary_path.parent}")
        for item in history:
            checkpoint_path = ROOT / item["checkpoint"]
            checkpoint, digest = read_checkpoint(checkpoint_path, item["sha256"])
            if sha256(checkpoint_path) != digest:
                raise RuntimeError(f"Checkpoint identity mismatch: {checkpoint_path}")
            spec = ModelSpec(**checkpoint["model_spec"])
            if (spec.method != method or checkpoint["training_seed"] != seed
                    or checkpoint["protocol_sha256"] != protocol["protocol_sha256"]
                    or checkpoint["source_inventory_sha256"] != protocol["source_inventory"]["sha256"]
                    or checkpoint["manifest_sha256"] != protocol["data"]["manifest_sha256"]
                    or checkpoint["config_hash"] != summary["config_sha256"]):
                raise RuntimeError(f"Checkpoint metadata does not match run: {checkpoint_path}")
            parameter_hash = parameter_sha256(checkpoint["online"])
            found[method, seed] += 1
            candidates.append({"method": method, "seed": seed, "point": int(item["point"]),
                               "run_id": summary["run_id"], "run_directory": summary_path.parent.relative_to(ROOT).as_posix(),
                               "checkpoint": item["checkpoint"], "sha256": digest,
                               "parameter_sha256": parameter_hash,
                               "model_spec": checkpoint["model_spec"],
                               "parameters": summary["parameters"], "training_seconds": summary["training_seconds"],
                               "config_sha256": summary["config_sha256"],
                               "source_inventory_sha256": protocol["source_inventory"]["sha256"],
                               "training_updates": summary["learner_updates"],
                               "environment_steps": summary["environment_steps"]})
    if len(candidates) != 105 or set(found) != expected or any(count != 7 for count in found.values()):
        raise RuntimeError("The complete 15-run, seven-checkpoint candidate matrix is not present")
    return sorted(candidates, key=lambda row: (METHODS.index(row["method"]), row["seed"], row["point"]))


def verify_classical_baselines(validation_ids: list[str], defaults: dict) -> list[dict]:
    path = PHASEB5A / "validation/matched_baselines.jsonl"
    rows = read_jsonl(path)
    groups = {}
    for method in ("random_feasible", "greedy", "kernighan_lin", "metis"):
        group = [row for row in rows if row["method"] == method]
        if len(group) != len(validation_ids) or {row["graph_id"] for row in group} != set(validation_ids):
            raise RuntimeError(f"Phase 5A {method} baseline does not cover the exact validation cohort")
        if any(row["split"] != "validation" or row["k"] != 2 or row["lambda_cut"] != 0.5
               or row["lambda_balance"] != 0.5 or row["lambda_violation"] != 10.0 for row in group):
            raise RuntimeError(f"Phase 5A {method} baseline provenance is incompatible")
        groups[method] = group
    # Keep METIS's 180 unavailable attempts distinct from completed assignments.
    if any(row["status"] != "unavailable" for row in groups["metis"]):
        raise RuntimeError("Unexpected METIS status in the frozen Phase 3 baseline records")
    return rows


def main() -> None:
    started = time.perf_counter()
    options = read_phase5b_config(ROOT)
    torch.set_num_threads(options["cpu_threads"])
    protocol = verify_protocol(PHASE5B / "protocol.json", ROOT)
    bundle, _, validation, _ = checked_cohorts(ROOT, options)
    require_validation_only(validation)
    experiment = load_config(ROOT / "configs/experiments.yaml")
    defaults = load_config(ROOT / "configs/default.yaml")
    records = select_records(bundle, "validation", allowed_splits={"validation"})
    if [row["graph_id"] for row in records] != protocol["data"]["validation_ids"]:
        raise RuntimeError("Validation graph order differs from the frozen protocol")
    baseline_rows = verify_classical_baselines(protocol["data"]["validation_ids"], defaults)
    candidates = candidate_runs(protocol)
    validation_results, assignment_rows, registry = [], [], []
    candidate_dir = PHASE5B / "validation-candidates"
    candidate_dir.mkdir(parents=True, exist_ok=True)
    evaluation_state_path = PHASE5B / "validation-evaluation-state.json"
    caps = experiment["budgets"]["inference_seconds"]
    with TimedWorker() as worker:
        for candidate in candidates:
            method = candidate["method"]
            group_path = candidate_dir / f"{method}-seed-{candidate['seed']}-point-{candidate['point']:05d}.json"
            if group_path.exists():
                saved = json.loads(group_path.read_bytes())
                if (saved["checkpoint_sha256"] != candidate["sha256"]
                        or saved.get("parameter_sha256") != candidate["parameter_sha256"]
                        or saved.get("candidate") != candidate
                        or saved["protocol_sha256"] != protocol["protocol_sha256"]
                        or len(saved["rows"]) != len(records)
                        or {row["graph_id"] for row in saved["rows"]} != set(protocol["data"]["validation_ids"])):
                    raise RuntimeError(f"Cached validation group has stale provenance: {group_path}")
                if any(row.get("checkpoint_sha256") != candidate["sha256"]
                       or row.get("split") != "validation" for row in saved["rows"]):
                    raise RuntimeError(f"Cached validation rows have mismatched checkpoint or split: {group_path}")
                rows, assignments, measure = saved["rows"], saved["assignments"], saved["summary"]
            else:
                _, common, _ = model_config(method, "full", experiment, defaults, defaults)
                settings = {method: {"checkpoint_path": str(ROOT / candidate["checkpoint"]),
                                    "checkpoint_sha256": candidate["sha256"],
                                    "parameter_sha256": candidate["parameter_sha256"],
                                    "model_spec": candidate["model_spec"], "device": "cpu",
                                    "cpu_threads": options["cpu_threads"]}}
                rows, assignments = [], []
                for row, assignment in evaluate_records(bundle, records, common, {method: learned_method}, settings,
                                                         {method: [options["validation"]["evaluation_seed"]]},
                                                         caps, worker):
                    row.update(method=method, train_seed=candidate["seed"], point=candidate["point"],
                               checkpoint_path=candidate["checkpoint"], checkpoint_sha256=candidate["sha256"],
                               run_id=candidate["run_id"],
                               checkpoint_hash_seconds=(row.get("method_metadata") or {}).get("checkpoint_hash_seconds"),
                               model_initialization_load_seconds=(row.get("method_metadata") or {}).get("model_load_seconds"))
                    rows.append(row)
                    if assignment is not None:
                        assignments.append({"method": method, "seed": candidate["seed"],
                                            "point": candidate["point"], "graph_id": row["graph_id"],
                                            "assignment": list(assignment),
                                            "checkpoint_sha256": candidate["sha256"]})
                measure = summarize(rows, method=method, seed=candidate["seed"], point=candidate["point"],
                                    checkpoint=candidate["checkpoint"], checkpoint_sha256=candidate["sha256"])
                measure["model_spec"] = candidate["model_spec"]
                measure["parameter_sha256"] = candidate["parameter_sha256"]
                measure["parameters"] = candidate["parameters"]
                measure["training_seconds"] = candidate["training_seconds"]
                measure["run_id"] = candidate["run_id"]
                measure["run_directory"] = candidate["run_directory"]
                measure["config_sha256"] = candidate["config_sha256"]
                measure["source_inventory_sha256"] = candidate["source_inventory_sha256"]
                measure["training_updates"] = candidate["training_updates"]
                measure["environment_steps"] = candidate["environment_steps"]
                measure["checkpoint_identity_verified"] = True
                payload = {"protocol_sha256": protocol["protocol_sha256"],
                                                   "checkpoint_sha256": candidate["sha256"],
                                                   "parameter_sha256": candidate["parameter_sha256"],
                                                   "candidate": candidate, "summary": measure,
                                                   "rows": rows, "assignments": assignments}
                tmp_group = group_path.with_suffix(".json.tmp")
                tmp_group.write_bytes(json_bytes(payload))
                tmp_group.replace(group_path)
                state = {"protocol_sha256": protocol["protocol_sha256"],
                         "completed_checkpoint_groups": len(list(candidate_dir.glob("*.json"))),
                         "total_checkpoint_groups": len(candidates),
                         "last_completed_group": group_path.relative_to(ROOT).as_posix(),
                         "last_checkpoint_sha256": candidate["sha256"],
                         "evaluation_elapsed_seconds": time.perf_counter() - started,
                         "pending_groups": max(0, len(candidates) - len(list(candidate_dir.glob("*.json"))))}
                tmp = evaluation_state_path.with_suffix(".json.tmp")
                tmp.write_bytes(json_bytes(state))
                tmp.replace(evaluation_state_path)
                update_handoff(protocol, phase5b_run_matrix(protocol["methods"], protocol["training_seeds"]),
                               f"Evaluated validation checkpoint group {state['completed_checkpoint_groups']}/{len(candidates)}",
                               f"Continue evaluating remaining Phase 5B checkpoints; next group follows {candidate['method']}-seed-{candidate['seed']}-point-{candidate['point']}.")
            validation_results.extend(rows)
            assignment_rows.extend(assignments)
            registry.append(measure)
            print(json.dumps({"method": method, "seed": candidate["seed"], "point": candidate["point"],
                              "objective": measure["mean_common_objective"],
                              "successful": measure["successful"], "feasible": measure["feasible"]}), flush=True)

    selection = []
    for method in METHODS:
        for seed in protocol["training_seeds"]:
            group = [row for row in registry if row["method"] == method and row["seed"] == seed]
            for row in group:
                row["expected_graphs"] = len(records)
            selected = select_checkpoint(group)
            for row in group:
                roles = []
                if row["point"] == min(r["point"] for r in group):
                    roles.append("initial")
                if row is selected:
                    roles.append("selected")
                if row["point"] == max(r["point"] for r in group):
                    roles.append("final")
                row["roles"] = roles or ["candidate"]
            selection.append({"method": method, "seed": seed, "selected_point": selected["point"],
                              "checkpoint": selected["checkpoint"], "checkpoint_sha256": selected["checkpoint_sha256"],
                              "selection_rule": protocol["validation"]["selection_order"]})
    provenance = {"protocol_sha256": protocol["protocol_sha256"],
                  "validation_manifest_sha256": protocol["data"]["validation_manifest_sha256"],
                  "classical_baseline_source": "results/phase5a/validation/matched_baselines.jsonl",
                  "device": "cpu", "checkpoint_count": len(candidates),
                  "validation_graph_count": len(records),
                  "evaluation_elapsed_seconds": time.perf_counter() - started,
                  "steady_state_inference_seconds_total": sum(
                      float(row["inference_seconds"]) for row in validation_results
                      if row.get("status") == "ok" and row.get("inference_seconds") is not None),
                  "checkpoint_hash_seconds_total": sum(
                      float(row["checkpoint_hash_seconds"]) for row in validation_results
                      if row.get("status") == "ok" and row.get("checkpoint_hash_seconds") is not None),
                  "model_initialization_load_seconds_total": sum(
                      float(row["model_initialization_load_seconds"]) for row in validation_results
                      if row.get("status") == "ok" and row.get("model_initialization_load_seconds") is not None)}
    outputs = {
        PHASE5B / "validation-results.csv": csv_bytes(validation_results),
        PHASE5B / "per-seed-results.json": json_bytes(registry),
        PHASE5B / "checkpoint-registry.json": json_bytes(
            {"provenance": provenance, "candidates": registry, "selected": selection,
             "classical_baseline_attempts": len(baseline_rows)}),
        PHASE5B / "assignments.jsonl": jsonl_bytes(assignment_rows),
        PHASE5B / "classical-baselines.jsonl": jsonl_bytes(baseline_rows),
        PHASE5B / "validation-provenance.json": json_bytes(provenance),
    }
    for destination, content in outputs.items():
        scratch = destination.with_suffix(destination.suffix + ".tmp")
        scratch.write_bytes(content)
        scratch.replace(destination)
    update_handoff(protocol, phase5b_run_matrix(protocol["methods"], protocol["training_seeds"]),
                   "All candidate checkpoints evaluated on the fixed validation cohort",
                   "Run Phase 5B diagnostics on fixed training observations and selected validation rollouts.")
    print(json.dumps({"candidate_count": len(registry), "validation_rows": len(validation_results),
                      "assignment_rows": len(assignment_rows), "selected": selection}, indent=2))


PHASEB5A = ROOT / "results/phase5a"


if __name__ == "__main__":
    main()
