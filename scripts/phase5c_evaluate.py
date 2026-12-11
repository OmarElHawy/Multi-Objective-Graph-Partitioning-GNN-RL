"""Evaluate each Phase 5C checkpoint on the frozen 180-graph validation cohort."""

from __future__ import annotations

import csv
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from statistics import mean

import torch

from _dataset_cli import ROOT
from graph_partitioning.agents.phase5c import read_phase5c_config, verify_phase5c_protocol
from graph_partitioning.agents.phase5b import parameter_sha256, select_checkpoint
from graph_partitioning.agents.training import model_config
from graph_partitioning.data.preprocess import load_config
from graph_partitioning.data.serialization import json_bytes
from graph_partitioning.evaluation.learned import load_worker_model, rollout_model
from graph_partitioning.evaluation.runner import prepare_instance, select_records
from graph_partitioning.models.checkpoint import read_checkpoint


RESULTS = ROOT / "results/phase5c"
EXPERIMENTS = ROOT / "experiments/phase5c"
EVALUATION_CAP_SECONDS = 60.0


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_bytes(rows: list[dict]) -> bytes:
    if not rows:
        return b""
    fields = sorted(set().union(*(row.keys() for row in rows)))
    from io import StringIO
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fields, lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def atomic(path: Path, body: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(body)
    temp.replace(path)


def candidates_for_run(protocol: dict) -> list[dict]:
    expected_points = protocol["model"]["checkpoint_steps"]
    output = []
    for item in protocol["run_matrix"]:
        variant, seed = item["variant"], int(item["seed"])
        run_root = EXPERIMENTS / "runs" / variant / f"seed-{seed}"
        summaries = []
        if run_root.exists():
            for path in run_root.rglob("summary.json"):
                row = json.loads(path.read_bytes())
                if (row.get("protocol_sha256") == protocol["protocol_sha256"]
                        and row.get("phase5c_variant") == variant and int(row.get("seed", -1)) == seed
                        and row.get("status") == "completed"):
                    summaries.append((path, row))
        if len(summaries) != 1:
            raise RuntimeError(f"Expected one completed Phase 5C run for {variant}/seed-{seed}; found {len(summaries)}")
        summary_path, summary = summaries[0]
        if (summary["environment_steps"] != 30000 or summary["learner_updates"] != 7250
                or summary["target_syncs"] != protocol["model"]["target_sync_updates"]
                or summary["initial_parameter_sha256"] != protocol["initial_model_hashes"][str(seed)]):
            raise RuntimeError(f"Run counters, syncs, or initialization identity mismatch: {summary_path}")
        history = [json.loads(line) for line in (summary_path.parent / "validation.jsonl").read_text(
            encoding="utf-8").splitlines() if line.strip()]
        if [int(row["point"]) for row in history] != expected_points:
            raise RuntimeError(f"Checkpoint schedule mismatch for {variant}/seed-{seed}")
        for item_row in history:
            checkpoint_path = ROOT / item_row["checkpoint"]
            payload, actual = read_checkpoint(checkpoint_path, item_row["sha256"])
            expected_updates = max(0, (int(item_row["point"]) - 1000) // 4)
            if (payload["environment_steps"] != int(item_row["point"])
                    or payload["learner_updates"] != expected_updates
                    or payload.get("phase5c_variant") != variant
                    or payload.get("target_algorithm") != protocol["variants"][variant]["target_algorithm"]):
                raise RuntimeError(f"Checkpoint payload identity/counters mismatch: {checkpoint_path}")
            output.append({"variant": variant, "method": variant, "seed": seed,
                           "point": int(item_row["point"]), "checkpoint": item_row["checkpoint"],
                           "checkpoint_sha256": actual, "parameter_sha256": parameter_sha256(payload["online"]),
                           "model_spec": payload["model_spec"], "parameters": summary["parameters"],
                           "config_sha256": summary["config_sha256"],
                           "source_inventory_sha256": summary["source_inventory_sha256"],
                           "training_seconds": summary["training_seconds"],
                           "training_updates": payload["learner_updates"],
                           "environment_steps": payload["environment_steps"],
                           "target_algorithm": protocol["variants"][variant]["target_algorithm"],
                           "initial_parameter_sha256": summary["initial_parameter_sha256"],
                           "run_id": summary["run_id"],
                           "run_directory": summary_path.parent.relative_to(ROOT).as_posix(),
                           "checkpoint_identity_verified": True})
    return output


def summarize(rows: list[dict], candidate: dict, expected: int) -> dict:
    good = [row for row in rows if row["status"] == "ok"]
    if not good:
        return {**candidate, "attempted": len(rows), "successful": 0, "errors": len(rows),
                "timeouts": sum(row["status"] == "timeout" for row in rows), "unavailable": 0,
                "feasible": 0, "feasibility_rate": None, "mean_common_objective": None,
                "expected_graphs": expected}
    return {**candidate, "attempted": len(rows), "successful": len(good),
            "errors": sum(row["status"] == "error" for row in rows),
            "timeouts": sum(row["status"] == "timeout" for row in rows), "unavailable": 0,
            "feasible": sum(bool(row["feasible"]) for row in good),
            "feasibility_rate": mean(float(row["feasible"]) for row in good),
            "mean_common_objective": mean(float(row["objective"]) for row in good),
            "cut_ratio": mean(float(row["cut_ratio"]) for row in good),
            "imbalance": mean(float(row["imbalance"]) for row in good),
            "normalized_violation": mean(float(row["normalized_violation"]) for row in good),
            "empty_partitions": sum(int(row["empty_partitions"]) for row in good),
            "total_overload": sum(int(row["total_overload"]) for row in good),
            "fallback_count": sum(int(row["fallback_count"]) for row in good),
            "inference_seconds_total": sum(float(row["inference_seconds"]) for row in good),
            "inference_seconds_mean": mean(float(row["inference_seconds"]) for row in good),
            "expected_graphs": expected}


def main() -> None:
    started = time.perf_counter()
    protocol = verify_phase5c_protocol(RESULTS / "protocol.json", ROOT,
                                      allow_posttraining_evaluation_patch=True)
    options = read_phase5c_config(ROOT)
    torch.set_num_threads(options["cpu_threads"])
    experiment = load_config(ROOT / "configs/experiments.yaml")
    defaults = load_config(ROOT / "configs/default.yaml")
    common = load_config(ROOT / "configs" / experiment["evaluation"]["common_objective_config"])
    method, config, _ = model_config("graphsage_dqn", "full", experiment, defaults, common)
    records = select_records(ROOT / experiment["phase1"]["dataset_path"], "validation",
                             allowed_splits={"validation"})
    if [row["graph_id"] for row in records] != protocol["data"]["validation_ids"]:
        raise RuntimeError("Validation graph order/identity differs from the frozen Phase 5C protocol")
    graph_cache = {row["graph_id"]: prepare_instance(ROOT / experiment["phase1"]["dataset_path"], row)
                   for row in records}
    candidates = candidates_for_run(protocol)
    group_dir = RESULTS / "evaluation-groups"
    group_dir.mkdir(parents=True, exist_ok=True)
    all_rows, registry = [], []
    for index, candidate in enumerate(candidates, 1):
        group_path = group_dir / f"{candidate['variant']}-seed-{candidate['seed']}-point-{candidate['point']:05d}.json"
        if group_path.exists():
            group = json.loads(group_path.read_bytes())
            if (group.get("protocol_sha256") != protocol["protocol_sha256"]
                    or group.get("checkpoint_sha256") != candidate["checkpoint_sha256"]
                    or len(group.get("rows", [])) != len(records)):
                raise ValueError(f"Existing evaluation group identity mismatch: {group_path}")
            rows = group["rows"]
            summary = group["summary"]
        else:
            checkpoint = ROOT / candidate["checkpoint"]
            model, spec, metadata, load_seconds, hash_seconds = load_worker_model(
                checkpoint, candidate["checkpoint_sha256"], candidate["model_spec"], torch.device("cpu"),
                candidate["parameter_sha256"])
            if metadata["training_seed"] != candidate["seed"] or metadata["aligned_run"] != candidate["run_id"]:
                raise RuntimeError(f"Evaluator loaded an unintended checkpoint: {candidate['checkpoint']}")
            rows = []
            for record in records:
                graph_id = record["graph_id"]
                start = time.perf_counter()
                try:
                    def check_deadline():
                        if time.perf_counter() - start > EVALUATION_CAP_SECONDS:
                            raise TimeoutError(f"Validation graph exceeded {EVALUATION_CAP_SECONDS:.1f} seconds")
                    assignment, info, order = rollout_model(
                        model, spec, graph_cache[graph_id], config, torch.device("cpu"),
                        protocol["validation"]["evaluation_seed"], graph_id,
                        check_deadline=check_deadline)
                    elapsed = time.perf_counter() - start
                    if elapsed > EVALUATION_CAP_SECONDS:
                        rows.append({"variant": candidate["variant"], "seed": candidate["seed"],
                                     "point": candidate["point"], "graph_id": graph_id,
                                     "status": "timeout", "inference_seconds": elapsed,
                                     "checkpoint_sha256": candidate["checkpoint_sha256"]})
                    else:
                        metrics = info["metrics"]
                        rows.append({"variant": candidate["variant"], "method": candidate["variant"],
                                     "seed": candidate["seed"], "point": candidate["point"],
                                     "graph_id": graph_id, "family": record["family"],
                                     "nodes": record["nodes"], "graph_seed": record["seed"],
                                     "split": "validation", "status": "ok", "assignment": list(assignment),
                                     "objective": metrics.objective, "cut_ratio": metrics.cut_ratio,
                                     "imbalance": metrics.imbalance,
                                     "normalized_violation": metrics.normalized_violation,
                                     "feasible": metrics.feasible, "empty_partitions": metrics.empty_partitions,
                                     "overloaded_partitions": metrics.overloaded_partitions,
                                     "total_overload": metrics.total_overload,
                                     "fallback_count": info["fallback_count"],
                                     "inference_seconds": elapsed, "node_order": list(order),
                                     "checkpoint": candidate["checkpoint"],
                                     "checkpoint_sha256": candidate["checkpoint_sha256"],
                                     "parameter_sha256": candidate["parameter_sha256"],
                                     "evaluation_device": "cpu"})
                except TimeoutError as error:
                    rows.append({"variant": candidate["variant"], "seed": candidate["seed"],
                                 "point": candidate["point"], "graph_id": graph_id,
                                 "status": "timeout", "error": str(error),
                                 "inference_seconds": time.perf_counter() - start,
                                 "checkpoint_sha256": candidate["checkpoint_sha256"]})
                except Exception as error:
                    rows.append({"variant": candidate["variant"], "seed": candidate["seed"],
                                 "point": candidate["point"], "graph_id": graph_id,
                                 "status": "error", "error": f"{type(error).__name__}: {error}",
                                 "inference_seconds": time.perf_counter() - start,
                                 "checkpoint_sha256": candidate["checkpoint_sha256"]})
            summary = summarize(rows, candidate, len(records))
            summary.update(model_initialization_load_seconds=load_seconds,
                           checkpoint_hash_seconds=hash_seconds,
                           evaluation_device="cpu", evaluation_seed=protocol["validation"]["evaluation_seed"])
            atomic(group_path, json_bytes({"protocol_sha256": protocol["protocol_sha256"],
                                           "checkpoint_sha256": candidate["checkpoint_sha256"],
                                           "summary": summary, "rows": rows}))
        all_rows.extend(rows)
        registry.append(summary)
        state = {"protocol_sha256": protocol["protocol_sha256"], "candidate_groups_completed": index,
                 "candidate_group_total": len(candidates), "last_group": group_path.relative_to(ROOT).as_posix(),
                 "last_checkpoint_sha256": candidate["checkpoint_sha256"],
                 "evaluation_elapsed_seconds": time.perf_counter() - started,
                 "pending_groups": len(candidates) - index}
        atomic(RESULTS / "validation-evaluation-state.json", json_bytes(state))
        handoff = ROOT / "PHASE5C_HANDOFF.md"
        handoff_text = handoff.read_text(encoding="utf-8")
        handoff_text += (f"\n\nLatest validation group: {index}/{len(candidates)} "
                         f"({candidate['variant']}, seed {candidate['seed']}, point {candidate['point']}); "
                         f"checkpoint `{candidate['checkpoint_sha256']}`.\n")
        handoff.write_text(handoff_text, encoding="utf-8")
        print(json.dumps({"completed_group": index, "total_groups": len(candidates),
                          "variant": candidate["variant"], "seed": candidate["seed"],
                          "point": candidate["point"], "success": summary["successful"],
                          "objective": summary["mean_common_objective"]}), flush=True)

    selections = []
    for variant in options["variants"]:
        for seed in options["training_seeds"]:
            group = [row for row in registry if row["variant"] == variant and row["seed"] == seed]
            for row in group:
                row["successful"] = row["successful"]
                row["expected_graphs"] = len(records)
            selected = select_checkpoint([{**row, "successful": row["successful"]}
                                          for row in group])
            for row in group:
                roles = []
                if row["point"] == min(r["point"] for r in group):
                    roles.append("initial")
                if row["point"] == selected["point"]:
                    roles.append("selected")
                if row["point"] == max(r["point"] for r in group):
                    roles.append("final")
                row["roles"] = roles or ["candidate"]
            selections.append({"variant": variant, "method": variant, "seed": seed,
                               "selected_point": selected["point"], "checkpoint": selected["checkpoint"],
                               "checkpoint_sha256": selected["checkpoint_sha256"],
                               "selection_rule": options["checkpoint_selection"]["ranking"]})
    provenance = {"protocol_sha256": protocol["protocol_sha256"],
                  "validation_manifest_sha256": protocol["data"]["validation_manifest_sha256"],
                  "validation_graph_count": len(records), "candidate_checkpoint_count": len(candidates),
                  "evaluation_device": "cpu", "evaluation_seed": protocol["validation"]["evaluation_seed"],
                  "evaluation_wall_seconds": time.perf_counter() - started,
                  "reserved_splits_evaluated": []}
    atomic(RESULTS / "validation-results.csv", csv_bytes(all_rows))
    atomic(RESULTS / "checkpoint-registry.json", json_bytes({"provenance": provenance,
                                                                "candidates": registry,
                                                                "selected": selections}))
    atomic(RESULTS / "validation-provenance.json", json_bytes(provenance))
    handoff = ROOT / "PHASE5C_HANDOFF.md"
    text = handoff.read_text(encoding="utf-8")
    text += f"\n\n## Validation evaluation\n\nAll {len(candidates)} candidates were evaluated on {len(records)} validation graphs. Wall time: {provenance['evaluation_wall_seconds']:.1f} seconds.\n"
    handoff.write_text(text, encoding="utf-8")
    print(json.dumps({"candidate_count": len(registry), "validation_rows": len(all_rows),
                      "selections": selections, "wall_seconds": provenance["evaluation_wall_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
