"""Evaluate every Phase 5D checkpoint on the same complete validation cohort."""

from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path

import torch

from _dataset_cli import ROOT
from graph_partitioning.agents.phase5b import parameter_sha256
from graph_partitioning.agents.phase5d import read_phase5d_config, select_phase5d_checkpoint, verify_phase5d_protocol
from graph_partitioning.data.preprocess import load_config
from graph_partitioning.data.serialization import json_bytes
from graph_partitioning.evaluation.learned import load_worker_model, rollout_model
from graph_partitioning.evaluation.phase5d import (COMPLETED_STATUSES, completed_evaluation_row,
                                                    outcome_row, summarize_checkpoint,
                                                    variant_partition_config)
from graph_partitioning.evaluation.runner import prepare_instance, select_records
from graph_partitioning.models.checkpoint import read_checkpoint


RESULTS = ROOT / "results/phase5d"
EXPERIMENTS = ROOT / "experiments/phase5d"


def atomic(path: Path, body: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(body)
    temp.replace(path)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        atomic(path, b"")
        return
    fields = sorted(set().union(*(row.keys() for row in rows)))
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def candidates_for_runs(protocol: dict) -> list[dict]:
    output = []
    for item in protocol["run_matrix"]:
        variant, seed = item["variant"], int(item["seed"])
        run_root = EXPERIMENTS / "runs" / variant / f"seed-{seed}"
        summaries = []
        if run_root.exists():
            for path in run_root.rglob("summary.json"):
                summary = json.loads(path.read_bytes())
                if (summary.get("protocol_sha256") == protocol["protocol_sha256"]
                        and summary.get("phase5d_variant") == variant
                        and int(summary.get("seed", -1)) == seed
                        and summary.get("status") == "completed"):
                    summaries.append((path, summary))
        if not summaries:
            continue
        if len(summaries) != 1:
            raise RuntimeError(f"Expected one completed run for {variant}/seed-{seed}, found {len(summaries)}")
        summary_path, summary = summaries[0]
        if (summary.get("environment_steps") != 30000 or summary.get("learner_updates") != 7250
                or summary.get("expected_learner_updates") != 7250
                or summary.get("training_graph_pool_size") != 900
                or summary.get("initial_parameter_sha256") != protocol["initial_model_hashes"][str(seed)]
                or summary.get("target_syncs") != list(range(500, 7251, 500))
                or summary.get("mask_overload") != protocol["variant_configurations"][variant]["mask_overload"]):
            raise RuntimeError(f"Training run counters/configuration differ from protocol: {summary_path}")
        history_path = summary_path.parent / "validation.jsonl"
        history = [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if [int(row["point"]) for row in history] != protocol["dqn"]["checkpoint_steps"]:
            raise RuntimeError(f"Checkpoint schedule mismatch in {history_path}")
        for item_row in history:
            checkpoint_path = ROOT / item_row["checkpoint"]
            payload, digest = read_checkpoint(checkpoint_path, item_row["sha256"])
            expected_updates = max(0, (int(item_row["point"]) - 1000) // 4)
            expected_variant = protocol["variant_configurations"][variant]
            if (payload.get("protocol_sha256") != protocol["protocol_sha256"]
                    or payload.get("source_inventory_sha256") != protocol["source_inventory"]["sha256"]
                    or payload.get("phase5d_variant") != variant
                    or payload.get("training_seed") != seed
                    or payload.get("checkpoint_point") != int(item_row["point"])
                    or payload.get("environment_steps") != int(item_row["point"])
                    or payload.get("learner_updates") != expected_updates
                    or payload.get("training_reward_weights") != expected_variant["training_reward_weights"]
                    or payload.get("mask_overload") != expected_variant["mask_overload"]
                    or payload.get("common_evaluation_weights") != protocol["common_evaluation_weights"]
                    or payload.get("model_spec", {}).get("method") != "graphsage_dqn"):
                raise RuntimeError(f"Checkpoint content metadata/counters mismatch: {checkpoint_path}")
            output.append({"variant": variant, "method": "graphsage_dqn", "seed": seed,
                           "point": int(item_row["point"]), "checkpoint": item_row["checkpoint"],
                           "checkpoint_sha256": digest, "parameter_sha256": parameter_sha256(payload["online"]),
                           "model_spec": payload["model_spec"], "parameters": summary["parameters"],
                           "config_sha256": summary["config_sha256"],
                           "source_inventory_sha256": summary["source_inventory_sha256"],
                           "training_seconds": summary["training_seconds"],
                           "training_updates": payload["learner_updates"],
                           "environment_steps": payload["environment_steps"],
                           "training_reward_weights": payload["training_reward_weights"],
                           "common_evaluation_weights": payload["common_evaluation_weights"],
                           "mask_overload": payload["mask_overload"],
                           "initial_parameter_sha256": summary["initial_parameter_sha256"],
                           "run_id": summary["run_id"],
                           "run_directory": summary_path.parent.relative_to(ROOT).as_posix(),
                           "checkpoint_identity_verified": True})
    return output


def validate_group_identity(group: dict, candidate: dict, expected_ids: list[str]) -> list[dict]:
    if (group.get("protocol_sha256") is None
            or group.get("checkpoint_sha256") != candidate["checkpoint_sha256"]
            or group.get("variant") != candidate["variant"]
            or int(group.get("seed", -1)) != candidate["seed"]
            or int(group.get("point", -1)) != candidate["point"]):
        raise ValueError("Cached evaluation group belongs to a different protocol/checkpoint/variant")
    rows = group.get("rows", [])
    ids = [row.get("graph_id") for row in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(expected_ids):
        raise ValueError("Cached evaluation group does not cover each frozen validation graph exactly once")
    return rows


def evaluate_candidate(candidate: dict, protocol: dict, records: list[dict], graph_cache: dict,
                       model, spec, config, reward_weights) -> list[dict]:
    rows = []
    cap = protocol["evaluation"]["timeout_seconds_per_graph"]
    device = torch.device("cpu")
    for record in records:
        graph_id = record["graph_id"]
        started = time.perf_counter()
        try:
            def check_deadline():
                if time.perf_counter() - started > cap:
                    raise TimeoutError(f"Validation graph exceeded the {cap:g}s inference deadline")

            assignment, info, order = rollout_model(
                model, spec, graph_cache[graph_id], config, device,
                protocol["validation"]["evaluation_seed"], graph_id, check_deadline=check_deadline)
            elapsed = time.perf_counter() - started
            if elapsed > cap:
                rows.append(outcome_row(candidate, record, "timeout", error="Inference deadline exceeded",
                                        inference_seconds=elapsed))
            else:
                rows.append(completed_evaluation_row(
                    candidate=candidate, record=record, assignment=assignment,
                    graph=graph_cache[graph_id], config=config, reward_weights=reward_weights,
                    inference_seconds=elapsed, fallback_count=info["fallback_count"],
                    genuine_decisions=info["genuine_decisions"],
                    forced_decisions=info["forced_nonempty_preserving_decisions"], node_order=order))
        except TimeoutError as error:
            rows.append(outcome_row(candidate, record, "timeout", error=str(error),
                                    inference_seconds=time.perf_counter() - started))
        except Exception as error:
            rows.append(outcome_row(candidate, record, "error",
                                    error=f"{type(error).__name__}: {error}",
                                    inference_seconds=time.perf_counter() - started))
    return rows


def main() -> None:
    started = time.perf_counter()
    protocol = verify_phase5d_protocol(RESULTS / "protocol.json", ROOT)
    options = read_phase5d_config(ROOT)
    torch.set_num_threads(options["cpu_threads"])
    experiment = load_config(ROOT / "configs/experiments.yaml")
    defaults = load_config(ROOT / "configs/default.yaml")
    common = load_config(ROOT / "configs" / experiment["evaluation"]["common_objective_config"])
    bundle = ROOT / experiment["phase1"]["dataset_path"]
    records = select_records(bundle, "validation", allowed_splits={"validation"})
    if [row["graph_id"] for row in records] != protocol["validation"]["graph_ids"]:
        raise RuntimeError("Validation graph identity/order differs from the frozen Phase 5D protocol")
    graph_cache = {row["graph_id"]: prepare_instance(bundle, row) for row in records}
    candidates = candidates_for_runs(protocol)
    groups = RESULTS / "evaluation-groups"
    groups.mkdir(parents=True, exist_ok=True)
    all_rows, registry = [], []
    for index, candidate in enumerate(candidates, 1):
        config, reward = variant_partition_config(candidate["variant"], experiment, defaults, common, protocol)
        if candidate["mask_overload"] != config.mask_overload:
            raise RuntimeError("Evaluator mask does not match the checkpoint variant")
        group_path = groups / (f"{candidate['variant']}-seed-{candidate['seed']}-"
                               f"point-{candidate['point']:05d}.json")
        model_load_seconds = 0.0
        checkpoint_hash_seconds = 0.0
        if group_path.exists():
            cached = json.loads(group_path.read_bytes())
            if cached.get("protocol_sha256") != protocol["protocol_sha256"]:
                raise ValueError(f"Evaluation group has a different protocol hash: {group_path}")
            rows = validate_group_identity(cached, candidate, protocol["validation"]["graph_ids"])
            summary = cached["summary"]
            model_load_seconds = float(summary.get("model_initialization_load_seconds", 0.0))
            checkpoint_hash_seconds = float(summary.get("checkpoint_hash_seconds", 0.0))
        else:
            checkpoint = ROOT / candidate["checkpoint"]
            model, spec, metadata, load_seconds, hash_seconds = load_worker_model(
                checkpoint, candidate["checkpoint_sha256"], candidate["model_spec"], torch.device("cpu"),
                candidate["parameter_sha256"])
            if metadata["training_seed"] != candidate["seed"] or metadata["aligned_run"] != candidate["run_id"]:
                raise RuntimeError(f"Loaded model is not the intended candidate: {candidate['checkpoint']}")
            rows = evaluate_candidate(candidate, protocol, records, graph_cache, model, spec, config, reward)
            model_load_seconds = load_seconds
            checkpoint_hash_seconds = hash_seconds
            summary = summarize_checkpoint(rows, candidate, protocol["validation"]["graph_ids"])
            summary.update(model_initialization_load_seconds=model_load_seconds,
                           checkpoint_hash_seconds=checkpoint_hash_seconds, evaluation_device="cpu",
                           evaluation_seed=protocol["validation"]["evaluation_seed"])
            atomic(group_path, json_bytes({"protocol_sha256": protocol["protocol_sha256"],
                                           "checkpoint_sha256": candidate["checkpoint_sha256"],
                                           "variant": candidate["variant"], "seed": candidate["seed"],
                                           "point": candidate["point"], "summary": summary, "rows": rows}))
        # Recompute the summary even for cached outcomes; the graph rows are the authority.
        summary = summarize_checkpoint(rows, candidate, protocol["validation"]["graph_ids"])
        summary.update(evaluation_group=group_path.relative_to(ROOT).as_posix(),
                       model_initialization_load_seconds=model_load_seconds,
                       checkpoint_hash_seconds=checkpoint_hash_seconds,
                       evaluation_device="cpu")
        all_rows.extend(rows)
        registry.append(summary)
        state = {"protocol_sha256": protocol["protocol_sha256"], "candidate_groups_completed": index,
                 "candidate_group_total": len(candidates),
                 "last_group": group_path.relative_to(ROOT).as_posix(),
                 "last_checkpoint_sha256": candidate["checkpoint_sha256"],
                 "evaluation_elapsed_seconds": time.perf_counter() - started,
                 "pending_groups": len(candidates) - index}
        atomic(RESULTS / "validation-evaluation-state.json", json_bytes(state))
        print(json.dumps({"completed_group": index, "total_groups": len(candidates),
                          "variant": candidate["variant"], "seed": candidate["seed"],
                          "point": candidate["point"], "attempted": summary["attempted"],
                          "feasible": summary["completed_feasible"],
                          "infeasible": summary["completed_infeasible"],
                          "complete": summary["evaluation_complete"],
                          "mean_common_objective": summary["mean_common_objective"]}), flush=True)

    # Both selection rules operate only on complete 180-graph cohorts.
    selected_common, selected_variant = [], []
    for variant in options["variants"]:
        for seed in options["training_seeds"]:
            group = [row for row in registry if row["variant"] == variant and row["seed"] == seed]
            if group:
                selected_common.append({**select_phase5d_checkpoint(group, objective_field="mean_common_objective"),
                                        "selection_rule": "common_objective"})
                if variant.startswith("sensitivity_"):
                    selected_variant.append({**select_phase5d_checkpoint(
                        group, objective_field="mean_training_objective"),
                        "selection_rule": "variant_specific_objective"})
    registry_payload = {"schema_version": 1, "protocol_sha256": protocol["protocol_sha256"],
                        "candidates": registry, "selected_primary": selected_common,
                        "selected_sensitivity_secondary": selected_variant}
    atomic(RESULTS / "checkpoint-registry.json", json_bytes(registry_payload))
    write_csv(RESULTS / "validation-results.csv", all_rows)
    write_csv(RESULTS / "checkpoint-evaluation-summary.csv", registry)
    print(json.dumps({"event": "evaluation_finished", "candidate_groups": len(registry),
                      "validation_rows": len(all_rows), "selected_primary": len(selected_common),
                      "selected_sensitivity_secondary": len(selected_variant),
                      "elapsed_seconds": time.perf_counter() - started,
                      "reserved_evaluation_splits_used": []}, indent=2))


if __name__ == "__main__":
    main()
