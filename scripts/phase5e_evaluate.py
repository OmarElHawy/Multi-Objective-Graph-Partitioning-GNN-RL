"""Run the frozen Phase 5E learned and classical evaluations; never trains models."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import torch

from _dataset_cli import ROOT
from graph_partitioning.agents.phase5b import parameter_sha256, source_inventory
from graph_partitioning.baselines import CLASSICAL_METHODS, METHODS
from graph_partitioning.baselines.common import PartitionConfig
from graph_partitioning.data.preprocess import read_manifest
from graph_partitioning.data.serialization import json_bytes, json_hash
from graph_partitioning.evaluation.learned import learned_method
from graph_partitioning.evaluation.metrics import PartitionGraph
from graph_partitioning.evaluation.objective import ObjectiveWeights
from graph_partitioning.evaluation.phase5e import (
    COMPLETED_STATUSES, canonical_json_bytes, gap_fields, outcome_status,
    resolve_partition_config, score_assignment, summarize_outcomes, validate_evaluation_group,
    verify_protocol,
)
from graph_partitioning.evaluation.runner import MethodJob, TimedWorker, prepare_instance
from graph_partitioning.models.checkpoint import read_checkpoint


RESULTS = ROOT / "results/phase5e"
PROTOCOL_PATH = RESULTS / "protocol.json"
REGISTRY_PATH = RESULTS / "frozen-checkpoint-registry.json"
ORDER_PATH = RESULTS / "node-order-manifest.json"
STATE_PATH = RESULTS / "handoff-state.json"
HANDOFF_PATH = ROOT / "PHASE5E_HANDOFF.md"
COMMON_WEIGHTS = ObjectiveWeights(0.5, 0.5, 10.0)
CLASSICAL_SEEDS = {"random_feasible": [60000, 60001, 60002], "greedy": [60000],
                   "kernighan_lin": [60000, 60001, 60002], "metis": [60000]}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic(path: Path, body: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(body)
    temp.replace(path)


def atomic_json(path: Path, value: Any) -> bytes:
    body = json_bytes(value)
    atomic(path, body)
    return body


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        atomic(path, b"")
        return
    fields = sorted(set().union(*(row.keys() for row in rows)))
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, sort_keys=True, ensure_ascii=False)
                             if isinstance(value, (dict, list, tuple)) else value
                             for key, value in row.items()})
    temp.replace(path)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def verify_frozen_inputs() -> tuple[dict, dict, dict, dict[str, dict]]:
    protocol = _read_json(PROTOCOL_PATH)
    verify_protocol(protocol)
    registry = _read_json(REGISTRY_PATH)
    order_manifest = _read_json(ORDER_PATH)
    if sha256_file(ROOT / protocol["configuration"]["path"]) != protocol["configuration"]["sha256"]:
        raise ValueError("Phase 5E configuration changed after protocol freeze")
    if sha256_file(REGISTRY_PATH) != protocol["checkpoints"]["registry_sha256"]:
        raise ValueError("Frozen checkpoint registry changed after protocol freeze")
    if sha256_file(ORDER_PATH) != protocol["node_order_robustness"]["order_manifest_sha256"]:
        raise ValueError("Frozen node-order manifest changed after protocol freeze")
    if source_inventory(ROOT) != protocol["runtime_environment"]["source_inventory"]:
        raise ValueError("Phase 5E source inventory changed after final protocol freeze")
    bundle = ROOT / protocol["dataset"]["bundle"]
    if sha256_file(bundle / "graphs.jsonl") != protocol["dataset"]["manifest_sha256"]:
        raise ValueError("Phase 1 dataset manifest changed after protocol freeze")
    if registry["unique_evaluation_checkpoint_count"] != len(registry["candidates"]):
        raise ValueError("Checkpoint registry count does not match its candidate list")
    if len(order_manifest["orders"]) != 225:
        raise ValueError("Frozen node-order manifest does not cover 225 test graphs")
    # Verify every selected file and parameter state before any model can see a held-out graph.
    for candidate in registry["candidates"]:
        path = ROOT / candidate["checkpoint"]
        checkpoint, digest = read_checkpoint(path, candidate["checkpoint_sha256"])
        if (digest != candidate["checkpoint_sha256"]
                or checkpoint.get("training_seed") != candidate["training_seed"]
                or checkpoint.get("model_spec") != candidate["model_spec"]
                or parameter_sha256(checkpoint["online"]) != candidate["parameter_sha256"]):
            raise ValueError(f"Frozen checkpoint identity changed: {candidate['checkpoint']}")
        if (checkpoint.get("phase5d_variant") is not None
                and (checkpoint.get("mask_overload") != candidate["mask_overload"]
                     or checkpoint.get("training_reward_weights") != candidate["training_reward_weights"])):
            raise ValueError(f"Variant metadata changed: {candidate['checkpoint']}")
    records_by_cohort = {}
    manifest = read_manifest(bundle)
    for cohort, descriptor in protocol["dataset"]["cohorts"].items():
        expected_ids = descriptor["graph_ids"]
        by_id = {row["graph_id"]: row for row in manifest if row["split"] == descriptor["split"]}
        if set(expected_ids) - set(by_id):
            raise ValueError(f"Missing frozen cohort graph IDs in Phase 1 manifest: {cohort}")
        records = [by_id[graph_id] for graph_id in expected_ids]
        if len(records) != descriptor["graph_count"]:
            raise ValueError(f"Cohort size changed: {cohort}")
        for record, frozen in zip(records, descriptor["records"], strict=True):
            if (record["topology_sha256"] != frozen["topology_sha256"]
                    or record["path"] is None
                    or sha256_file(bundle / record["path"]) != frozen["graph_file_sha256"]):
                raise ValueError(f"Frozen graph identity changed: {record['graph_id']}")
        records_by_cohort[cohort] = records
    torch.set_num_threads(2)
    return protocol, registry, order_manifest, records_by_cohort


def candidate_selections(registry: dict) -> dict[str, list[dict]]:
    result: dict[str, list[dict]] = {}
    for row in registry["selections"]:
        if not row["is_alias"]:
            result.setdefault(row["evaluation_id"], []).append(row)
    return result


def _candidate_row(candidate: dict, selection_rows: list[dict]) -> dict:
    labels = sorted({row["method_label"] for row in selection_rows})
    keys = sorted({row["method_key"] for row in selection_rows})
    return {"evaluation_id": candidate["evaluation_id"], "candidate_id": candidate["evaluation_id"],
            "method": candidate["method"], "method_keys": keys, "method_labels": labels,
            "phase": candidate["phase"], "variant": candidate["variant"],
            "training_seed": candidate["training_seed"], "checkpoint_point": candidate["checkpoint_point"],
            "selection_ids": [row["selection_id"] for row in selection_rows],
            "checkpoint": candidate["checkpoint"], "checkpoint_sha256": candidate["checkpoint_sha256"],
            "parameter_sha256": candidate["parameter_sha256"],
            "training_reward_weights": candidate["training_reward_weights"],
            "mask_overload": candidate["mask_overload"], "enforce_nonempty": True,
            "validation_mean_common_objective": candidate["validation_mean_common_objective"],
            "validation_feasibility_rate": candidate["validation_feasibility_rate"]}


def _graph_identity(record: dict) -> dict:
    return {"graph_id": record["graph_id"], "split": record["split"],
            "family": record["family"], "nodes": record["nodes"], "edges": record["edges"],
            "graph_seed": record["seed"], "topology_sha256": record["topology_sha256"]}


def _evaluate_one(worker: TimedWorker, *, name: str, method, graph: PartitionGraph,
                  record: dict, config: PartitionConfig, seed: int, settings: dict,
                  cap: float, cohort: str, candidate: dict | None = None,
                  inference_id: str, node_order_mode: str = "descending_degree_then_node_id") -> dict:
    started = time.perf_counter()
    job = MethodJob(name, method, graph, config, seed, settings)
    result = worker.run(job, cap)
    method_wall = time.perf_counter() - started
    status = outcome_status(result.status, result.feasible)
    weights = ObjectiveWeights(**(candidate["training_reward_weights"] if candidate else {
        "lambda_cut": 0.5, "lambda_balance": 0.5, "lambda_violation": 10.0}))
    row = {**_graph_identity(record), "cohort": cohort, "evaluation_id": inference_id,
           "method": name, "status": status, "error": result.error,
           "assignment": list(result.assignment) if result.assignment is not None else None,
           "common_evaluation_lambda_cut": config.weights.lambda_cut,
           "common_evaluation_lambda_balance": config.weights.lambda_balance,
           "common_evaluation_lambda_violation": config.weights.lambda_violation,
           "training_lambda_cut": weights.lambda_cut,
           "training_lambda_balance": weights.lambda_balance,
           "training_lambda_violation": weights.lambda_violation,
           "mask_overload": config.mask_overload, "enforce_nonempty": True,
           "evaluation_seed": seed, "evaluation_device": "cpu",
           "inference_seconds": result.inference_seconds,
           "method_wall_seconds_including_worker_and_independent_metric_check": method_wall,
           "fallback_count": result.fallback_count,
           "node_order_mode": node_order_mode,
           "node_order": result.metadata.get("node_order"),
           "model_load_seconds": result.metadata.get("model_load_seconds"),
           "checkpoint_hash_seconds": result.metadata.get("checkpoint_hash_seconds"),
           "checkpoint": result.checkpoint_path or settings.get("checkpoint_path"),
           "checkpoint_sha256": settings.get("checkpoint_sha256"),
           "parameter_sha256": settings.get("parameter_sha256"),
           "training_seed": result.train_seed, "training_seconds": result.training_seconds,
           "method_metadata": result.metadata}
    if candidate:
        row.update({"candidate_id": candidate["evaluation_id"], "phase": candidate["phase"],
                    "variant": candidate["variant"], "method_spec": candidate["model_spec"],
                    "training_seed": candidate["training_seed"],
                    "checkpoint_point": candidate["checkpoint_point"],
                    "selection_ids": candidate.get("selection_ids", []),
                    "validation_mean_common_objective": candidate["validation_mean_common_objective"],
                    "validation_feasibility_rate": candidate["validation_feasibility_rate"]})
    if result.assignment is not None:
        metrics = score_assignment(graph, result.assignment, tolerance=config.tolerance,
                                   training_weights=weights, evaluation_weights=COMMON_WEIGHTS)
        if not metrics["feasible"] and status != "completed_infeasible":
            raise ValueError("Independent metrics found an infeasible assignment with a feasible status")
        if metrics["feasible"] and status != "completed_feasible":
            raise ValueError("Independent metrics found a feasible assignment with an infeasible status")
        row.update(metrics)
    return row


def _group_path(cohort: str, evaluation_id: str) -> Path:
    safe = evaluation_id.replace("/", "_").replace("\\", "_").replace(":", "_")
    return RESULTS / "evaluation-groups" / cohort / f"{safe}.json"


def _load_group(path: Path, *, protocol: dict, evaluation_id: str,
                checkpoint_sha256: str | None, graph_ids: list[str]) -> tuple[dict, dict]:
    payload_bytes = path.read_bytes()
    digest_path = path.with_suffix(path.suffix + ".sha256")
    if not digest_path.is_file() or digest_path.read_text(encoding="ascii").strip() != hashlib.sha256(payload_bytes).hexdigest():
        raise ValueError(f"Cached group content hash missing or invalid: {path}")
    group = json.loads(payload_bytes)
    rows = validate_evaluation_group(group, protocol_sha256=protocol["protocol_sha256"],
                                     evaluation_id=evaluation_id,
                                     checkpoint_sha256=checkpoint_sha256,
                                     expected_graph_ids=graph_ids)
    return group, {"path": path.relative_to(ROOT).as_posix(),
                   "sha256": hashlib.sha256(payload_bytes).hexdigest(),
                   "rows": rows}


def _save_group(path: Path, group: dict) -> dict:
    payload = json_bytes(group)
    atomic(path, payload)
    digest = hashlib.sha256(payload).hexdigest()
    atomic(path.with_suffix(path.suffix + ".sha256"), (digest + "\n").encode("ascii"))
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": digest,
            "rows": group["rows"], "summary": group["summary"]}


def _load_state(protocol: dict) -> dict:
    if STATE_PATH.exists():
        state = _read_json(STATE_PATH)
        if state.get("protocol_sha256") != protocol["protocol_sha256"]:
            raise ValueError("Handoff state belongs to a different frozen protocol")
        state.setdefault("started_epoch", time.time())
        return state
    return {"phase": "phase5e", "protocol_sha256": protocol["protocol_sha256"],
            "status": "evaluation_in_progress", "completed_groups": {}, "cohort_status": {},
            "attempted_outcomes": 0, "started_epoch": time.time(), "runtime_seconds": 0.0,
            "heldout_inference_started": False, "failures": [], "known_blockers": []}


def _update_handoff(state: dict, pending: list[str], current: str) -> None:
    state["current_task"] = current
    state["pending_cohorts"] = pending
    state["runtime_seconds"] = max(0.0, time.time() - state.get("started_epoch", time.time()))
    atomic_json(STATE_PATH, state)
    completed = sorted(state.get("completed_groups", {}))
    latest = completed[-8:]
    content = f"""# Phase 5E Handoff

## Frozen protocol

- Protocol SHA-256: `{state['protocol_sha256']}`
- Status: `{state.get('status')}`
- Evaluation has used only the frozen checkpoints and cohorts; training is not part of Phase 5E.
- Runtime consumed: {state['runtime_seconds']:.1f} seconds.

## Completed work

- Preflight: synthetic reporting smoke and locked full regression passed before protocol freeze; exact counts are recorded in `protocol.json`.
- Historical integrity and selected-checkpoint provenance verified before inference.
- Completed candidate groups: {len(completed)}.
- Outcomes attempted: {state.get('attempted_outcomes', 0)}.
- Latest completed groups: {', '.join(latest) if latest else 'none'}.

## Current task and next action

- Current: `{current}`
- Pending cohorts: {', '.join(pending) if pending else 'none'}
- Next command: `python scripts/phase5e_evaluate.py --cohort {pending[0] if pending else 'all'}`

## Artifact paths

- Graph-level results: `results/phase5e/*-results.csv`
- Candidate groups: `results/phase5e/evaluation-groups/`
- Protocol and node-order manifest: `results/phase5e/protocol.json`, `results/phase5e/node-order-manifest.json`
- Smoke evidence: `results/phase5e/smoke/`

## Failures and blockers

- METIS backend: unavailable in the locked environment (`ModuleNotFoundError: No module named 'pymetis'`); expected unavailable outcomes are retained.
- Other unresolved failures: {json.dumps(state.get('failures', []), ensure_ascii=False)}
"""
    temp = HANDOFF_PATH.with_name(HANDOFF_PATH.name + ".tmp")
    temp.write_text(content, encoding="utf-8", newline="\n")
    temp.replace(HANDOFF_PATH)


def _candidate_group(worker: TimedWorker, *, cohort: str, candidate: dict,
                     selection_rows: list[dict], records: list[dict], graph_cache: dict[str, PartitionGraph],
                     protocol: dict, state: dict, node_order_override: dict[str, list[int]] | None = None,
                     group_suffix: str = "") -> dict:
    evaluation_id = candidate["evaluation_id"] + group_suffix
    group_path = _group_path(cohort, evaluation_id)
    expected_ids = [row["graph_id"] for row in records]
    if group_path.exists():
        group, info = _load_group(group_path, protocol=protocol, evaluation_id=evaluation_id,
                                  checkpoint_sha256=candidate["checkpoint_sha256"], graph_ids=expected_ids)
    else:
        rows = []
        timeout = protocol["evaluation"]["snap_timeout_seconds"] if cohort == "snap" else protocol["evaluation"]["synthetic_timeout_seconds"]
        for record in records:
            order = (tuple(node_order_override[record["graph_id"]]) if node_order_override is not None
                     else protocol["partitioning"]["default_node_order"])
            config, training_weights = resolve_partition_config(
                weights=candidate["training_reward_weights"],
                tolerance=candidate["capacity_tolerance"],
                mask_overload=candidate["mask_overload"], node_order=order)
            settings = {"checkpoint_path": str((ROOT / candidate["checkpoint"]).resolve()),
                        "checkpoint_sha256": candidate["checkpoint_sha256"],
                        "parameter_sha256": candidate["parameter_sha256"],
                        "model_spec": candidate["model_spec"], "device": "cpu", "cpu_threads": 2}
            try:
                row = _evaluate_one(worker, name="learned", method=learned_method,
                                    graph=graph_cache[record["graph_id"]], record=record,
                                    config=config, seed=protocol["evaluation"]["evaluation_seed"],
                                    settings=settings, cap=timeout, cohort=cohort, candidate=candidate,
                                    inference_id=evaluation_id,
                                    node_order_mode="stored_shuffled" if node_order_override is not None else "descending_degree_then_node_id")
            except Exception as error:
                row = {**_graph_identity(record), "cohort": cohort, "evaluation_id": evaluation_id,
                       "method": "learned", "status": "execution_error",
                       "error": f"{type(error).__name__}: {error}",
                       "checkpoint": candidate["checkpoint"],
                       "checkpoint_sha256": candidate["checkpoint_sha256"],
                       "parameter_sha256": candidate["parameter_sha256"],
                       "phase": candidate["phase"], "variant": candidate["variant"],
                       "training_seed": candidate["training_seed"], "evaluation_device": "cpu",
                       "mask_overload": candidate["mask_overload"], "enforce_nonempty": True}
            rows.append(row)
        summary = summarize_outcomes(rows, expected_ids)
        group = {"schema_version": 1, "protocol_sha256": protocol["protocol_sha256"],
                 "evaluation_id": evaluation_id, "cohort": cohort,
                 "checkpoint_sha256": candidate["checkpoint_sha256"],
                 "candidate": _candidate_row(candidate, selection_rows),
                 "expected_graph_ids_sha256": json_hash(expected_ids),
                 "summary": summary, "rows": rows}
        info = _save_group(group_path, group)
    state["completed_groups"][f"{cohort}/{evaluation_id}"] = {
        "path": info["path"], "sha256": info["sha256"], "expected": len(expected_ids),
        "attempted": len(info["rows"]), "completed_feasible": sum(r.get("status") == "completed_feasible" for r in info["rows"]),
        "completed_infeasible": sum(r.get("status") == "completed_infeasible" for r in info["rows"]),
        "timeouts": sum(r.get("status") == "timeout" for r in info["rows"]),
        "execution_errors": sum(r.get("status") == "execution_error" for r in info["rows"]),
        "backend_unavailable": sum(r.get("status") == "backend_unavailable" for r in info["rows"]),
        "evaluation_complete": len(info["rows"]) == len(expected_ids)}
    state["attempted_outcomes"] = sum(row["attempted"] for row in state["completed_groups"].values())
    state["heldout_inference_started"] = True
    return group


def _baseline_identity(method: str, seed: int, cohort: str) -> str:
    return f"{method}-seed-{seed}-{cohort}"


def _baseline_group(worker: TimedWorker, *, cohort: str, method_name: str, seed: int,
                    records: list[dict], graph_cache: dict[str, PartitionGraph],
                    protocol: dict, state: dict, node_order_override: dict[str, list[int]] | None = None) -> dict:
    evaluation_id = _baseline_identity(method_name, seed, cohort)
    if node_order_override is not None:
        evaluation_id += "-shuffled"
    storage_cohort = cohort if node_order_override is None else "order-shuffled"
    group_path = _group_path(storage_cohort, evaluation_id)
    expected_ids = [row["graph_id"] for row in records]
    if group_path.exists():
        group, info = _load_group(group_path, protocol=protocol, evaluation_id=evaluation_id,
                                  checkpoint_sha256=None, graph_ids=expected_ids)
    else:
        rows = []
        timeout = protocol["evaluation"]["snap_timeout_seconds"] if cohort == "snap" else protocol["evaluation"]["synthetic_timeout_seconds"]
        method = CLASSICAL_METHODS[method_name]
        settings = {"coefficient": 0.05} if method_name == "greedy" else (
            {"restarts": 3, "max_iter": 10} if method_name == "kernighan_lin" else (
                {"ncuts": 1, "niter": 10} if method_name == "metis" else {}))
        if method_name == "random_feasible":
            settings = {}
        for record in records:
            order = (tuple(node_order_override[record["graph_id"]]) if node_order_override is not None
                     else protocol["partitioning"]["default_node_order"])
            config = PartitionConfig(partitions=2, tolerance=0.05, weights=COMMON_WEIGHTS,
                                     node_order=order, mask_overload=True)
            try:
                row = _evaluate_one(worker, name=method_name, method=method,
                                    graph=graph_cache[record["graph_id"]], record=record,
                                    config=config, seed=seed, settings=settings, cap=timeout,
                                    cohort=storage_cohort, inference_id=evaluation_id,
                                    node_order_mode="stored_shuffled" if node_order_override is not None else "descending_degree_then_node_id")
            except Exception as error:
                row = {**_graph_identity(record), "cohort": storage_cohort, "evaluation_id": evaluation_id,
                       "method": method_name, "status": "execution_error",
                       "error": f"{type(error).__name__}: {error}", "evaluation_seed": seed,
                       "evaluation_device": "cpu", "mask_overload": True, "enforce_nonempty": True}
            rows.append(row)
        group = {"schema_version": 1, "protocol_sha256": protocol["protocol_sha256"],
                 "evaluation_id": evaluation_id, "cohort": storage_cohort, "checkpoint_sha256": None,
                 "method": method_name, "evaluation_seed": seed,
                 "expected_graph_ids_sha256": json_hash(expected_ids),
                 "summary": summarize_outcomes(rows, expected_ids), "rows": rows}
        info = _save_group(group_path, group)
    state["completed_groups"][f"{storage_cohort}/{evaluation_id}"] = {
        "path": info["path"], "sha256": info["sha256"], "expected": len(expected_ids),
        "attempted": len(info["rows"]), "completed_feasible": sum(r.get("status") == "completed_feasible" for r in info["rows"]),
        "completed_infeasible": sum(r.get("status") == "completed_infeasible" for r in info["rows"]),
        "timeouts": sum(r.get("status") == "timeout" for r in info["rows"]),
        "execution_errors": sum(r.get("status") == "execution_error" for r in info["rows"]),
        "backend_unavailable": sum(r.get("status") == "backend_unavailable" for r in info["rows"]),
        "evaluation_complete": len(info["rows"]) == len(expected_ids)}
    state["attempted_outcomes"] = sum(row["attempted"] for row in state["completed_groups"].values())
    state["heldout_inference_started"] = True
    return group


def _apply_exact_gaps(groups_root: Path, protocol: dict, registry: dict,
                      candidates: list[dict], records: list[dict]) -> list[dict]:
    exact_path = _group_path("exact", "exact-exact")
    if not exact_path.exists():
        return []
    exact_group, _ = _load_group(exact_path, protocol=protocol, evaluation_id="exact-exact",
                                 checkpoint_sha256=None, graph_ids=[r["graph_id"] for r in records])
    optimum_by_id = {}
    for row in exact_group["rows"]:
        if row["status"] == "completed_feasible" and row.get("common_objective") is not None:
            optimum_by_id[row["graph_id"]] = {"J_opt": row["common_objective"], "exact_status": "optimal"}
        else:
            optimum_by_id[row["graph_id"]] = {"J_opt": None,
                                               "exact_status": "solver_infeasible" if row["status"] == "solver_infeasible" else row["status"]}
    exact_rows = []
    evaluation_group_paths = list((groups_root / "exact").glob("*.json"))
    for group_path in evaluation_group_paths:
        if group_path.name == "exact-exact.json":
            continue
        payload = _read_json(group_path)
        if payload.get("protocol_sha256") != protocol["protocol_sha256"]:
            raise ValueError(f"Exact evaluation group belongs to another protocol: {group_path}")
        changed = False
        for row in payload["rows"]:
            expected = optimum_by_id[row["graph_id"]]
            row.update(expected)
            metrics = gap_fields(row.get("common_objective"), expected["J_opt"],
                                 method_feasible=row.get("status") == "completed_feasible",
                                 exact_status=expected["exact_status"], equality_tolerance=1e-9)
            row.update(metrics)
            if metrics.get("negative_gap_investigation_required"):
                raise RuntimeError(f"Material negative exact gap requires investigation: {row['graph_id']} {row.get('method')}")
            changed = True
            exact_rows.append(row)
        if changed:
            # Refresh group and digest sidecar atomically after adding certified exact comparisons.
            payload_bytes = json_bytes(payload)
            atomic(group_path, payload_bytes)
            atomic(group_path.with_suffix(group_path.suffix + ".sha256"),
                   (hashlib.sha256(payload_bytes).hexdigest() + "\n").encode("ascii"))
    return exact_rows


def _write_cohort_outputs(cohort: str, rows: list[dict]) -> None:
    filename = {"test": "test-results.csv", "exact": "exact-results.csv",
                "size_generalization": "size-generalization-results.csv", "snap": "snap-results.csv"}[cohort]
    write_csv(RESULTS / filename, rows)


def _update_matrix(protocol: dict, registry: dict, state: dict) -> None:
    matrix = []
    for candidate in registry["candidates"]:
        for cohort in ("test", "exact", "size_generalization", "snap"):
            key = f"{cohort}/{candidate['evaluation_id']}"
            record = state["completed_groups"].get(key)
            matrix.append({"evaluation_id": candidate["evaluation_id"], "method": candidate["method"],
                           "variant": candidate["variant"], "training_seed": candidate["training_seed"],
                           "cohort": cohort, "expected_graphs": protocol["dataset"]["cohorts"][cohort]["graph_count"],
                           "status": "complete" if record and record["evaluation_complete"] else "pending",
                           "attempted": record["attempted"] if record else 0,
                           "feasible": record["completed_feasible"] if record else 0,
                           "infeasible": record["completed_infeasible"] if record else 0,
                           "timeouts": record["timeouts"] if record else 0,
                           "errors": record["execution_errors"] if record else 0,
                           "unavailable": record["backend_unavailable"] if record else 0,
                           "checkpoint_sha256": candidate["checkpoint_sha256"],
                           "selection_ids": candidate["selection_ids"]})
    for cohort in ("test", "exact", "size_generalization", "snap"):
        for method_name, seeds in CLASSICAL_SEEDS.items():
            for seed in seeds:
                evaluation_id = _baseline_identity(method_name, seed, cohort)
                record = state["completed_groups"].get(f"{cohort}/{evaluation_id}")
                matrix.append({"evaluation_id": evaluation_id, "method": method_name, "variant": "classical",
                               "training_seed": None, "evaluation_seed": seed, "cohort": cohort,
                               "expected_graphs": protocol["dataset"]["cohorts"][cohort]["graph_count"],
                               "status": "complete" if record and record["evaluation_complete"] else "pending",
                               "attempted": record["attempted"] if record else 0,
                               "feasible": record["completed_feasible"] if record else 0,
                               "infeasible": record["completed_infeasible"] if record else 0,
                               "timeouts": record["timeouts"] if record else 0,
                               "errors": record["execution_errors"] if record else 0,
                               "unavailable": record["backend_unavailable"] if record else 0,
                               "checkpoint_sha256": None, "selection_ids": []})
    exact_state = state["completed_groups"].get("exact/exact-exact")
    matrix.append({"evaluation_id": "exact-exact", "method": "exact", "variant": "exact_solver",
                   "training_seed": None, "evaluation_seed": 60000, "cohort": "exact",
                   "expected_graphs": 90, "status": "complete" if exact_state and exact_state["evaluation_complete"] else "pending",
                   "attempted": exact_state["attempted"] if exact_state else 0,
                   "feasible": exact_state["completed_feasible"] if exact_state else 0,
                   "infeasible": exact_state["completed_infeasible"] if exact_state else 0,
                   "timeouts": exact_state["timeouts"] if exact_state else 0,
                   "errors": exact_state["execution_errors"] if exact_state else 0,
                   "unavailable": exact_state["backend_unavailable"] if exact_state else 0,
                   "checkpoint_sha256": None, "selection_ids": []})
    # Shuffled-order robustness is a separate repeated-measures cohort over the same test IDs.
    for candidate in registry["candidates"]:
        if candidate["phase"] != "phase5b" or candidate["method"] not in {"graphsage_dqn", "mlp_dqn", "imitation"}:
            continue
        evaluation_id = candidate["evaluation_id"] + "-shuffled"
        record = state["completed_groups"].get(f"order-shuffled/{evaluation_id}")
        matrix.append({"evaluation_id": evaluation_id, "method": candidate["method"],
                       "variant": "shuffled_node_order", "training_seed": candidate["training_seed"],
                       "cohort": "order-shuffled", "expected_graphs": 225,
                       "status": "complete" if record and record["evaluation_complete"] else "pending",
                       "attempted": record["attempted"] if record else 0,
                       "feasible": record["completed_feasible"] if record else 0,
                       "infeasible": record["completed_infeasible"] if record else 0,
                       "timeouts": record["timeouts"] if record else 0,
                       "errors": record["execution_errors"] if record else 0,
                       "unavailable": record["backend_unavailable"] if record else 0,
                       "checkpoint_sha256": candidate["checkpoint_sha256"],
                       "selection_ids": candidate["selection_ids"]})
    for method_name in ("greedy", "random_feasible"):
        for seed in CLASSICAL_SEEDS[method_name]:
            evaluation_id = _baseline_identity(method_name, seed, "order") + "-shuffled"
            record = state["completed_groups"].get(f"order-shuffled/{evaluation_id}")
            matrix.append({"evaluation_id": evaluation_id, "method": method_name,
                           "variant": "shuffled_node_order", "training_seed": None,
                           "evaluation_seed": seed, "cohort": "order-shuffled", "expected_graphs": 225,
                           "status": "complete" if record and record["evaluation_complete"] else "pending",
                           "attempted": record["attempted"] if record else 0,
                           "feasible": record["completed_feasible"] if record else 0,
                           "infeasible": record["completed_infeasible"] if record else 0,
                           "timeouts": record["timeouts"] if record else 0,
                           "errors": record["execution_errors"] if record else 0,
                           "unavailable": record["backend_unavailable"] if record else 0,
                           "checkpoint_sha256": None, "selection_ids": []})
    write_csv(RESULTS / "evaluation-matrix.csv", matrix)


def _read_all_groups(cohort: str) -> list[dict]:
    output = []
    directory = RESULTS / "evaluation-groups" / cohort
    if not directory.exists():
        return output
    for path in sorted(directory.glob("*.json")):
        if path.name == "exact-exact.json" and cohort == "exact":
            continue
        payload = _read_json(path)
        if "rows" in payload:
            output.extend(payload["rows"])
    return output


def _run_one_cohort(cohort: str, protocol: dict, registry: dict,
                    records_by_cohort: dict[str, list[dict]], orders: dict[str, list[int]],
                    state: dict, worker: TimedWorker) -> None:
    dataset_cohort = "test" if cohort == "order" else cohort
    records = records_by_cohort[dataset_cohort]
    graph_cache: dict[str, PartitionGraph] = {}
    prepare_started = time.perf_counter()
    bundle = ROOT / protocol["dataset"]["bundle"]
    for row in records:
        graph_cache[row["graph_id"]] = prepare_instance(bundle, row)
    preparation_seconds = time.perf_counter() - prepare_started
    state.setdefault("cohort_preparation_seconds", {})[cohort] = preparation_seconds
    selections = candidate_selections(registry)

    if cohort == "exact":
        method = METHODS["exact"]
        rows = []
        group_path = _group_path("exact", "exact-exact")
        if group_path.exists():
            group, _ = _load_group(group_path, protocol=protocol, evaluation_id="exact-exact",
                                   checkpoint_sha256=None,
                                   graph_ids=[row["graph_id"] for row in records])
        else:
            for record in records:
                cfg = PartitionConfig(weights=COMMON_WEIGHTS, mask_overload=True,
                                      node_order=protocol["partitioning"]["default_node_order"])
                rows.append(_evaluate_one(worker, name="exact", method=method,
                                          graph=graph_cache[record["graph_id"]], record=record,
                                          config=cfg, seed=60000, settings={},
                                          cap=protocol["evaluation"]["synthetic_timeout_seconds"],
                                          cohort=cohort, inference_id="exact-exact"))
            group = {"schema_version": 1, "protocol_sha256": protocol["protocol_sha256"],
                     "evaluation_id": "exact-exact", "cohort": "exact", "checkpoint_sha256": None,
                     "method": "exact", "evaluation_seed": 60000,
                     "expected_graph_ids_sha256": json_hash([r["graph_id"] for r in records]),
                     "summary": summarize_outcomes(rows, [r["graph_id"] for r in records]), "rows": rows}
            info = _save_group(group_path, group)
        state["completed_groups"]["exact/exact-exact"] = {
            "path": group_path.relative_to(ROOT).as_posix(), "sha256": sha256_file(group_path),
            "expected": len(records), "attempted": len(group["rows"]),
            "completed_feasible": sum(r.get("status") == "completed_feasible" for r in group["rows"]),
            "completed_infeasible": sum(r.get("status") == "completed_infeasible" for r in group["rows"]),
            "timeouts": sum(r.get("status") == "timeout" for r in group["rows"]),
            "execution_errors": sum(r.get("status") == "execution_error" for r in group["rows"]),
            "backend_unavailable": sum(r.get("status") == "backend_unavailable" for r in group["rows"]),
            "evaluation_complete": len(group["rows"]) == len(records)}
        state["attempted_outcomes"] = sum(row["attempted"] for row in state["completed_groups"].values())
        state["heldout_inference_started"] = True
        _update_handoff(state, [name for name in ["test", "exact", "size_generalization", "snap", "order"]
                                if name not in state.get("finished_cohorts", [])], "exact solver baseline")
        _update_matrix(protocol, registry, state)

    if cohort == "order":
        candidate_rows = [candidate for candidate in registry["candidates"]
                          if candidate["phase"] == "phase5b" and candidate["method"] in
                          {"graphsage_dqn", "mlp_dqn", "imitation"}]
        for candidate in candidate_rows:
            _candidate_group(worker, cohort="order-shuffled", candidate=candidate,
                             selection_rows=selections[candidate["evaluation_id"]], records=records,
                             graph_cache=graph_cache, protocol=protocol, state=state,
                             node_order_override=orders, group_suffix="-shuffled")
            _update_handoff(state, ["order-shuffled"], f"shuffled-order {candidate['evaluation_id']}")
            _update_matrix(protocol, registry, state)
            print(json.dumps({"event": "group_complete", "cohort": "order-shuffled",
                              "evaluation_id": candidate["evaluation_id"]}), flush=True)
        for method_name in ("greedy", "random_feasible"):
            for seed in CLASSICAL_SEEDS[method_name]:
                _baseline_group(worker, cohort="order", method_name=method_name, seed=seed,
                                records=records, graph_cache=graph_cache, protocol=protocol,
                                state=state, node_order_override=orders)
                _update_handoff(state, ["order-shuffled"], f"shuffled-order {method_name} seed {seed}")
                print(json.dumps({"event": "group_complete", "cohort": "order-shuffled",
                                  "method": method_name, "seed": seed}), flush=True)
        state.setdefault("finished_cohorts", []).append("order")
        _write_order_results(protocol, registry, records, state)
        _update_handoff(state, [], "Phase 5E evaluation matrix complete; analysis pending")
        return

    # For the exact cohort, the optimum is certified and persisted before candidate comparisons.
    if cohort != "exact":
        pass
    candidate_rows = registry["candidates"]
    for index, candidate in enumerate(candidate_rows, 1):
        _candidate_group(worker, cohort=cohort, candidate=candidate,
                         selection_rows=selections[candidate["evaluation_id"]], records=records,
                         graph_cache=graph_cache, protocol=protocol, state=state)
        state.setdefault("cohort_completed_groups", {}).setdefault(cohort, 0)
        state["cohort_completed_groups"][cohort] += 1
        _update_handoff(state, [name for name in ["test", "exact", "size_generalization", "snap", "order"]
                                if name not in state.get("finished_cohorts", [])],
                        f"{cohort}: learned checkpoint group {index}/{len(candidate_rows)}")
        _update_matrix(protocol, registry, state)
        print(json.dumps({"event": "group_complete", "cohort": cohort,
                          "candidate": index, "candidate_total": len(candidate_rows),
                          "evaluation_id": candidate["evaluation_id"],
                          "checkpoint_sha256": candidate["checkpoint_sha256"]}), flush=True)
    for method_name, seeds in CLASSICAL_SEEDS.items():
        for seed in seeds:
            _baseline_group(worker, cohort=cohort, method_name=method_name, seed=seed,
                            records=records, graph_cache=graph_cache, protocol=protocol, state=state)
            _update_handoff(state, [name for name in ["test", "exact", "size_generalization", "snap", "order"]
                                    if name not in state.get("finished_cohorts", [])],
                            f"{cohort}: classical baseline {method_name} seed {seed}")
            _update_matrix(protocol, registry, state)
            print(json.dumps({"event": "group_complete", "cohort": cohort,
                              "method": method_name, "seed": seed}), flush=True)
    if cohort == "exact":
        rows = _apply_exact_gaps(RESULTS / "evaluation-groups", protocol, registry,
                                 candidate_rows, records)
        exact_group, _ = _load_group(_group_path("exact", "exact-exact"), protocol=protocol,
                                     evaluation_id="exact-exact", checkpoint_sha256=None,
                                     graph_ids=[row["graph_id"] for row in records])
        for exact_row in exact_group["rows"]:
            if exact_row.get("status") == "completed_feasible":
                exact_row.update({"J_opt": exact_row["common_objective"], "exact_status": "optimal",
                                  "absolute_gap": 0.0, "relative_gap_percent": None
                                  if exact_row["common_objective"] == 0 else 0.0,
                                  "gap_type": "absolute" if exact_row["common_objective"] == 0 else "relative",
                                  "exact_optimum_match": True})
            else:
                exact_row.update({"J_opt": None, "exact_status": exact_row["status"],
                                  "absolute_gap": None, "relative_gap_percent": None,
                                  "gap_type": "unavailable", "exact_optimum_match": False})
        exact_info = _save_group(_group_path("exact", "exact-exact"), exact_group)
        state["completed_groups"]["exact/exact-exact"]["sha256"] = exact_info["sha256"]
        state["completed_groups"]["exact/exact-exact"]["path"] = exact_info["path"]
        rows.extend(exact_group["rows"])
    else:
        rows = _read_all_groups(cohort)
    _write_cohort_outputs(cohort, rows)
    state.setdefault("finished_cohorts", []).append(cohort)
    _update_handoff(state, [name for name in ["test", "exact", "size_generalization", "snap", "order"]
                            if name not in state.get("finished_cohorts", [])], f"{cohort} cohort completed")
    _update_matrix(protocol, registry, state)


def _write_order_results(protocol: dict, registry: dict, records: list[dict], state: dict) -> None:
    test_rows = _read_all_groups("test")
    default_order = [row for row in test_rows if
                     (row.get("candidate_id") and row.get("phase") == "phase5b"
                      and row.get("method_spec", {}).get("method") in {"graphsage_dqn", "mlp_dqn", "imitation"})
                     or row.get("method") in {"greedy", "random_feasible"}]
    shuffled_rows = _read_all_groups("order-shuffled")
    for row in default_order:
        row["order_cohort"] = "default"
        row["paired_group_id"] = f"{row.get('candidate_id') or row['method']}-seed-{row.get('training_seed') or row.get('evaluation_seed')}"
    for row in shuffled_rows:
        row["order_cohort"] = "shuffled"
        row["paired_group_id"] = f"{row.get('candidate_id') or row['method']}-seed-{row.get('training_seed') or row.get('evaluation_seed')}"
    write_csv(RESULTS / "order-robustness-results.csv", default_order + shuffled_rows)


def _run_ordered(cohort: str, protocol: dict, registry: dict, records_by_cohort: dict,
                 order_manifest: dict, state: dict, worker: TimedWorker) -> None:
    if cohort == "order":
        _run_one_cohort("order", protocol, registry, records_by_cohort,
                        order_manifest["orders"], state, worker)
    else:
        _run_one_cohort(cohort, protocol, registry, records_by_cohort,
                        order_manifest["orders"], state, worker)


def run(cohorts: list[str]) -> None:
    protocol, registry, order_manifest, records_by_cohort = verify_frozen_inputs()
    state = _load_state(protocol)
    requested = [name for name in ("test", "exact", "size_generalization", "snap", "order")
                 if "all" in cohorts or name in cohorts]
    pending = [name for name in requested if name not in state.get("finished_cohorts", [])]
    _update_handoff(state, pending, "starting frozen evaluation" if pending else "all requested cohorts are already complete")
    with TimedWorker() as worker:
        for cohort in requested:
            if cohort in state.get("finished_cohorts", []):
                continue
            _run_ordered(cohort, protocol, registry, records_by_cohort,
                         order_manifest, state, worker)
    _update_matrix(protocol, registry, state)
    state["status"] = "evaluation_complete" if not [name for name in ("test", "exact", "size_generalization", "snap", "order")
                                                          if name not in state.get("finished_cohorts", [])] else "evaluation_in_progress"
    state["completed_groups_count"] = len(state.get("completed_groups", {}))
    state["pending_cohorts"] = [name for name in ("test", "exact", "size_generalization", "snap", "order")
                                 if name not in state.get("finished_cohorts", [])]
    atomic_json(STATE_PATH, state)
    print(json.dumps({"event": "cohort_run_finished", "requested": requested,
                      "finished": state.get("finished_cohorts", []),
                      "pending": state["pending_cohorts"],
                      "groups": state["completed_groups_count"],
                      "attempted_outcomes": state["attempted_outcomes"],
                      "runtime_seconds": state["runtime_seconds"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=("test", "exact", "size_generalization", "snap", "order", "all"),
                        default="all")
    args = parser.parse_args()
    run([args.cohort])
