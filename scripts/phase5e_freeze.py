"""Freeze Phase 5E cohorts, validation-selected checkpoints, and provenance."""

from __future__ import annotations

import hashlib
import importlib
import json
import platform
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch_geometric

from _dataset_cli import ROOT
from graph_partitioning.agents.phase5b import parameter_sha256, select_checkpoint, source_inventory
from graph_partitioning.agents.phase5d import select_phase5d_checkpoint
from graph_partitioning.data.preprocess import load_config, read_manifest
from graph_partitioning.data.serialization import json_hash
from graph_partitioning.evaluation.metrics import PartitionGraph
from graph_partitioning.evaluation.phase5e import (
    canonical_json_bytes, deterministic_order_manifest, freeze_protocol, sha256_bytes,
    json_sha256, verify_protocol,
)
from graph_partitioning.evaluation.runner import prepare_instance
from graph_partitioning.models.checkpoint import read_checkpoint


RESULTS = ROOT / "results/phase5e"
CONFIG_PATH = ROOT / "configs/phase5e.yaml"
SEEDS = [11, 22, 33, 44, 55]
COMMON = {"lambda_cut": 0.5, "lambda_balance": 0.5, "lambda_violation": 10.0}
DEFAULT_ORDER = "descending_degree_then_node_id"


def _read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_name(path.name + ".tmp")
    scratch.write_bytes(canonical_json_bytes(value))
    scratch.replace(path)


def _verify_historical_protocol(path: Path, phase: str, expected_hash: str | None = None) -> dict:
    payload = _read(path)
    body = {key: value for key, value in payload.items() if key != "protocol_sha256"}
    actual = json_hash(body)
    if actual != payload.get("protocol_sha256") or (expected_hash and actual != expected_hash):
        raise ValueError(f"Historical {phase} protocol hash mismatch")
    if not str(payload.get("phase", "")).startswith(phase):
        raise ValueError(f"Historical protocol at {path} identifies as {payload.get('phase')!r}")
    return payload


def _verify_historical_archives(root: Path, p5d: dict) -> dict:
    refs = {item["path"]: item["sha256"] for item in p5d["historical_references"]["archives"]}
    archives = {}
    for phase, filename in (("phase5b", "PHASE5B_REPRODUCIBILITY_SNAPSHOT.zip"),
                            ("phase5c", "PHASE5C_CODE_REVIEW.zip")):
        path = root / filename
        digest = _digest(path)
        if digest != refs[filename]:
            raise ValueError(f"Preserved historical archive hash changed: {filename}")
        with zipfile.ZipFile(path) as archive:
            bad = archive.testzip()
            if bad is not None:
                raise ValueError(f"Historical source archive CRC failure: {filename}:{bad}")
        archives[phase] = {"path": filename, "sha256": digest, "size_bytes": path.stat().st_size,
                           "crc_verified": True}
    return archives


def _verify_p5d_postrun_attestation(root: Path, baseline_inventory: dict) -> dict:
    path = root / "results/phase5d/postrun-source-attestation.json"
    attestation = _read(path)
    frozen = baseline_inventory["pre_phase5e_source_inventory"]
    historical = attestation.get("current_source_inventory", {})
    if (historical.get("files") != {item["path"]: item["sha256"] for item in frozen["files"]}
            or historical.get("sha256") != frozen.get("sha256")
            or attestation.get("current_source_inventory_sha256") != frozen.get("sha256")
            or attestation.get("training_and_evaluation_completed_before_patch") is not True
            or attestation.get("training_or_inference_semantics_changed") is not False):
        raise ValueError("Historical Phase 5D postrun source attestation does not match the pre-Phase-5E inventory")
    return {"path": "results/phase5d/postrun-source-attestation.json", "sha256": _digest(path),
            "source_inventory_sha256": frozen["sha256"],
            "training_or_inference_semantics_changed": False,
            "strict_current_tree_verifier_status": "not_applicable_after_attested_postrun_source_changes"}


def _cohort_records(root: Path, config: dict) -> tuple[dict[str, list[dict]], str]:
    bundle = root / "data/processed/phase1"
    manifest_path = bundle / "graphs.jsonl"
    manifest_sha = _digest(manifest_path)
    all_rows = read_manifest(bundle)
    records: dict[str, list[dict]] = {}
    for label, split, expected in (("test", "test", 225), ("exact", "exact", 90),
                                   ("size_generalization", "size_generalization", 150),
                                   ("validation", "validation", 180), ("snap", "external", 1)):
        rows = [row for row in all_rows if row["split"] == split]
        if len(rows) != expected or len({row["graph_id"] for row in rows}) != expected:
            raise ValueError(f"Unexpected {label} cohort size or duplicate graph IDs")
        if label == "snap" and rows[0]["graph_id"] != config["cohorts"]["snap"]["graph_id"]:
            raise ValueError("External graph identity differs from the frozen Phase 1 cohort")
        cell_counts = Counter((row["family"], int(row["nodes"])) for row in rows)
        if label == "test" and (len(cell_counts) != 9 or set(cell_counts.values()) != {25}):
            raise ValueError("Test cohort does not have the frozen 3x3x25 stratification")
        if label == "exact" and (len(cell_counts) != 9 or set(cell_counts.values()) != {10}):
            raise ValueError("Exact cohort does not have the frozen 3x3x10 stratification")
        if label == "size_generalization" and (len(cell_counts) != 6 or set(cell_counts.values()) != {25}):
            raise ValueError("Size-generalization cohort does not have the frozen 3x2x25 stratification")
        details = []
        for row in rows:
            graph_path = bundle / row["path"]
            graph = prepare_instance(bundle, row)
            if len(graph.node_loads) != int(row["nodes"]) or len(graph.edges) != int(row["edges"]):
                raise ValueError(f"Manifest dimensions do not match graph content: {row['graph_id']}")
            details.append({"graph_id": row["graph_id"], "split": row["split"],
                            "family": row["family"], "nodes": int(row["nodes"]),
                            "edges": int(row["edges"]), "seed": row["seed"],
                            "connected_components": row.get("connected_components"),
                            "isolated_nodes": row.get("isolated_nodes"),
                            "topology_sha256": row["topology_sha256"],
                            "graph_file_sha256": _digest(graph_path),
                            "node_loads_unit": all(load == 1 for load in graph.node_loads),
                            "edge_weights_unit": all(weight == 1.0 for _, _, weight in graph.edges)})
        if label != "snap" and any(not row["node_loads_unit"] or not row["edge_weights_unit"] for row in details):
            raise ValueError(f"{label} cohort violates unit-load/unit-edge requirements")
        records[label] = details
    snap = _read(bundle / "snap.json")
    snap_record = records["snap"][0]
    processed = snap.get("processed", {})
    snap_stats = {"nodes": snap_record["nodes"], "undirected_edges": snap_record["edges"],
                  "connected_components": processed.get("connected_components"),
                  "isolated_nodes": processed.get("isolated_nodes"),
                  "raw_sha256": snap.get("archive_sha256")}
    if snap_stats != {"nodes": 1005, "undirected_edges": 16064, "connected_components": 20,
                      "isolated_nodes": 19, "raw_sha256": snap.get("archive_sha256")}:
        raise ValueError(f"SNAP preprocessing identity mismatch: {snap_stats}")
    return records, manifest_sha


def _candidate_run(protocol: dict, registry: dict, selected: dict, phase: str,
                   base_method: str | None = None, selection_rule: str | None = None) -> tuple[dict, dict]:
    if phase == "phase5b":
        key = (selected["method"], int(selected["seed"]))
        candidates = [row for row in registry["candidates"] if
                      (row["method"], int(row["seed"])) == key]
        chosen = select_checkpoint(candidates)
        selected_point = int(selected["selected_point"])
        phase_variant = "full"
        method = selected["method"]
    elif phase == "phase5c":
        key = (selected["variant"], int(selected["seed"]))
        candidates = [row for row in registry["candidates"] if
                      (row["variant"], int(row["seed"])) == key]
        chosen = select_checkpoint(candidates)
        selected_point = int(selected["selected_point"])
        phase_variant = selected["variant"]
        method = "graphsage_dqn"
    else:
        key = (selected["variant"], int(selected["seed"]))
        candidates = [row for row in registry["candidates"] if
                      (row["variant"], int(row["seed"])) == key]
        objective_field = "mean_training_objective" if selection_rule == "variant_specific_objective" else "mean_common_objective"
        chosen = select_phase5d_checkpoint(candidates, objective_field=objective_field)
        selected_point = int(selected["point"])
        phase_variant = selected["variant"]
        method = "graphsage_dqn"
    if (int(chosen["point"]) != selected_point
            or chosen.get("checkpoint_sha256") != selected.get("checkpoint_sha256")):
        raise ValueError(f"Frozen selection no longer matches validation candidate: {phase}/{key}")
    if int(chosen.get("expected_graphs", 180)) != 180 or int(chosen.get("attempted", chosen.get("successful", 180))) != 180:
        raise ValueError(f"Checkpoint selection did not use all 180 validation graphs: {phase}/{key}")
    return chosen, {"method": method, "variant": phase_variant, "point": selected_point,
                    "selection_rule": selection_rule or selected.get("selection_rule")}


def _validate_checkpoint(root: Path, phase: str, selected: dict, chosen: dict,
                         phase_protocol: dict, info: dict) -> dict:
    relative = selected["checkpoint"]
    path = root / relative
    payload, digest = read_checkpoint(path, selected["checkpoint_sha256"])
    if digest != chosen.get("checkpoint_sha256"):
        raise ValueError(f"Checkpoint digest differs between selected row and validation candidate: {relative}")
    seed = int(selected["seed"])
    spec = payload.get("model_spec")
    if payload.get("training_seed") != seed or not isinstance(spec, dict):
        raise ValueError(f"Checkpoint seed or model specification is missing: {relative}")
    if phase == "phase5b":
        expected_method = selected["method"]
        if spec.get("method") != expected_method or payload.get("protocol_sha256") != phase_protocol["protocol_sha256"]:
            raise ValueError(f"Phase 5B checkpoint metadata disagrees with its frozen registry: {relative}")
        weights = dict(phase_protocol["partitioning"]["common_objective"])
        mask = bool(phase_protocol["partitioning"]["mask_overload"])
        part = phase_protocol["partitioning"]
        config_sha = chosen["config_sha256"]
        expected_run_id = chosen["run_id"]
    elif phase == "phase5c":
        expected_method = "graphsage_dqn"
        if (spec.get("method") != expected_method or payload.get("protocol_sha256") != phase_protocol["protocol_sha256"]
                or payload.get("phase5c_variant") != selected["variant"]):
            raise ValueError(f"Phase 5C checkpoint metadata disagrees with its frozen registry: {relative}")
        source = _read(root / "results/phase5b/protocol.json")
        weights = dict(source["partitioning"]["common_objective"])
        mask = bool(source["partitioning"]["mask_overload"])
        part = source["partitioning"]
        config_sha = chosen["config_sha256"]
        expected_run_id = chosen["run_id"]
    else:
        expected_method = "graphsage_dqn"
        if (spec.get("method") != expected_method or payload.get("phase5d_variant") != selected["variant"]
                or payload.get("protocol_sha256") != phase_protocol["protocol_sha256"]):
            raise ValueError(f"Phase 5D checkpoint metadata disagrees with its frozen registry: {relative}")
        frozen = phase_protocol["variant_configurations"][selected["variant"]]
        weights = dict(frozen["training_reward_weights"])
        mask = bool(frozen["mask_overload"])
        part = {"partitions": 2, "tolerance": 0.05, "node_order": DEFAULT_ORDER,
                "enforce_nonempty": True}
        if (payload.get("training_reward_weights") != weights or payload.get("mask_overload") != mask
                or payload.get("common_evaluation_weights") != COMMON):
            raise ValueError(f"Phase 5D variant configuration differs from its checkpoint metadata: {relative}")
        config_sha = chosen["config_sha256"]
        expected_run_id = chosen["run_id"]
    if payload.get("run_id") != expected_run_id:
        raise ValueError(f"Checkpoint run identity does not match validation registry: {relative}")
    if payload.get("config_hash") != config_sha:
        raise ValueError(f"Checkpoint configuration hash does not match validation candidate: {relative}")
    run_root = root / chosen["run_directory"]
    snapshot = _read(run_root / "config.json")
    if json_hash(snapshot) != config_sha or snapshot.get("seed") != seed:
        raise ValueError(f"Original run configuration snapshot failed hash/seed verification: {relative}")
    if phase in {"phase5b", "phase5c"}:
        partition = snapshot.get("partition", {})
        snap_weights = partition.get("weights", snapshot.get("reward"))
        if (snap_weights != weights or partition.get("mask_overload") != mask
                or partition.get("partitions") != part["partitions"]
                or partition.get("tolerance") != part.get("capacity_tolerance", part.get("tolerance"))
                or not partition.get("enforce_nonempty", True)):
            raise ValueError(f"Original run configuration does not support the recorded evaluation config: {relative}")
    if phase == "phase5d":
        config_snapshot_partition = snapshot.get("partition", {})
        snapshot_common = config_snapshot_partition.get("weights")
        snapshot_training = snapshot.get("reward")
        if (config_snapshot_partition.get("mask_overload") != mask
                or snapshot_common != COMMON or snapshot_training != weights
                or not config_snapshot_partition.get("enforce_nonempty", True)):
            raise ValueError(f"Phase 5D run snapshot disagrees with selected variant: {relative}")
    parameter_hash = parameter_sha256(payload["online"])
    if selected.get("parameter_sha256") and selected["parameter_sha256"] != parameter_hash:
        raise ValueError(f"Checkpoint parameter hash differs from selected registry: {relative}")
    return {"phase": phase, "variant": info["variant"], "method": expected_method,
            "training_seed": seed, "checkpoint_point": info["point"], "selection_rule": info["selection_rule"],
            "checkpoint": relative, "checkpoint_sha256": digest, "parameter_sha256": parameter_hash,
            "configuration_sha256": config_sha, "run_id": expected_run_id,
            "model_spec": spec, "training_reward_weights": weights, "mask_overload": mask,
            "enforce_nonempty": True, "partitions": int(part["partitions"]),
            "capacity_tolerance": float(part.get("capacity_tolerance", part.get("tolerance", 0.05))),
            "validation_graphs": 180, "validation_complete": True,
            "validation_mean_common_objective": chosen.get("mean_common_objective"),
            "validation_feasibility_rate": chosen.get("feasibility_rate"),
            "training_updates": chosen.get("training_updates"),
            "environment_steps": chosen.get("environment_steps"),
            "source_protocol_sha256": phase_protocol["protocol_sha256"],
            "checkpoint_identity_verified": True}


def build_frozen_registry(root: Path, protocols: dict[str, dict]) -> dict:
    selections: list[dict] = []
    candidates_by_identity: dict[str, dict] = {}

    def register(phase: str, selected: dict, chosen: dict, info: dict) -> None:
        item = _validate_checkpoint(root, phase, selected, chosen, protocols[phase], info)
        identity = json_hash({"checkpoint_sha256": item["checkpoint_sha256"],
                              "model_spec": item["model_spec"], "training_seed": item["training_seed"],
                              "mask_overload": item["mask_overload"]})
        evaluation_id = f"eval-{identity[:20]}"
        item["evaluation_id"] = evaluation_id
        if evaluation_id in candidates_by_identity:
            old = candidates_by_identity[evaluation_id]
            if old["checkpoint_sha256"] != item["checkpoint_sha256"] or old["mask_overload"] != item["mask_overload"]:
                raise ValueError("Evaluation ID collision across distinct checkpoint identities")
            old.setdefault("selection_ids", []).append(info["selection_id"])
        else:
            item["selection_ids"] = [info["selection_id"]]
            candidates_by_identity[evaluation_id] = item
        selections.append({"selection_id": info["selection_id"], "method_key": info["method_key"],
                           "method_label": info["method_label"], "phase": phase,
                           "variant": info["variant"], "training_seed": int(selected["seed"]),
                           "selection_rule": info["selection_rule"], "checkpoint_point": info["point"],
                           "checkpoint": item["checkpoint"], "checkpoint_sha256": item["checkpoint_sha256"],
                           "parameter_sha256": item["parameter_sha256"], "evaluation_id": evaluation_id,
                           "is_alias": False})

    p5b_registry = _read(root / "results/phase5b/checkpoint-registry.json")
    for method in ("graphsage_dqn", "mlp_dqn", "imitation"):
        for selected in (row for row in p5b_registry["selected"] if row["method"] == method):
            chosen, basic = _candidate_run(protocols["phase5b"], p5b_registry, selected, "phase5b")
            label = {"graphsage_dqn": "GraphSAGE-DQN", "mlp_dqn": "MLP-DQN", "imitation": "GraphSAGE imitation"}[method]
            register("phase5b", selected, chosen,
                     {**basic, "selection_id": f"phase5b-{method}-seed-{selected['seed']}",
                      "method_key": method, "method_label": label})

    p5c_registry = _read(root / "results/phase5c/checkpoint-registry.json")
    for selected in p5c_registry["selected"]:
        chosen, basic = _candidate_run(protocols["phase5c"], p5c_registry, selected, "phase5c")
        method_key = selected["variant"]
        label = "Double DQN (exploratory)" if method_key == "graphsage_double_dqn" else "Label-swap augmentation (exploratory)"
        register("phase5c", selected, chosen,
                 {**basic, "selection_id": f"phase5c-{method_key}-seed-{selected['seed']}",
                  "method_key": method_key, "method_label": label})

    p5d_registry = _read(root / "results/phase5d/checkpoint-registry.json")
    for selection_rule, selected_rows in (("common_objective", p5d_registry["selected_primary"]),
                                          ("variant_specific_objective", p5d_registry["selected_sensitivity_secondary"])):
        for selected in selected_rows:
            chosen, basic = _candidate_run(protocols["phase5d"], p5d_registry, selected, "phase5d", selection_rule=selection_rule)
            variant = selected["variant"]
            if variant.startswith("sensitivity_"):
                preference = "primary" if selection_rule == "common_objective" else "preference_specific"
                method_key = f"{variant}_{preference}"
                label = f"Reward sensitivity {variant[-2:]} ({preference.replace('_', ' ')})"
            else:
                method_key = variant
                label = "No overload mask" if variant == "no_overload_mask" else "No balance reward"
            register("phase5d", selected, chosen,
                     {**basic, "selection_id": f"phase5d-{method_key}-seed-{selected['seed']}",
                      "method_key": method_key, "method_label": label})

    # These are prespecified aliases, not additional independent model evaluations.
    for selection in list(selections):
        if selection["method_key"] in {"mlp_dqn", "graphsage_dqn"} and selection["phase"] == "phase5b":
            alias_key = "no_graphsage" if selection["method_key"] == "mlp_dqn" else "sensitivity_05"
            alias_label = "No GraphSAGE (MLP-DQN reference)" if alias_key == "no_graphsage" else "Reward sensitivity 0.5/0.5 (primary GraphSAGE-DQN reference)"
            selections.append({"selection_id": f"alias-{alias_key}-seed-{selection['training_seed']}",
                               "method_key": alias_key, "method_label": alias_label,
                               "phase": "alias", "variant": alias_key,
                               "training_seed": selection["training_seed"],
                               "selection_rule": "reuses_validation_selected_reference",
                               "checkpoint_point": selection["checkpoint_point"],
                               "checkpoint": selection["checkpoint"],
                               "checkpoint_sha256": selection["checkpoint_sha256"],
                               "parameter_sha256": selection["parameter_sha256"],
                               "evaluation_id": selection["evaluation_id"], "is_alias": True,
                               "alias_of": selection["method_key"]})
    candidates = sorted(candidates_by_identity.values(), key=lambda row: (row["phase"], row["variant"],
                                                                           row["training_seed"], row["evaluation_id"]))
    if len([s for s in selections if s["phase"] == "phase5b" and not s["is_alias"]]) != 15:
        raise ValueError("Phase 5B must contribute three validation-selected methods across five seeds")
    if len([s for s in selections if s["phase"] == "phase5c" and not s["is_alias"]]) != 10:
        raise ValueError("Phase 5C must contribute two exploratory methods across five seeds")
    if len([s for s in selections if s["phase"] == "phase5d" and not s["is_alias"]]) != 30:
        raise ValueError("Phase 5D must contribute 20 primary and 10 sensitivity-secondary selections")
    if len(candidates) < 45 or len(candidates) > 55:
        raise ValueError(f"Unexpected number of unique checkpoint evaluations: {len(candidates)}")
    return {"schema_version": 1, "selection_provenance": "validation-only; no held-out metrics used",
            "source_registries": {phase: {"path": f"results/{phase}/checkpoint-registry.json",
                                           "sha256": _digest(root / f"results/{phase}/checkpoint-registry.json"),
                                           "source_protocol_sha256": protocols[phase]["protocol_sha256"]}
                                  for phase in ("phase5b", "phase5c", "phase5d")},
            "unique_evaluation_checkpoint_count": len(candidates), "selection_count": len(selections),
            "candidates": candidates, "selections": selections,
            "reference_aliases": {"no_graphsage": "mlp_dqn", "sensitivity_05": "graphsage_dqn"}}


def build_protocol(root: Path, config: dict, registry: dict, order_manifest: dict,
                   cohorts: dict[str, list[dict]], manifest_sha: str,
                   historical: dict, hardware: dict, preflight: dict) -> dict:
    cfg_sha = _digest(CONFIG_PATH)
    all_cohorts = {name: {"split": rows[0]["split"], "graph_count": len(rows),
                          "graph_ids": [row["graph_id"] for row in rows],
                          "records": rows, "cohort_sha256": json_hash(rows)}
                   for name, rows in cohorts.items()}
    candidate_count = registry["unique_evaluation_checkpoint_count"]
    baseline_replicates = 8
    expected = {"test_learned_graph_outcomes": candidate_count * 225,
                "test_classical_graph_outcomes": baseline_replicates * 225,
                "exact_learned_graph_outcomes": candidate_count * 90,
                "exact_classical_graph_outcomes": baseline_replicates * 90,
                "exact_solver_graph_outcomes": 90,
                "size_generalization_learned_graph_outcomes": candidate_count * 150,
                "size_generalization_classical_graph_outcomes": baseline_replicates * 150,
                "snap_learned_graph_outcomes": candidate_count,
                "snap_classical_graph_outcomes": baseline_replicates,
                "node_order_shuffled_learned_graph_outcomes": 15 * 225,
                "node_order_shuffled_classical_graph_outcomes": 4 * 225}
    source = source_inventory(root)
    try:
        pymetis = importlib.import_module("pymetis")
        metis_status = {"available": True, "version": str(getattr(pymetis, "__version__", "unknown")), "error": None}
    except Exception as error:
        metis_status = {"available": False, "version": None,
                        "error": f"{type(error).__name__}: {error}"}
    body = {"schema_version": 1, "phase": "phase5e",
            "scope": "evaluation_only_no_training_finetuning_or_heldout_checkpoint_selection",
            "configuration": {"path": "configs/phase5e.yaml", "sha256": cfg_sha,
                              "canonical_content": config},
            "frozen_at_local": "2026-12-04 Africa/Cairo",
            "dataset": {"bundle": "data/processed/phase1", "manifest_sha256": manifest_sha,
                        "manifest_path": "data/processed/phase1/graphs.jsonl", "cohorts": all_cohorts,
                        "reserved_cohorts": ["test", "exact", "size_generalization", "snap"]},
            "historical_integrity": historical,
            "checkpoints": {"registry_path": "results/phase5e/frozen-checkpoint-registry.json",
                            "registry_sha256": sha256_bytes(canonical_json_bytes(registry)),
                            "unique_evaluation_checkpoint_count": candidate_count,
                            "training_seeds": SEEDS, "selection_split": "validation",
                            "heldout_selection_permitted": False},
            "partitioning": {"partitions": 2, "unit_node_load": 1, "unit_edge_weight": 1,
                              "capacity_tolerance": 0.05, "enforce_nonempty": True,
                              "default_node_order": DEFAULT_ORDER,
                              "common_evaluation_weights": COMMON,
                              "variant_training_weights_and_masks": {
                                  row["evaluation_id"]: {"training_reward_weights": row["training_reward_weights"],
                                                         "mask_overload": row["mask_overload"],
                                                         "enforce_nonempty": True}
                                  for row in registry["candidates"]}},
            "evaluation": {"device": "cpu", "cpu_threads": 2,
                           "evaluation_seed": 60000, "synthetic_timeout_seconds": 60,
                           "snap_timeout_seconds": 600,
                           "exact_objective_equality_tolerance": 1e-9,
                           "failure_statuses": ["completed_feasible", "completed_infeasible", "timeout",
                                                "execution_error", "backend_unavailable", "solver_infeasible",
                                                "missing", "not_applicable"],
                           "completed_infeasible_included_in_primary_objective_aggregates": True,
                           "model_eval_and_inference_mode": True,
                           "model_loading_and_checkpoint_hashing_reported_separately": True,
                           "metis_preflight": metis_status},
            "classical_baselines": {"methods": ["random_feasible", "greedy", "kernighan_lin", "metis"],
                                    "random_feasible_seeds": [60000, 60001, 60002],
                                    "greedy_seed": 60000, "greedy_coefficient": 0.05,
                                    "kernighan_lin_seeds": [60000, 60001, 60002],
                                    "kernighan_lin_restarts": 3, "kernighan_lin_max_iter": 10,
                                    "metis_seed": 60000, "metis_ncuts": 1, "metis_niter": 10,
                                    "exact_solver_cohort": "exact"},
            "node_order_robustness": {"order_manifest_path": "results/phase5e/node-order-manifest.json",
                                      "order_manifest_sha256": json_sha256(order_manifest),
                                      "order_count": len(order_manifest["orders"]),
                                      "default_order": DEFAULT_ORDER,
                                      "comparison_order": "stored_shuffled_per_graph",
                                      "order_seed": 61000,
                                      "learned_methods": ["graphsage_dqn", "mlp_dqn", "imitation"],
                                      "classical_sequential_methods": ["greedy", "random_feasible"],
                                      "same_order_for_matched_methods": True},
            "selection_rules": {"source": "frozen validation checkpoint registries",
                                "primary": ["feasibility_rate_desc", "mean_common_objective_asc", "earliest_checkpoint"],
                                "phase5d_sensitivity_secondary": ["feasibility_rate_desc", "mean_training_objective_asc", "earliest_checkpoint"],
                                "heldout_selection_or_reselection": False},
            "expected_matrix": expected,
            "statistical_aggregation": {"learned": "graph means by seed; report mean and sample SD over five seed means",
                                        "classical": "graph-level mean and spread; preserve method replicate hierarchy",
                                        "paired_comparisons": "same graph IDs; report seed-level paired differences; descriptive only",
                                        "significance_claims": False},
            "optional_variable_load": {"status": "deferred", "reason": "required frozen unit-load cohorts, exact analysis, and full checkpoint matrix have priority; optional and not needed for acceptance"},
            "runtime_environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                                    "cuda_runtime": torch.version.cuda, "pyg": torch_geometric.__version__,
                                    "device": "cpu", "cpu_threads": torch.get_num_threads(),
                                    "hardware": hardware, "source_inventory": source,
                                    "git_revision": source.get("git_revision"),
                                    "git_dirty": source.get("git_dirty"),
                                    "git_status": "unavailable_no_git_repository" if source.get("git_revision") is None else "available"},
            "artifact_roles": {"validation": "validation-selected model provenance only; not held-out evaluation",
                               "test": "final held-out synthetic cohort",
                               "exact": "reserved exact-optimality benchmark",
                               "size_generalization": "reserved larger-size frozen-policy cohort",
                               "snap": "single external topology case study"},
            "protocol_preflight_requirements": ["full_regression_suite", "focused_phase5e_tests",
                                                "synthetic_pipeline_smoke", "reporting_and_archive_smoke"],
            "preflight_evidence": preflight,
            "reserved_training_splits_used": []}
    return freeze_protocol(body)


def _collect_inputs() -> tuple[dict, dict, dict, dict, dict, str, dict, dict]:
    if sys.version_info[:3] != (3, 12, 2):
        raise RuntimeError(f"Phase 5E requires Python 3.12.2; found {platform.python_version()}")
    if str(torch.__version__) != "2.5.1+cu121" or torch_geometric.__version__ != "2.7.0":
        raise RuntimeError(f"Unexpected locked software stack: torch={torch.__version__}, pyg={torch_geometric.__version__}")
    torch.set_num_threads(2)
    config = load_config(CONFIG_PATH)
    if config["partitioning"]["common_objective"] != COMMON:
        raise ValueError("Common evaluation objective changed from the frozen project definition")
    baseline_inventory = _read(RESULTS / "protected-artifact-inventory.json")
    historical = {}
    for phase, expected in (("phase5b", "098a205b730b8de726a2415dc58658fda816ef7b81bc43e421b252f1f873c7d7"),
                            ("phase5c", "77991c1771a24382ae934783ca210f720011d18ce1e0a5d48d8b7a21362e3599"),
                            ("phase5d", "4a4e3ff8cc248500a9426e6a33e30e2528d75c805b736c782c9049991beb3ecf")):
        historical[phase] = {"protocol_sha256": _verify_historical_protocol(ROOT / f"results/{phase}/protocol.json", phase, expected)["protocol_sha256"],
                             "protocol_file_sha256": _digest(ROOT / f"results/{phase}/protocol.json")}
    historical["phase5b_phase5c_review_archives"] = _verify_historical_archives(ROOT, _read(ROOT / "results/phase5d/protocol.json"))
    historical["phase5d_postrun_source_attestation"] = _verify_p5d_postrun_attestation(ROOT, baseline_inventory)
    historical["phase5d_frozen_source_inventory_sha256"] = _read(ROOT / "results/phase5d/protocol.json")["source_inventory"]["sha256"]
    cohorts, manifest_sha = _cohort_records(ROOT, config)
    registry = build_frozen_registry(ROOT, {phase: _read(ROOT / f"results/{phase}/protocol.json")
                                             for phase in ("phase5b", "phase5c", "phase5d")})
    order_manifest = deterministic_order_manifest(
        [{"graph_id": row["graph_id"], "nodes": row["nodes"]} for row in cohorts["test"]],
        int(config["seeds"]["shuffled_order"]))
    import psutil
    hardware = {"processor": platform.processor(), "machine": platform.machine(),
                "logical_cpu_count": __import__("os").cpu_count(),
                "total_ram_bytes": psutil.virtual_memory().total}
    return config, baseline_inventory, historical, registry, order_manifest, manifest_sha, cohorts, hardware


def prepare() -> dict:
    config, baseline_inventory, historical, registry, order_manifest, manifest_sha, cohorts, hardware = _collect_inputs()
    _atomic_json(RESULTS / "node-order-manifest.json", order_manifest)
    _atomic_json(RESULTS / "frozen-checkpoint-registry.json", registry)
    _atomic_json(RESULTS / "handoff-state.json", {
        "phase": "phase5e", "status": "prepared_pre_smoke_and_pre_evaluation",
        "completed": ["historical_integrity_audit", "checkpoint_identity_and_selection_audit",
                      "reserved_cohort_identity_and_hashes", "node_order_manifest"],
        "current_task": "development_only_pipeline_smoke_and_full_regression_preflight",
        "pending": ["pipeline_smoke", "full_regression", "protocol_freeze", "heldout_evaluation", "analysis", "archive"],
        "heldout_inference_started": False, "known_blockers": [],
        "protected_inventory_sha256": _digest(RESULTS / "protected-artifact-inventory.json"),
        "candidate_count": registry["unique_evaluation_checkpoint_count"],
        "next_command": "python scripts/phase5e_smoke.py; python -m pytest -q"})
    handoff = f"""# Phase 5E Handoff

## Prepared, before any held-out inference

- Protected inventory: `results/phase5e/protected-artifact-inventory.json` ({baseline_inventory['file_count']} files; SHA-256 `{_digest(RESULTS / 'protected-artifact-inventory.json')}`).
- Frozen validation-selected checkpoint registry: `results/phase5e/frozen-checkpoint-registry.json` ({registry['unique_evaluation_checkpoint_count']} unique checkpoint identities; {registry['selection_count']} selections and aliases).
- Cohort identities and source hashes are prepared from the original Phase 1 manifest; no graph was generated or modified.
- Shuffled-order manifest: `results/phase5e/node-order-manifest.json`.
- Historical Phase 5B–5D protocol hashes and prior output artifacts remain protected.
- Phase 5D post-run source attestation matches the pre-Phase-5E source inventory. Strict historical source verifiers are not rewritten or globally bypassed.
- Held-out learned-policy inference started: **No**.

## Current task

Run the development-only smoke and full regression suite. Freeze `results/phase5e/protocol.json` only after those checks pass. Next command: `python scripts/phase5e_smoke.py`.

## Integrity state

- Historical audit evidence: `{historical['phase5d_postrun_source_attestation']['sha256']}`
- Phase 1 manifest SHA-256: `{manifest_sha}`
- Runtime policy: `{platform.python_version()} / torch {torch.__version__} / PyG {torch_geometric.__version__} / CPU / 2 threads.
- METIS import preflight will be stored in the frozen protocol.

## Pending

Test (225), exact (90), size generalization (150), SNAP (1), shuffled-order robustness, figures, aggregates, post-run inventory verification, and review archive. No model selection or training is allowed in Phase 5E.
"""
    (ROOT / "PHASE5E_HANDOFF.md").write_text(handoff, encoding="utf-8", newline="\n")
    return {"registry": registry, "manifest_sha256": manifest_sha, "test_graphs": len(cohorts["test"]),
            "exact_graphs": len(cohorts["exact"]), "size_generalization_graphs": len(cohorts["size_generalization"]),
            "snap_graphs": len(cohorts["snap"]), "historical": historical,
            "metis_preflight": importlib.util.find_spec("pymetis") is not None}


def freeze() -> dict:
    config, baseline_inventory, historical, registry, order_manifest, manifest_sha, cohorts, hardware = _collect_inputs()
    smoke_path = RESULTS / "smoke/pipeline-smoke.json"
    tests_path = RESULTS / "smoke/preflight-tests.json"
    if not smoke_path.is_file() or not tests_path.is_file():
        raise RuntimeError("Pipeline smoke and full regression evidence must exist before protocol freeze")
    smoke, test_evidence = _read(smoke_path), _read(tests_path)
    if smoke.get("status") != "passed" or smoke.get("synthetic_data_excluded") is not True:
        raise RuntimeError("Development-only pipeline smoke must pass and confirm fixture exclusion")
    if test_evidence.get("status") != "passed" or test_evidence.get("exit_code") != 0:
        raise RuntimeError("The full applicable regression suite must pass before protocol freeze")
    registry_path = RESULTS / "frozen-checkpoint-registry.json"
    order_path = RESULTS / "node-order-manifest.json"
    if _read(registry_path) != registry or _read(order_path) != order_manifest:
        raise RuntimeError("Prepared checkpoint registry or node order changed after preflight")
    preflight = {"pipeline_smoke": {"path": "results/phase5e/smoke/pipeline-smoke.json",
                                    "sha256": _digest(smoke_path), "status": smoke["status"],
                                    "synthetic_data_excluded": True},
                 "full_regression": {"path": "results/phase5e/smoke/preflight-tests.json",
                                     "sha256": _digest(tests_path), "status": test_evidence["status"],
                                     "exit_code": test_evidence["exit_code"],
                                     "passed": test_evidence["passed"], "failed": test_evidence["failed"],
                                     "skipped": test_evidence["skipped"], "warnings": test_evidence["warnings"]}}
    protocol = build_protocol(ROOT, config, registry, order_manifest, cohorts, manifest_sha,
                              historical, hardware, preflight)
    old_protocol_path = RESULTS / "protocol.json"
    if old_protocol_path.is_file():
        old_protocol_bytes = old_protocol_path.read_bytes()
        old_protocol = json.loads(old_protocol_bytes)
        verify_protocol(old_protocol)
        if _read(RESULTS / "handoff-state.json").get("heldout_inference_started") is True:
            raise RuntimeError("Cannot revise the frozen protocol after any held-out inference has started")
        revisions = RESULTS / "protocol-revisions"
        revisions.mkdir(parents=True, exist_ok=True)
        preserved = revisions / "protocol-revision-1.json"
        if not preserved.exists():
            preserved.write_bytes(old_protocol_bytes)
        if hashlib.sha256(preserved.read_bytes()).hexdigest() != hashlib.sha256(old_protocol_bytes).hexdigest():
            raise RuntimeError("Preserved provisional protocol differs from its original bytes")
        revision_reason = ("The original freeze was explicitly provisional and preceded completion of the final "
                           "evaluation, analysis, result-verification, and review-archive source pipeline. "
                           "The required smoke and full regression suite were rerun before this revision; "
                           "no held-out inference had started and frozen cohorts/checkpoints/configuration were unchanged.")
        body = {key: value for key, value in protocol.items() if key != "protocol_sha256"}
        body.update({"protocol_revision": 2,
                     "supersedes_protocol_sha256": old_protocol["protocol_sha256"],
                     "superseded_protocol_path": "results/phase5e/protocol-revisions/protocol-revision-1.json",
                     "protocol_revision_reason": revision_reason})
        protocol = freeze_protocol(body)
        _atomic_json(revisions / "protocol-revision-history.json", {
            "schema_version": 1, "scope": "pre-evaluation protocol evolution only",
            "previous_revision": {"revision": 1, "protocol_sha256": old_protocol["protocol_sha256"],
                                  "preserved_path": "results/phase5e/protocol-revisions/protocol-revision-1.json",
                                  "file_sha256": hashlib.sha256(old_protocol_bytes).hexdigest(),
                                  "heldout_inference_started": False},
            "current_revision": {"revision": 2, "protocol_sha256": protocol["protocol_sha256"],
                                 "reason": revision_reason,
                                 "cohorts_checkpoints_and_settings_changed": False}})
    _atomic_json(RESULTS / "protocol.json", protocol)
    # Verify exact canonical round-trip and all frozen file identities before any held-out rollout.
    verify_protocol(_read(RESULTS / "protocol.json"))
    if _digest(CONFIG_PATH) != protocol["configuration"]["sha256"]:
        raise ValueError("Phase 5E config changed during protocol freeze")
    if _digest(RESULTS / "frozen-checkpoint-registry.json") != protocol["checkpoints"]["registry_sha256"]:
        # The protocol hashes canonical object bytes, and the on-disk file uses identical canonical bytes.
        raise ValueError("Frozen checkpoint registry hash mismatch")
    if _digest(RESULTS / "node-order-manifest.json") != protocol["node_order_robustness"]["order_manifest_sha256"]:
        raise ValueError("Frozen node-order manifest hash mismatch")
    _atomic_json(RESULTS / "handoff-state.json", {
        "phase": "phase5e", "protocol_sha256": protocol["protocol_sha256"],
        "status": "frozen_pre_evaluation", "completed": ["historical_integrity_audit", "checkpoint_identity_and_selection_audit",
                                                              "reserved_cohort_identity_and_hashes", "node_order_manifest"],
        "current_task": "heldout_evaluation",
        "pending": ["test", "exact", "size_generalization", "snap", "node_order", "analysis", "archive"],
        "heldout_inference_started": False, "runtime_seconds": 0.0,
        "known_blockers": [], "next_command": "python scripts/phase5e_evaluate.py --cohort test"})
    handoff = f"""# Phase 5E Handoff

## Frozen state

- Protocol SHA-256: `{protocol['protocol_sha256']}`
- Frozen checkpoint registry: `results/phase5e/frozen-checkpoint-registry.json` ({registry['unique_evaluation_checkpoint_count']} unique checkpoint identities; {registry['selection_count']} validation selection/alias records)
- Reserved graph cohorts and topology/file hashes: `results/phase5e/protocol.json`
- Shuffled test node-order manifest: `results/phase5e/node-order-manifest.json`
- Protected pre-Phase-5E inventory: `results/phase5e/protected-artifact-inventory.json`
- Held-out learned-policy inference started: **No**

## Completed before inference

- Historical Phase 5B–5D protocol identities verified without changing their hashes.
- Historical Phase 5B/5C archive SHA-256 and ZIP CRC checked.
- Phase 5D post-run source attestation matched the pre-Phase-5E source inventory. Its stricter at-freeze verifier is not applicable after the attested post-run-only source changes; the preserved source snapshot and attestation remain authoritative for historical identity.
- All selected checkpoints matched their recorded content hashes, parameter hashes, run configurations, training seeds, and validation-only selection rows.
- Reserved cohort IDs, topology hashes, graph-file hashes, and the SNAP preprocessing identity were frozen.
- METIS preflight: `{protocol['evaluation']['metis_preflight']['error'] or 'backend available'}`

## Current task and next action

The development-only pipeline smoke and full regression suite passed before protocol freeze. The next action is held-out evaluation using only the frozen cohort, registry, and settings. Exact command: `python scripts/phase5e_evaluate.py --cohort test`.

## Pending evaluations

Test (225 graphs), exact (90), size generalization (150), SNAP (1), one shuffled order for each test graph on the required sequential methods, and all figures/aggregates remain pending. No training or checkpoint selection from held-out data is allowed.
"""
    (ROOT / "PHASE5E_HANDOFF.md").write_text(handoff, encoding="utf-8", newline="\n")
    return protocol


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true", help="Freeze the protocol after smoke/tests pass")
    args = parser.parse_args()
    if args.freeze:
        result = freeze()
        output = {"protocol_sha256": result["protocol_sha256"],
                  "unique_evaluation_checkpoint_count": result["checkpoints"]["unique_evaluation_checkpoint_count"],
                  "expected_matrix": result["expected_matrix"],
                  "metis_preflight": result["evaluation"]["metis_preflight"],
                  "heldout_inference_started": False}
    else:
        output = prepare()
    print(json.dumps(output, indent=2))
