"""Phase 5D protocol, run-matrix, selection, and aggregation contracts."""

from __future__ import annotations

import hashlib
import json
import os
import math
import platform
import subprocess
from collections import defaultdict
from importlib.metadata import distributions
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import torch
import torch_geometric
import psutil

from graph_partitioning.agents.phase5b import digest_file, source_inventory
from graph_partitioning.data.preprocess import load_config
from graph_partitioning.data.serialization import json_bytes, json_hash
from graph_partitioning.data.teacher import per_cell
from graph_partitioning.evaluation.runner import select_records
from graph_partitioning.models.inputs import DECISION_WIDTH, NODE_WIDTH


PHASE5B_PROTOCOL_SHA256 = "098a205b730b8de726a2415dc58658fda816ef7b81bc43e421b252f1f873c7d7"
PHASE5C_PROTOCOL_SHA256 = "77991c1771a24382ae934783ca210f720011d18ce1e0a5d48d8b7a21362e3599"
PHASE5B_ARCHIVE_SHA256 = "71844dff1ccd09db42246976c0008dfefbc4ad122890809c63a03937ae0c3442"
PHASE5C_ARCHIVE_SHA256 = "fc2eddaca9c1a8d8ee3ce0a405266edf287f6c968f5b167f2161fabdaad135d4"
VARIANTS = ("no_overload_mask", "no_balance_reward", "sensitivity_02", "sensitivity_08")
SEEDS = (11, 22, 33, 44, 55)
CHECKPOINT_STEPS = (0, 5000, 10000, 15000, 20000, 25000, 30000)
COMMON_WEIGHTS = {"lambda_cut": 0.5, "lambda_balance": 0.5, "lambda_violation": 10.0}


def read_phase5d_config(root: Path) -> dict[str, Any]:
    return load_config(root / "configs/phase5d.yaml")


def phase5d_run_matrix(config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    variants = list(config["variants"]) if config else list(VARIANTS)
    seeds = list(config["training_seeds"]) if config else list(SEEDS)
    if tuple(variants) != VARIANTS or tuple(seeds) != SEEDS:
        raise ValueError("Phase 5D uses its frozen four-variant, five-seed matrix")
    return [{"variant": variant, "seed": seed} for variant in variants for seed in seeds]


def expected_dqn_updates(steps: int, warmup: int = 1000, interval: int = 4) -> int:
    if steps < 0 or warmup < 0 or interval < 1:
        raise ValueError("Invalid DQN schedule")
    return max(0, steps - warmup) // interval


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _installed_distributions() -> list[dict[str, str]]:
    return sorted(({"name": item.metadata["Name"], "version": item.version}
                   for item in distributions() if item.metadata.get("Name")),
                  key=lambda item: item["name"].lower())


def _check_historical_protocol(root: Path, phase: str, expected: str) -> dict:
    path = root / f"results/{phase}/protocol.json"
    payload = json.loads(path.read_bytes())
    body = {key: value for key, value in payload.items() if key != "protocol_sha256"}
    if payload.get("protocol_sha256") != expected or json_hash(body) != expected:
        raise ValueError(f"Preserved {phase} protocol hash is invalid")
    return payload


def _check_archive(root: Path, filename: str, expected: str) -> dict[str, Any]:
    import zipfile

    path = root / filename
    if _sha(path) != expected:
        raise ValueError(f"Preserved historical archive hash changed: {filename}")
    with zipfile.ZipFile(path) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise ValueError(f"Historical archive CRC failure in {filename}: {bad}")
    return {"path": filename, "sha256": expected, "size_bytes": path.stat().st_size,
            "crc_verified": True}


def build_protocol_body(root: Path, *, require_smoke: bool = True) -> dict[str, Any]:
    """Build the immutable protocol only after complete synthetic pipeline preflight."""
    from graph_partitioning.agents.training import model_config
    from graph_partitioning.data.teacher import frozen_teacher
    from graph_partitioning.evaluation.objective import ObjectiveWeights

    config_path = root / "configs/phase5d.yaml"
    config = load_config(config_path)
    if require_smoke:
        smoke_path = root / "results/phase5d/smoke/pipeline-smoke.json"
        smoke = json.loads(smoke_path.read_bytes())
        if smoke.get("status") != "passed" or smoke.get("synthetic_data_excluded") is not True:
            raise ValueError("The complete synthetic reporting-pipeline smoke must pass before protocol freeze")
    exp_path = root / "configs/experiments.yaml"
    experiment = load_config(exp_path)
    defaults = load_config(root / "configs/default.yaml")
    common = load_config(root / "configs" / experiment["evaluation"]["common_objective_config"])
    training = load_config(root / "configs" / experiment["training_config"])
    expected_common = {"lambda_cut": 0.5, "lambda_balance": 0.5, "lambda_violation": 10.0}
    if common.get("objective") != expected_common:
        raise ValueError("Common evaluation objective is frozen at (0.5, 0.5, 10.0)")
    expected_architecture = {"aggregation": "mean", "layers": 2, "hidden_channels": 64,
                             "activation": "relu", "dropout": 0.1}
    if training.get("graphsage") != expected_architecture:
        raise ValueError("Approved GraphSAGE architecture changed in the shared training config")
    if defaults["problem"].get("partitions") != 2 or defaults["environment"].get("node_order") != \
            "descending_degree_then_node_id":
        raise ValueError("Phase 5D requires K=2 and the existing descending-degree node ordering")
    if config["training_pool"]["expected_graphs"] != 900 or config["validation"]["expected_graphs"] != 180:
        raise ValueError("Phase 5D requires the original 900/180 train-validation cohort")
    if not defaults["environment"]["enforce_nonempty"]:
        raise ValueError("Phase 5D must retain the nonempty-partition rule")

    bundle = root / experiment["phase1"]["dataset_path"]
    train = select_records(bundle, "train", allowed_splits={"train"})
    validation = select_records(bundle, "validation", allowed_splits={"validation"})
    if len(train) != 900 or len(validation) != 180:
        raise ValueError("Dataset manifests do not contain exactly the approved train and validation splits")
    expected_cells = {(family, size) for family in experiment["synthetic"]["family_order"]
                      for size in experiment["synthetic"]["node_sizes"]}
    for label, records in (("training", train), ("validation", validation)):
        cells = defaultdict(int)
        for row in records:
            if row["split"] != ("train" if label == "training" else "validation"):
                raise ValueError("Dataset split isolation failed")
            cells[row["family"], row["nodes"]] += 1
        expected_count = 100 if label == "training" else 20
        if set(cells) != expected_cells or set(cells.values()) != {expected_count}:
            raise ValueError(f"Unexpected {label} graph family/size composition")

    methods = {}
    for variant in VARIANTS:
        method, partition, reward = model_config("graphsage_dqn", variant, experiment, defaults, common)
        if method != "graphsage_dqn" or partition.partitions != 2:
            raise ValueError(f"Unexpected model method or partition count in {variant}")
        methods[variant] = {"method": method, "mask_overload": partition.mask_overload,
                            "enforce_nonempty": defaults["environment"]["enforce_nonempty"],
                            "partition_config": {"partitions": partition.partitions,
                                "tolerance": partition.tolerance, "node_order": partition.node_order,
                                "weights": {"lambda_cut": partition.weights.lambda_cut,
                                            "lambda_balance": partition.weights.lambda_balance,
                                            "lambda_violation": partition.weights.lambda_violation}},
                            "training_reward_weights": {"lambda_cut": reward.lambda_cut,
                                "lambda_balance": reward.lambda_balance,
                                "lambda_violation": reward.lambda_violation}}
    if methods["no_overload_mask"]["mask_overload"] is not False:
        raise ValueError("no_overload_mask must disable only the capacity mask")
    if any(methods[v]["mask_overload"] is not True for v in VARIANTS if v != "no_overload_mask"):
        raise ValueError("Only no_overload_mask may disable capacity masking")
    if methods["no_balance_reward"]["training_reward_weights"] != {
            "lambda_cut": 1.0, "lambda_balance": 0.0, "lambda_violation": 10.0}:
        raise ValueError("Existing no_balance_reward weights differ from the approved configuration")
    for variant, cut in (("sensitivity_02", 0.2), ("sensitivity_08", 0.8)):
        weights = methods[variant]["training_reward_weights"]
        if (not math.isclose(weights["lambda_cut"], cut, rel_tol=0, abs_tol=1e-12)
                or not math.isclose(weights["lambda_balance"], 1-cut, rel_tol=0, abs_tol=1e-12)
                or weights["lambda_violation"] != 10.0):
            raise ValueError(f"Existing reward sensitivity weights differ for {variant}")

    dqn = training["dqn"]
    expected = {"learning_rate": 0.001, "discount": 1.0, "replay_capacity": 50000,
                "batch_size": 64, "warmup_transitions": 1000, "target_update_learner_steps": 500,
                "update_every_environment_steps": 4, "gradient_clip": 1.0,
                "epsilon_start": 1.0, "epsilon_end": 0.05, "epsilon_decay_fraction": 0.6,
                "optimizer": "adam", "loss": "huber"}
    for key, value in expected.items():
        if dqn.get(key) != value:
            raise ValueError(f"Approved DQN value {key} changed: {dqn.get(key)!r} != {value!r}")
    if expected_dqn_updates(30000, dqn["warmup_transitions"], dqn["update_every_environment_steps"]) != 7250:
        raise AssertionError("Unexpected final DQN update count")
    teacher = frozen_teacher(root / "results/phase3/tuning/selection.json", bundle)
    if teacher.get("coefficient") != 0.05:
        raise ValueError("Frozen Greedy coefficient differs from 0.05")

    p5b = _check_historical_protocol(root, "phase5b", PHASE5B_PROTOCOL_SHA256)
    p5c = _check_historical_protocol(root, "phase5c", PHASE5C_PROTOCOL_SHA256)
    initial_hashes = p5c.get("initial_model_hashes", {})
    if set(initial_hashes) != {str(seed) for seed in SEEDS}:
        raise ValueError("The preserved Phase 5C protocol lacks the five original-seed initialization hashes")
    archives = [_check_archive(root, "PHASE5B_REPRODUCIBILITY_SNAPSHOT.zip", PHASE5B_ARCHIVE_SHA256),
                _check_archive(root, "PHASE5C_CODE_REVIEW.zip", PHASE5C_ARCHIVE_SHA256)]
    inventory = source_inventory(root)
    source_fingerprint = json_hash(inventory["files"])
    try:
        git_status = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True,
                                    text=True, timeout=10)
        git_dirty = bool(git_status.stdout) if git_status.returncode == 0 else None
        git_revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                                      text=True, timeout=10)
        revision = git_revision.stdout.strip() if git_revision.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        git_dirty, revision = None, None

    return {
        "schema_version": 1, "phase": "phase5d",
        "protocol_scope": "four prespecified GraphSAGE-DQN ablations; no new full-method training",
        "frozen_config_sha256": _sha(config_path),
        "experiment_config_sha256": _sha(exp_path),
        "training_config_sha256": _sha(root / "configs/train_dqn.yaml"),
        "defaults_config_sha256": _sha(root / "configs/default.yaml"),
        "source_inventory": inventory,
        "source_fingerprint_sha256": source_fingerprint,
        "git_revision": revision, "git_dirty": git_dirty,
        "software": {"python": platform.python_version(), "torch": str(torch.__version__),
                     "cuda_runtime": torch.version.cuda, "torch_geometric": torch_geometric.__version__,
                     "device": config["device"], "cpu_threads": config["cpu_threads"],
                     "requirements_lock_sha256": _sha(root / "requirements-lock.txt"),
                     "cuda_verification_lock_sha256": _sha(root / "requirements-cuda-verification-lock.txt"),
                     "installed_distributions": _installed_distributions()},
        "hardware": {"os": platform.platform(), "processor": platform.processor(),
                     "logical_cpu_count": os.cpu_count(),
                     "physical_cpu_count": psutil.cpu_count(logical=False),
                     "system_ram_bytes": psutil.virtual_memory().total},
        "training_pool": {"manifest_sha256": _sha(bundle / "graphs.jsonl"), "split": "train",
                          "graph_count": len(train), "graph_ids": [row["graph_id"] for row in train],
                          "graph_ids_sha256": json_hash([row["graph_id"] for row in train]),
                          "sampling": config["sampling"]},
        "validation": {"split": "validation", "manifest_sha256": _sha(bundle / "graphs.jsonl"),
                       "graph_count": len(validation), "graph_ids": [row["graph_id"] for row in validation],
                       "graph_ids_sha256": json_hash([row["graph_id"] for row in validation]),
                       "evaluation_seed": config["validation"]["evaluation_seed"],
                       "checkpoint_device": config["validation"]["inference_device"]},
        "common_evaluation_weights": COMMON_WEIGHTS,
        "variant_configurations": methods,
        "model": {"method": "graphsage_dqn", **training["graphsage"],
                  "node_input_features": NODE_WIDTH, "shared_decision_features": DECISION_WIDTH,
                  "action_head_input_features": training["graphsage"]["hidden_channels"] + DECISION_WIDTH,
                  "actions": 2},
        "dqn": {**dqn, "environment_steps_per_seed": 30000, "expected_learner_updates": 7250,
                "checkpoint_steps": list(CHECKPOINT_STEPS)},
        "training_seeds": list(SEEDS), "run_matrix": phase5d_run_matrix(config),
        "initial_model_hashes": initial_hashes,
        "training_graph_sampling": "uniform episode-start graph sampling with replacement from training manifest",
        "matched_sampling": "per training seed, all variants consume the same independent random.Random(seed) graph-index sequence",
        "validation_monitor_ids": [row["graph_id"] for row in per_cell(
            validation, config["validation"]["monitor_graphs_per_family_size"])],
        "checkpoint_selection": config["checkpoint_selection"],
        "evaluation": {"timeout_seconds_per_graph": config["validation"]["inference_cap_seconds_per_graph"],
                       "statuses": ["completed_feasible", "completed_infeasible", "timeout", "error", "unavailable"],
                       "selection_requires_all_expected_graphs": True,
                       "common_objective": COMMON_WEIGHTS,
                       "variant_objective_recomputed_from_raw_metrics": True},
        "compute_caps": {"seconds_per_run": 7200, "aggregate_training_seconds": 86400,
                         "run_count": 20},
        "restart_policy": "restart incomplete attempt from original seed; no deterministic resume claim",
        "reserved_splits": list(config["reserved_splits"]),
        "historical_references": {"phase5b_protocol_sha256": p5b["protocol_sha256"],
                                  "phase5c_protocol_sha256": p5c["protocol_sha256"],
                                  "archives": archives,
                                  "phase5b_source_inventory_sha256": p5b["source_inventory"]["sha256"],
                                  "phase5c_source_inventory_sha256": p5c["source_inventory"]["sha256"]},
        "historical_verifier_strategy": "phase-specific current source inventory; unchanged historical strict verifiers; use preserved archives for exact past source identity",
    }


def freeze_protocol(root: Path) -> dict[str, Any]:
    target = root / "results/phase5d/protocol.json"
    if target.exists():
        raise FileExistsError("A Phase 5D protocol is already frozen; refusing to overwrite it")
    body = build_protocol_body(root, require_smoke=True)
    protocol = {**body, "protocol_sha256": json_hash(body)}
    encoded = json_bytes(protocol)
    round_trip = json.loads(encoded)
    if json_hash({key: value for key, value in round_trip.items() if key != "protocol_sha256"}) != protocol["protocol_sha256"]:
        raise RuntimeError("Canonical protocol hash failed round-trip verification")
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".tmp")
    temp.write_bytes(encoded)
    temp.replace(target)
    return protocol


def verify_phase5d_protocol(path: Path, root: Path, *, check_source: bool = True) -> dict[str, Any]:
    protocol = json.loads(path.read_bytes())
    body = {key: value for key, value in protocol.items() if key != "protocol_sha256"}
    if protocol.get("phase") != "phase5d" or json_hash(body) != protocol.get("protocol_sha256"):
        raise ValueError("Phase 5D canonical protocol hash mismatch")
    if _sha(root / "configs/phase5d.yaml") != protocol["frozen_config_sha256"]:
        raise ValueError("Phase 5D configuration changed after freeze")
    if _sha(root / "configs/experiments.yaml") != protocol["experiment_config_sha256"]:
        raise ValueError("Shared experiment configuration changed after freeze")
    if check_source:
        current = source_inventory(root)
        if current != protocol["source_inventory"]:
            raise ValueError("Phase 5D source inventory changed after protocol freeze")
    if _sha(root / "PHASE5B_REPRODUCIBILITY_SNAPSHOT.zip") != PHASE5B_ARCHIVE_SHA256:
        raise ValueError("Preserved Phase 5B source archive changed")
    if _sha(root / "PHASE5C_CODE_REVIEW.zip") != PHASE5C_ARCHIVE_SHA256:
        raise ValueError("Preserved Phase 5C source archive changed")
    return protocol


def select_phase5d_checkpoint(rows: list[dict[str, Any]], *, objective_field: str) -> dict[str, Any]:
    complete = [row for row in rows if row.get("evaluation_complete") is True
                and row.get("expected_graphs") == 180 and row.get("attempted") == 180
                and row.get("completed_feasible", 0) + row.get("completed_infeasible", 0) == 180
                and row.get(objective_field) is not None]
    if not complete:
        raise ValueError("No checkpoint has complete evaluation coverage")
    return min(complete, key=lambda row: (-row["feasibility_rate"], row[objective_field], row["point"]))


def aggregate_seed_rows(rows: list[dict[str, Any]], metrics: tuple[str, ...]) -> dict[str, Any]:
    if not rows:
        raise ValueError("Cannot aggregate an empty set")
    output: dict[str, Any] = {"training_seeds": len(rows)}
    for metric in metrics:
        values = [float(row[metric]) for row in rows if row.get(metric) is not None]
        output[f"{metric}_mean_across_seeds"] = mean(values) if values else None
        output[f"{metric}_sample_sd_across_seeds"] = stdev(values) if len(values) > 1 else (0.0 if values else None)
    return output


def paired_seed_differences(left: dict[int, float], right: dict[int, float]) -> dict[str, Any]:
    if set(left) != set(right) or not left:
        raise ValueError("Paired comparisons require identical nonempty training seeds")
    values = [left[seed] - right[seed] for seed in sorted(left)]
    return {"per_seed_difference": {str(seed): left[seed] - right[seed] for seed in sorted(left)},
            "mean_difference": mean(values),
            "sample_sd_difference": stdev(values) if len(values) > 1 else 0.0,
            "paired_training_seeds": len(values)}


def observed_nondominated_seed_points(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return unique observed feasible seed-level points; cut and imbalance are minimized."""
    candidates = [row for row in rows if row.get("feasibility_rate") == 1.0
                  and row.get("mean_cut_ratio") is not None and row.get("mean_imbalance") is not None]
    unique: dict[tuple[float, float], dict[str, Any]] = {}
    for row in sorted(candidates, key=lambda item: (int(item["seed"]), int(item["point"]))):
        unique.setdefault((float(row["mean_cut_ratio"]), float(row["mean_imbalance"])), row)
    points = list(unique.values())
    return [row for row in points if not any(
        other is not row and other["mean_cut_ratio"] <= row["mean_cut_ratio"]
        and other["mean_imbalance"] <= row["mean_imbalance"]
        and (other["mean_cut_ratio"] < row["mean_cut_ratio"]
             or other["mean_imbalance"] < row["mean_imbalance"])
        for other in points)]
