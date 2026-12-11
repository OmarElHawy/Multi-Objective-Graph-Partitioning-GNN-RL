"""Frozen Phase 5B protocol, dataset identities, and teacher-data support."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch_geometric
import numpy as np
import psutil

from graph_partitioning.baselines.common import PartitionConfig, run_method
from graph_partitioning.baselines.greedy import greedy
from graph_partitioning.data.preprocess import load_config, read_manifest
from graph_partitioning.data.serialization import json_bytes, json_hash
from graph_partitioning.data.teacher import collect_teacher, frozen_teacher, per_cell
from graph_partitioning.env.partition_env import GraphPartitionEnv
from graph_partitioning.evaluation.objective import ObjectiveWeights
from graph_partitioning.evaluation.runner import prepare_instance, select_records
from graph_partitioning.models.inputs import DecisionState, GraphStore
from graph_partitioning.utils.seed import seed_everything


PHASE5A_INPUTS = (
    "results/phase5a/phase5a-summary.json",
    "results/phase5a/recovery-audit.json",
    "results/phase5a/protocol.json",
    "results/phase5a/diagnostics/run.json",
    "results/phase5a/validation/run.json",
)
CONFIG_FILES = (
    "configs/experiments.yaml",
    "configs/default.yaml",
    "configs/train_dqn.yaml",
    "configs/phase5b.yaml",
    "results/phase3/tuning/selection.json",
)


def expected_dqn_updates(steps: int, warmup: int, update_every: int) -> int:
    """Count updates from the approved post-warm-up schedule."""
    if steps < 0 or warmup < 0 or update_every < 1:
        raise ValueError("Invalid DQN schedule values")
    return max(0, steps - warmup) // update_every


def target_sync_schedule(updates: int, interval: int) -> list[int]:
    if updates < 0 or interval < 1:
        raise ValueError("Invalid target synchronization schedule")
    return list(range(interval, updates + 1, interval))


def imitation_update_budget(unique_decisions: int, batch_size: int,
                            reference_examples: int, reference_decisions: int) -> dict[str, Any]:
    """Preserve Phase 5A sampled-data exposure using an integer update count."""
    if min(unique_decisions, batch_size, reference_examples, reference_decisions) < 1:
        raise ValueError("Imitation budget inputs must be positive")
    ratio = reference_examples / reference_decisions
    updates = round(ratio * unique_decisions / batch_size)
    examples = updates * batch_size
    return {"optimizer_updates": updates, "sampled_examples": examples,
            "effective_dataset_passes": examples / unique_decisions,
            "reference_exposure_ratio": ratio}


def phase5b_run_matrix(methods: list[str] | tuple[str, ...],
                       seeds: list[int] | tuple[int, ...]) -> list[dict[str, Any]]:
    if not methods or not seeds or len(set(methods)) != len(methods) or len(set(seeds)) != len(seeds):
        raise ValueError("Run matrix methods and seeds must be nonempty and unique")
    return [{"method": method, "seed": seed} for method in methods for seed in seeds]


def sample_episode_graph(rng: random.Random, training_rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not training_rows:
        raise ValueError("Cannot sample an episode from an empty training pool")
    return rng.choice(training_rows)


def validate_checkpoint_schedule(method: str, points: list[int], options: dict[str, Any]) -> None:
    expected = (options["imitation"]["checkpoint_updates"] if method == "imitation"
                else options["dqn"]["checkpoint_steps"])
    if points != expected:
        raise ValueError(f"{method} checkpoint schedule mismatch: expected {expected}, found {points}")


def select_checkpoint(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Select by feasibility, objective, then earliest checkpoint."""
    complete = [row for row in rows if row.get("successful") == row.get("expected_graphs")
                and row.get("mean_common_objective") is not None
                and row.get("feasibility_rate") is not None]
    if not complete:
        raise ValueError("No fully evaluated checkpoint can be selected")
    return min(complete, key=lambda row: (-row["feasibility_rate"],
                                          row["mean_common_objective"], row["point"]))


def require_validation_only(records: list[dict[str, Any]]) -> None:
    forbidden = sorted({row.get("split", "<missing>") for row in records
                        if row.get("split") != "validation"})
    if forbidden:
        raise ValueError(f"Phase 5B learned evaluation is validation-only; rejected splits: {forbidden}")


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest_file(path: Path) -> str:
    return digest_bytes(path.read_bytes())


def protocol_hash(payload: dict[str, Any]) -> str:
    # Normalize non-string mapping keys exactly as the persisted JSON round trip does.
    return json_hash(json.loads(json_bytes(payload)))


def configuration_hash(payload: dict[str, Any]) -> str:
    return json_hash(payload)


def parameter_sha256(state_dict: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(state_dict.items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def read_phase5b_config(root: Path) -> dict[str, Any]:
    return load_config(root / "configs/phase5b.yaml")


def source_inventory(root: Path) -> dict[str, Any]:
    files = []
    for directory, suffixes in (("src", {".py"}), ("scripts", {".py"}),
                                ("tests", {".py"}), ("configs", {".yaml", ".yml"})):
        if (root / directory).exists():
            files.extend(path for path in (root / directory).rglob("*")
                         if path.is_file() and path.suffix.lower() in suffixes)
    files.extend(root / name for name in ("pyproject.toml", "requirements-lock.txt",
                                         "requirements-cuda-verification-lock.txt")
                 if (root / name).is_file())
    hashes = {path.relative_to(root).as_posix(): digest_file(path) for path in sorted(files)}
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                                  text=True, check=True, timeout=5).stdout.strip() or None
        status = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True,
                                text=True, check=True, timeout=5).stdout
        dirty = bool(status)
    except (OSError, subprocess.SubprocessError):
        revision, dirty = None, None
    return {"files": hashes, "sha256": json_hash(hashes), "git_revision": revision,
            "git_dirty": dirty}


def software_stack() -> dict[str, Any]:
    packages = {dist.metadata["Name"].lower(): dist.version
                for dist in importlib.metadata.distributions() if dist.metadata.get("Name")}
    return {"python": platform.python_version(), "torch": str(torch.__version__),
            "cuda_runtime": torch.version.cuda, "pyg": torch_geometric.__version__,
            "numpy": packages.get("numpy"), "packages": packages,
            "cpu_threads": torch.get_num_threads()}


def hardware_snapshot() -> dict[str, Any]:
    gpu = None
    try:
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gpu = {"name": props.name, "total_vram_bytes": props.total_memory}
    except (RuntimeError, AssertionError):
        gpu = {"detected": True, "details": "CUDA device properties could not be queried"}
    return {"platform": platform.platform(), "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(), "physical_cpu_count": psutil.cpu_count(logical=False),
            "system_ram_bytes": psutil.virtual_memory().total, "training_device": "cpu",
            "gpu_detected_but_unused_for_training": gpu}


def verify_approved_software_stack(stack: dict[str, Any], options: dict[str, Any]) -> None:
    expected = {"python": "3.12.2", "torch": "2.5.1+cu121", "cuda_runtime": "12.1",
                "pyg": "2.7.0", "cpu_threads": options["cpu_threads"]}
    differences = {key: (stack.get(key), value) for key, value in expected.items()
                   if stack.get(key) != value}
    if options["device"] != "cpu" or options["cpu_threads"] != 2:
        differences["device_policy"] = ((options["device"], options["cpu_threads"]), ("cpu", 2))
    if differences:
        raise RuntimeError(f"Phase 5B requires the verified CPU software stack; found {differences}")


def verify_frozen_settings(options: dict[str, Any], defaults: dict[str, Any],
                           training: dict[str, Any], teacher: dict[str, Any]) -> None:
    expected_dqn = {"optimizer": "adam", "learning_rate": 0.001, "loss": "huber", "discount": 1.0,
                    "replay_capacity": 50000, "batch_size": 64, "warmup_transitions": 1000,
                    "target_update_learner_steps": 500, "update_every_environment_steps": 4,
                    "gradient_clip": 1.0, "epsilon_start": 1.0, "epsilon_end": 0.05,
                    "epsilon_decay_fraction": 0.6}
    expected_architecture = {"aggregation": "mean", "layers": 2, "hidden_channels": 64,
                             "activation": "relu", "dropout": 0.1}
    errors = []
    if options["training_seeds"] != [11, 22, 33, 44, 55]:
        errors.append("training seeds")
    if options["methods"] != ["graphsage_dqn", "mlp_dqn", "imitation"]:
        errors.append("learned methods")
    if options["dqn"]["environment_steps_per_seed"] != 30000:
        errors.append("DQN environment-step budget")
    if options["dqn"]["checkpoint_steps"] != [0, 5000, 10000, 15000, 20000, 25000, 30000]:
        errors.append("DQN checkpoint schedule")
    if (options["dqn"]["max_seconds_per_run"] != 7200
            or options["dqn"]["aggregate_compute_cap_seconds"] != 86400):
        errors.append("DQN compute caps")
    if options["training_pool"]["expected_graphs"] != 900 or not options["training_pool"]["matched_dqn_methods_share_sequence"]:
        errors.append("full matched training pool")
    if defaults["problem"]["partitions"] != 2 or defaults["problem"]["unit_node_load"] != 1 \
            or defaults["problem"]["unit_edge_weight"] != 1:
        errors.append("K=2 and unit graph weights")
    if (defaults["objective"]["lambda_cut"], defaults["objective"]["lambda_balance"],
            defaults["objective"]["lambda_violation"]) != (0.5, 0.5, 10.0):
        errors.append("common objective")
    if training["dqn"] != expected_dqn or training["graphsage"] != expected_architecture:
        errors.append("approved DQN or GraphSAGE configuration")
    if teacher["coefficient"] != 0.05:
        errors.append("frozen Greedy teacher coefficient")
    if (options["imitation"]["expected_unique_teacher_decisions"] != 51000
            or options["imitation"]["optimizer_updates"] != 3200
            or options["imitation"]["sampled_examples"] != 204800
            or options["imitation"]["checkpoint_updates"] != [0, 533, 1067, 1600, 2133, 2667, 3200]):
        errors.append("imitation teacher exposure or schedule")
    if options["imitation"]["max_seconds_per_run"] != 7200:
        errors.append("imitation per-run compute cap")
    if options["validation"]["expected_graphs"] != 180 or options["validation"]["monitor_graphs_per_family_size"] != 1:
        errors.append("validation cohort or monitoring subset")
    if options["training_pool"]["policy"] != "uniform_episode_start_with_replacement":
        errors.append("approved graph sampling policy")
    if errors:
        raise ValueError("Approved Phase 5B settings were changed: " + ", ".join(errors))


def checked_cohorts(root: Path, options: dict[str, Any]) -> tuple[Path, list[dict], list[dict], dict]:
    experiment = load_config(root / "configs/experiments.yaml")
    bundle = root / experiment["phase1"]["dataset_path"]
    manifest = read_manifest(bundle)
    train = [row for row in manifest if row["split"] == "train"]
    validation = [row for row in manifest if row["split"] == "validation"]
    expected_cells = {(family, int(size)) for family in experiment["synthetic"]["family_order"]
                      for size in experiment["synthetic"]["node_sizes"]}
    train_counts = Counter((row["family"], int(row["nodes"])) for row in train)
    validation_counts = Counter((row["family"], int(row["nodes"])) for row in validation)
    if (len(train) != options["training_pool"]["expected_graphs"]
            or len(validation) != options["validation"]["expected_graphs"]
            or set(train_counts) != expected_cells or set(validation_counts) != expected_cells
            or set(train_counts.values()) != {100} or set(validation_counts.values()) != {20}):
        raise ValueError("Phase 5B requires the complete 900/180 approved family-size cohorts")
    train_ids = {row["graph_id"] for row in train}
    val_ids = {row["graph_id"] for row in validation}
    if train_ids & val_ids:
        raise ValueError("Training and validation manifest IDs overlap")
    reserved_counts = Counter(row["split"] for row in manifest if row["split"] not in {"train", "validation"})
    identity = {"manifest_sha256": digest_file(bundle / "graphs.jsonl"),
                "training_manifest_sha256": json_hash(train),
                "validation_manifest_sha256": json_hash(validation),
                "training_ids": [row["graph_id"] for row in train],
                "validation_ids": [row["graph_id"] for row in validation],
                "training_records": [{key: row[key] for key in
                                      ("graph_id", "path", "topology_sha256", "family", "nodes", "edges", "seed")}
                                     for row in train],
                "validation_records": [{key: row[key] for key in
                                        ("graph_id", "path", "topology_sha256", "family", "nodes", "edges", "seed")}
                                       for row in validation],
                "counts_by_family_size": {
                    "train": {f"{key[0]}:{key[1]}": train_counts[key] for key in sorted(expected_cells)},
                    "validation": {f"{key[0]}:{key[1]}": validation_counts[key] for key in sorted(expected_cells)}},
                "reserved_manifest_split_counts": dict(sorted(reserved_counts.items()))}
    return bundle, train, validation, identity


def _teacher_objective(root: Path, bundle: Path, records: list[dict], config: PartitionConfig,
                       coefficient: float, seed: int) -> dict[str, Any]:
    objectives, feasible, fallbacks = [], [], []
    for row in records:
        graph = prepare_instance(bundle, row)
        result = run_method("greedy", greedy, graph, config, seed, {"coefficient": coefficient})
        if result.status != "ok" or result.metrics is None:
            raise RuntimeError(f"Frozen Greedy teacher failed on {row['graph_id']}: {result.error}")
        objectives.append(result.metrics.objective)
        feasible.append(result.metrics.feasible)
        fallbacks.append(result.fallback_count or 0)
    return {"graphs": len(records), "mean_common_objective": sum(objectives) / len(objectives),
            "feasibility_rate": sum(feasible) / len(feasible), "fallback_count": sum(fallbacks)}


def verify_unit_graph_data(bundle: Path, records: list[dict]) -> dict[str, Any]:
    """Confirm unit node loads and edge weights without opening reserved graph files."""
    checked = 0
    for row in records:
        graph = prepare_instance(bundle, row)
        if any(load != 1 for load in graph.node_loads) or any(weight != 1.0 for _, _, weight in graph.edges):
            raise ValueError(f"Phase 5B requires unit node loads and unit edge weights: {row['graph_id']}")
        checked += 1
    return {"graphs_checked": checked, "node_loads": "all unit", "edge_weights": "all unit",
            "reserved_split_files_opened": False}


def _write_atomic(path: Path, body: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_name(path.name + ".tmp")
    scratch.write_bytes(body)
    scratch.replace(path)


def make_teacher_dataset(root: Path, bundle: Path, train_rows: list[dict], config: PartitionConfig,
                         teacher: dict, options: dict[str, Any], path: Path) -> dict[str, Any]:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite teacher data: {path}")
    store = GraphStore()
    examples = collect_teacher(bundle, train_rows, float(teacher["coefficient"]), config, store,
                               split="train", seed=11)
    train_ids = {row["graph_id"] for row in train_rows}
    forced = genuine = 0
    graph_orders = {}
    body = bytearray()
    seen = set()
    for example in examples:
        state = example.state
        if state.graph_id not in train_ids:
            raise ValueError(f"Teacher state is outside the training split: {state.graph_id}")
        if not state.action_mask[example.action]:
            raise ValueError(f"Teacher action is masked for {state.graph_id}")
        identity = (state.graph_id, state.current_node)
        if identity in seen:
            raise ValueError(f"Duplicate teacher decision: {identity}")
        seen.add(identity)
        graph_orders.setdefault(state.graph_id, list(state.node_order or ()))
        if sum(state.action_mask) == 1:
            forced += 1
        elif sum(state.action_mask) == 2:
            genuine += 1
        else:
            raise ValueError("Teacher state has an invalid K=2 action mask")
        record = {"graph_id": state.graph_id,
                  "assignment": np.frombuffer(state.assignment, dtype=np.int8).tolist(),
                  "current_node": state.current_node, "partition_loads": list(state.partition_loads),
                  "remaining_fraction": state.remaining_fraction,
                  "assigned_neighbor_counts": list(state.assigned_neighbor_counts),
                  "action_mask": list(state.action_mask), "teacher_action": example.action}
        body.extend(json_bytes(record))
    expected = options["imitation"]["expected_unique_teacher_decisions"]
    if len(examples) != expected or forced + genuine != expected:
        raise ValueError(f"Expected {expected} unique teacher decisions, collected {len(examples)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic(path, bytes(body))
    index_path = path.with_name("training-graph-index.json")
    _write_atomic(index_path, json_bytes({"graph_orders": graph_orders,
                                         "graph_ids": [row["graph_id"] for row in train_rows],
                                         "manifest_sha256": digest_file(bundle / "graphs.jsonl")}))
    phase5a_sample = options["imitation"]["phase5a_sampled_examples_per_seed"]
    phase5a_decisions = options["imitation"]["phase5a_unique_decisions_per_seed"]
    ratio = phase5a_sample / phase5a_decisions
    batch = load_config(root / "configs/train_dqn.yaml")["dqn"]["batch_size"]
    budget = imitation_update_budget(len(examples), batch, phase5a_sample, phase5a_decisions)
    updates = budget["optimizer_updates"]
    sampled = budget["sampled_examples"]
    if updates != options["imitation"]["optimizer_updates"] or sampled != options["imitation"]["sampled_examples"]:
        raise ValueError("Frozen imitation exposure budget does not match its YAML configuration")
    return {"training_file": path.relative_to(root).as_posix(),
            "training_file_sha256": digest_file(path),
            "graph_index_file": index_path.relative_to(root).as_posix(),
            "graph_index_sha256": digest_file(index_path),
            "training_graphs": len(train_rows), "unique_decisions": len(examples),
            "forced_decisions": forced, "genuine_two_action_decisions": genuine,
            "teacher_action_validity_verified": True, "teacher_graph_split": "train",
            "teacher_graph_ids_sha256": json_hash([row["graph_id"] for row in train_rows]),
            "teacher_coefficient": float(teacher["coefficient"]),
            "phase5a_effective_exposure_ratio": ratio, "batch_size": batch,
            "optimizer_updates_per_seed": updates, "sampled_examples_per_seed": sampled,
             "effective_dataset_passes": budget["effective_dataset_passes"],
            "checkpoint_updates": options["imitation"]["checkpoint_updates"]}


def make_protocol(root: Path, teacher_dataset: dict[str, Any], train_teacher: dict[str, Any],
                  validation_teacher: dict[str, Any]) -> dict[str, Any]:
    options = read_phase5b_config(root)
    experiment = load_config(root / "configs/experiments.yaml")
    defaults = load_config(root / "configs/default.yaml")
    training = load_config(root / "configs/train_dqn.yaml")
    config_paths = {name: root / name for name in CONFIG_FILES}
    config_hashes = {name: digest_file(path) for name, path in config_paths.items()}
    config_payloads = {name: load_config(path) for name, path in config_paths.items()
                       if path.suffix in {".yaml", ".yml"}}
    bundle, train_rows, validation_rows, data = checked_cohorts(root, options)
    data["unit_graph_validation"] = verify_unit_graph_data(bundle, train_rows + validation_rows)
    teacher = frozen_teacher(root / "results/phase3/tuning/selection.json", bundle)
    verify_frozen_settings(options, defaults, training, teacher)
    monitor_rows = per_cell(validation_rows, options["validation"]["monitor_graphs_per_family_size"])
    common = PartitionConfig(defaults["problem"]["partitions"], defaults["problem"]["capacity_tolerance"],
                             ObjectiveWeights(**defaults["objective"]), defaults["environment"]["node_order"],
                             defaults["environment"]["mask_overload"])
    source = source_inventory(root)
    stack = software_stack()
    verify_approved_software_stack(stack, options)
    imitation = dict(teacher_dataset)
    imitation["training_teacher_objective"] = train_teacher
    imitation["validation_teacher_objective"] = validation_teacher
    imitation["max_seconds_per_run"] = options["imitation"]["max_seconds_per_run"]
    core = {
        "schema_version": 1,
        "phase": "phase5b-core",
        "approved_scope": "five-seed core training and validation only",
        "partitioning": {"partitions": 2, "unit_node_load": 1, "unit_edge_weight": 1,
                          "capacity_tolerance": common.tolerance, "node_order": common.node_order,
                          "mask_overload": common.mask_overload, "enforce_nonempty": True,
                          "common_objective": asdict(common.weights)},
        "data": {**data, "bundle": "data/processed/phase1",
                 "all_train_graphs_available": len(train_rows),
                 "reserved_splits_forbidden": ["test", "exact_benchmark", "size_generalization", "snap_email_eu_core"]},
        "methods": options["methods"],
        "training_seeds": options["training_seeds"],
        "fresh_seed_initialization": True,
        "phase5a_checkpoints_used_for_initialization": False,
        "graph_sampling": {"policy": options["training_pool"]["policy"],
                            "rng": "random.Random(training_seed)",
                            "replacement": True,
                            "sequence_matched_between": ["graphsage_dqn", "mlp_dqn"],
                            "pool_order": "training manifest order",
                            "node_order": common.node_order,
                            "model_rng": "seed_everything(training_seed) before fresh model construction",
                            "exploration_rng": "random.Random(training_seed + 1)",
                            "replay_rng": "random.Random(training_seed + 2)"},
        "dqn": {**training["dqn"], "environment_steps_per_seed": options["dqn"]["environment_steps_per_seed"],
                "expected_learner_updates": expected_dqn_updates(
                    options["dqn"]["environment_steps_per_seed"],
                    training["dqn"]["warmup_transitions"],
                    training["dqn"]["update_every_environment_steps"]),
                "expected_target_sync_updates": target_sync_schedule(
                    expected_dqn_updates(options["dqn"]["environment_steps_per_seed"],
                                         training["dqn"]["warmup_transitions"],
                                         training["dqn"]["update_every_environment_steps"]),
                    training["dqn"]["target_update_learner_steps"]),
                "checkpoint_steps": options["dqn"]["checkpoint_steps"],
                "max_seconds_per_run": options["dqn"]["max_seconds_per_run"],
                "aggregate_compute_cap_seconds": options["dqn"]["aggregate_compute_cap_seconds"]},
        "model": {"graphsage": training["graphsage"],
                  "shared_decision_width": 8, "node_feature_width": 6, "q_outputs": 2,
                  "mlp_architecture": "approved shared-decision-feature baseline from phase 4"},
        "imitation": imitation,
        "device_policy": {"device": options["device"], "cpu_threads": options["cpu_threads"],
                          "python": stack["python"], "torch": stack["torch"], "pyg": stack["pyg"]},
        "validation": {"split": "validation", "records_sha256": data["validation_manifest_sha256"],
                       "graph_ids": data["validation_ids"],
                       "monitor_graph_ids": [row["graph_id"] for row in monitor_rows],
                       "monitor_graph_ids_sha256": json_hash([row["graph_id"] for row in monitor_rows]),
                       "checkpoint_device": "cpu",
                       "evaluation_seed": options["validation"]["evaluation_seed"],
                       "evaluation_procedure": "deterministic greedy inference; masked actions; 180 complete graphs",
                       "selection_order": options["checkpoint_selection"]["ranking"],
                       "checkpoint_schedules": {"dqn_steps": options["dqn"]["checkpoint_steps"],
                                                 "imitation_updates": options["imitation"]["checkpoint_updates"]}},
        "phase5a_inputs_sha256": {name: digest_file(root / name) for name in PHASE5A_INPUTS},
        "configuration_files_sha256": config_hashes,
        "configuration_payloads": config_payloads,
        "configuration_sha256": configuration_hash({"files": config_hashes, "phase5b": options}),
        "software_stack": stack,
        "hardware": hardware_snapshot(),
        "source_inventory": source,
        "restart_policy": "restart_only_from_original_seed; never treat inference checkpoints as resumable training state",
        "protocol_creation_constraints": {"teacher_coefficient": teacher["coefficient"],
                                           "validation_checkpoint_selection": True,
                                           "no_reserved_learned_evaluation": True,
                                           "no_ablation_training": True,
                                           "no_final_held_out_evaluation": True},
    }
    return {**core, "protocol_sha256": protocol_hash(core)}


def verify_protocol(path: Path, root: Path) -> dict[str, Any]:
    protocol = json.loads(path.read_bytes())
    core = {key: value for key, value in protocol.items() if key != "protocol_sha256"}
    if protocol_hash(core) != protocol["protocol_sha256"]:
        raise ValueError("Phase 5B canonical protocol hash mismatch")
    current_source = source_inventory(root)
    if current_source != protocol["source_inventory"]:
        raise ValueError("Source inventory changed after protocol freeze")
    options = read_phase5b_config(root)
    _, train, validation, data = checked_cohorts(root, options)
    if data["manifest_sha256"] != protocol["data"]["manifest_sha256"]:
        raise ValueError("Dataset manifest changed after Phase 5B protocol freeze")
    if ([r["graph_id"] for r in train] != protocol["data"]["training_ids"]
            or [r["graph_id"] for r in validation] != protocol["data"]["validation_ids"]):
        raise ValueError("Training or validation IDs changed after Phase 5B protocol freeze")
    for name, expected in protocol["configuration_files_sha256"].items():
        if digest_file(root / name) != expected:
            raise ValueError(f"Configuration or teacher artifact changed after freeze: {name}")
    stack = software_stack()
    verify_approved_software_stack(stack, options)
    if stack != protocol["software_stack"]:
        raise ValueError("Python, PyTorch, PyG, dependency, or CPU-thread environment changed after freeze")
    teacher_path = root / protocol["imitation"]["training_file"]
    index_path = root / protocol["imitation"]["graph_index_file"]
    if (digest_file(teacher_path) != protocol["imitation"]["training_file_sha256"]
            or digest_file(index_path) != protocol["imitation"]["graph_index_sha256"]):
        raise ValueError("Frozen imitation teacher data changed after protocol freeze")
    return protocol


def load_teacher_examples(path: Path, graph_index_path: Path, train_rows: list[dict],
                          bundle: Path, config: PartitionConfig, store: GraphStore):
    """Load immutable training decisions and populate only training graph topology."""
    from graph_partitioning.data.teacher import TeacherExample

    index = json.loads(graph_index_path.read_bytes())
    train_by_id = {row["graph_id"]: row for row in train_rows}
    graph_ids = index["graph_ids"]
    if set(graph_ids) != set(train_by_id) or len(graph_ids) != len(train_by_id):
        raise ValueError("Teacher graph index does not match the full training split")
    for graph_id in graph_ids:
        row = train_by_id[graph_id]
        graph = prepare_instance(bundle, row)
        env = GraphPartitionEnv(graph, tolerance=config.tolerance,
                                mask_overload=config.mask_overload)
        obs, info = env.reset(seed=11, options={"node_order": index["graph_orders"][graph_id]})
        store.snapshot(graph_id, obs, info["node_order"])
    examples = []
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            graph_id = row["graph_id"]
            if graph_id not in train_by_id:
                raise ValueError(f"Teacher decision is outside the training manifest: {graph_id}")
            order = tuple(map(int, index["graph_orders"][graph_id]))
            state = DecisionState(graph_id, np.asarray(row["assignment"], dtype=np.int8).tobytes(),
                                  int(row["current_node"]),
                                  tuple(map(int, row["partition_loads"])),
                                  float(row["remaining_fraction"]),
                                  tuple(map(int, row["assigned_neighbor_counts"])),
                                  bytes(row["action_mask"]), order)
            action = int(row["teacher_action"])
            if state.terminal or not state.action_mask[action]:
                raise ValueError("Frozen teacher action is invalid under its recorded mask")
            identity = (graph_id, state.current_node)
            if identity in seen:
                raise ValueError(f"Duplicate frozen teacher decision: {identity}")
            seen.add(identity)
            examples.append(TeacherExample(state, action))
    if len(examples) != 51000:
        raise ValueError(f"Expected 51,000 frozen training decisions, found {len(examples)}")
    return examples
