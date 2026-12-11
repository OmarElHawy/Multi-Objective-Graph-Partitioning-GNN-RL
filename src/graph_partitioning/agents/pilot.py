"""Prespecified Phase 5A cohorts, experiment provenance and run policy."""

import hashlib
import importlib.metadata
import json
import platform
import random
import subprocess
from collections import defaultdict
from pathlib import Path

import torch

from graph_partitioning.data.preprocess import load_config
from graph_partitioning.data.serialization import json_hash
from graph_partitioning.data.teacher import per_cell
from graph_partitioning.evaluation.runner import select_records


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stack() -> dict:
    packages = {p.metadata["Name"].lower(): p.version
                for p in importlib.metadata.distributions() if p.metadata.get("Name")}
    return {"python": platform.python_version(), "torch": str(torch.__version__),
            "cuda_runtime": torch.version.cuda, "packages": dict(sorted(packages.items()))}


def source_identity(root):
    sources = sorted(path for directory, pattern in (("src", "*.py"), ("configs", "*.yaml"))
                     for path in (root / directory).rglob(pattern))
    sources.extend(sorted((root / "scripts").glob("*train*.py")))
    files = {path.relative_to(root).as_posix(): digest(path) for path in sources}
    try:
        git = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, timeout=5)
        dirty = bool(git.stdout) if git.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        dirty = None
    return {"source_sha256": json_hash(files), "git_dirty": dirty}


def make_cohorts(config_path: Path, bundle: Path) -> tuple[dict, list, list]:
    experiment = load_config(config_path)
    options = load_config(config_path.parent / "phase5a.yaml")
    cells = defaultdict(list)
    for row in select_records(bundle, "train", allowed_splits={"train"}):
        cells[row["family"], row["nodes"]].append(row)
    expected = {(family, n) for family in experiment["synthetic"]["family_order"]
                for n in experiment["synthetic"]["node_sizes"]}
    if set(cells) != expected:
        raise ValueError("Pilot requires exactly the nine approved training cells")
    rng = random.Random(options["subset_seed"])
    per_group = experiment["budgets"]["pilot"]["graphs_per_family_size"]
    training = [row for cell in sorted(cells)
                for row in rng.sample(sorted(cells[cell], key=lambda item: item["graph_id"]), per_group)]
    val = select_records(bundle, "validation", allowed_splits={"validation"})
    if {(r["family"], r["nodes"]) for r in val} != expected or len(val) != 180:
        raise ValueError("Expected complete 180-graph validation cohort")
    monitor = per_cell(val, options["monitor_graphs_per_family_size"])
    ids = [row["graph_id"] for row in training]
    manifest = {"subset_selection_seed": options["subset_seed"], "training_ids": ids,
                "training_subset_sha256": json_hash(ids),
                "monitor_ids": [row["graph_id"] for row in monitor],
                "validation_ids": [row["graph_id"] for row in val],
                "validation_records_sha256": json_hash(val),
                "manifest_sha256": digest(bundle / "graphs.jsonl")}
    return manifest, training, monitor


def protocol_core(config_path, cohort):
    experiment = load_config(config_path)
    names = {"experiment": config_path, "phase5a": config_path.parent / "phase5a.yaml",
             "training": config_path.parent / experiment["training_config"],
             "defaults": config_path.parent / experiment["defaults"],
             "common_objective": config_path.parent / experiment["evaluation"]["common_objective_config"]}
    configurations = json.loads(json.dumps({name: load_config(path) for name, path in names.items()}))
    return {"cohort": cohort, "configurations": configurations,
            "configuration_files_sha256": {name: digest(path) for name, path in names.items()},
            "training_seeds": experiment["seeds"]["training"][:experiment["budgets"]["pilot"]["seed_count"]],
            "resume_policy": "restart_from_original_seed", "checkpoint_ranking":
            ["feasible_rate_desc", "mean_objective_asc", "earliest_point"]}


def verify_protocol(path, core, device, profile_mode, source, teacher):
    protocol = json.loads(path.read_bytes())
    payload = {key: value for key, value in protocol.items() if key != "protocol_sha256"}
    if (protocol["protocol_sha256"] != json_hash(payload) or
            any(protocol[key] != value for key, value in core.items()) or
            protocol["device"] != str(device) or protocol["stack"] != stack() or
            protocol["source_sha256"] != source or protocol["teacher_sha256"] != digest(teacher)
            or profile_mode != "normal"):
        raise ValueError("Pilot execution must match the frozen protocol, software stack and device")
    return protocol["protocol_sha256"]


def checkpoint_rank(row):
    return -row["feasible_rate"], row["objective"], row["point"]


def require_fresh_pilot(preset, variant, resume):
    if preset in {"pilot", "benchmark"} and (resume is not None or variant != "full"):
        raise ValueError("Phase 5A requires a fresh run from the original seed with the full variant")
