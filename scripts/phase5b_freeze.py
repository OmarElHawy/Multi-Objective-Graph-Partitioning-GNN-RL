"""Prepare the training-only Greedy teacher data and freeze Phase 5B."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from _dataset_cli import ROOT
from graph_partitioning.agents.phase5b import (
    _teacher_objective, checked_cohorts, make_protocol, make_teacher_dataset,
    read_phase5b_config, verify_protocol,
)
from graph_partitioning.agents.training import model_config
from graph_partitioning.data.preprocess import load_config
from graph_partitioning.data.serialization import json_bytes
from graph_partitioning.data.teacher import frozen_teacher
from graph_partitioning.evaluation.objective import ObjectiveWeights
from graph_partitioning.utils.seed import seed_everything


def atomic_new(path: Path, body: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite frozen Phase 5B artifact: {path}")
    scratch = path.with_name(path.name + ".tmp")
    scratch.write_bytes(body)
    scratch.replace(path)


def create_handoff(protocol: dict, teacher: dict) -> None:
    path = ROOT / "PHASE5B_HANDOFF.md"
    if not path.exists() or "<!-- phase5b-pre-run-handoff -->" not in path.read_text(encoding="utf-8"):
        raise FileExistsError(f"Refusing to replace anything other than the reviewed pre-run handoff: {path}")
    methods = protocol["methods"]
    seeds = protocol["training_seeds"]
    pending = [f"{method}-seed-{seed}" for seed in seeds for method in methods]
    text = f"""# Phase 5B handoff

## Frozen protocol

Protocol: `results/phase5b/protocol.json`

Protocol SHA-256: `{protocol['protocol_sha256']}`

Full training pool: {len(protocol['data']['training_ids'])} manifest graphs. Full validation cohort: {len(protocol['data']['validation_ids'])} manifest graphs. Reserved learned-policy evaluation splits remain unused.

Training stack: Python {protocol['software_stack']['python']}, PyTorch {protocol['software_stack']['torch']}, PyG {protocol['software_stack']['pyg']}, CPU with {protocol['device_policy']['cpu_threads']} threads.

The frozen Greedy teacher coefficient is {teacher['teacher_coefficient']}. Training decisions are stored once in `{teacher['training_file']}` with SHA-256 `{teacher['training_file_sha256']}`. The exact supervised budget is {teacher['optimizer_updates_per_seed']} updates per seed and {teacher['sampled_examples_per_seed']} sampled examples ({teacher['effective_dataset_passes']:.6f} effective dataset passes).

## Preflight

The Phase 5A scientific audit is `results/phase5b/preflight-audit.json`. No material implementation defect invalidating Phase 5A results was found. Identical initial objectives were verified as exact partition-label swaps on all 180 validation graphs. GraphSAGE Q-value calibration remains a measured diagnostic concern; no algorithm or architecture change was made.

Protected Phase 0–5A artifact inventory: 1,648 files, all SHA-256 checks matched before changes. Original assignment and master plan were not modified.

## Current task

The protocol is frozen and verified. No Phase 5B training run has started. The next action is to execute the 15-run matrix sequentially, preserving every run and updating the ledger and handoff after each attempt.

## Run matrix

Pending run IDs: {', '.join(pending)}.

DQN budget per run: {protocol['dqn']['environment_steps_per_seed']} environment transitions and {protocol['dqn']['expected_learner_updates']} learner updates, with checkpoints at {protocol['dqn']['checkpoint_steps']}.

Imitation budget per run: {teacher['optimizer_updates_per_seed']} supervised optimizer updates, with checkpoints at {teacher['checkpoint_updates']}.

Each run has a maximum of {protocol['dqn']['max_seconds_per_run']} seconds. Aggregate Phase 5B learned-method compute cap: {protocol['dqn']['aggregate_compute_cap_seconds']} seconds. Runs use the restart-only policy and are initialized from the original training seed.

## Artifact locations

- Run directories and checkpoints: `experiments/phase5b/`
- Frozen teacher dataset: `{teacher['training_file']}`
- Protocol and provenance: `results/phase5b/protocol.json`
- Training compute ledger: `results/phase5b/compute-ledger.jsonl`
- Validation and checkpoint registry: `results/phase5b/`
- Preflight report: `results/phase5b/preflight-audit.json`

## Recovery rule

Before starting or retrying a run, inspect this handoff, the compute ledger, and existing run summaries. Never overwrite completed artifacts. A failed or interrupted run remains recorded and incomplete; any retry starts from its original seed in a new attempt directory. No test, exact benchmark, larger-size, or SNAP learned-policy evaluation is permitted in Phase 5B.
"""
    scratch = path.with_name(path.name + ".tmp")
    scratch.write_text(text, encoding="utf-8")
    scratch.replace(path)


def main() -> None:
    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    options = read_phase5b_config(ROOT)
    torch.set_num_threads(options["cpu_threads"])
    seed_everything(11, torch.device("cpu"))
    bundle, train_rows, validation_rows, identities = checked_cohorts(ROOT, options)
    experiment = load_config(ROOT / "configs/experiments.yaml")
    defaults = load_config(ROOT / "configs/default.yaml")
    objective_config = load_config(ROOT / "configs/default.yaml")
    _, partition_config, _ = model_config("graphsage_dqn", "full", experiment, defaults,
                                           objective_config)
    teacher_artifact = ROOT / "results/phase3/tuning/selection.json"
    teacher = frozen_teacher(teacher_artifact, bundle)
    teacher_path = ROOT / "experiments/phase5b/teacher/train-decisions.jsonl"
    teacher_started = time.perf_counter()
    teacher_summary = make_teacher_dataset(ROOT, bundle, train_rows, partition_config,
                                           teacher, options, teacher_path)
    teacher_data_seconds = time.perf_counter() - teacher_started
    train_teacher_started = time.perf_counter()
    train_score = _teacher_objective(ROOT, bundle, train_rows, partition_config,
                                     float(teacher["coefficient"]), 60000)
    teacher_training_evaluation_seconds = time.perf_counter() - train_teacher_started
    validation_teacher_started = time.perf_counter()
    validation_score = _teacher_objective(ROOT, bundle, validation_rows, partition_config,
                                          float(teacher["coefficient"]),
                                          options["validation"]["evaluation_seed"])
    teacher_validation_evaluation_seconds = time.perf_counter() - validation_teacher_started
    protocol = make_protocol(ROOT, teacher_summary, train_score, validation_score)
    protocol_path = ROOT / "results/phase5b/protocol.json"
    atomic_new(protocol_path, json_bytes(protocol))
    verify_protocol(protocol_path, ROOT)
    atomic_new(ROOT / "results/phase5b/source-inventory.json",
               json_bytes(protocol["source_inventory"]))
    atomic_new(ROOT / "results/phase5b/software-environment.json",
               json_bytes(protocol["software_stack"]))
    preparation = {"protocol_sha256": protocol["protocol_sha256"],
                   "started_utc": started_utc,
                   "teacher_dataset_and_index_seconds": teacher_data_seconds,
                   "teacher_training_objective_seconds": teacher_training_evaluation_seconds,
                   "teacher_validation_objective_seconds": teacher_validation_evaluation_seconds,
                   "freeze_total_seconds": time.perf_counter() - started,
                   "teacher_training_graphs": len(train_rows), "teacher_validation_graphs": len(validation_rows)}
    atomic_new(ROOT / "results/phase5b/preparation-metadata.json", json_bytes(preparation))
    create_handoff(protocol, teacher_summary)
    print(json.dumps({"protocol": protocol_path.relative_to(ROOT).as_posix(),
                      "protocol_sha256": protocol["protocol_sha256"],
                      "training_graphs": len(train_rows), "validation_graphs": len(validation_rows),
                      "teacher": teacher_summary, "teacher_train_objective": train_score,
                      "teacher_validation_objective": validation_score,
                      "training_ids_sha256": identities["training_manifest_sha256"],
                      "validation_ids_sha256": identities["validation_manifest_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
