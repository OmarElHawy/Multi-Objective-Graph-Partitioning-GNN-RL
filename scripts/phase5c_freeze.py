"""Freeze Phase 5C inputs, protocol, provenance, and run matrix before training."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import torch

from _dataset_cli import ROOT
from graph_partitioning.agents.dqn import DQNAgent, DQNConfig
from graph_partitioning.agents.phase5b import (
    checked_cohorts, parameter_sha256, read_phase5b_config, sample_episode_graph,
    software_stack, source_inventory, verify_approved_software_stack, protocol_hash as phase5b_protocol_hash,
)
from graph_partitioning.agents.phase5c import (
    PHASE5B_PROTOCOL_SHA256, VARIANTS, expected_dqn_updates, phase5c_run_matrix,
    protocol_hash, read_phase5c_config,
)
from graph_partitioning.agents.training import model_config
from graph_partitioning.data.preprocess import load_config
from graph_partitioning.data.serialization import json_bytes, json_hash
from graph_partitioning.data.teacher import per_cell
from graph_partitioning.models.q_network import ModelSpec
from graph_partitioning.utils.seed import seed_everything


PHASE5C = ROOT / "results/phase5c"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_write(path: Path, payload: bytes, *, refuse_existing: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if refuse_existing and path.exists():
        raise FileExistsError(f"Refusing to overwrite frozen Phase 5C artifact: {path}")
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)


def graph_step_sequence(training_rows: list[dict], seed: int, budget: int) -> dict:
    rng = random.Random(seed)
    step_ids, episodes = [], []
    while len(step_ids) < budget:
        row = sample_episode_graph(rng, training_rows)
        count = min(int(row["nodes"]), budget - len(step_ids))
        step_ids.extend([row["graph_id"]] * count)
        episodes.append({"graph_id": row["graph_id"], "steps": count,
                         "complete": count == int(row["nodes"])})
    return {"graph_sequence_sha256": hashlib.sha256("\n".join(step_ids).encode("utf-8")).hexdigest(),
            "episode_graphs": episodes,
            "unique_graphs_visited": len(set(step_ids)),
            "incomplete_final_episode": not episodes[-1]["complete"],
            "incomplete_final_episode_graph_id": episodes[-1]["graph_id"] if not episodes[-1]["complete"] else None}


def initial_model_hashes(seeds: list[int], experiment: dict, defaults: dict, common: dict, hyper: dict) -> dict:
    method, _, _ = model_config("graphsage_dqn", "full", experiment, defaults, common)
    spec = ModelSpec(method, **hyper["graphsage"])
    config = DQNConfig(**hyper["dqn"])
    hashes = {}
    for seed in seeds:
        seed_everything(seed, torch.device("cpu"))
        agent = DQNAgent(spec, config, "cpu", seed + 1)
        hashes[str(seed)] = parameter_sha256(agent.online.state_dict())
    return hashes


def verify_frozen_phase5b(root: Path) -> dict:
    """Verify Phase 5B against its immutable source snapshot, not Phase 5C edits."""
    protocol_path = root / "results/phase5b/protocol.json"
    archive_path = root / "PHASE5B_REPRODUCIBILITY_SNAPSHOT.zip"
    protocol = json.loads(protocol_path.read_bytes())
    core = {key: value for key, value in protocol.items() if key != "protocol_sha256"}
    if phase5b_protocol_hash(core) != protocol.get("protocol_sha256"):
        raise ValueError("Frozen Phase 5B canonical protocol hash mismatch")
    expected_inventory = protocol["source_inventory"]
    if json_hash(expected_inventory["files"]) != expected_inventory["sha256"]:
        raise ValueError("Frozen Phase 5B source inventory hash mismatch")
    with zipfile.ZipFile(archive_path, "r") as archive:
        archived_protocol = json.loads(archive.read("results/phase5b/protocol.json"))
        archived_inventory = json.loads(archive.read("results/phase5b/source-inventory.json"))
        if archived_protocol != protocol or archived_inventory != expected_inventory:
            raise ValueError("Phase 5B reproducibility snapshot does not contain the frozen protocol and inventory")
        for relative, expected_hash in expected_inventory["files"].items():
            try:
                payload = archive.read(relative)
            except KeyError as exc:
                raise ValueError(f"Phase 5B snapshot is missing source file {relative}") from exc
            if hashlib.sha256(payload).hexdigest() != expected_hash:
                raise ValueError(f"Phase 5B snapshot source hash mismatch: {relative}")
    options = read_phase5b_config(root)
    stack = software_stack()
    verify_approved_software_stack(stack, options)
    if stack != protocol["software_stack"]:
        raise ValueError("Software stack differs from the frozen Phase 5B stack")
    for relative, expected_hash in protocol["configuration_files_sha256"].items():
        if sha256_file(root / relative) != expected_hash:
            raise ValueError(f"Frozen Phase 5B configuration or teacher artifact changed: {relative}")
    for key, field in (("training_file", "training_file_sha256"),
                       ("graph_index_file", "graph_index_sha256")):
        relative = protocol["imitation"][key]
        if sha256_file(root / relative) != protocol["imitation"][field]:
            raise ValueError(f"Frozen Phase 5B teacher artifact changed: {relative}")
    return protocol


def main() -> None:
    protocol_path = PHASE5C / "protocol.json"
    if protocol_path.exists():
        raise FileExistsError("Phase 5C protocol already exists; do not overwrite a frozen protocol")
    superseded_path = PHASE5C / "protocol-pre-runner-fix.json"
    superseded = json.loads(superseded_path.read_bytes()) if superseded_path.exists() else None
    options = read_phase5c_config(ROOT)
    torch.set_num_threads(options["cpu_threads"])
    base_protocol = verify_frozen_phase5b(ROOT)
    if base_protocol["protocol_sha256"] != PHASE5B_PROTOCOL_SHA256:
        raise ValueError("Frozen Phase 5B protocol hash differs from the approved value")
    _, training_rows, validation_rows, identities = checked_cohorts(ROOT, read_phase5b_config(ROOT))
    if len(training_rows) != 900 or len(validation_rows) != 180:
        raise ValueError("Phase 5C requires the original 900/180 train/validation cohorts")
    experiment_path = ROOT / "configs/experiments.yaml"
    experiment = load_config(experiment_path)
    defaults = load_config(ROOT / "configs/default.yaml")
    common = load_config(ROOT / "configs" / experiment["evaluation"]["common_objective_config"])
    hyper = load_config(ROOT / "configs" / experiment["training_config"])
    registry = json.loads((ROOT / "results/phase5b/checkpoint-registry.json").read_bytes())
    training_diagnostics = list(csv.DictReader(
        (ROOT / "results/phase5b/diagnostics/training_diagnostics.csv").open(
            newline="", encoding="utf-8-sig")))
    dqn = options["dqn"]
    updates = expected_dqn_updates(dqn["environment_steps_per_seed"], hyper["dqn"]["warmup_transitions"],
                                   hyper["dqn"]["update_every_environment_steps"])
    if updates != dqn["expected_learner_updates"]:
        raise ValueError("Configured Phase 5C learner-update count does not match the approved schedule")
    source = source_inventory(ROOT)
    atomic_write(PHASE5C / "source-inventory.json", json_bytes(source), refuse_existing=True)
    seeds = options["training_seeds"]
    graph_sequences = {str(seed): graph_step_sequence(training_rows, seed, dqn["environment_steps_per_seed"])
                       for seed in seeds}
    p5b_sequences = {}
    for seed in seeds:
        rows = [row for row in training_diagnostics
                if row["method"] in {"graphsage_dqn", "mlp_dqn"} and int(row["seed"]) == seed]
        by_method = {row["method"]: row["graph_sampling_sequence_sha256"] for row in rows}
        if set(by_method) != {"graphsage_dqn", "mlp_dqn"} or len(set(by_method.values())) != 1:
            raise ValueError(f"Phase 5B matched graph sequence is inconsistent for seed {seed}")
        if graph_sequences[str(seed)]["graph_sequence_sha256"] != by_method["graphsage_dqn"]:
            raise ValueError(f"Phase 5C graph sequence does not reproduce Phase 5B for seed {seed}")
        p5b_sequences[str(seed)] = by_method
    model_hashes = initial_model_hashes(seeds, experiment, defaults, common, hyper)
    phase5b_initial = {}
    for seed in seeds:
        row = next(candidate for candidate in registry["candidates"]
                   if candidate["method"] == "graphsage_dqn" and candidate["seed"] == seed
                   and candidate["point"] == 0)
        phase5b_initial[str(seed)] = row["parameter_sha256"]
        if model_hashes[str(seed)] != phase5b_initial[str(seed)]:
            raise ValueError(f"Phase 5C initial GraphSAGE parameters differ from Phase 5B seed {seed}")
    val_monitor = per_cell(validation_rows, options["validation"]["monitor_graphs_per_family_size"])
    smoke = [json.loads((PHASE5C / f"smoke/{variant}.json").read_bytes()) for variant in VARIANTS]
    for result in smoke:
        if (result["split"] != "train" or result["environment_steps"] != options["smoke"]["environment_steps_per_variant"]
                or result["learner_updates"] != options["smoke"]["learner_updates_expected"]
                or result["weights_reused_for_full_run"]):
            raise ValueError(f"Phase 5C development smoke check is incomplete or not training-only: {result['variant']}")
    payload = {
        "schema_version": 1,
        "phase": "phase5c",
        "protocol_revision": 2 if superseded else 1,
        "supersedes_protocol_sha256": superseded.get("protocol_sha256") if superseded else None,
        "revision_reason": ("Corrected the run-matrix progress callback signature after an interrupted, incomplete attempt."
                            if superseded else None),
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase5b_protocol_sha256": base_protocol["protocol_sha256"],
        "phase5b_source_inventory_sha256": base_protocol["source_inventory"]["sha256"],
        "configuration_sha256": sha256_file(ROOT / "configs/phase5c.yaml"),
        "source_inventory": source,
        "software_stack": software_stack(),
        "device_policy": {"device": options["device"], "cpu_threads": options["cpu_threads"],
                          "profile_mode": options["profile_mode"], "cuda_training": False},
        "data": {"manifest_sha256": identities["manifest_sha256"],
                 "training_manifest_sha256": identities["training_manifest_sha256"],
                 "validation_manifest_sha256": identities["validation_manifest_sha256"],
                 "training_ids_sha256": json_hash(identities["training_ids"]),
                 "validation_ids_sha256": json_hash(identities["validation_ids"]),
                 "training_ids": identities["training_ids"],
                 "validation_ids": identities["validation_ids"],
                 "training_count": len(training_rows), "validation_count": len(validation_rows),
                 "reserved_manifest_split_counts": identities["reserved_manifest_split_counts"]},
        "validation": {"monitor_graph_ids": [row["graph_id"] for row in val_monitor],
                       "evaluation_seed": options["validation"]["evaluation_seed"],
                       "selection_order": options["checkpoint_selection"]["ranking"],
                       "all_candidate_graph_count": len(validation_rows)},
        "training_seeds": seeds,
        "variants": options["variants"],
        "run_matrix": phase5c_run_matrix(options),
        "model": {"spec": {"method": "graphsage_dqn", **hyper["graphsage"]},
                  "dqn": hyper["dqn"],
                  "environment_steps_per_seed": dqn["environment_steps_per_seed"],
                  "expected_learner_updates": updates,
                  "target_sync_updates": dqn["target_sync_updates"],
                  "checkpoint_steps": dqn["checkpoint_steps"],
                  "common_objective": defaults["objective"],
                  "node_order": defaults["environment"]["node_order"],
                  "partitions": defaults["problem"]["partitions"],
                  "unit_node_loads_and_unit_edge_weights": True},
        "graph_sampling": {"policy": options["training_pool"]["policy"],
                           "rng": options["training_pool"]["sequence_rng"],
                           "matched_sequences_by_seed": graph_sequences,
                           "phase5b_reference_sequence_hashes": p5b_sequences,
                           "same_graph_sequence_within_matched_seed": True},
        "initial_model_hashes": model_hashes,
        "phase5b_initial_model_hashes": phase5b_initial,
        "development_smoke_checks": smoke,
        "restart_policy": "restart_incomplete_runs_from_original_seed; no checkpoint resume",
        "reserved_learned_evaluation_splits": options["reserved_evaluation_splits"],
        "compute_caps": {"seconds_per_run": dqn["max_seconds_per_run"],
                         "aggregate_seconds": dqn["aggregate_compute_cap_seconds"],
                         "smoke_seconds_per_variant": options["smoke"]["max_seconds_per_variant"]},
        "checkpoint_identity_policy": "SHA-256 content hash and parameter hash per checkpoint",
        "metric_evaluation_policy": "All candidate checkpoints evaluated deterministically on the same 180 validation graph IDs.",
    }
    payload["protocol_sha256"] = protocol_hash(payload)
    atomic_write(protocol_path, json_bytes(payload), refuse_existing=True)
    with (PHASE5C / "run-matrix.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["variant", "seed", "status", "attempt", "run_id",
                                                    "environment_steps", "learner_updates", "training_seconds"])
        writer.writeheader()
        for item in payload["run_matrix"]:
            writer.writerow({**item, "status": "pending", "attempt": 0, "run_id": "",
                             "environment_steps": 0, "learner_updates": 0, "training_seconds": 0.0})
    ledger = PHASE5C / "compute-ledger.jsonl"
    if not ledger.exists():
        atomic_write(ledger, json_bytes({"event": "protocol_frozen", "protocol_sha256": payload["protocol_sha256"],
                                         "training_compute_seconds": 0,
                                         "at_utc": datetime.now(timezone.utc).isoformat()}))
    else:
        with ledger.open("ab") as stream:
            if superseded:
                stream.write(json_bytes({"event": "protocol_superseded",
                                         "protocol_sha256": superseded["protocol_sha256"],
                                         "superseded_protocol_sha256": superseded["protocol_sha256"],
                                         "superseded_by_protocol_sha256": payload["protocol_sha256"],
                                         "reason": payload["revision_reason"],
                                         "at_utc": datetime.now(timezone.utc).isoformat()}))
            stream.write(json_bytes({"event": "protocol_frozen", "protocol_sha256": payload["protocol_sha256"],
                                     "supersedes_protocol_sha256": payload["supersedes_protocol_sha256"],
                                     "training_compute_seconds": 0,
                                     "at_utc": datetime.now(timezone.utc).isoformat()}))
    with ledger.open("ab") as stream:
        for result in smoke:
            stream.write(json_bytes({"event": "finished", "task": "smoke", "variant": result["variant"],
                                     "seed": result["seed"], "status": "completed",
                                     "actual_wall_seconds": result["training_seconds"],
                                     "environment_steps": result["environment_steps"],
                                     "learner_updates": result["learner_updates"],
                                     "protocol_sha256": payload["protocol_sha256"],
                                     "weights_reused_for_full_run": False}))
    handoff = f"""# Phase 5C handoff

## Frozen protocol

- Protocol: `results/phase5c/protocol.json`
- Protocol SHA-256: `{payload['protocol_sha256']}`
- Phase 5B protocol SHA-256: `{base_protocol['protocol_sha256']}`
- Training pool: 900 training graphs; validation cohort: 180 validation graphs.
- Variants: GraphSAGE-Double DQN and GraphSAGE-DQN with partition-label replay augmentation.
- DQN budget: 30,000 environment steps and 7,250 learner updates per run.
- Device: CPU, {options['cpu_threads']} threads; restart-only recovery.
- Reserved learned-policy splits: test, exact benchmark, size generalization, and SNAP.

## Current task

The scientific preflight audit found reporting interpretation issues only. All 105 Phase 5B checkpoint files, parameter hashes, model specs, and checkpoint-payload counters were verified. No Phase 5B outputs were changed.

Development-only smoke checks completed for both variants: 1,200 environment steps and 50 learner updates each on training graph `{smoke[0]['graph_id']}`. The weights were discarded.

Exact next action: launch the frozen ten-run Phase 5C training matrix.

## Run matrix

Pending: {len(payload['run_matrix'])} runs. Completed: none. Full training has not started.

Compute ledger: `results/phase5c/compute-ledger.jsonl`.

"""
    atomic_write(ROOT / "PHASE5C_HANDOFF.md", handoff.encode("utf-8"), refuse_existing=True)
    print(json.dumps({"protocol_sha256": payload["protocol_sha256"],
                      "source_inventory_sha256": source["sha256"],
                      "training_graphs": len(training_rows), "validation_graphs": len(validation_rows),
                      "run_count": len(payload["run_matrix"]), "learner_updates": updates,
                      "initial_hashes_match_phase5b": model_hashes == phase5b_initial,
                      "graph_sequences_match_phase5b": True}, indent=2))


if __name__ == "__main__":
    main()
