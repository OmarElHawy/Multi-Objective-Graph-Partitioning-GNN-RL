"""Small, isolated utilities for the approved Phase 5C improvements."""

from __future__ import annotations

import random
from dataclasses import replace
from pathlib import Path
from typing import Sequence

import numpy as np

from graph_partitioning.models.inputs import DecisionState
from graph_partitioning.data.preprocess import load_config
from graph_partitioning.data.serialization import json_hash
from graph_partitioning.agents.phase5b import source_inventory

from .replay_buffer import Transition


VARIANTS = ("graphsage_double_dqn", "graphsage_label_swap")
PHASE5B_PROTOCOL_SHA256 = "098a205b730b8de726a2415dc58658fda816ef7b81bc43e421b252f1f873c7d7"


def read_phase5c_config(root: Path) -> dict:
    return load_config(root / "configs/phase5c.yaml")


def phase5c_run_matrix(config: dict) -> list[dict]:
    variants = list(config["variants"])
    seeds = list(config["training_seeds"])
    if variants != list(VARIANTS) or len(set(seeds)) != len(seeds):
        raise ValueError("Phase 5C requires its two prespecified variants and unique seeds")
    return [{"variant": variant, "seed": seed} for variant in variants for seed in seeds]


def expected_dqn_updates(steps: int, warmup: int = 1000, interval: int = 4) -> int:
    if steps < 0 or warmup < 0 or interval < 1:
        raise ValueError("Invalid DQN schedule")
    return max(0, steps - warmup) // interval


def protocol_hash(payload: dict) -> str:
    return json_hash(payload)


def verify_phase5c_protocol(path: Path, root: Path, *,
                            allow_posttraining_evaluation_patch: bool = False) -> dict:
    import json

    protocol = json.loads(path.read_bytes())
    body = {key: value for key, value in protocol.items() if key != "protocol_sha256"}
    if protocol.get("protocol_sha256") != protocol_hash(body):
        raise ValueError("Phase 5C protocol hash does not match its canonical content")
    if protocol.get("phase") != "phase5c" or protocol.get("phase5b_protocol_sha256") != PHASE5B_PROTOCOL_SHA256:
        raise ValueError("Phase 5C must bind to the frozen Phase 5B protocol")
    current = source_inventory(root)
    frozen = protocol.get("source_inventory")
    if frozen != current:
        if not allow_posttraining_evaluation_patch:
            raise ValueError("Phase 5C source inventory changed after protocol freeze")
        attestation_path = root / "results/phase5c/evaluation-code-attestation.json"
        attestation = json.loads(attestation_path.read_bytes())
        changed = sorted(set(frozen["files"]) | set(current["files"]))
        changed = [name for name in changed if frozen["files"].get(name) != current["files"].get(name)]
        allowed = {
            "src/graph_partitioning/agents/phase5c.py",
            "scripts/phase5c_evaluate.py", "scripts/phase5c_diagnostics.py", "scripts/phase5c_analyze.py",
            "scripts/phase5c_package_review.py", "scripts/phase5c_run_matrix.py",
            "tests/test_phase5c_algorithms.py",
            "tests/test_phase5c_reporting.py",
        }
        if (attestation.get("protocol_sha256") != protocol.get("protocol_sha256")
                or attestation.get("frozen_source_inventory_sha256") != frozen.get("sha256")
                or attestation.get("source_inventory") != current
                or attestation.get("changed_paths") != changed
                or not set(changed).issubset(allowed)
                or attestation.get("post_training_evaluation_only") is not True
                or attestation.get("all_training_runs_completed_before_patch") is not True):
            raise ValueError("Post-training evaluation-code attestation is missing or does not match the source changes")
    config_bytes = (root / "configs/phase5c.yaml").read_bytes()
    import hashlib
    if hashlib.sha256(config_bytes).hexdigest() != protocol.get("configuration_sha256"):
        raise ValueError("Phase 5C configuration changed after protocol freeze")
    return protocol


def swap_partition_labels(state: DecisionState) -> DecisionState:
    """Return a fresh state with the two partition labels swapped."""
    assignment = np.frombuffer(state.assignment, dtype=np.int8).copy()
    if not np.isin(assignment, (-1, 0, 1)).all():
        raise ValueError("Partition-label augmentation only supports labels -1, 0, and 1")
    original = assignment.copy()
    assignment[original == 0] = 1
    assignment[original == 1] = 0
    if len(state.action_mask) != 2:
        raise ValueError("Partition-label augmentation requires exactly two actions")
    return replace(state, assignment=assignment.tobytes(),
                   partition_loads=state.partition_loads[::-1],
                   assigned_neighbor_counts=state.assigned_neighbor_counts[::-1],
                   action_mask=state.action_mask[::-1])


def swap_transition_labels(transition: Transition) -> Transition:
    """Transform both states and the chosen action without mutating replay data."""
    if transition.action not in (0, 1):
        raise ValueError("Partition-label augmentation requires a binary action")
    return Transition(state=swap_partition_labels(transition.state),
                      action=1 - transition.action, reward=transition.reward,
                      next_state=swap_partition_labels(transition.next_state),
                      terminated=transition.terminated, truncated=transition.truncated)


def augment_transitions(transitions: Sequence[Transition], rng: random.Random,
                        probability: float = 0.5) -> list[Transition]:
    """Independently swap sampled transitions using a dedicated RNG stream."""
    if not 0.0 <= probability <= 1.0:
        raise ValueError("Augmentation probability must be in [0, 1]")
    return [swap_transition_labels(item) if rng.random() < probability else item
            for item in transitions]
