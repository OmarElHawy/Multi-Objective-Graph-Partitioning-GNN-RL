"""Narrow attestation for reporting-only source fixes after Phase 5D runs."""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from graph_partitioning.agents.phase5b import source_inventory
from graph_partitioning.agents.phase5d import verify_phase5d_protocol
from graph_partitioning.data.serialization import json_bytes, json_hash


ATTESTATION_RELATIVE_PATH = "results/phase5d/postrun-source-attestation.json"
POSTRUN_ALLOWLIST = frozenset({
    "src/graph_partitioning/agents/phase5d_postrun.py",
    "src/graph_partitioning/agents/phase5d_reporting.py",
    "src/graph_partitioning/evaluation/phase5d.py",
    "scripts/phase5d_analyze.py",
    "scripts/phase5d_attest_postrun.py",
    "scripts/phase5d_diagnostics.py",
    "scripts/phase5d_diagnostics.py",
    "tests/test_phase5d_reporting.py",
})


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _changed_files(frozen: dict[str, str], current: dict[str, str]) -> list[dict[str, Any]]:
    changes = []
    for path in sorted(set(frozen) | set(current)):
        before, after = frozen.get(path), current.get(path)
        if before != after:
            changes.append({"path": path, "before_sha256": before, "after_sha256": after})
    return changes


def _validate_completed_experiments(root: Path, protocol: dict) -> dict[str, int]:
    expected_runs = {(row["variant"], int(row["seed"])) for row in protocol["run_matrix"]}
    matrix_path = root / "results/phase5d/run-matrix.csv"
    with matrix_path.open(newline="", encoding="utf-8") as stream:
        runs = list(csv.DictReader(stream))
    actual_runs = {(row["variant"], int(row["seed"])) for row in runs}
    if actual_runs != expected_runs or len(runs) != len(expected_runs):
        raise ValueError("Postrun analysis requires exactly the frozen completed 20-run matrix")
    if any(row.get("status") != "completed" or int(row.get("environment_steps", -1)) != 30000
           or int(row.get("learner_updates", -1)) != 7250 for row in runs):
        raise ValueError("Postrun analysis requires every DQN run to meet its frozen budget")

    state_path = root / "results/phase5d/validation-evaluation-state.json"
    state = json.loads(state_path.read_bytes())
    if (state.get("protocol_sha256") != protocol["protocol_sha256"]
            or state.get("candidate_group_total") != 140
            or state.get("candidate_groups_completed") != 140
            or state.get("pending_groups") != 0):
        raise ValueError("The frozen validation evaluation did not complete all 140 checkpoint groups")
    registry = json.loads((root / "results/phase5d/checkpoint-registry.json").read_bytes())
    candidates = registry.get("candidates", [])
    if len(candidates) != 140:
        raise ValueError("Checkpoint registry does not contain all 140 candidate checkpoints")

    graph_path = root / "results/phase5d/validation-results.csv"
    with graph_path.open(newline="", encoding="utf-8") as stream:
        outcomes = list(csv.DictReader(stream))
    if len(outcomes) != 140 * 180:
        raise ValueError("Expected exactly 25,200 frozen validation graph outcomes")
    expected_graphs = set(protocol["validation"]["graph_ids"])
    groups: dict[tuple[str, int, int], list[dict[str, str]]] = {}
    for row in outcomes:
        if row.get("split") != "validation" or row.get("graph_id") not in expected_graphs:
            raise ValueError("Postrun outcome contains a non-validation or out-of-cohort graph")
        key = (row["variant"], int(row["seed"]), int(row["point"]))
        groups.setdefault(key, []).append(row)
    expected_groups = {(row["variant"], int(row["seed"]), int(row["point"])) for row in candidates}
    if set(groups) != expected_groups or len(groups) != 140:
        raise ValueError("Graph-level outcomes do not match all registry checkpoint groups")
    for key, rows in groups.items():
        statuses = {row["status"] for row in rows}
        if len(rows) != 180 or {row["graph_id"] for row in rows} != expected_graphs:
            raise ValueError(f"Checkpoint {key} lacks exact validation cohort coverage")
        if not statuses.issubset({"completed_feasible", "completed_infeasible"}):
            raise ValueError(f"Checkpoint {key} has unresolved validation outcomes")
    return {"completed_runs": len(runs), "candidate_groups": len(groups),
            "graph_outcomes": len(outcomes)}


def create_postrun_attestation(root: Path, protocol_path: Path) -> dict[str, Any]:
    protocol = verify_phase5d_protocol(protocol_path, root, check_source=False)
    experiment_counts = _validate_completed_experiments(root, protocol)
    frozen_files = protocol["source_inventory"]["files"]
    current = source_inventory(root)
    changed = _changed_files(frozen_files, current["files"])
    unexpected = sorted({row["path"] for row in changed} - POSTRUN_ALLOWLIST)
    if unexpected:
        raise ValueError(f"Unattested post-freeze source changes are not allowed: {unexpected}")
    for row in changed:
        if row["before_sha256"] != frozen_files.get(row["path"]):
            raise ValueError(f"Frozen source identity cannot be established for {row['path']}")
    if not changed:
        raise ValueError("Expected a documented postrun reporting correction")

    summary_times = [path.stat().st_mtime for path in
                     (root / "experiments/phase5d/runs").rglob("summary.json")]
    evaluation_times = [path.stat().st_mtime for path in
                        (root / "results/phase5d/evaluation-groups").glob("*.json")]
    postrun_times = [(root / row["path"]).stat().st_mtime for row in changed if row["after_sha256"]]
    latest_experiment = max(summary_times + evaluation_times, default=0)
    earliest_patch = min(postrun_times, default=0)
    if earliest_patch <= latest_experiment:
        raise ValueError("Source correction timestamps do not establish postrun-only timing")

    body = {
        "schema_version": 1,
        "phase": "phase5d",
        "protocol_sha256": protocol["protocol_sha256"],
        "frozen_source_inventory_sha256": protocol["source_inventory"]["sha256"],
        "current_source_inventory_sha256": current["sha256"],
        "current_source_inventory": current,
        "changed_source_files": changed,
        "postrun_allowlist": sorted(POSTRUN_ALLOWLIST),
        "training_and_evaluation_completed_before_patch": True,
        "training_or_inference_semantics_changed": False,
        "posttraining_analysis_only": True,
        "reason": "CSV DictReader yields numeric fields as strings; report reconciliation and plotting require explicit numeric coercion.",
        "completion_evidence": experiment_counts,
        "latest_training_or_evaluation_artifact_mtime_utc": datetime.fromtimestamp(
            latest_experiment, timezone.utc).isoformat(),
        "earliest_allowlisted_source_change_mtime_utc": datetime.fromtimestamp(
            earliest_patch, timezone.utc).isoformat(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    attestation = {**body, "attestation_sha256": json_hash(body)}
    path = root / ATTESTATION_RELATIVE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(json_bytes(attestation))
    temp.replace(path)
    return attestation


def verify_phase5d_postrun_protocol(protocol_path: Path, root: Path) -> tuple[dict, dict]:
    protocol = verify_phase5d_protocol(protocol_path, root, check_source=False)
    path = root / ATTESTATION_RELATIVE_PATH
    attestation = json.loads(path.read_bytes())
    body = {key: value for key, value in attestation.items() if key != "attestation_sha256"}
    if json_hash(body) != attestation.get("attestation_sha256"):
        raise ValueError("Postrun source attestation hash mismatch")
    if (attestation.get("protocol_sha256") != protocol["protocol_sha256"]
            or attestation.get("frozen_source_inventory_sha256") != protocol["source_inventory"]["sha256"]):
        raise ValueError("Postrun attestation is tied to a different frozen protocol")
    if (attestation.get("training_and_evaluation_completed_before_patch") is not True
            or attestation.get("training_or_inference_semantics_changed") is not False
            or attestation.get("posttraining_analysis_only") is not True):
        raise ValueError("Postrun attestation scope flags are invalid")

    current = source_inventory(root)
    if current["files"] != attestation["current_source_inventory"].get("files"):
        raise ValueError("Source tree changed after postrun attestation")
    changes = _changed_files(protocol["source_inventory"]["files"], current["files"])
    if changes != attestation.get("changed_source_files"):
        raise ValueError("Current source changes differ from the attested file list")
    allowed = set(attestation.get("postrun_allowlist", []))
    if allowed != POSTRUN_ALLOWLIST or {row["path"] for row in changes} - allowed:
        raise ValueError("Postrun source changes exceed the narrow reporting allowlist")
    counts = _validate_completed_experiments(root, protocol)
    if counts != attestation.get("completion_evidence"):
        raise ValueError("Completed training/evaluation evidence changed after attestation")
    return protocol, attestation
