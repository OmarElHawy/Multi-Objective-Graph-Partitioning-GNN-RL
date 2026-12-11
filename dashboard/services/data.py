"""Validated loaders for frozen Phase 5E artifacts and graph topology."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd

from .paths import project_root, resolve_relative


class DashboardDataError(ValueError):
    """Raised when a required saved artifact is missing or malformed."""


COHORT_TABLES = {
    "test": "test-results.csv",
    "exact": "exact-results.csv",
    "size_generalization": "size-generalization-results.csv",
    "snap": "snap-results.csv",
}
EXTRA_TABLES = (
    "evaluation-matrix.csv",
    "aggregate-results.csv",
    "per-seed-results.csv",
    "family-breakdown.csv",
    "family-size-breakdown.csv",
    "optimality-summary.csv",
    "runtime-summary.csv",
    "ablation-results.csv",
    "reward-sensitivity-results.csv",
    "order-robustness-results.csv",
    "size-breakdown.csv",
    "phase5b-imitation-accuracy.csv",
)
COMPLETED_STATUSES = {"completed_feasible", "completed_infeasible"}


def _phase5e(root: Path) -> Path:
    return root / "results" / "phase5e"


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise DashboardDataError(f"Required file is unavailable: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise DashboardDataError(f"Could not read valid JSON from {path}: {error}") from error
    if not isinstance(value, dict):
        raise DashboardDataError(f"Expected a JSON object in {path}")
    return value


def read_table(path: Path, required: tuple[str, ...] = ()) -> pd.DataFrame:
    if not path.is_file():
        raise DashboardDataError(f"Required result table is unavailable: {path}")
    try:
        frame = pd.read_csv(path, low_memory=False)
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise DashboardDataError(f"Could not read valid CSV from {path}: {error}") from error
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise DashboardDataError(f"{path.name} is missing required columns: {', '.join(missing)}")
    return frame


def load_phase5e_summary(root: Path) -> dict[str, Any]:
    return read_json(_phase5e(root) / "phase5e-summary.json")


def load_protocol(root: Path) -> dict[str, Any]:
    return read_json(_phase5e(root) / "protocol.json")


def load_checkpoint_registry(root: Path) -> dict[str, Any]:
    return read_json(_phase5e(root) / "frozen-checkpoint-registry.json")


def load_cohort_results(root: Path, cohort: str) -> pd.DataFrame:
    if cohort not in COHORT_TABLES:
        raise DashboardDataError(f"Unsupported saved cohort: {cohort}")
    return read_table(
        _phase5e(root) / COHORT_TABLES[cohort],
        ("evaluation_id", "graph_id", "method_key", "status", "common_objective"),
    )


def load_table(root: Path, name: str) -> pd.DataFrame:
    if name not in EXTRA_TABLES:
        raise DashboardDataError(f"Unsupported Phase 5E table: {name}")
    return read_table(_phase5e(root) / name)


def load_evaluation_matrix(root: Path) -> pd.DataFrame:
    return read_table(
        _phase5e(root) / "evaluation-matrix.csv",
        ("evaluation_id", "cohort", "attempted", "expected_graphs", "status"),
    )


def unique_attempt_counts(matrix: pd.DataFrame) -> dict[str, int]:
    """Count canonical matrix attempts, never expanded method aliases."""
    attempts = pd.to_numeric(matrix["attempted"], errors="coerce").fillna(0)
    return {"evaluation_groups": int(len(matrix)),
            "unique_attempts": int(attempts.sum())}


def expanded_reporting_rows(root: Path) -> int:
    return sum(len(load_cohort_results(root, cohort))
               for cohort in COHORT_TABLES if ( _phase5e(root) / COHORT_TABLES[cohort]).exists())


def load_manifest(root: Path) -> dict[str, dict[str, Any]]:
    path = root / "data" / "processed" / "phase1" / "graphs.jsonl"
    if not path.is_file():
        return {}
    records: dict[str, dict[str, Any]] = {}
    try:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                graph_id = row.get("graph_id")
                if isinstance(graph_id, str):
                    records[graph_id] = row
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise DashboardDataError(f"Could not read dataset graph manifest: {error}") from error
    return records


def load_graph(root: Path, graph_id: str, manifest: dict[str, dict[str, Any]] | None = None) -> nx.Graph:
    """Load exact saved topology, or the verified bundled defense example."""
    records = manifest if manifest is not None else load_manifest(root)
    entry = records.get(graph_id)
    if entry:
        relative = entry.get("path")
        if isinstance(relative, str):
            path = resolve_relative(root / "data" / "processed" / "phase1", relative)
            if path.is_file():
                return _read_graph_json(path)
    asset = root / "dashboard" / "assets" / "representative-graph.json"
    metadata_path = root / "dashboard" / "assets" / "representative-metadata.json"
    if graph_id == "test-ba-n100-000" and asset.is_file():
        metadata = read_json(metadata_path)
        if metadata.get("graph_id") != graph_id:
            raise DashboardDataError("Bundled example metadata does not match its graph ID")
        return _read_graph_json(asset)
    raise DashboardDataError(
        f"Topology for {graph_id} is not included. Add the processed graph dataset or use "
        "the bundled representative example."
    )


def _read_graph_json(path: Path) -> nx.Graph:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise DashboardDataError(f"Could not read graph topology {path}: {error}") from error
    if not isinstance(payload, dict) or not isinstance(payload.get("node_loads"), list) or not isinstance(payload.get("edges"), list):
        raise DashboardDataError(f"Graph topology has an invalid schema: {path}")
    graph = nx.Graph()
    for node, load in enumerate(payload["node_loads"]):
        if type(load) is not int or load <= 0:
            raise DashboardDataError(f"Invalid load at node {node} in {path}")
        graph.add_node(node, load=load)
    for row in payload["edges"]:
        if (not isinstance(row, list) or len(row) != 3 or type(row[0]) is not int
                or type(row[1]) is not int or not 0 <= row[0] < row[1] < len(graph)):
            raise DashboardDataError(f"Invalid edge record in {path}: {row!r}")
        graph.add_edge(row[0], row[1], weight=row[2])
    return graph


def graph_ids_with_topology(root: Path, cohort: str, frame: pd.DataFrame | None = None) -> list[str]:
    rows = frame if frame is not None else load_cohort_results(root, cohort)
    ids = rows.loc[rows["assignment"].notna(), "graph_id"].dropna().astype(str).unique().tolist()
    manifest = load_manifest(root)
    available: list[str] = []
    for graph_id in ids:
        try:
            load_graph(root, graph_id, manifest)
        except DashboardDataError:
            continue
        available.append(graph_id)
    return sorted(available)


def load_training_records(root: Path, phase: str, method: str, seed: int, record_type: str) -> pd.DataFrame:
    """Load historical episode/validation JSONL for one selected run only."""
    if phase not in {"phase5b", "phase5c", "phase5d"} or record_type not in {"episodes", "validation", "steps"}:
        raise DashboardDataError("Unsupported training log selection")
    base = root / "experiments" / phase / "runs"
    if not base.exists():
        return pd.DataFrame()
    candidates = list(base.rglob(f"{record_type}.jsonl"))
    matches: list[Path] = []
    for path in candidates:
        try:
            meta_path = path.parent / "metadata.json"
            config_path = path.parent / "config.json"
            meta = read_json(meta_path) if meta_path.exists() else {}
            config = read_json(config_path) if config_path.exists() else {}
        except DashboardDataError:
            continue
        relative = path.relative_to(base)
        if phase == "phase5b":
            found_method = relative.parts[0].rsplit("-seed-", 1)[0]
        elif phase == "phase5c":
            found_method = str(config.get("phase5c_variant", relative.parts[0]))
        else:
            found_method = str(config.get("variant", relative.parts[0]))
        relative_text = "/".join(path.relative_to(base).parts)
        seed_match = re.search(r"(?:^|/)seed-(\d+)(?:/|$)", relative_text)
        if not seed_match and phase == "phase5b":
            seed_match = re.search(r"seed-(\d+)", relative_text)
        found_seed = config.get("seed")
        if found_seed is None and seed_match:
            found_seed = int(seed_match.group(1))
        if found_method == method and str(found_seed) == str(seed):
            matches.append(path)
    if not matches:
        return pd.DataFrame()
    path = sorted(matches)[-1]
    rows: list[dict[str, Any]] = []
    try:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    rows.append(json.loads(line))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise DashboardDataError(f"Could not read training log {path}: {error}") from error
    frame = pd.DataFrame(rows)
    frame.attrs["path"] = str(path.relative_to(root))
    return frame


def list_training_runs(root: Path, phase: str) -> pd.DataFrame:
    """List available historical runs using path metadata, without loading large logs."""
    if phase not in {"phase5b", "phase5c", "phase5d"}:
        return pd.DataFrame(columns=["method", "seed", "phase", "path"])
    base = root / "experiments" / phase / "runs"
    rows: list[dict[str, Any]] = []
    if not base.exists():
        return pd.DataFrame(columns=["method", "seed", "phase", "path"])
    for path in base.rglob("validation.jsonl"):
        rel = path.relative_to(base)
        if phase == "phase5b":
            match = re.search(r"seed-(\d+)", rel.parts[0])
            method = rel.parts[0].rsplit("-seed-", 1)[0]
        else:
            method = rel.parts[0]
            match = re.search(r"seed-(\d+)", "/".join(rel.parts))
            config_path = path.parent / "config.json"
            try:
                config = read_json(config_path)
                method = str(config.get("phase5c_variant", config.get("variant", method)))
            except DashboardDataError:
                pass
        if match:
            rows.append({"method": method, "seed": int(match.group(1)), "phase": phase,
                         "path": str(path.parent.relative_to(root))})
    return pd.DataFrame(rows).drop_duplicates().sort_values(["method", "seed"]).reset_index(drop=True)
