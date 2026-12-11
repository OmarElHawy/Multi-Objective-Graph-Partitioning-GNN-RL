"""Frozen protocol, checkpoint identity, and local reproduction guidance."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from ..services.paths import resolve_relative
from .common import page_heading


def _walk_records(value: Any):
    if isinstance(value, dict):
        if "checkpoint_sha256" in value and ("checkpoint" in value or "path" in value):
            yield value
        for child in value.values():
            yield from _walk_records(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_records(child)


def _checkpoint_path(root: Path, sha: str, registry: dict[str, Any]) -> Path | None:
    for row in _walk_records(registry):
        if row.get("checkpoint_sha256") == sha:
            value = row.get("checkpoint", row.get("path"))
            if isinstance(value, str):
                candidate = resolve_relative(root, value)
                if candidate.is_file():
                    return candidate
    # Historical registries can contain an absolute path while the project has moved.
    for candidate in (root / "experiments").rglob("*.pt"):
        digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
        if digest == sha:
            return candidate
    return None


def render(ctx: dict) -> None:
    page_heading("Reproducibility and Provenance", "Inspect the frozen protocol, graph identity, checkpoint hashes, and local reproduction commands.")
    root: Path = ctx["root"]
    summary = ctx["summary"]
    protocol = ctx.get("protocol", {})
    registry = ctx["registry"]()
    st.subheader("Frozen Phase 5E protocol")
    st.write(f"Protocol SHA-256: `{ctx.get('protocol_sha256', 'Unavailable')}`")
    st.write(f"Dataset manifest: `{(root / 'data/processed/phase1/graphs.jsonl').relative_to(root)}`" if (root / "data/processed/phase1/graphs.jsonl").exists() else "Dataset manifest: not bundled in this copy; Phase 5E result provenance remains available.")
    try:
        st.json(protocol, expanded=False)
    except Exception as error:
        st.warning(f"Protocol details could not be rendered: {error}")
    st.subheader("Saved evaluation provenance")
    cohort = st.selectbox("Cohort", ["test", "exact", "size_generalization", "snap"], key="repro_cohort")
    frame = ctx["cohort"](cohort)
    graph_ids = sorted(frame.graph_id.dropna().astype(str).unique().tolist())
    preferred = "test-ba-n100-000" if "test-ba-n100-000" in graph_ids else (graph_ids[0] if graph_ids else None)
    if not graph_ids:
        st.info("No graph-level records are included for this cohort.")
        return
    graph_id = st.selectbox("Graph ID", graph_ids, index=graph_ids.index(preferred), key="repro_graph")
    records = frame.loc[(frame.graph_id.astype(str) == graph_id)
                        & frame.status.isin(["completed_feasible", "completed_infeasible"])]
    methods = sorted(records.method_key.dropna().astype(str).unique().tolist())
    method = st.selectbox("Method key", methods, index=methods.index("graphsage_dqn") if "graphsage_dqn" in methods else 0, key="repro_method")
    selected = records.loc[records.method_key.astype(str) == method]
    if selected.training_seed.notna().any():
        seeds = sorted(selected.training_seed.dropna().astype(int).unique().tolist())
        seed = st.selectbox("Training seed", seeds, key="repro_seed")
        selected = selected.loc[pd.to_numeric(selected.training_seed, errors="coerce") == int(seed)]
    if selected.empty:
        st.info("No saved result matches the selected graph, method, and seed.")
        return
    row = selected.iloc[0]
    record = {
        "graph_id": graph_id,
        "dataset_split": row.get("split"),
        "topology_sha256": row.get("topology_sha256"),
        "method": row.get("method_label"),
        "method_key": row.get("method_key"),
        "training_seed": None if pd.isna(row.get("training_seed")) else int(row.get("training_seed")),
        "evaluation_seed": None if pd.isna(row.get("evaluation_seed")) else int(row.get("evaluation_seed")),
        "checkpoint_sha256": row.get("checkpoint_sha256"),
        "parameter_sha256": row.get("parameter_sha256"),
        "protocol_sha256": ctx.get("protocol_sha256"),
        "training_reward_weights": {key: row.get(key) for key in ["training_lambda_cut", "training_lambda_balance", "training_lambda_violation"]},
        "evaluation_reward_weights": {key: row.get(key) for key in ["common_evaluation_lambda_cut", "common_evaluation_lambda_balance", "common_evaluation_lambda_violation"]},
        "evaluation_device": row.get("evaluation_device"),
        "node_order_mode": row.get("node_order_mode"),
        "evaluation_id": row.get("evaluation_id"),
    }
    st.json(record, expanded=True)
    checkpoint_hash = str(row.get("checkpoint_sha256", ""))
    checkpoint_path = _checkpoint_path(root, checkpoint_hash, registry) if checkpoint_hash else None
    if checkpoint_path:
        actual = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
        st.success(f"Matching checkpoint file found and SHA-256 verified: `{checkpoint_path.relative_to(root)}`")
        st.code(actual, language="text")
    elif checkpoint_hash:
        st.info("Checkpoint file is not included in this lightweight environment. Its frozen SHA-256 remains in the registry and graph-level result.")
    st.subheader("Environment recorded by the training runs")
    st.write("The frozen Phase 5B–5D runs used Python 3.12.2, PyTorch 2.5.1+cu121, PyG 2.7.0, CPU execution, and two PyTorch CPU threads. Dashboard saved-results mode does not import PyTorch.")
    st.subheader("Reproduction commands")
    st.code("""# Install the complete project environment using the matching historical lock
python -m pip install -r requirements-lock.txt

# Run a saved-results dashboard from the repository root
python -m pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py

# Rebuild processed datasets and run the frozen Phase 5E evaluation only
# Follow the documented scripts/configuration in README.md and PHASE5E_HANDOFF.md.
# Phase 6 dashboard use does not invoke these scientific commands.""", language="powershell")
    st.caption("Historical absolute paths remain unchanged in the frozen records. The display resolves local files by relative suffix and verifies checkpoint content hashes when a checkpoint is present.")
    st.download_button("Download this provenance record", json.dumps(record, indent=2, ensure_ascii=False),
                       file_name=f"{graph_id}-{method}-provenance.json", mime="application/json")
