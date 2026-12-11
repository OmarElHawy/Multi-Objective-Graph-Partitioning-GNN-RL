"""Phase 6 Streamlit entry point for saved experimental results."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
SRC_DIR = PROJECT_DIR / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dashboard.services.data import (  # noqa: E402
    load_checkpoint_registry,
    load_cohort_results,
    load_evaluation_matrix,
    load_graph,
    load_manifest,
    load_phase5e_summary,
    load_protocol,
    load_table,
    list_training_runs,
    load_training_records,
)
from dashboard.services.paths import project_root  # noqa: E402
from dashboard.views import ablations, comparison, exact, explorer, generalization, methodology, overview, reproducibility, training  # noqa: E402


ROOT = project_root(__file__)


@st.cache_data(show_spinner=False)
def _summary(root_text: str):
    return load_phase5e_summary(Path(root_text))


@st.cache_data(show_spinner=False)
def _protocol(root_text: str):
    return load_protocol(Path(root_text))


@st.cache_data(show_spinner=False)
def _registry(root_text: str):
    return load_checkpoint_registry(Path(root_text))


@st.cache_data(show_spinner=False)
def _table(root_text: str, name: str):
    return load_table(Path(root_text), name)


@st.cache_data(show_spinner=False)
def _cohort(root_text: str, name: str):
    return load_cohort_results(Path(root_text), name)


@st.cache_data(show_spinner=False)
def _matrix(root_text: str):
    return load_evaluation_matrix(Path(root_text))


@st.cache_data(show_spinner=False)
def _manifest(root_text: str):
    return load_manifest(Path(root_text))


@st.cache_data(show_spinner=False)
def _graph(root_text: str, graph_id: str):
    return load_graph(Path(root_text), graph_id, _manifest(root_text))


@st.cache_data(show_spinner=False)
def _graph_ids(root_text: str, cohort: str, frame):
    from dashboard.services.data import graph_ids_with_topology
    return graph_ids_with_topology(Path(root_text), cohort, frame)


@st.cache_data(show_spinner=False)
def _training_runs(root_text: str, phase: str):
    return list_training_runs(Path(root_text), phase)


@st.cache_data(show_spinner=False)
def _training_records(root_text: str, phase: str, method: str, seed: int, record_type: str):
    return load_training_records(Path(root_text), phase, method, seed, record_type)


def main() -> None:
    st.set_page_config(page_title="Graph Partitioning Research Dashboard", page_icon="◈", layout="wide", initial_sidebar_state="auto")
    st.markdown("""
    <style>
      :root { --ink:#183044; --muted:#647786; --accent:#146C94; --paper:#F5F8FA; }
      .stApp { background: #f7f9fb; color: var(--ink); }
      [data-testid="stSidebar"] { background: #edf3f6; border-right: 1px solid #d8e2e8; }
      h1, h2, h3 { color: #183044; letter-spacing: -0.02em; }
      [data-testid="stAppViewContainer"] h1 { font-size: clamp(1.4rem, 3.5vw, 2.25rem); line-height: 1.15; overflow-wrap: anywhere; }
      [data-testid="stMetric"] { background: white; border: 1px solid #e1e8ed; padding: 0.85rem 1rem; border-radius: 12px; }
      div[data-testid="stCaptionContainer"] { color: #647786; }
      .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1480px; }
      hr { border-color: #dce5ea; }
    </style>
    """, unsafe_allow_html=True)

    if not (ROOT / "results" / "phase5e" / "phase5e-summary.json").exists():
        st.error("Frozen Phase 5E results are not available in this project copy. Add results/phase5e to enable the saved-results dashboard.")
        st.stop()
    try:
        summary = _summary(str(ROOT))
        protocol = _protocol(str(ROOT))
    except Exception as error:
        st.error(f"Could not load the frozen Phase 5E protocol: {error}")
        st.stop()
    protocol_sha = str(summary.get("protocol_sha256", "Unavailable"))
    ctx = {
        "root": ROOT,
        "summary": summary,
        "protocol": protocol,
        "protocol_sha256": protocol_sha,
        "registry": lambda: _registry(str(ROOT)),
        "table": lambda name: _table(str(ROOT), name),
        "cohort": lambda name: _cohort(str(ROOT), name),
        "matrix": lambda: _matrix(str(ROOT)),
        "graph": lambda graph_id: _graph(str(ROOT), graph_id),
        "graph_ids": lambda cohort, frame: _graph_ids(str(ROOT), cohort, frame),
        "training_runs": lambda phase: _training_runs(str(ROOT), phase),
        "training": lambda phase, method, seed, kind: _training_records(str(ROOT), phase, method, seed, kind),
    }
    st.sidebar.markdown("### ◈ Graph Partitioning")
    st.sidebar.caption("Frozen Phase 5E results · local and offline")
    page = st.sidebar.radio("Navigate", [
        "Overview", "Interactive Graph Explorer", "Method Comparison", "Training Analysis",
        "Exact Optimality", "Generalization and Robustness", "Ablations and Sensitivity",
        "Reproducibility and Provenance", "Methodology",
    ], label_visibility="collapsed")
    st.sidebar.markdown("---")
    st.sidebar.caption("Two partitions · fixed evaluation objective · no training or model updates")
    st.sidebar.caption(f"Protocol `{protocol_sha[:12]}`")
    views = {
        "Overview": overview.render,
        "Interactive Graph Explorer": explorer.render,
        "Method Comparison": comparison.render,
        "Training Analysis": training.render,
        "Exact Optimality": exact.render,
        "Generalization and Robustness": generalization.render,
        "Ablations and Sensitivity": ablations.render,
        "Reproducibility and Provenance": reproducibility.render,
        "Methodology": methodology.render,
    }
    views[page](ctx)
    st.markdown("---")
    st.caption("Phase 6 dashboard · saved results are read-only · no new scientific evaluation is performed")


if __name__ == "__main__" or st.runtime.exists():
    main()
