"""Defense-friendly description of the implemented project method."""

from __future__ import annotations

import streamlit as st
import streamlit.components.v1 as components

from .common import page_heading


PIPELINE_SVG = """<svg viewBox="0 0 1080 380" role="img" aria-label="GraphSAGE-DQN graph partitioning pipeline" xmlns="http://www.w3.org/2000/svg">
<defs><marker id="arrow" markerWidth="9" markerHeight="9" refX="7" refY="3" orient="auto"><path d="M0,0 L0,6 L8,3 z" fill="#667788"/></marker></defs>
<rect width="1080" height="380" rx="18" fill="#f7fafc"/>
<g font-family="Segoe UI,Arial,sans-serif" text-anchor="middle">
<g fill="#e5f0f6" stroke="#3478B8" stroke-width="2"><rect x="28" y="76" width="160" height="82" rx="13"/><rect x="230" y="76" width="180" height="82" rx="13"/><rect x="456" y="76" width="182" height="82" rx="13"/><rect x="682" y="76" width="170" height="82" rx="13"/><rect x="896" y="76" width="154" height="82" rx="13"/></g>
<g fill="#172b3a" font-size="16" font-weight="600"><text x="108" y="108">Graph + state</text><text x="108" y="133" font-size="13">topology · 6 node features</text><text x="320" y="108">GraphSAGE encoder</text><text x="320" y="133" font-size="13">2 mean layers · 64 hidden</text><text x="547" y="108">Current node +</text><text x="547" y="133" font-size="13">8 shared decision features</text><text x="767" y="108">Q-value head</text><text x="767" y="133" font-size="13">2 raw action values</text><text x="973" y="108">Masked action</text><text x="973" y="133" font-size="13">valid partition choice</text></g>
<g stroke="#667788" stroke-width="2.5" marker-end="url(#arrow)"><path d="M188 117 H222"/><path d="M410 117 H448"/><path d="M638 117 H674"/><path d="M852 117 H888"/></g>
<g fill="#ffffff" stroke="#79a98f" stroke-width="2"><rect x="182" y="240" width="206" height="82" rx="13"/><rect x="438" y="240" width="206" height="82" rx="13"/><rect x="694" y="240" width="206" height="82" rx="13"/></g>
<g fill="#172b3a" font-size="15" font-weight="600"><text x="285" y="272">Environment reward</text><text x="285" y="296" font-size="13">negative objective change</text><text x="541" y="272">Replay + target network</text><text x="541" y="296" font-size="13">masked DQN updates</text><text x="797" y="272">Sequential assignment</text><text x="797" y="296" font-size="13">repeat until all nodes assigned</text></g>
<g stroke="#667788" stroke-width="2.2" marker-end="url(#arrow)"><path d="M973 158 V194 H797 V232"/><path d="M694 281 H652"/><path d="M438 281 H396"/><path d="M182 281 H108 V169"/></g>
<text x="540" y="357" fill="#52616d" font-size="13">Frozen evaluation reads saved model outputs; this dashboard does not train or tune.</text>
</g></svg>"""


def render(ctx: dict) -> None:
    page_heading("Methodology", "A concise explanation of the implemented pipeline, constraints, objectives, and comparisons.")
    components.html(PIPELINE_SVG, height=390, scrolling=False)
    with st.expander("Graph partitioning and objective", expanded=True):
        st.markdown("""
        A graph consists of nodes and edges. The two-way partition assigns each node to one side.
        The project minimizes edge cut while keeping partition loads balanced and respecting a
        capacity bound. The common evaluation scalarization is
        `J = 0.5 × cut_ratio + 0.5 × imbalance + 10 × normalized_violation`.
        Each undirected cut edge is counted once. Feasibility requires a complete assignment,
        both partitions nonempty, and no load over capacity.
        """)
    with st.expander("Graph families and data splits"):
        st.markdown("""
        **ER** graphs add edges independently with a fixed probability. **BA** graphs grow by
        preferential attachment. **SBM** graphs draw edges according to block connection
        probabilities. Synthetic training and validation graphs use sizes 20, 50, and 100 nodes.
        Test, exact, larger-size, and SNAP results are shown from frozen Phase 5E artifacts only.
        SNAP is a single external graph case study.
        """)
    with st.expander("GraphSAGE and DQN"):
        st.markdown("""
        The primary encoder uses two PyTorch Geometric SAGEConv layers with mean aggregation,
        hidden width 64, ReLU, and dropout 0.1. Each node has six features: normalized load,
        degree, weighted degree, and one-hot state indicators for unassigned / partition 0 /
        partition 1. The current-node embedding is concatenated with eight shared state features:
        normalized current load and degree information, partition loads, remaining-node fraction,
        and normalized assigned-neighbor counts.

        DQN estimates two raw Q-values, one per partition. The valid-action mask is applied in
        random exploration, greedy selection, and next-state target maximization. A replay buffer
        stores transitions; a separately synchronized target network stabilizes the bootstrap
        target. The action sequence assigns one node at a time until the graph is complete.
        """)
    with st.expander("Imitation and classical baselines"):
        st.markdown("""
        The distinct GraphSAGE imitation model learns the frozen Greedy teacher's action labels
        with masked cross-entropy. Teacher-forced classification accuracy is not the same as
        autonomous partition quality. Classical comparisons include Random Feasible, Greedy,
        and Kernighan–Lin. METIS is reported as backend unavailable where it could not run.
        """)
    with st.expander("Optimality, generalization, and ablation"):
        st.markdown("""
        The exact benchmark reports objective gaps and feasible optimum matches. Optimal Solution
        Rate is not classification accuracy; relative gaps omit zero-valued exact optima and use
        absolute gaps for those cases. Larger synthetic graphs, the single SNAP graph, and node-order
        variants are reported as frozen robustness analyses. Ablations isolate GraphSAGE, capacity
        masking, balance reward, and reward-weight choices; common evaluation weights remain fixed.
        """)
    st.warning("Live inference is not enabled in this dashboard. All visualizations and comparisons use saved, frozen Phase 5E outcomes.")
