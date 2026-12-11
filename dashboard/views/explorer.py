"""Interactive inspection of saved graph topology and frozen assignments."""

from __future__ import annotations

import json

import altair as alt
import pandas as pd
import streamlit as st

from ..components.graph_view import PARTITION_COLORS, graph_chart, visualization_frame
from ..services.scientific import compare_saved_metrics, parse_json_cell, score_assignment
from .common import cohort_selector, page_heading


def _filtered_result(frame: pd.DataFrame, graph_id: str, method: str, seed: str,
                     evaluation_seed: str, node_order: str) -> pd.Series | None:
    subset = frame.loc[(frame.graph_id.astype(str) == graph_id)
                       & (frame.method_key.astype(str) == method)
                       & frame.status.isin(["completed_feasible", "completed_infeasible"])]
    if "training_seed" in subset:
        if seed == "Classical / not applicable":
            subset = subset.loc[subset.training_seed.isna()]
        else:
            subset = subset.loc[pd.to_numeric(subset.training_seed, errors="coerce") == int(seed)]
    if "evaluation_seed" in subset and evaluation_seed != "Any available":
        subset = subset.loc[subset.evaluation_seed.astype(str) == evaluation_seed]
    if "node_order_mode" in subset and node_order != "Any available":
        subset = subset.loc[subset.node_order_mode.astype(str) == node_order]
    return None if subset.empty else subset.sort_values([c for c in ["training_seed", "evaluation_seed"] if c in subset], na_position="first").iloc[0]


def _assignment(row: pd.Series) -> list[int]:
    result = parse_json_cell(row.get("assignment"))
    if not isinstance(result, list):
        raise ValueError("The selected saved result does not contain an assignment")
    return [int(value) for value in result]


def _show_balance(graph, metrics, title: str) -> None:
    st.markdown(f"**{title}**")
    loads = pd.DataFrame({"Partition": [f"Partition {i}" for i in range(2)],
                          "Load": list(metrics.partition_loads),
                          "Capacity": [metrics.capacity, metrics.capacity]})
    bars = alt.Chart(loads).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, color="#3478B8").encode(
        x=alt.X("Partition:N", sort=None), y=alt.Y("Load:Q", title="Assigned node load"),
        tooltip=["Partition", "Load", "Capacity"],
    )
    cap = alt.Chart(loads).mark_rule(color="#D18A2F", strokeDash=[5, 4], strokeWidth=2).encode(y="Capacity:Q")
    st.altair_chart((bars + cap).properties(height=230), width="stretch")
    parts = st.columns(4)
    parts[0].metric("Target load B", f"{metrics.target_load:.2f}")
    parts[1].metric("Capacity U", str(metrics.capacity))
    parts[2].metric("Total overload", str(metrics.total_overload))
    parts[3].metric("Empty partitions", str(metrics.empty_partitions))


def _metric_breakdown(row: pd.Series, graph, assignment: list[int], label: str) -> None:
    metrics = score_assignment(graph, assignment)
    saved = compare_saved_metrics(row, metrics)
    st.subheader(f"{label} · partition balance and objective")
    st.write("**Assignment status:** " + ("Feasible" if metrics.feasible else "Infeasible"))
    _show_balance(graph, metrics, "Partition loads")
    cut_contribution = 0.5 * metrics.cut_ratio
    balance_contribution = 0.5 * (metrics.imbalance or 0.0)
    violation_contribution = 10.0 * metrics.normalized_violation
    cards = st.columns(3)
    cards[0].metric("Cut weight", f"{metrics.edge_cut:g} / {metrics.total_edge_weight:g}")
    cards[1].metric("Cut ratio", f"{metrics.cut_ratio:.4f}")
    cards[2].metric("Imbalance", f"{(metrics.imbalance or 0):.4f}")
    cards = st.columns(2)
    cards[0].metric("Normalized violation", f"{metrics.normalized_violation:.4f}")
    cards[1].metric("Common objective J", f"{(metrics.objective or 0):.6f}")
    breakdown = pd.DataFrame({"Component": ["0.5 × cut ratio", "0.5 × imbalance", "10 × normalized violation"],
                              "Contribution": [cut_contribution, balance_contribution, violation_contribution]})
    st.bar_chart(breakdown.set_index("Component"), horizontal=True)
    mismatches = [key for key, result in saved.items() if not result["matches"]]
    if mismatches:
        st.warning("Recomputed metrics do not match stored fields for: " + ", ".join(mismatches))
    else:
        st.caption("Recomputed cut, balance, violation, and common objective agree with the saved outcome within 1e−9.")


def render(ctx: dict) -> None:
    page_heading("Interactive Graph Explorer", "Inspect saved node assignments, cut edges, loads, and result provenance on their original topology.")
    cohort, frame = cohort_selector(ctx, "explorer_cohort")
    if frame.empty:
        return
    available = ctx["graph_ids"](cohort, frame)
    if not available:
        st.info("No graph topology is bundled for this cohort. Use the representative example or install the processed graph dataset.")
        return
    family_options = ["All"] + sorted(frame.family.dropna().astype(str).unique().tolist())
    family = st.selectbox("Graph family", family_options, key="explorer_family")
    if family != "All":
        frame = frame.loc[frame.family.astype(str) == family]
    size_values = sorted(pd.to_numeric(frame.nodes, errors="coerce").dropna().astype(int).unique().tolist()) if "nodes" in frame else []
    sizes: list[str | int] = ["All"] + size_values
    size = st.selectbox("Graph size", sizes, key="explorer_size")
    if size != "All":
        frame = frame.loc[pd.to_numeric(frame.nodes, errors="coerce") == int(size)]
    available = [graph_id for graph_id in available if graph_id in set(frame.graph_id.astype(str))]
    if not available:
        st.info("No matching graphs have local topology. The lightweight bundle intentionally contains only its representative graph.")
        return
    preferred = "test-ba-n100-000"
    graph_id = st.selectbox("Graph ID", available, index=available.index(preferred) if preferred in available else 0, key="explorer_graph")
    graph_rows = frame.loc[(frame.graph_id.astype(str) == graph_id)
                           & frame.status.isin(["completed_feasible", "completed_infeasible"])]
    methods = sorted(graph_rows.method_key.dropna().astype(str).unique().tolist())
    if not methods:
        st.info("This graph has no completed assignment records in the selected cohort.")
        return
    default_method = "graphsage_dqn" if "graphsage_dqn" in methods else methods[0]
    method_a = st.selectbox("Method", methods, index=methods.index(default_method), key="explorer_method_a")
    row_a_candidates = graph_rows.loc[graph_rows.method_key.astype(str) == method_a]
    seeds_a = sorted(row_a_candidates.training_seed.dropna().astype(int).unique().tolist()) if "training_seed" in row_a_candidates else []
    seed_a_options = ["Classical / not applicable"] if not seeds_a else [str(value) for value in seeds_a]
    seed_a = st.selectbox("Training seed", seed_a_options, key="explorer_seed_a")
    eval_a_options = ["Any available"] + sorted(row_a_candidates.evaluation_seed.dropna().astype(str).unique().tolist()) if "evaluation_seed" in row_a_candidates else ["Any available"]
    eval_a = st.selectbox("Evaluation seed", eval_a_options, key="explorer_eval_seed_a")
    order_options = ["Any available"] + sorted(row_a_candidates.node_order_mode.dropna().astype(str).unique().tolist()) if "node_order_mode" in row_a_candidates else ["Any available"]
    order_a = st.selectbox("Node order", order_options, key="explorer_order_a")
    row_a = _filtered_result(graph_rows, graph_id, method_a, seed_a, eval_a, order_a)
    if row_a is None:
        st.warning("No result matches the selected method and provenance filters.")
        return
    compare = st.toggle("Compare a second saved assignment", value=False, key="explorer_compare")
    row_b = None
    if compare:
        method_b = st.selectbox("Comparison method", methods, index=methods.index(default_method), key="explorer_method_b")
        row_b_candidates = graph_rows.loc[graph_rows.method_key.astype(str) == method_b]
        seeds_b = sorted(row_b_candidates.training_seed.dropna().astype(int).unique().tolist())
        seed_b = st.selectbox("Comparison training seed", ["Classical / not applicable"] if not seeds_b else [str(v) for v in seeds_b], key="explorer_seed_b")
        eval_b = st.selectbox("Comparison evaluation seed", ["Any available"] + sorted(row_b_candidates.evaluation_seed.dropna().astype(str).unique().tolist()), key="explorer_eval_seed_b")
        row_b = _filtered_result(graph_rows, graph_id, method_b, seed_b, eval_b, "Any available")
        if row_b is None:
            st.warning("No comparison result matches the selected provenance filters.")
            return
    try:
        graph = ctx["graph"](graph_id)
        assignment_a = _assignment(row_a)
        assignment_b = _assignment(row_b) if row_b is not None else None
        nodes, edges, meta = visualization_frame(graph, assignment_a, assignment_b)
    except Exception as error:
        st.error(f"Could not prepare the selected saved graph: {error}")
        return
    if meta["sampled"]:
        st.warning(f"Bounded visualization view: showing {meta['visible_nodes']:,} of {meta['full_nodes']:,} nodes and {meta['visible_edges']:,} of {meta['full_edges']:,} edges. Metrics below use the complete graph and assignment.")
    else:
        st.caption(f"Full graph view · {meta['visible_nodes']:,} nodes · {meta['visible_edges']:,} edges · deterministic layout seed {meta['layout_seed']}.")
    if row_b is not None and assignment_b is not None:
        nodes_b = nodes.copy()
        nodes_b["partition_a"] = nodes_b["partition_b"]
        nodes_b["color"] = nodes_b.partition_a.map(PARTITION_COLORS)
        edges_b = edges.copy()
        edges_b["cut_a"] = edges_b["cut_b"].fillna(False)
        left, right = st.columns(2)
        with left:
            st.markdown(f"**{row_a.get('method_label', method_a)}**")
            st.altair_chart(graph_chart(nodes, edges, height=460), width="stretch")
        with right:
            st.markdown(f"**{row_b.get('method_label', row_b.method_key)}**")
            st.altair_chart(graph_chart(nodes_b, edges_b, height=460), width="stretch")
    else:
        st.altair_chart(graph_chart(nodes, edges), width="stretch")
    st.caption("Hover over nodes for ID, partition, degree, and node load. Red edges cross the displayed partition assignment; zoom and pan are enabled.")
    st.subheader("Selected outcome")
    import networkx as nx
    st.write(f"**Graph:** {graph_id} · {graph.number_of_nodes()} nodes · {graph.number_of_edges()} edges · {nx.number_connected_components(graph)} connected components · {sum(degree == 0 for _, degree in graph.degree())} isolated nodes")
    provenance = st.columns(4)
    provenance[0].write(f"Method: `{row_a.get('method_label', method_a)}`")
    provenance[1].write(f"Training seed: `{row_a.get('training_seed', 'n/a')}`")
    provenance[2].write(f"Evaluation seed: `{row_a.get('evaluation_seed', 'n/a')}`")
    provenance[3].write(f"Node order: `{row_a.get('node_order_mode', 'n/a')}`")
    _metric_breakdown(row_a, graph, assignment_a, str(row_a.get("method_label", method_a)))
    if row_b is not None and assignment_b is not None:
        _metric_breakdown(row_b, graph, assignment_b, str(row_b.get("method_label", row_b.method_key)))
    node_table = nodes[["node", "partition_a", "degree", "load"]].rename(columns={"partition_a": "partition"})
    st.download_button("Download visible node assignments", node_table.to_csv(index=False),
                       file_name=f"{graph_id}-visible-assignments.csv", mime="text/csv")
    if row_a.get("checkpoint_sha256"):
        st.caption(f"Checkpoint SHA-256: `{row_a.checkpoint_sha256}` · evaluation ID: `{row_a.evaluation_id}`")
