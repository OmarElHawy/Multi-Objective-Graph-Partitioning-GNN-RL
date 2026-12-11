"""Saved larger-size, external-graph, and node-order robustness results."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from ..services.scientific import completed_outcomes
from .common import page_heading


def render(ctx: dict) -> None:
    page_heading("Generalization and Robustness", "Review the frozen size-generalization, SNAP case study, and node-order sensitivity outputs.")
    cohort = st.selectbox("Saved cohort", ["size_generalization", "snap"],
                          format_func=lambda v: "Larger synthetic graphs" if v == "size_generalization" else "SNAP Email-Eu-core case study",
                          key="generalization_cohort")
    frame = ctx["cohort"](cohort)
    methods = [m for m in ["graphsage_dqn", "mlp_dqn", "imitation", "random_feasible", "greedy", "kernighan_lin"]
               if m in set(frame.method_key.astype(str))]
    selected = st.multiselect("Methods", methods, default=[m for m in methods if m in {"graphsage_dqn", "mlp_dqn", "imitation", "kernighan_lin"}], key="generalization_methods")
    result = completed_outcomes(frame.loc[frame.method_key.astype(str).isin(selected)])
    if not result.empty:
        result["nodes"] = pd.to_numeric(result.nodes, errors="coerce")
        aggregate = result.groupby(["method_key", "method_label", "nodes"], as_index=False).agg(
            mean_J=("common_objective", "mean"), feasibility=("feasible", "mean"),
            cut_ratio=("raw_cut_ratio", "mean"), imbalance=("raw_imbalance", "mean"),
            inference_seconds=("inference_seconds", "mean"), completed=("graph_id", "size"),
            graph_count=("graph_id", "nunique"),
        )
        if cohort == "size_generalization":
            chart = alt.Chart(aggregate).mark_line(point=True).encode(
                x=alt.X("nodes:Q", title="Graph size (nodes)"), y=alt.Y("mean_J:Q", title="Mean common objective J"),
                color=alt.Color("method_label:N", title="Method"),
                tooltip=["method_label", "nodes", "mean_J", "feasibility", "cut_ratio", "imbalance", "completed", "graph_count"],
            ).properties(height=330).interactive()
            st.altair_chart(chart, width="stretch")
        else:
            st.warning("SNAP Email-Eu-core is one external graph case study. It does not establish broad generalization across real-world networks.")
        st.dataframe(aggregate, hide_index=True, width="stretch")
        st.caption("SNAP metrics use the complete saved graph outcomes. Any graph view shown elsewhere is bounded for readability and is not used to compute these values.")
    st.subheader("Node-order robustness")
    order = ctx["table"]("order-robustness-results.csv")
    order = completed_outcomes(order.loc[order.method_key.astype(str).isin(["graphsage_dqn", "mlp_dqn", "imitation", "greedy"])])
    if order.empty:
        st.info("No completed node-order robustness records are available.")
    else:
        if "method_label" not in order:
            display_names = {"graphsage_dqn": "GraphSAGE-DQN", "mlp_dqn": "MLP-DQN",
                             "imitation": "GraphSAGE imitation", "greedy": "Greedy"}
            order["method_label"] = order.method_key.map(display_names).fillna(order.method_key)
        grouped = order.groupby(["method_key", "method_label", "node_order_mode"], as_index=False).agg(
            mean_J=("common_objective", "mean"), feasibility=("feasible", "mean"),
            mean_cut_ratio=("raw_cut_ratio", "mean"), mean_imbalance=("raw_imbalance", "mean"),
            records=("graph_id", "size"), graphs=("graph_id", "nunique"),
        )
        st.dataframe(grouped, hide_index=True, width="stretch")
        if "node_order_mode" in order:
            st.altair_chart(alt.Chart(grouped).mark_bar().encode(
                x=alt.X("node_order_mode:N", title="Node-order mode"), y=alt.Y("mean_J:Q", title="Mean common objective J"),
                color="method_label:N", tooltip=list(grouped.columns),
            ).properties(height=330), width="stretch")
        # Pair only same method, graph, and training seed whenever seed exists.
        keys = ["method_key", "graph_id"] + (["training_seed"] if "training_seed" in order and order.training_seed.notna().any() else [])
        if "node_order_mode" in order:
            pivot = order.pivot_table(index=keys, columns="node_order_mode", values="common_objective", aggfunc="mean").reset_index()
            mode_cols = [c for c in pivot.columns if str(c).lower().find("shuffle") >= 0]
            default_cols = [c for c in pivot.columns if "descending" in str(c).lower()]
            if mode_cols and default_cols:
                pivot["shuffled_minus_descending"] = pivot[mode_cols[0]] - pivot[default_cols[0]]
                st.caption(f"Paired node-order change uses matching graph and training seed where present; {int(pivot.shuffled_minus_descending.notna().sum())} paired rows.")
                st.dataframe(pivot.groupby("method_key").shuffled_minus_descending.agg(["count", "mean", "std"]).reset_index(), hide_index=True, width="stretch")
    optional = ctx["summary"].get("optional_variable_load", {})
    st.info(f"Variable-load robustness: {optional.get('status', 'deferred')}. No new experiment was run for this dashboard.")
