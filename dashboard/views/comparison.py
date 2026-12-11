"""Matched saved-result comparisons with explicit uncertainty sources."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from ..services.scientific import completed_outcomes
from .common import METHOD_COLORS, cohort_selector, page_heading


PRIMARY_METHODS = ["graphsage_dqn", "mlp_dqn", "imitation", "random_feasible",
                   "greedy", "kernighan_lin", "metis"]


def _aggregate(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method, group in frame.groupby("method_key"):
        complete = completed_outcomes(group)
        if complete.empty:
            rows.append({"method_key": method, "method_label": group.method_label.iloc[0],
                         "mean_J": None, "sd": None, "sd_source": "No completed assignments",
                         "completed": 0, "feasible": 0, "infeasible": 0,
                         "cut": None, "imbalance": None, "violation": None,
                         "runtime": None, "attempted": len(group),
                         "unavailable": int(group.status.astype(str).str.contains("unavailable").sum()),
                         "timeouts": int(group.status.astype(str).str.contains("timeout").sum()),
                         "errors": int(group.status.astype(str).str.contains("error").sum())})
            continue
        if complete.training_seed.notna().any():
            seed_means = complete.groupby("training_seed").common_objective.mean()
            mean_j = float(seed_means.mean())
            sd = float(seed_means.std(ddof=1)) if len(seed_means) > 1 else None
            source = f"Sample SD across {len(seed_means)} training-seed means"
        else:
            graph_means = complete.groupby("graph_id").common_objective.mean()
            mean_j = float(graph_means.mean())
            sd = float(graph_means.std(ddof=1)) if len(graph_means) > 1 else None
            source = f"Sample SD across {len(graph_means)} graph means"
        rows.append({
            "method_key": method,
            "method_label": str(complete.method_label.iloc[0]),
            "mean_J": mean_j, "sd": sd, "sd_source": source,
            "completed": len(complete), "feasible": int(complete.feasible.fillna(False).sum()),
            "infeasible": int((~complete.feasible.fillna(False)).sum()),
            "cut": float(pd.to_numeric(complete.raw_cut_ratio, errors="coerce").mean()),
            "imbalance": float(pd.to_numeric(complete.raw_imbalance, errors="coerce").mean()),
            "violation": float(pd.to_numeric(complete.normalized_violation, errors="coerce").mean()),
            "runtime": float(pd.to_numeric(complete.inference_seconds, errors="coerce").mean()) if "inference_seconds" in complete else None,
            "attempted": len(group),
            "unavailable": int(group.status.astype(str).str.contains("unavailable").sum()),
            "timeouts": int(group.status.astype(str).str.contains("timeout").sum()),
            "errors": int(group.status.astype(str).str.contains("error").sum()),
        })
    return pd.DataFrame(rows)


def render(ctx: dict) -> None:
    page_heading("Method Comparison", "Compare methods on matched frozen graph cohorts. Completed infeasible assignments remain in the objective summaries.")
    cohort, frame = cohort_selector(ctx, "comparison_cohort")
    if frame.empty:
        return
    c1, c2 = st.columns(2)
    families = ["All"] + sorted(frame.family.dropna().astype(str).unique().tolist()) if "family" in frame else ["All"]
    family = c1.selectbox("Graph family", families, key="comparison_family")
    sizes = ["All"] + sorted(pd.to_numeric(frame.nodes, errors="coerce").dropna().astype(int).unique().tolist()) if "nodes" in frame else ["All"]
    size = c2.selectbox("Graph size", sizes, key="comparison_size")
    if family != "All":
        frame = frame.loc[frame.family.astype(str) == family]
    if size != "All":
        frame = frame.loc[pd.to_numeric(frame.nodes, errors="coerce") == int(size)]
    offered = [method for method in PRIMARY_METHODS if method in set(frame.method_key.astype(str))]
    selected = st.multiselect("Methods", offered, default=[m for m in offered if m != "metis"],
                              format_func=lambda value: str(frame.loc[frame.method_key == value, "method_label"].iloc[0]),
                              key="comparison_methods")
    if not selected:
        st.info("Select at least one method to inspect its stored outcomes.")
        return
    view = frame.loc[frame.method_key.astype(str).isin(selected)].copy()
    summary = _aggregate(view)
    st.subheader("Outcome summary")
    st.dataframe(summary[["method_label", "mean_J", "sd", "sd_source", "attempted", "completed", "feasible", "infeasible", "unavailable", "timeouts", "errors", "cut", "imbalance", "violation", "runtime"]],
                 hide_index=True, width="stretch")
    visible = summary.dropna(subset=["mean_J"])
    if not visible.empty:
        visible = visible.copy()
        visible["lower"] = visible.mean_J - visible.sd.fillna(0)
        visible["upper"] = visible.mean_J + visible.sd.fillna(0)
        err = alt.Chart(visible).mark_rule(strokeWidth=2).encode(
            x=alt.X("method_label:N", sort=None, title="Method"),
            y=alt.Y("lower:Q", title="Common objective J"), y2="upper:Q",
            color=alt.Color("method_key:N", scale=alt.Scale(domain=list(METHOD_COLORS), range=list(METHOD_COLORS.values())), legend=None),
            tooltip=["method_label", "mean_J", "sd", "sd_source"],
        )
        points = alt.Chart(visible).mark_point(filled=True, size=115).encode(
            x=alt.X("method_label:N", sort=None, title="Method"), y="mean_J:Q",
            color=alt.Color("method_key:N", scale=alt.Scale(domain=list(METHOD_COLORS), range=list(METHOD_COLORS.values())), legend=None),
            tooltip=["method_label", "mean_J", "sd", "sd_source", "completed", "feasible", "infeasible"],
        )
        st.altair_chart((err + points).properties(height=340).interactive(), width="stretch")
        st.caption("Error bars show the SD source named in the table: training-seed means for learned policies, graph means for classical methods. These uncertainty sources differ.")
    complete = completed_outcomes(view)
    if not complete.empty:
        st.subheader("Per-result distribution")
        box = alt.Chart(complete).mark_boxplot(extent="min-max", size=30).encode(
            x=alt.X("method_label:N", sort=None, title="Method"),
            y=alt.Y("common_objective:Q", title="Common objective J"),
            color=alt.Color("method_key:N", scale=alt.Scale(domain=list(METHOD_COLORS), range=list(METHOD_COLORS.values())), legend=None),
            tooltip=["method_label", "graph_id", "training_seed", "common_objective", "feasible"],
        ).properties(height=350)
        st.altair_chart(box, width="stretch")
        st.caption("Distribution points are graph-level evaluation rows; for learned methods they include repeated evaluations across training seeds.")
        st.subheader("Matched differences versus Random Feasible")
        if "random_feasible" in selected:
            base = complete.loc[complete.method_key == "random_feasible"].groupby("graph_id", as_index=False).common_objective.mean().rename(columns={"common_objective": "random_J"})
            pairs = []
            for method in selected:
                if method == "random_feasible":
                    continue
                method_rows = complete.loc[complete.method_key == method].groupby("graph_id", as_index=False).common_objective.mean()
                paired = method_rows.merge(base, on="graph_id", how="inner")
                if not paired.empty:
                    pairs.append({"method_key": method,
                                  "method_label": str(complete.loc[complete.method_key == method, "method_label"].iloc[0]),
                                  "matched_graphs": len(paired),
                                  "mean_J_difference": float((paired.common_objective - paired.random_J).mean())})
            if pairs:
                st.dataframe(pd.DataFrame(pairs), hide_index=True, width="stretch")
                st.caption("Negative differences indicate a lower common objective than Random Feasible on the same graph IDs. Descriptive graph-paired statistic; it is not the official Phase 5E matched percentage improvement.")
        else:
            st.caption("Include Random Feasible to view paired per-graph objective differences.")
    unavailable = frame.loc[(frame.method_key == "metis") & (~frame.status.isin(["completed_feasible", "completed_infeasible"]))]
    if not unavailable.empty:
        st.warning(f"METIS: {len(unavailable)} backend-unavailable records in this cohort filter. They are not included as infeasible assignments or given an objective value.")
    if cohort == "test" and family == "All" and size == "All":
        official = ctx["summary"].get("method_comparison", {}).get("graphsage_dqn", {}).get("improvement_over_random_percent")
        if official is not None:
            st.info(f"Official stored Phase 5E matched GraphSAGE-DQN improvement over Random Feasible: {official:.2f}%. This uses the protocol's per-seed matched aggregation, which is distinct from the graph-level difference shown above.")
    st.download_button("Download filtered saved outcomes", view.to_csv(index=False),
                       file_name=f"phase5e-{cohort}-filtered-outcomes.csv", mime="text/csv")
