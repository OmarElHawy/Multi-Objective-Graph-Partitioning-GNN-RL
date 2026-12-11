"""Exact benchmark summaries and denominator-aware optimality reporting."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from ..services.scientific import exact_optimality_summary
from .common import page_heading


def render(ctx: dict) -> None:
    page_heading("Exact Optimality", "Compare frozen assignments against the certified two-way exact solver on 90 small graphs.")
    raw = ctx["table"]("optimality-summary.csv")
    summary = exact_optimality_summary(raw)
    if summary.empty:
        st.info("The saved optimality summary is unavailable.")
        return
    order = ["graphsage_dqn", "mlp_dqn", "imitation", "greedy", "kernighan_lin", "random_feasible", "metis"]
    summary["sort"] = summary.method_key.map({value: index for index, value in enumerate(order)}).fillna(999)
    summary = summary.sort_values(["sort", "method_label"]).drop(columns="sort")
    display = summary.copy()
    display["optimal rate (all expected)"] = display.rate_all_expected.map(lambda v: f"{v:.2%}")
    display["feasible matches / expected"] = display.apply(lambda r: f"{int(r.matches)} / {int(r.expected)}", axis=1)
    display["feasible completed"] = display.completed_feasible.astype(int)
    st.dataframe(display[["method_label", "optimal rate (all expected)", "feasible matches / expected",
                          "attempted", "expected", "completed_feasible", "mean_absolute_gap",
                          "mean_relative_gap", "relative_gap_denominator", "zero_optimum_denominator"]],
                 hide_index=True, width="stretch")
    rates = summary.loc[summary.method_key != "metis"]
    chart = alt.Chart(rates).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X("method_label:N", sort=None, title="Method"),
        y=alt.Y("rate_all_expected:Q", axis=alt.Axis(format="%"), title="Optimal Solution Rate (all expected)"),
        color=alt.Color("method_key:N", legend=None),
        tooltip=["method_label", alt.Tooltip("matches:Q", title="Optimal feasible matches"),
                 alt.Tooltip("expected:Q", title="Expected evaluations"), "rate_all_expected",
                 "rate_conditional_mean"],
    ).properties(height=340)
    st.altair_chart(chart, width="stretch")
    st.markdown("**Interpretation**")
    st.markdown("""
    - **Optimal Solution Rate** counts feasible assignments matching the certified optimum; it is not classification accuracy.
    - The all-expected denominator counts missing or infeasible methods as non-matches. The conditional rate uses completed feasible assignments only.
    - Relative optimality gaps exclude zero exact optima; those cases use absolute objective gaps. Infeasible assignments cannot be optimal feasible solutions.
    """)
    imitation = ctx["table"]("phase5b-imitation-accuracy.csv")
    if not imitation.empty:
        st.subheader("Imitation teacher-forced validation accuracy")
        st.dataframe(imitation, hide_index=True, width="stretch")
        st.caption("These supervised validation accuracies (overall about 93.25%; genuine two-action decisions about 92.90%) are separate from autonomous partitioning quality.")
    st.caption("Exact solver completion and method feasibility denominators are shown explicitly above. METIS backend unavailability is not an infeasible assignment.")
    st.download_button("Download exact optimality summary", summary.to_csv(index=False),
                       file_name="phase5e-exact-optimality-dashboard-summary.csv", mime="text/csv")
