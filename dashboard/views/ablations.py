"""Ablation, reward sensitivity, and exploratory Phase 5C result views."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from ..services.scientific import completed_outcomes
from .common import page_heading


def _aggregate(frame: pd.DataFrame) -> pd.DataFrame:
    complete = completed_outcomes(frame)
    if complete.empty:
        return pd.DataFrame()
    return complete.groupby(["method_key", "method_label"], as_index=False).agg(
        mean_common_J=("common_objective", "mean"), feasibility=("feasible", "mean"),
        mean_violation=("normalized_violation", "mean"), mean_overload=("total_overload", "mean"),
        maximum_overload=("total_overload", "max"), mean_cut_ratio=("raw_cut_ratio", "mean"),
        mean_imbalance=("raw_imbalance", "mean"),
        mean_training_objective=("training_objective", "mean"), completed=("graph_id", "size"),
    )


def render(ctx: dict) -> None:
    page_heading("Ablations and Reward Sensitivity", "Frozen Phase 5D variants plus separately labeled exploratory Phase 5C methods.")
    ablation = ctx["table"]("ablation-results.csv")
    sensitivity = ctx["table"]("reward-sensitivity-results.csv")
    cohort = st.selectbox("Evaluation cohort", ["test", "exact", "size_generalization", "snap"], key="ablation_cohort")
    left = ablation.loc[ablation.cohort == cohort]
    right = sensitivity.loc[sensitivity.cohort == cohort]
    base_keys = ["graphsage_dqn", "no_graphsage", "no_overload_mask", "no_balance_reward"]
    sensitivity_keys = ["sensitivity_02_primary", "sensitivity_05", "sensitivity_08_primary"]
    st.subheader("Core ablations and reward settings")
    first = _aggregate(left.loc[left.method_key.isin(base_keys)])
    second = _aggregate(right.loc[right.method_key.isin(sensitivity_keys)])
    shown = pd.concat([first, second], ignore_index=True)
    if shown.empty:
        st.info("No matching completed results are available for this cohort.")
    else:
        st.dataframe(shown, hide_index=True, width="stretch")
        st.altair_chart(alt.Chart(shown).mark_circle(size=145, opacity=0.82).encode(
            x=alt.X("mean_cut_ratio:Q", title="Mean cut ratio (lower is better)"),
            y=alt.Y("mean_imbalance:Q", title="Mean imbalance (lower is better)"),
            color=alt.Color("method_label:N", title="Variant"),
            size=alt.Size("feasibility:Q", title="Feasibility rate", scale=alt.Scale(range=[50, 350])),
            tooltip=["method_label", "mean_common_J", "feasibility", "mean_violation", "mean_overload", "maximum_overload", "completed"],
        ).properties(height=400).interactive(), width="stretch")
    if cohort == "test" and not shown.empty:
        no_mask = shown.loc[shown.method_key == "no_overload_mask"]
        full = shown.loc[shown.method_key == "graphsage_dqn"]
        if not no_mask.empty and not full.empty:
            st.warning(f"Feasibility on the common test cohort: full GraphSAGE-DQN {full.feasibility.iloc[0]:.0%}; no-overload-mask {no_mask.feasibility.iloc[0]:.0%}. Completed infeasible assignments are retained in objective and overload summaries.")
    st.caption("The no_graphsage result aliases MLP-DQN in the frozen registry; it is not an additional independent run. The sensitivity 0.5/0.5 row reuses the primary GraphSAGE-DQN checkpoints.")
    preference_keys = ["sensitivity_02_preference_specific", "sensitivity_08_preference_specific"]
    preference = _aggregate(right.loc[right.method_key.isin(preference_keys)])
    st.subheader("Preference-specific checkpoint selections")
    if preference.empty:
        st.info("No preference-specific sensitivity selections are available in this saved cohort.")
    else:
        st.dataframe(preference, hide_index=True, width="stretch")
        st.caption("These checkpoint selections optimize the sensitivity variant's training-weight objective after feasibility. The table still reports the common evaluation J and raw metrics for direct comparison.")
    st.markdown("**Primary selection rule:** feasibility, common objective, then earliest checkpoint. Preference-specific selections are shown separately above; their raw cut and imbalance use the same cohort as their common-J counterparts.")
    st.markdown("Observed nondominated feasible points are summarized at the method-level mean over the same selected cohort; duplicate cut/imbalance points are collapsed. This is descriptive and is not an exact Pareto frontier.")
    st.subheader("Exploratory Phase 5C variants")
    p5c = ctx["cohort"](cohort)
    exploratory = _aggregate(p5c.loc[p5c.method_key.isin(["graphsage_double_dqn", "graphsage_label_swap"])])
    if exploratory.empty:
        st.info("No exploratory Phase 5C results are available for this cohort.")
    else:
        st.dataframe(exploratory, hide_index=True, width="stretch")
        st.caption("Double DQN and label-swap augmentation are exploratory Phase 5C comparisons. Standard GraphSAGE-DQN remains the primary academic method.")
    if not shown.empty:
        st.download_button("Download displayed frozen variant summary", shown.to_csv(index=False),
                           file_name=f"phase5e-{cohort}-variant-dashboard-summary.csv", mime="text/csv")
