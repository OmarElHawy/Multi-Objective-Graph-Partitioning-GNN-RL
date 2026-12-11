"""Inspection of saved training episodes, steps, and validation checkpoints."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from ..services.data import list_training_runs
from .common import page_heading


METHOD_NAMES = {
    "graphsage_dqn": "GraphSAGE-DQN", "mlp_dqn": "MLP-DQN", "imitation": "GraphSAGE imitation",
    "graphsage_double_dqn": "Double DQN (exploratory)", "graphsage_label_swap": "Label swap (exploratory)",
    "no_overload_mask": "No overload mask", "no_balance_reward": "No balance reward",
    "sensitivity_02": "Sensitivity 0.2 / 0.8", "sensitivity_08": "Sensitivity 0.8 / 0.2",
}


def _line(frame: pd.DataFrame, x: str, y: str, title: str) -> None:
    if frame.empty or x not in frame or y not in frame:
        st.info(f"No saved {title.lower()} values are available for this run.")
        return
    chart = alt.Chart(frame).mark_line(point=True).encode(
        x=alt.X(f"{x}:Q", title=x.replace("_", " ").title()),
        y=alt.Y(f"{y}:Q", title=title),
        tooltip=[field for field in [x, y, "learner_updates", "epsilon", "replay_size"] if field in frame],
    ).properties(height=310).interactive()
    st.altair_chart(chart, width="stretch")


def render(ctx: dict) -> None:
    page_heading("Training Analysis", "Historical logs only. Validation curves are kept separate from final held-out cohort results.")
    phase = st.selectbox("Experiment phase", ["phase5b", "phase5c", "phase5d"], key="training_phase")
    runs = ctx["training_runs"](phase)
    if runs.empty:
        st.info(f"No saved validation logs were found under experiments/{phase}/runs.")
        return
    methods = sorted(runs.method.astype(str).unique().tolist())
    method = st.selectbox("Method / variant", methods, format_func=lambda value: METHOD_NAMES.get(value, value), key="training_method")
    available_seeds = sorted(runs.loc[runs.method.astype(str) == method, "seed"].astype(int).unique().tolist())
    seed = st.selectbox("Training seed", available_seeds, key="training_seed")
    validation = ctx["training"](phase, method, int(seed), "validation")
    episodes = ctx["training"](phase, method, int(seed), "episodes")
    steps = ctx["training"](phase, method, int(seed), "steps")
    if validation.empty:
        st.warning("The selected run has no saved validation records.")
        return
    validation = validation.sort_values("environment_steps")
    episodes = episodes.sort_values("environment_steps") if not episodes.empty and "environment_steps" in episodes else episodes
    steps = steps.sort_values("environment_steps") if not steps.empty and "environment_steps" in steps else steps
    st.caption(f"Run: `{validation.attrs.get('path', 'historical validation log')}` · {len(validation)} saved validation checkpoints · seed {seed}.")
    st.subheader("Validation checkpoints")
    _line(validation, "environment_steps", "objective", "Mean common validation objective J")
    _line(validation, "environment_steps", "feasible_rate", "Validation feasibility rate")
    if "learner_updates" in validation:
        st.caption(f"Learner updates recorded at final selected point: {int(validation.learner_updates.max()):,}.")
    st.dataframe(validation[[column for column in ["point", "environment_steps", "learner_updates", "objective", "feasible_rate", "evaluation_device"] if column in validation]],
                 hide_index=True, width="stretch")
    if not episodes.empty:
        st.subheader("Completed-episode history")
        reward_column = "reward" if "reward" in episodes else None
        if reward_column:
            _line(episodes, "environment_steps", reward_column, "Episode return")
        for metric, label in [("objective", "Completed-episode common objective"), ("cut_ratio", "Episode cut ratio"),
                              ("imbalance", "Episode imbalance")]:
            if metric in episodes:
                _line(episodes, "environment_steps", metric, label)
    if not steps.empty:
        st.subheader("Exploration and action behavior")
        for metric, label in [("epsilon", "Epsilon"), ("valid_action_count", "Valid actions per decision"),
                              ("reward", "Per-step reward")]:
            if metric in steps:
                _line(steps.iloc[::max(1, len(steps) // 300)], "environment_steps", metric, label)
        if "action" in steps:
            st.bar_chart(steps.action.value_counts().sort_index(), horizontal=True)
            st.caption("Step logs do not contain a learner-loss field in the frozen Phase 5B–5D artifacts. No loss curve is inferred from episode reward or validation objective.")
    else:
        st.info("No per-step history is bundled for the selected run in this project copy. Available validation and completed-episode records remain shown above.")
    st.warning("DQN and imitation training losses are not interchangeable. The available Phase 5B–5D event logs record episode, step, and validation metrics; the frozen logs do not provide per-update DQN loss values for all runs.")
    st.download_button("Download validation records", validation.to_csv(index=False),
                       file_name=f"{phase}-{method}-seed-{seed}-validation.csv", mime="text/csv")
