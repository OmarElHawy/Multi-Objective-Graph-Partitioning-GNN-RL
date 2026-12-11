"""Shared view utilities and display conventions."""

from __future__ import annotations

from typing import Any

import altair as alt
import pandas as pd
import streamlit as st


METHOD_COLORS = {
    "graphsage_dqn": "#146C94", "mlp_dqn": "#48A9A6", "imitation": "#8E6BBF",
    "random_feasible": "#9DA3A8", "greedy": "#D18A2F", "kernighan_lin": "#3A8D6D",
    "metis": "#6B7280", "no_overload_mask": "#C54B4B", "no_balance_reward": "#BA6DA7",
    "sensitivity_02_primary": "#4B7A9B", "sensitivity_08_primary": "#BE7E40",
    "graphsage_double_dqn": "#5B6FA8", "graphsage_label_swap": "#7A8F48",
}


def page_heading(title: str, subtitle: str) -> None:
    st.title(title)
    st.caption(subtitle)


def completed_rows(frame: pd.DataFrame) -> pd.DataFrame:
    if "status" not in frame:
        return frame.iloc[0:0].copy()
    return frame.loc[frame.status.isin(["completed_feasible", "completed_infeasible"])].copy()


def plot_lines(frame: pd.DataFrame, x: str, y: str, color: str = "method_label", *, height: int = 360) -> alt.Chart:
    return alt.Chart(frame).mark_line(point=True).encode(
        x=alt.X(f"{x}:Q", title=x.replace("_", " ").title()),
        y=alt.Y(f"{y}:Q", title=y.replace("_", " ").title()),
        color=alt.Color(f"{color}:N", title="Method"),
        tooltip=[alt.Tooltip(field, title=field.replace("_", " ").title())
                 for field in frame.columns if field in {x, y, color, "training_seed", "phase"}],
    ).properties(height=height).interactive()


def metric_card(label: str, value: Any, help_text: str | None = None) -> None:
    st.metric(label, value, help=help_text)


def cohort_selector(ctx: dict[str, Any], key: str = "cohort") -> tuple[str, pd.DataFrame]:
    options = ["test", "exact", "size_generalization", "snap"]
    labels = {"test": "Held-out synthetic test", "exact": "Exact benchmark",
              "size_generalization": "Larger-size generalization", "snap": "SNAP case study"}
    cohort = st.selectbox("Evaluation cohort", options, format_func=lambda value: labels[value], key=key)
    try:
        frame = ctx["cohort"](cohort)
    except Exception as error:
        st.error(f"Saved results are unavailable for this cohort: {error}")
        return cohort, pd.DataFrame()
    return cohort, frame
