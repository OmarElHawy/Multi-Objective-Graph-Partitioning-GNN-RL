"""Scientific calculations used by dashboard views."""

from __future__ import annotations

import json
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from graph_partitioning.evaluation.metrics import PartitionMetrics, evaluate_partition
from graph_partitioning.evaluation.objective import DEFAULT_WEIGHTS, ObjectiveWeights

from .data import COMPLETED_STATUSES


def completed_outcomes(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep all completed assignments, including completed infeasible ones."""
    if "status" not in frame:
        return frame.iloc[0:0].copy()
    result = frame.loc[frame["status"].isin(COMPLETED_STATUSES)].copy()
    if "common_objective" in result:
        result["common_objective"] = pd.to_numeric(result["common_objective"], errors="coerce")
    if "feasible" in result:
        result["feasible"] = result["feasible"].map(_bool_value)
    return result


def _bool_value(value: Any) -> bool | None:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None or pd.isna(value):
        return None
    value = str(value).strip().lower()
    return True if value in {"true", "1", "yes"} else False if value in {"false", "0", "no"} else None


def parse_json_cell(value: Any) -> Any:
    if isinstance(value, (list, dict)):
        return value
    if value is None or pd.isna(value) or not str(value).strip():
        return None
    try:
        return json.loads(str(value))
    except (TypeError, json.JSONDecodeError):
        return None


def score_assignment(
    graph: nx.Graph,
    assignment: list[int] | tuple[int, ...],
    weights: ObjectiveWeights = DEFAULT_WEIGHTS,
    tolerance: float = 0.05,
) -> PartitionMetrics:
    """Call the project's canonical metric implementation for dashboard values."""
    return evaluate_partition(graph, assignment, partitions=2, tolerance=tolerance, weights=weights)


def compare_saved_metrics(row: pd.Series, metrics: PartitionMetrics, atol: float = 1e-9) -> dict[str, Any]:
    checks: dict[str, tuple[float | None, float | None]] = {
        "common_objective": (_float_or_none(row.get("common_objective")), metrics.objective),
        "raw_cut_ratio": (_float_or_none(row.get("raw_cut_ratio")), metrics.cut_ratio),
        "raw_imbalance": (_float_or_none(row.get("raw_imbalance")), metrics.imbalance),
        "normalized_violation": (_float_or_none(row.get("normalized_violation")), metrics.normalized_violation),
    }
    return {name: {"saved": saved, "recomputed": computed,
                   "matches": saved is not None and computed is not None and abs(saved - computed) <= atol}
            for name, (saved, computed) in checks.items()}


def _float_or_none(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def seed_level_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Return mean per training seed, retaining method and graph filters."""
    completed = completed_outcomes(frame)
    if completed.empty or "training_seed" not in completed:
        return pd.DataFrame(columns=["method_key", "training_seed", "mean_J", "feasibility"])
    grouped = completed.groupby(["method_key", "training_seed"], dropna=False)
    return grouped.agg(
        mean_J=("common_objective", "mean"),
        feasibility=("feasible", "mean"),
        cut_ratio=("raw_cut_ratio", "mean"),
        imbalance=("raw_imbalance", "mean"),
        normalized_violation=("normalized_violation", "mean"),
        completed_graphs=("graph_id", "nunique"),
    ).reset_index()


def aggregate_methods(frame: pd.DataFrame) -> pd.DataFrame:
    """Aggregate canonical outcomes with graph- and seed-level variation explicit."""
    completed = completed_outcomes(frame)
    if completed.empty:
        return pd.DataFrame()
    return completed.groupby(["method_key", "method_label"], dropna=False).agg(
        mean_common_objective=("common_objective", "mean"),
        feasibility_rate=("feasible", "mean"),
        mean_cut_ratio=("raw_cut_ratio", "mean"),
        mean_imbalance=("raw_imbalance", "mean"),
        mean_violation=("normalized_violation", "mean"),
        mean_inference_seconds=("inference_seconds", "mean"),
        completed=("graph_id", "size"),
        feasible=("feasible", "sum"),
    ).reset_index()


def seed_mean_sd(frame: pd.DataFrame, method_key: str, metric: str = "common_objective") -> tuple[float | None, float | None]:
    completed = completed_outcomes(frame)
    if metric not in completed:
        return None, None
    subset = completed.loc[completed["method_key"] == method_key]
    if subset.empty or "training_seed" not in subset:
        return None, None
    means = pd.to_numeric(subset.groupby("training_seed")[metric].mean(), errors="coerce").dropna()
    if means.empty:
        return None, None
    return float(means.mean()), float(means.std(ddof=1)) if len(means) > 1 else None


def exact_optimality_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute mean exact-match rate over the stored per-seed aggregates."""
    if "method_key" not in frame:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for method, group in frame.groupby("method_key"):
        completed = pd.to_numeric(group["completed_feasible"], errors="coerce").fillna(0)
        matches = pd.to_numeric(group["optimal_feasible_matches"], errors="coerce").fillna(0)
        expected = pd.to_numeric(group["expected_method_evaluations"], errors="coerce").replace(0, np.nan)
        conditional = matches / completed.replace(0, np.nan)
        all_expected = matches / expected
        rows.append({
            "method_key": method,
            "method_label": group["method_label"].iloc[0],
            "attempted": pd.to_numeric(group["attempted"], errors="coerce").sum(),
            "expected": pd.to_numeric(group["expected_method_evaluations"], errors="coerce").sum(),
            "completed_feasible": completed.sum(),
            "matches": matches.sum(),
            "rate_all_expected": matches.sum() / max(pd.to_numeric(group["expected_method_evaluations"], errors="coerce").sum(), 1),
            "rate_conditional_mean": conditional.mean(),
            "mean_absolute_gap": pd.to_numeric(group["mean_absolute_gap"], errors="coerce").mean(),
            "mean_relative_gap": pd.to_numeric(group["mean_relative_gap_percent"], errors="coerce").mean(),
            "relative_gap_denominator": pd.to_numeric(group["relative_gap_denominator"], errors="coerce").sum(),
            "zero_optimum_denominator": pd.to_numeric(group["absolute_gap_denominator"], errors="coerce").sum(),
        })
    return pd.DataFrame(rows)
