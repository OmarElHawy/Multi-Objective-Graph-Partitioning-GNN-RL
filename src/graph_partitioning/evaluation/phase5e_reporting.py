"""Transparent Phase 5E result aggregation and descriptive paired comparisons."""

from __future__ import annotations

from collections import defaultdict
from statistics import mean, median, stdev
from typing import Any

from .phase5e import COMPLETED_STATUSES

METRICS = ("common_objective", "training_objective", "raw_cut_ratio", "raw_imbalance",
           "normalized_violation", "total_overload", "inference_seconds")


def expand_selection_rows(rows: list[dict[str, Any]], selections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add frozen display labels and aliases without rerunning or altering inference."""
    by_eval: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for selection in selections:
        by_eval[selection["evaluation_id"]].append(selection)
    expanded = []
    for row in rows:
        if not row.get("candidate_id"):
            expanded.append({**row, "method_key": row.get("method"), "method_label": row.get("method"),
                             "is_alias": False})
            continue
        for selection in by_eval.get(row["candidate_id"], []):
            expanded.append({**row, "method_key": selection["method_key"],
                             "method_label": selection["method_label"],
                             "selection_id": selection["selection_id"],
                             "is_alias": selection["is_alias"],
                             "alias_of": selection.get("alias_of")})
    return expanded


def seed_level_summary(rows: list[dict[str, Any]], *, group_fields: tuple[str, ...],
                       expected_graph_ids: list[str]) -> list[dict[str, Any]]:
    """Summarize each seed against the expected denominator, keeping completed infeasible rows."""
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(field) for field in group_fields)].append(row)
    expected = set(expected_graph_ids)
    result = []
    for key, group in sorted(groups.items(), key=lambda item: tuple(map(str, item[0]))):
        ids = [row.get("graph_id") for row in group]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate graph rows within seed aggregate {key}")
        if set(ids) - expected:
            raise ValueError(f"Unexpected graph IDs within seed aggregate {key}")
        completed = [row for row in group if row.get("status") in COMPLETED_STATUSES]
        feasible = [row for row in completed if row["status"] == "completed_feasible"]
        out = dict(zip(group_fields, key, strict=True))
        out.update({"expected_graphs": len(expected), "attempted": len(group),
                    "completed": len(completed), "completed_feasible": len(feasible),
                    "completed_infeasible": len(completed) - len(feasible),
                    "timeouts": sum(row.get("status") == "timeout" for row in group),
                    "execution_errors": sum(row.get("status") == "execution_error" for row in group),
                    "backend_unavailable": sum(row.get("status") == "backend_unavailable" for row in group),
                    "missing": len(expected - set(ids)),
                    "evaluation_complete": len(group) == len(expected) and set(ids) == expected
                    and len(completed) == len(expected),
                    "feasibility_rate_over_expected": len(feasible) / len(expected) if expected else None,
                    "feasibility_rate_over_completed": len(feasible) / len(completed) if completed else None})
        for metric in METRICS:
            values = [float(row[metric]) for row in completed if row.get(metric) is not None]
            out[f"mean_{metric}"] = mean(values) if values else None
            if metric in {"common_objective", "raw_cut_ratio", "raw_imbalance", "total_overload"}:
                out[f"median_{metric}"] = median(values) if values else None
        out["maximum_total_overload"] = max((float(row["total_overload"]) for row in completed
                                             if row.get("total_overload") is not None), default=None)
        out["empty_partitions"] = sum(int(row.get("empty_partitions") or 0) for row in completed)
        out["source_variation"] = "within-seed graph instances"
        result.append(out)
    return result


def seed_aggregate(seed_rows: list[dict[str, Any]], *, group_fields: tuple[str, ...],
                   metric_fields: tuple[str, ...]) -> list[dict[str, Any]]:
    """Aggregate five training-seed means; never count graph-seed evaluations as runs."""
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for row in seed_rows:
        groups[tuple(row.get(field) for field in group_fields)].append(row)
    result = []
    for key, group in sorted(groups.items(), key=lambda item: tuple(map(str, item[0]))):
        out = dict(zip(group_fields, key, strict=True))
        seeds = sorted(int(row["training_seed"]) for row in group if row.get("training_seed") is not None)
        out["training_seeds"] = seeds
        out["seed_count"] = len(seeds)
        out["complete_seed_count"] = sum(bool(row.get("evaluation_complete")) for row in group)
        for metric in metric_fields:
            values = [float(row[f"mean_{metric}"]) for row in group if row.get(f"mean_{metric}") is not None]
            out[f"{metric}_mean_across_seeds"] = mean(values) if values else None
            out[f"{metric}_sample_sd_across_seeds"] = stdev(values) if len(values) > 1 else None
        values = [float(row["feasibility_rate_over_expected"]) for row in group
                  if row.get("feasibility_rate_over_expected") is not None]
        out["feasibility_rate_mean_across_seeds"] = mean(values) if values else None
        out["feasibility_rate_sample_sd_across_seeds"] = stdev(values) if len(values) > 1 else None
        out["aggregation_level"] = "mean of per-training-seed graph means"
        out["significance_claim"] = False
        result.append(out)
    return result


def classical_graph_summary(rows: list[dict[str, Any]], *, group_fields: tuple[str, ...],
                            expected_graph_ids: list[str]) -> list[dict[str, Any]]:
    """First average stochastic solver repeats per graph, then summarize across graph instances."""
    grouped: dict[tuple, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[tuple(row.get(field) for field in group_fields)][row["graph_id"]].append(row)
    result = []
    for key, by_graph in sorted(grouped.items(), key=lambda item: tuple(map(str, item[0]))):
        per_graph = []
        for graph_id in expected_graph_ids:
            repeats = by_graph.get(graph_id, [])
            completed = [row for row in repeats if row.get("status") in COMPLETED_STATUSES]
            feasible = [row for row in completed if row["status"] == "completed_feasible"]
            item = {"graph_id": graph_id, "attempted": len(repeats), "completed": len(completed),
                    "feasibility_rate_over_expected": (len(feasible) / len(repeats)
                                                        if repeats and completed else None)}
            for metric in METRICS:
                values = [float(row[metric]) for row in completed if row.get(metric) is not None]
                item[f"mean_{metric}"] = mean(values) if values else None
            per_graph.append(item)
        out = dict(zip(group_fields, key, strict=True))
        out.update({"expected_graphs": len(expected_graph_ids),
                    "attempted_evaluations": sum(item["attempted"] for item in per_graph),
                    "completed_evaluations": sum(item["completed"] for item in per_graph),
                    "feasible_graphs": sum(item["feasibility_rate_over_expected"] is not None
                                             and item["feasibility_rate_over_expected"] > 0 for item in per_graph),
                    "graphs_with_any_completed_outcome": sum(item["completed"] > 0 for item in per_graph),
                    "evaluation_complete": all(item["completed"] > 0 for item in per_graph),
                    "aggregation_level": "graph means after within-graph solver-repeat averaging",
                    "variation_source": "graph instances; solver repeats are not independent graphs"})
        for metric in METRICS:
            values = [float(item[f"mean_{metric}"]) for item in per_graph
                      if item.get(f"mean_{metric}") is not None]
            out[f"{metric}_mean_across_graphs"] = mean(values) if values else None
            out[f"{metric}_sample_sd_across_graphs"] = stdev(values) if len(values) > 1 else None
        feasibility_values = [item["feasibility_rate_over_expected"] for item in per_graph
                              if item["feasibility_rate_over_expected"] is not None]
        out["feasibility_rate_mean_across_graphs"] = mean(feasibility_values) if feasibility_values else None
        out["feasibility_rate_sample_sd_across_graphs"] = stdev(feasibility_values) if len(feasibility_values) > 1 else None
        result.append(out)
    return result


def paired_graph_differences(left: list[dict[str, Any]], right: list[dict[str, Any]],
                             *, metric: str) -> dict[str, Any]:
    left_by_id = {row["graph_id"]: row for row in left if row.get("status") in COMPLETED_STATUSES}
    right_by_id = {row["graph_id"]: row for row in right if row.get("status") in COMPLETED_STATUSES}
    common = sorted(set(left_by_id) & set(right_by_id))
    diffs = [float(left_by_id[key][metric]) - float(right_by_id[key][metric]) for key in common]
    return {"paired_graphs": len(common), "missing_or_failed_left": len(left) - len(left_by_id),
            "missing_or_failed_right": len(right) - len(right_by_id),
            "mean_left_minus_right": mean(diffs) if diffs else None,
            "sample_sd_graph_differences": stdev(diffs) if len(diffs) > 1 else None,
            "variation_source": "paired graph-instance differences; descriptive"}


def nondominated_feasible_points(rows: list[dict[str, Any]], *, cut_key: str = "mean_raw_cut_ratio",
                                 imbalance_key: str = "mean_raw_imbalance") -> list[dict[str, Any]]:
    """Return observed minimization-nondominated points; duplicate objective points are coalesced."""
    eligible = [row for row in rows if row.get("fully_feasible_all_observations") is True
                and row.get(cut_key) is not None and row.get(imbalance_key) is not None]
    points = []
    for row in eligible:
        cut, imbalance = float(row[cut_key]), float(row[imbalance_key])
        dominated = any(float(other[cut_key]) <= cut and float(other[imbalance_key]) <= imbalance
                        and (float(other[cut_key]) < cut or float(other[imbalance_key]) < imbalance)
                        for other in eligible)
        if not dominated:
            points.append({**row, "pareto_scope": "observed method-by-seed means over identical 225-graph cohort",
                           "frontier_claim": "observed nondominated points only; not an exact Pareto frontier"})
    unique: dict[tuple[float, float], dict[str, Any]] = {}
    for row in points:
        key = (float(row[cut_key]), float(row[imbalance_key]))
        if key in unique:
            unique[key].setdefault("duplicate_method_seed_points", []).append(
                {"method_key": row.get("method_key"), "training_seed": row.get("training_seed")})
        else:
            unique[key] = row
    return list(unique.values())
