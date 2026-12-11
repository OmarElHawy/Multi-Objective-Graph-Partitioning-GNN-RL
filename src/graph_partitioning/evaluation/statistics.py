"""Aggregate results with explicit graph and stochastic-seed sample units."""

from collections import Counter, defaultdict
from statistics import mean, median, stdev
from typing import Any

METRICS = ("cut_ratio", "imbalance", "objective", "inference_seconds")


def describe(values: list[float]) -> dict[str, float | int | None]:
    return {"n": len(values), "mean": mean(values) if values else None,
            "sd": stdev(values) if len(values) > 1 else None,
            "median": median(values) if values else None}


def _describe_metrics(rows: list[dict[str, Any]], seed_keys: list[int]) -> dict:
    stats = {}
    for metric in METRICS:
        by_graph = defaultdict(list)
        by_seed = defaultdict(dict)
        for row in rows:
            value = row[metric]
            if value is not None:
                by_graph[row["graph_id"]].append(value)
                by_seed[row["eval_seed"]][row["graph_id"]] = value
        graph_stats = describe([mean(values) for values in by_graph.values()])
        shared_graphs = set.intersection(*(set(by_seed[seed]) for seed in seed_keys)) if seed_keys else set()
        seed_stats = describe([mean(by_seed[seed][graph] for graph in sorted(shared_graphs))
                               for seed in seed_keys] if shared_graphs else [])
        stats[metric] = {"across_graphs": graph_stats, "across_seed_means": seed_stats,
                         "seed_comparison_graphs": len(shared_graphs)}
    return stats


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Average seeds within each graph before estimating across-graph spread."""
    identities = {(row["method"], row["graph_id"], row["train_seed"], row["eval_seed"])
                  for row in rows}
    if len(identities) != len(rows):
        raise ValueError("Repeated method/graph/seed rows would bias the aggregation")
    if len({row["split"] for row in rows}) > 1:
        raise ValueError("Summarize each dataset split separately")
    groups = defaultdict(list)
    for row in rows:
        groups[row["method"]].append(row)
    summary = {}
    for method, group in groups.items():
        if len({row["config_hash"] for row in group}) > 1:
            raise ValueError(f"Summarize different configurations of {method} separately")
        training_seeds = {row["train_seed"] for row in group}
        if len(training_seeds) > 1:
            raise ValueError("Use separate training-seed summaries for learned methods")
        counts = Counter(row["status"] for row in group)
        successful = [row for row in group if row["status"] == "ok"]
        feasible = [row for row in successful if row["feasible"] is True]
        seeds = sorted({row["eval_seed"] for row in group})
        summary[method] = {
            "attempted": len(group), "successful": len(successful), "feasible": len(feasible),
            "attempted_graphs": len({row["graph_id"] for row in group}),
            "successful_graphs": len({row["graph_id"] for row in successful}),
            "feasible_graphs": len({row["graph_id"] for row in feasible}),
            "feasibility_rate": len(feasible) / len(group),
            "feasibility_rate_successful": len(feasible) / len(successful) if successful else None,
            "evaluation_seeds": seeds, "status_counts": dict(counts),
            "failed": counts["error"] + counts["infeasible"], "timed_out": counts["timeout"],
            "unavailable": counts["unavailable"],
            "successful_metrics": _describe_metrics(successful, seeds),
            "feasible_only_metrics": _describe_metrics(feasible, seeds),
        }
    return summary


def rank_greedy_candidates(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rank validation configurations with deterministic tie-breaking."""
    if not rows or any(row["split"] != "validation" or row["method"] != "greedy" for row in rows):
        raise ValueError("Greedy tuning accepts only Greedy results on the validation split")
    groups = defaultdict(list)
    for row in rows:
        groups[row["method_settings"]["coefficient"]].append(row)
    candidates = []
    for coefficient, group in groups.items():
        stats = summarize(group)["greedy"]
        objective = stats["successful_metrics"]["objective"]["across_graphs"]["mean"]
        candidates.append({"coefficient": coefficient, "feasibility_rate": stats["feasibility_rate"],
                           "mean_objective": objective, "attempted": stats["attempted"],
                           "successful": stats["successful"], "feasible": stats["feasible"]})
    return sorted(candidates, key=lambda row: (-row["feasibility_rate"],
                                               row["mean_objective"] if row["mean_objective"] is not None
                                               else float("inf"), row["coefficient"]))
