"""Variant-aware Phase 5D checkpoint evaluation and denominator-safe aggregation."""

from __future__ import annotations

from statistics import mean
from typing import Any

from graph_partitioning.baselines.common import PartitionConfig
from graph_partitioning.evaluation.metrics import PartitionGraph, evaluate_partition
from graph_partitioning.evaluation.objective import ObjectiveWeights


def variant_partition_config(variant: str, experiment: dict, defaults: dict, common: dict,
                             protocol: dict) -> tuple[PartitionConfig, ObjectiveWeights]:
    """Resolve and cross-check both rollout constraints and checkpoint reward semantics."""
    from graph_partitioning.agents.training import model_config

    method, config, reward = model_config("graphsage_dqn", variant, experiment, defaults, common)
    frozen = protocol["variant_configurations"].get(variant)
    if frozen is None or method != frozen["method"]:
        raise ValueError(f"Checkpoint variant {variant!r} is absent from the Phase 5D protocol")
    if config.mask_overload != frozen["mask_overload"]:
        raise ValueError(f"Evaluation capacity mask differs from frozen variant {variant}")
    expected_reward = frozen["training_reward_weights"]
    if {"lambda_cut": reward.lambda_cut, "lambda_balance": reward.lambda_balance,
            "lambda_violation": reward.lambda_violation} != expected_reward:
        raise ValueError(f"Training reward weights differ from checkpoint variant {variant}")
    if not defaults["environment"]["enforce_nonempty"] or not frozen["enforce_nonempty"]:
        raise ValueError("All Phase 5D variants must preserve the nonempty-partition constraint")
    if config.weights != ObjectiveWeights(**protocol["common_evaluation_weights"]):
        raise ValueError("Evaluation weights differ from the frozen common objective")
    return config, reward


def score_completed_assignment(graph: PartitionGraph, assignment: tuple[int, ...] | list[int],
                               *, config: PartitionConfig, reward_weights: ObjectiveWeights) -> dict[str, Any]:
    """Recompute raw metrics once, then report common and variant-specific scalarizations."""
    common = evaluate_partition(graph, assignment, partitions=config.partitions,
                                tolerance=config.tolerance, weights=config.weights)
    training_objective = reward_weights.score(common.cut_ratio, common.imbalance,
                                              common.normalized_violation)
    return {"raw_cut_ratio": common.cut_ratio, "raw_imbalance": common.imbalance,
            "normalized_violation": common.normalized_violation,
            "training_objective": training_objective,
            "common_objective": common.objective,
            "feasible": common.feasible, "total_overload": common.total_overload,
            "overloaded_partitions": common.overloaded_partitions,
            "empty_partitions": common.empty_partitions,
            "partition_loads": list(common.partition_loads),
            "capacity": common.capacity}


def completed_evaluation_row(*, candidate: dict, record: dict, assignment: tuple[int, ...],
                             graph: PartitionGraph, config: PartitionConfig,
                             reward_weights: ObjectiveWeights, inference_seconds: float,
                             fallback_count: int, genuine_decisions: int,
                             forced_decisions: int, node_order: tuple[int, ...]) -> dict[str, Any]:
    metrics = score_completed_assignment(graph, assignment, config=config, reward_weights=reward_weights)
    status = "completed_feasible" if metrics["feasible"] else "completed_infeasible"
    return {"variant": candidate["variant"], "method": "graphsage_dqn", "seed": candidate["seed"],
            "point": candidate["point"], "graph_id": record["graph_id"], "family": record["family"],
            "nodes": record["nodes"], "graph_seed": record["seed"], "split": "validation",
            "status": status, "assignment": list(assignment), **metrics,
            "common_evaluation_lambda_cut": config.weights.lambda_cut,
            "common_evaluation_lambda_balance": config.weights.lambda_balance,
            "common_evaluation_lambda_violation": config.weights.lambda_violation,
            "training_lambda_cut": reward_weights.lambda_cut,
            "training_lambda_balance": reward_weights.lambda_balance,
            "training_lambda_violation": reward_weights.lambda_violation,
            "mask_overload": config.mask_overload, "enforce_nonempty": True,
            "fallback_count": fallback_count, "genuine_two_action_decisions": genuine_decisions,
            "forced_nonempty_preserving_decisions": forced_decisions,
            "inference_seconds": inference_seconds, "node_order": list(node_order),
            "checkpoint": candidate["checkpoint"], "checkpoint_sha256": candidate["checkpoint_sha256"],
            "parameter_sha256": candidate["parameter_sha256"], "evaluation_device": "cpu"}


def outcome_row(candidate: dict, record: dict, status: str, *, error: str | None = None,
                inference_seconds: float | None = None) -> dict[str, Any]:
    if status not in {"timeout", "error", "unavailable"}:
        raise ValueError(f"Non-completed outcome status is unsupported: {status}")
    return {"variant": candidate["variant"], "method": "graphsage_dqn", "seed": candidate["seed"],
            "point": candidate["point"], "graph_id": record["graph_id"], "family": record["family"],
            "nodes": record["nodes"], "graph_seed": record["seed"], "split": "validation",
            "status": status, "error": error, "inference_seconds": inference_seconds,
            "checkpoint": candidate["checkpoint"], "checkpoint_sha256": candidate["checkpoint_sha256"],
            "mask_overload": candidate["mask_overload"], "evaluation_device": "cpu"}


COMPLETED_STATUSES = {"completed_feasible", "completed_infeasible"}


def summarize_checkpoint(rows: list[dict[str, Any]], candidate: dict,
                         expected_graph_ids: list[str]) -> dict[str, Any]:
    ids = [row.get("graph_id") for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Checkpoint evaluation has duplicate graph outcomes")
    if any(graph_id not in set(expected_graph_ids) for graph_id in ids):
        raise ValueError("Checkpoint evaluation contains a graph outside the frozen validation cohort")
    completed = [row for row in rows if row.get("status") in COMPLETED_STATUSES]
    feasible = [row for row in completed if row["status"] == "completed_feasible"]
    infeasible = [row for row in completed if row["status"] == "completed_infeasible"]
    attempted = len(rows)
    expected = len(expected_graph_ids)
    present = set(ids)
    evaluation_complete = (attempted == expected and present == set(expected_graph_ids)
                           and len(completed) == expected)

    def avg(key: str) -> float | None:
        values = [float(row[key]) for row in completed if row.get(key) is not None]
        return mean(values) if values else None

    return {**candidate, "expected_graphs": expected, "attempted": attempted,
            "completed_feasible": len(feasible), "completed_infeasible": len(infeasible),
            "timeouts": sum(row.get("status") == "timeout" for row in rows),
            "execution_errors": sum(row.get("status") == "error" for row in rows),
            "backend_unavailable": sum(row.get("status") == "unavailable" for row in rows),
            "missing": expected - attempted, "evaluation_complete": evaluation_complete,
            "feasibility_rate": len(feasible) / expected if expected else None,
            "mean_common_objective": avg("common_objective"),
            "mean_training_objective": avg("training_objective"),
            "mean_cut_ratio": avg("raw_cut_ratio"), "mean_imbalance": avg("raw_imbalance"),
            "mean_normalized_violation": avg("normalized_violation"),
            "mean_total_overload": avg("total_overload"),
            "maximum_total_overload": max((float(row["total_overload"]) for row in completed
                                           if row.get("total_overload") is not None), default=None),
            "mean_overloaded_partitions": avg("overloaded_partitions"),
            "mean_empty_partitions": avg("empty_partitions"),
            "genuine_two_action_decisions": sum(int(row.get("genuine_two_action_decisions") or 0)
                                                 for row in completed),
            "forced_nonempty_preserving_decisions": sum(
                int(row.get("forced_nonempty_preserving_decisions") or 0) for row in completed),
            "mean_inference_seconds": avg("inference_seconds"),
            "inference_seconds_total": sum(float(row["inference_seconds"]) for row in completed
                                            if row.get("inference_seconds") is not None)}


def aggregate_graph_rows(rows: list[dict[str, Any]], *, group_field: str) -> list[dict[str, Any]]:
    """Aggregate only within an identified checkpoint/seed and graph stratum."""
    if group_field not in {"family", "nodes"}:
        raise ValueError("Graph aggregation supports only family or node-size strata")
    keys = ("variant", "seed", "point", group_field)
    grouped: dict[tuple, list] = {}
    for row in rows:
        if row.get("status") not in COMPLETED_STATUSES:
            continue
        grouped.setdefault(tuple(row[key] for key in keys), []).append(row)
    outputs = []
    for key, group in sorted(grouped.items(), key=lambda item: tuple(map(str, item[0]))):
        feasible = sum(row["status"] == "completed_feasible" for row in group)
        outputs.append({**dict(zip(keys, key)), "expected_graphs": sum(
            1 for row in rows if all(row.get(name) == value for name, value in zip(keys, key))),
            "completed_graphs": len(group), "feasible_graphs": feasible,
            "feasibility_rate_over_completed": feasible / len(group),
            "mean_common_objective": mean(float(row["common_objective"]) for row in group),
            "mean_training_objective": mean(float(row["training_objective"]) for row in group),
            "mean_cut_ratio": mean(float(row["raw_cut_ratio"]) for row in group),
            "mean_imbalance": mean(float(row["raw_imbalance"]) for row in group),
            "mean_normalized_violation": mean(float(row["normalized_violation"]) for row in group),
            "mean_total_overload": mean(float(row["total_overload"]) for row in group),
            "maximum_total_overload": max(float(row["total_overload"]) for row in group)})
    return outputs
