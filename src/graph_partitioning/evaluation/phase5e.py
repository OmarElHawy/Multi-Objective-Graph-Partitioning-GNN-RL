"""Frozen Phase 5E evaluation contracts and independent metric calculations."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from statistics import mean, median, stdev
from typing import Any

import numpy as np

from graph_partitioning.baselines.common import PartitionConfig
from graph_partitioning.evaluation.metrics import PartitionGraph, evaluate_partition
from graph_partitioning.evaluation.objective import ObjectiveWeights

COMPLETED_STATUSES = {"completed_feasible", "completed_infeasible"}
NONCOMPLETED_STATUSES = {"timeout", "execution_error", "backend_unavailable", "not_attempted",
                        "solver_infeasible", "not_applicable"}


def canonical_json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def json_sha256(value: Any) -> str:
    return sha256_bytes(canonical_json_bytes(value))


def freeze_protocol(body: dict[str, Any]) -> dict[str, Any]:
    if "protocol_sha256" in body:
        raise ValueError("Protocol body must not contain a preexisting digest")
    return {**body, "protocol_sha256": json_sha256(body)}


def verify_protocol(protocol: dict[str, Any]) -> None:
    digest = protocol.get("protocol_sha256")
    body = {key: value for key, value in protocol.items() if key != "protocol_sha256"}
    if not isinstance(digest, str) or json_sha256(body) != digest:
        raise ValueError("Phase 5E protocol hash does not match canonical content")


def require_split(records: list[dict[str, Any]], split: str, expected: int | None = None) -> None:
    if any(row.get("split") != split for row in records):
        raise ValueError(f"Cohort contains a graph outside split {split!r}")
    ids = [row.get("graph_id") for row in records]
    if None in ids or len(ids) != len(set(ids)):
        raise ValueError("Cohort graph IDs must be present and unique")
    if expected is not None and len(records) != expected:
        raise ValueError(f"Expected {expected} records for {split}, found {len(records)}")


def deterministic_order_manifest(records: list[dict[str, Any]], seed: int) -> dict[str, Any]:
    """Generate one reproducible permutation per graph from one frozen RNG stream."""
    if not isinstance(seed, int) or seed < 0:
        raise ValueError("Node-order seed must be a nonnegative integer")
    ordered = sorted(records, key=lambda row: row["graph_id"])
    rng = np.random.default_rng(seed)
    orders = {}
    for row in ordered:
        graph_id, nodes = row["graph_id"], int(row["nodes"])
        if nodes < 1:
            raise ValueError("Cannot make a node order for an empty graph")
        orders[graph_id] = [int(node) for node in rng.permutation(nodes)]
    return {"schema_version": 1, "seed": seed, "generator": "numpy.default_rng; sorted graph IDs; one permutation each",
            "graph_count": len(orders), "orders": orders}


def resolve_partition_config(*, weights: dict[str, float], tolerance: float,
                             mask_overload: bool, node_order: str | tuple[int, ...] =
                             "descending_degree_then_node_id") -> tuple[PartitionConfig, ObjectiveWeights]:
    """Resolve frozen evaluation constraints and training objective independently."""
    training = ObjectiveWeights(**weights)
    evaluation = ObjectiveWeights(0.5, 0.5, 10.0)
    config = PartitionConfig(partitions=2, tolerance=tolerance, weights=evaluation,
                             node_order=node_order, mask_overload=mask_overload)
    return config, training


def score_assignment(graph: PartitionGraph, assignment: tuple[int, ...] | list[int], *,
                     tolerance: float, training_weights: ObjectiveWeights,
                     evaluation_weights: ObjectiveWeights = ObjectiveWeights()) -> dict[str, Any]:
    metrics = evaluate_partition(graph, assignment, partitions=2, tolerance=tolerance,
                                 weights=evaluation_weights)
    if not metrics.complete or metrics.imbalance is None:
        raise ValueError("Only complete assignments can be scored as outcomes")
    training_objective = training_weights.score(metrics.cut_ratio, metrics.imbalance,
                                                metrics.normalized_violation)
    return {
        "raw_cut_ratio": metrics.cut_ratio,
        "raw_imbalance": metrics.imbalance,
        "normalized_violation": metrics.normalized_violation,
        "training_objective": training_objective,
        "common_objective": metrics.objective,
        "feasible": metrics.feasible,
        "total_overload": metrics.total_overload,
        "overloaded_partitions": metrics.overloaded_partitions,
        "empty_partitions": metrics.empty_partitions,
        "partition_loads": list(metrics.partition_loads),
        "capacity": metrics.capacity,
    }


def gap_fields(method_objective: float | None, exact_objective: float | None, *,
               method_feasible: bool | None, exact_status: str,
               equality_tolerance: float = 1e-9) -> dict[str, Any]:
    """Calculate exact gaps only against an optimal certified feasible assignment."""
    if equality_tolerance < 0:
        raise ValueError("Equality tolerance must be nonnegative")
    if exact_status != "optimal" or exact_objective is None or not method_feasible or method_objective is None:
        return {"absolute_gap": None, "relative_gap_percent": None, "gap_type": "unavailable",
                "exact_optimum_match": False}
    absolute = float(method_objective) - float(exact_objective)
    materially_negative = absolute < -equality_tolerance
    match = abs(absolute) <= equality_tolerance
    relative = None if exact_objective == 0 else 100.0 * absolute / float(exact_objective)
    return {"absolute_gap": absolute, "relative_gap_percent": relative,
            "gap_type": "absolute" if exact_objective == 0 else "relative",
            "exact_optimum_match": bool(match), "negative_gap_investigation_required": materially_negative}


def outcome_status(status: str, feasible: bool | None) -> str:
    if status == "ok":
        if feasible is None:
            raise ValueError("Successful completed assignments require independently measured feasibility")
        return "completed_feasible" if feasible else "completed_infeasible"
    mapping = {"timeout": "timeout", "error": "execution_error", "unavailable": "backend_unavailable",
               "infeasible": "solver_infeasible"}
    if status not in mapping:
        raise ValueError(f"Unsupported evaluation status: {status}")
    return mapping[status]


def summarize_outcomes(rows: list[dict[str, Any]], expected_graph_ids: list[str]) -> dict[str, Any]:
    expected = set(expected_graph_ids)
    ids = [row.get("graph_id") for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate graph outcomes in one evaluation group")
    unexpected = set(ids) - expected
    if unexpected:
        raise ValueError(f"Evaluation contains graphs outside frozen cohort: {sorted(unexpected)[:3]}")
    completed = [row for row in rows if row.get("status") in COMPLETED_STATUSES]
    feasible = [row for row in completed if row["status"] == "completed_feasible"]
    infeasible = [row for row in completed if row["status"] == "completed_infeasible"]
    mean_field = lambda key: mean(float(row[key]) for row in completed if row.get(key) is not None) if any(
        row.get(key) is not None for row in completed) else None
    counts = {name: sum(row.get("status") == name for row in rows) for name in
              ("timeout", "execution_error", "backend_unavailable", "solver_infeasible", "not_applicable")}
    missing = len(expected - set(ids))
    return {"expected": len(expected), "attempted": len(rows), "completed": len(completed),
            "completed_feasible": len(feasible), "completed_infeasible": len(infeasible),
            "feasibility_rate_over_expected": len(feasible) / len(expected) if expected else None,
            "feasibility_rate_over_completed": len(feasible) / len(completed) if completed else None,
            "missing": missing, "evaluation_complete": missing == 0 and len(rows) == len(expected),
            **counts, "mean_common_objective_all_completed": mean_field("common_objective"),
            "mean_training_objective_all_completed": mean_field("training_objective"),
            "mean_cut_ratio_all_completed": mean_field("raw_cut_ratio"),
            "mean_imbalance_all_completed": mean_field("raw_imbalance"),
            "mean_normalized_violation_all_completed": mean_field("normalized_violation"),
            "mean_total_overload_all_completed": mean_field("total_overload"),
            "maximum_total_overload": max((float(row["total_overload"]) for row in completed
                                              if row.get("total_overload") is not None), default=None)}


def group_graph_results(rows: list[dict[str, Any]], group_fields: tuple[str, ...]) -> list[dict[str, Any]]:
    """Aggregate completed outcomes without crossing a checkpoint or graph cohort."""
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("status") in COMPLETED_STATUSES:
            grouped[tuple(row.get(field) for field in group_fields)].append(row)
    result = []
    for key, group in sorted(grouped.items(), key=lambda item: tuple(map(str, item[0]))):
        out = {field: value for field, value in zip(group_fields, key, strict=True)}
        out.update({"completed_graphs": len(group),
                    "feasible_graphs": sum(row["status"] == "completed_feasible" for row in group),
                    "feasibility_rate_over_completed": mean(row["status"] == "completed_feasible" for row in group),
                    "mean_common_objective": mean(float(row["common_objective"]) for row in group),
                    "mean_cut_ratio": mean(float(row["raw_cut_ratio"]) for row in group),
                    "mean_imbalance": mean(float(row["raw_imbalance"]) for row in group),
                    "mean_normalized_violation": mean(float(row["normalized_violation"]) for row in group),
                    "mean_total_overload": mean(float(row["total_overload"]) for row in group),
                    "maximum_total_overload": max(float(row["total_overload"]) for row in group)})
        result.append(out)
    return result


def seed_level_statistics(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"mean": None, "sample_sd": None, "seed_count": 0}
    return {"mean": mean(values), "sample_sd": stdev(values) if len(values) > 1 else None,
            "median": median(values), "seed_count": len(values)}


def select_validation_checkpoint(rows: list[dict[str, Any]], *, objective_field: str,
                                 expected_graphs: int = 180) -> dict[str, Any]:
    """Apply the frozen validation-only feasibility/objective/earliest-point order."""
    eligible = [row for row in rows if row.get("evaluation_complete") is True
                and row.get("expected_graphs") == expected_graphs
                and row.get("attempted") == expected_graphs
                and row.get("completed_feasible", 0) + row.get("completed_infeasible", 0) == expected_graphs
                and row.get("mean_common_objective") is not None
                and row.get(objective_field) is not None]
    if not eligible:
        raise ValueError("No fully evaluated validation checkpoint is eligible")
    return min(eligible, key=lambda row: (-float(row["feasibility_rate"]),
                                          float(row[objective_field]), int(row["point"])))


def evaluation_matrix(candidates: list[dict[str, Any]], cohort_sizes: dict[str, int]) -> list[dict[str, Any]]:
    """Build explicit expected evaluation rows; aliases are deliberately omitted."""
    rows = []
    for candidate in candidates:
        for cohort in ("test", "exact", "size_generalization", "snap"):
            rows.append({"evaluation_id": candidate["evaluation_id"], "candidate_id": candidate["evaluation_id"],
                         "method": candidate["method"], "variant": candidate["variant"],
                         "training_seed": candidate["training_seed"], "cohort": cohort,
                         "expected_graphs": cohort_sizes[cohort], "status": "pending",
                         "checkpoint_sha256": candidate["checkpoint_sha256"],
                         "selection_ids": candidate.get("selection_ids", [])})
    classical = {"random_feasible": [60000, 60001, 60002], "greedy": [60000],
                 "kernighan_lin": [60000, 60001, 60002], "metis": [60000]}
    for method, seeds in classical.items():
        for cohort in ("test", "exact", "size_generalization", "snap"):
            for seed in seeds:
                rows.append({"evaluation_id": f"{method}-seed-{seed}-{cohort}", "candidate_id": None,
                             "method": method, "variant": "classical", "training_seed": None,
                             "evaluation_seed": seed, "cohort": cohort,
                             "expected_graphs": cohort_sizes[cohort], "status": "pending",
                             "checkpoint_sha256": None, "selection_ids": []})
    # The order robustness cohort is a paired repeat over the frozen test graph IDs.
    for candidate in candidates:
        if candidate.get("phase") == "phase5b" and candidate.get("method") in {"graphsage_dqn", "mlp_dqn", "imitation"}:
            rows.append({"evaluation_id": candidate["evaluation_id"] + "-shuffled",
                         "candidate_id": candidate["evaluation_id"], "method": candidate["method"],
                         "variant": "shuffled_node_order", "training_seed": candidate["training_seed"],
                         "cohort": "order-shuffled", "expected_graphs": cohort_sizes["test"],
                         "status": "pending", "checkpoint_sha256": candidate["checkpoint_sha256"],
                         "selection_ids": candidate.get("selection_ids", [])})
    for method, seeds in (("greedy", [60000]), ("random_feasible", [60000, 60001, 60002])):
        for seed in seeds:
            rows.append({"evaluation_id": f"{method}-seed-{seed}-order-shuffled",
                         "candidate_id": None, "method": method, "variant": "shuffled_node_order",
                         "training_seed": None, "evaluation_seed": seed, "cohort": "order-shuffled",
                         "expected_graphs": cohort_sizes["test"], "status": "pending",
                         "checkpoint_sha256": None, "selection_ids": []})
    rows.append({"evaluation_id": "exact-exact", "candidate_id": None, "method": "exact",
                 "variant": "exact_solver", "training_seed": None, "evaluation_seed": 60000,
                 "cohort": "exact", "expected_graphs": cohort_sizes["exact"],
                 "status": "pending", "checkpoint_sha256": None, "selection_ids": []})
    return rows


def validate_evaluation_group(group: dict[str, Any], *, protocol_sha256: str,
                              evaluation_id: str, checkpoint_sha256: str | None,
                              expected_graph_ids: list[str]) -> list[dict[str, Any]]:
    if (group.get("protocol_sha256") != protocol_sha256
            or group.get("evaluation_id") != evaluation_id
            or group.get("checkpoint_sha256") != checkpoint_sha256):
        raise ValueError("Cached evaluation group identity differs from the frozen run")
    rows = group.get("rows")
    if not isinstance(rows, list):
        raise ValueError("Cached evaluation group does not contain graph-level rows")
    ids = [row.get("graph_id") for row in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(expected_graph_ids):
        raise ValueError("Cached evaluation group does not cover the frozen cohort exactly once")
    return rows

