from __future__ import annotations

import networkx as nx
import pytest
import torch

from graph_partitioning.baselines.common import PartitionConfig
from graph_partitioning.evaluation.metrics import PartitionGraph, evaluate_partition
from graph_partitioning.evaluation.objective import ObjectiveWeights
from graph_partitioning.evaluation.phase5e import (
    deterministic_order_manifest,
    evaluation_matrix,
    freeze_protocol,
    gap_fields,
    outcome_status,
    require_split,
    resolve_partition_config,
    score_assignment,
    select_validation_checkpoint,
    summarize_outcomes,
    verify_protocol,
    validate_evaluation_group,
)
from graph_partitioning.evaluation.phase5e_reporting import (
    expand_selection_rows,
    nondominated_feasible_points,
    paired_graph_differences,
    seed_aggregate,
    seed_level_summary,
)
from graph_partitioning.evaluation.learned import rollout_model
from graph_partitioning.models.q_network import ModelSpec


class PreferPartitionZero(torch.nn.Module):
    def forward(self, inputs):
        return torch.tensor([[9.0, -9.0]], dtype=torch.float32)


def test_protocol_hash_round_trip_and_tamper_detection() -> None:
    frozen = freeze_protocol({"schema_version": 1, "weights": {"cut": 0.5}})
    verify_protocol(frozen)
    assert freeze_protocol({"weights": {"cut": 0.5}, "schema_version": 1}) == frozen
    frozen["weights"]["cut"] = 0.2
    with pytest.raises(ValueError, match="hash"):
        verify_protocol(frozen)


def test_cohort_guard_rejects_split_leakage_and_duplicates() -> None:
    require_split([{"graph_id": "a", "split": "test"}], "test", 1)
    with pytest.raises(ValueError, match="outside split"):
        require_split([{"graph_id": "a", "split": "validation"}], "test")
    with pytest.raises(ValueError, match="unique"):
        require_split([{"graph_id": "a", "split": "test"},
                       {"graph_id": "a", "split": "test"}], "test")


def test_order_manifest_is_deterministic_and_contains_one_valid_order_per_graph() -> None:
    rows = [{"graph_id": "g2", "nodes": 5}, {"graph_id": "g1", "nodes": 3}]
    first = deterministic_order_manifest(rows, 61000)
    assert first == deterministic_order_manifest(rows, 61000)
    assert first["graph_count"] == 2
    assert set(first["orders"]) == {"g1", "g2"}
    assert sorted(first["orders"]["g1"]) == [0, 1, 2]
    assert sorted(first["orders"]["g2"]) == [0, 1, 2, 3, 4]


def test_validation_selection_requires_complete_coverage_and_uses_earliest_tie_break() -> None:
    rows = [
        {"point": 5000, "expected_graphs": 180, "attempted": 180, "evaluation_complete": True,
         "completed_feasible": 180, "completed_infeasible": 0, "feasibility_rate": 1.0,
         "mean_common_objective": 0.2, "mean_training_objective": 0.3},
        {"point": 10000, "expected_graphs": 180, "attempted": 180, "evaluation_complete": True,
         "completed_feasible": 180, "completed_infeasible": 0, "feasibility_rate": 1.0,
         "mean_common_objective": 0.2, "mean_training_objective": 0.1},
        {"point": 0, "expected_graphs": 180, "attempted": 179, "evaluation_complete": False,
         "completed_feasible": 179, "completed_infeasible": 0, "feasibility_rate": 179 / 180,
         "mean_common_objective": 0.01, "mean_training_objective": 0.01},
    ]
    assert select_validation_checkpoint(rows, objective_field="mean_common_objective")["point"] == 5000
    assert select_validation_checkpoint(rows, objective_field="mean_training_objective")["point"] == 10000


def test_matrix_omits_aliases_and_cached_group_requires_protocol_checkpoint_and_full_cohort() -> None:
    candidate = {"evaluation_id": "e1", "method": "graphsage_dqn", "variant": "full",
                 "training_seed": 11, "checkpoint_sha256": "abc", "selection_ids": ["s1", "alias"]}
    rows = evaluation_matrix([candidate], {"test": 2, "exact": 1,
                                           "size_generalization": 1, "snap": 1})
    assert sum(row["method"] == "graphsage_dqn" for row in rows) == 4
    assert sum(row["method"] == "exact" for row in rows) == 1
    group = {"protocol_sha256": "p", "evaluation_id": "e1", "checkpoint_sha256": "abc",
             "rows": [{"graph_id": "a"}, {"graph_id": "b"}]}
    assert validate_evaluation_group(group, protocol_sha256="p", evaluation_id="e1",
                                     checkpoint_sha256="abc", expected_graph_ids=["a", "b"]) == group["rows"]
    group["checkpoint_sha256"] = "changed"
    with pytest.raises(ValueError, match="identity"):
        validate_evaluation_group(group, protocol_sha256="p", evaluation_id="e1",
                                  checkpoint_sha256="abc", expected_graph_ids=["a", "b"])


def test_matrix_includes_only_frozen_sequential_methods_in_shuffled_order_cohort() -> None:
    candidates = [
        {"evaluation_id": "sage", "method": "graphsage_dqn", "variant": "full", "phase": "phase5b",
         "training_seed": 11, "checkpoint_sha256": "a", "selection_ids": ["s1"]},
        {"evaluation_id": "mlp", "method": "mlp_dqn", "variant": "full", "phase": "phase5b",
         "training_seed": 11, "checkpoint_sha256": "b", "selection_ids": ["s2"]},
        {"evaluation_id": "imitation", "method": "imitation", "variant": "full", "phase": "phase5b",
         "training_seed": 11, "checkpoint_sha256": "c", "selection_ids": ["s3"]},
        {"evaluation_id": "double", "method": "graphsage_double_dqn", "variant": "double", "phase": "phase5c",
         "training_seed": 11, "checkpoint_sha256": "d", "selection_ids": ["s4"]},
    ]
    rows = evaluation_matrix(candidates, {"test": 225, "exact": 90,
                                          "size_generalization": 150, "snap": 1})
    shuffled = [row for row in rows if row["cohort"] == "order-shuffled"]
    assert len(shuffled) == 7  # Three learned methods, Greedy, and three Random Feasible replicates.
    assert {row["method"] for row in shuffled} == {"graphsage_dqn", "mlp_dqn", "imitation",
                                                    "greedy", "random_feasible"}
    assert all(row["expected_graphs"] == 225 for row in shuffled)


def test_common_and_variant_objectives_preserve_infeasible_assignments() -> None:
    graph = PartitionGraph.from_networkx(nx.path_graph(4))
    assignment = (0, 0, 0, 1)
    weights = ObjectiveWeights(1.0, 0.0, 10.0)
    scored = score_assignment(graph, assignment, tolerance=0.05, training_weights=weights)
    direct = evaluate_partition(graph, assignment)
    assert not scored["feasible"]
    assert scored["total_overload"] == 1
    assert scored["common_objective"] == pytest.approx(direct.objective)
    assert scored["training_objective"] == pytest.approx(
        direct.cut_ratio + 10.0 * direct.normalized_violation)


@pytest.mark.parametrize("mask", [True, False])
def test_variant_configuration_preserves_mask_and_separates_training_from_common_objective(mask: bool) -> None:
    config, training = resolve_partition_config(
        weights={"lambda_cut": 1.0, "lambda_balance": 0.0, "lambda_violation": 10.0},
        tolerance=0.05, mask_overload=mask, node_order=(0, 1, 2, 3))
    assert config.mask_overload is mask
    assert config.weights == ObjectiveWeights(0.5, 0.5, 10.0)
    assert training == ObjectiveWeights(1.0, 0.0, 10.0)


def test_exact_gap_zero_optimum_infeasible_and_negative_gap_cases() -> None:
    assert gap_fields(0.2, 0.0, method_feasible=True, exact_status="optimal") == {
        "absolute_gap": 0.2, "relative_gap_percent": None, "gap_type": "absolute",
        "exact_optimum_match": False, "negative_gap_investigation_required": False}
    invalid = gap_fields(0.0, 0.0, method_feasible=False, exact_status="optimal")
    assert invalid["gap_type"] == "unavailable" and not invalid["exact_optimum_match"]
    negative = gap_fields(0.1, 0.2, method_feasible=True, exact_status="optimal")
    assert negative["negative_gap_investigation_required"]
    assert not negative["exact_optimum_match"]


def test_status_denominators_keep_completed_infeasible_and_failures_separate() -> None:
    assert outcome_status("ok", True) == "completed_feasible"
    assert outcome_status("ok", False) == "completed_infeasible"
    assert outcome_status("unavailable", None) == "backend_unavailable"
    rows = [
        {"graph_id": "a", "status": "completed_feasible", "common_objective": 0.1,
         "training_objective": 0.1, "raw_cut_ratio": 0.2, "raw_imbalance": 0.0,
         "normalized_violation": 0.0, "total_overload": 0},
        {"graph_id": "b", "status": "completed_infeasible", "common_objective": 5.1,
         "training_objective": 5.1, "raw_cut_ratio": 0.2, "raw_imbalance": 0.5,
         "normalized_violation": 0.45, "total_overload": 2},
        {"graph_id": "c", "status": "backend_unavailable"},
    ]
    summary = summarize_outcomes(rows, ["a", "b", "c", "d"])
    assert summary["expected"] == 4 and summary["attempted"] == 3
    assert summary["completed_feasible"] == 1 and summary["completed_infeasible"] == 1
    assert summary["backend_unavailable"] == 1 and summary["missing"] == 1
    assert summary["feasibility_rate_over_expected"] == pytest.approx(0.25)
    assert summary["mean_common_objective_all_completed"] == pytest.approx(2.6)
    assert not summary["evaluation_complete"]


def test_reporting_keeps_infeasible_rows_and_uses_training_seed_aggregation() -> None:
    rows = [
        {"graph_id": "g1", "method": "learned", "candidate_id": "e", "status": "completed_feasible",
         "training_seed": 11, "common_objective": 0.2, "training_objective": 0.3,
         "raw_cut_ratio": 0.4, "raw_imbalance": 0.0, "normalized_violation": 0.0,
         "total_overload": 0, "inference_seconds": 0.01},
        {"graph_id": "g2", "method": "learned", "candidate_id": "e", "status": "completed_infeasible",
         "training_seed": 11, "common_objective": 2.0, "training_objective": 2.1,
         "raw_cut_ratio": 0.2, "raw_imbalance": 0.5, "normalized_violation": 0.1,
         "total_overload": 1, "inference_seconds": 0.02},
    ]
    selections = [{"evaluation_id": "e", "method_key": "primary", "method_label": "Primary",
                   "selection_id": "s", "is_alias": False}]
    expanded = expand_selection_rows(rows, selections)
    seed = seed_level_summary(expanded, group_fields=("method_key", "training_seed"),
                              expected_graph_ids=["g1", "g2"])
    assert seed[0]["completed_infeasible"] == 1
    assert seed[0]["mean_common_objective"] == pytest.approx(1.1)
    assert seed[0]["feasibility_rate_over_expected"] == 0.5
    across = seed_aggregate(seed, group_fields=("method_key",),
                            metric_fields=("common_objective", "raw_cut_ratio"))
    assert across[0]["seed_count"] == 1
    assert across[0]["common_objective_mean_across_seeds"] == pytest.approx(1.1)


def test_snap_reporting_expands_selection_aliases_once_and_separates_evaluation_seeds() -> None:
    rows = [
        {"graph_id": "snap-full", "method": "graphsage_dqn", "candidate_id": "e1",
         "status": "completed_feasible", "training_seed": 11, "evaluation_seed": 60000,
         "common_objective": 0.2},
        {"graph_id": "snap-full", "method": "random_feasible", "candidate_id": None,
         "status": "completed_feasible", "training_seed": None, "evaluation_seed": 60000,
         "common_objective": 0.3},
        {"graph_id": "snap-full", "method": "random_feasible", "candidate_id": None,
         "status": "completed_feasible", "training_seed": None, "evaluation_seed": 60001,
         "common_objective": 0.4},
    ]
    selections = [
        {"evaluation_id": "e1", "method_key": "graphsage_dqn", "method_label": "GraphSAGE-DQN",
         "selection_id": "selected", "is_alias": False},
        {"evaluation_id": "e1", "method_key": "sensitivity_05", "method_label": "Sensitivity 0.5/0.5",
         "selection_id": "alias", "is_alias": True},
    ]

    expanded = expand_selection_rows(rows, selections)
    summaries = seed_level_summary(expanded,
                                   group_fields=("method_key", "training_seed", "evaluation_seed"),
                                   expected_graph_ids=["snap-full"])

    assert len(expanded) == 4
    assert len(summaries) == 4
    assert {(row["method_key"], row["training_seed"], row["evaluation_seed"])
            for row in summaries} == {
                ("graphsage_dqn", 11, 60000), ("sensitivity_05", 11, 60000),
                ("random_feasible", None, 60000), ("random_feasible", None, 60001),
            }
    assert all(row["evaluation_complete"] for row in summaries)


def test_unavailable_classical_backend_has_no_feasibility_rate() -> None:
    from graph_partitioning.evaluation.phase5e_reporting import classical_graph_summary

    summary = classical_graph_summary(
        [{"graph_id": "g1", "method_key": "metis", "status": "backend_unavailable"}],
        group_fields=("method_key",), expected_graph_ids=["g1"])
    assert summary[0]["attempted_evaluations"] == 1
    assert summary[0]["completed_evaluations"] == 0
    assert summary[0]["feasibility_rate_mean_across_graphs"] is None


def test_paired_graph_comparison_and_observed_feasible_nondominated_points() -> None:
    left = [{"graph_id": "g1", "status": "completed_feasible", "common_objective": 0.3},
            {"graph_id": "g2", "status": "completed_feasible", "common_objective": 0.4}]
    right = [{"graph_id": "g1", "status": "completed_feasible", "common_objective": 0.2},
             {"graph_id": "g2", "status": "timeout", "common_objective": None}]
    paired = paired_graph_differences(left, right, metric="common_objective")
    assert paired["paired_graphs"] == 1
    assert paired["mean_left_minus_right"] == pytest.approx(0.1)
    points = nondominated_feasible_points([
        {"method_key": "a", "training_seed": 11, "fully_feasible_all_observations": True,
         "mean_raw_cut_ratio": 0.3, "mean_raw_imbalance": 0.1},
        {"method_key": "b", "training_seed": 11, "fully_feasible_all_observations": True,
         "mean_raw_cut_ratio": 0.4, "mean_raw_imbalance": 0.2},
        {"method_key": "c", "training_seed": 11, "fully_feasible_all_observations": False,
         "mean_raw_cut_ratio": 0.1, "mean_raw_imbalance": 0.0},
    ])
    assert [row["method_key"] for row in points] == ["a"]


@pytest.mark.parametrize("mask, expected_feasible", [(True, True), (False, False)])
def test_sequential_rollout_respects_variant_capacity_mask_and_never_repairs(mask, expected_feasible) -> None:
    graph = PartitionGraph.from_networkx(nx.path_graph(4))
    config = PartitionConfig(mask_overload=mask, node_order=(0, 1, 2, 3))
    spec = ModelSpec("graphsage_dqn", 64, 0.1, 2, "mean", "relu")
    assignment, info, order = rollout_model(PreferPartitionZero().eval(), spec, graph, config,
                                            torch.device("cpu"), 60000, f"fixture-{mask}")
    measured = evaluate_partition(graph, assignment)
    assert order == (0, 1, 2, 3)
    assert measured.complete
    assert (measured.feasible is True) is expected_feasible
    assert measured.empty_partitions == 0
    if mask:
        assert measured.total_overload == 0
    else:
        assert measured.total_overload > 0
    # The outcome remains exactly the policy's assignment; no post-rollout repair is applied.
    assert tuple(assignment) == (0, 0, 0, 1) if not mask else tuple(assignment) in {
        (0, 0, 1, 1), (0, 1, 0, 1), (1, 0, 0, 1)}
