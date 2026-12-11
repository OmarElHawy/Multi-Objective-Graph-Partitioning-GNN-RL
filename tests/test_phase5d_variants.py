"""Regression tests for Phase 5D ablation propagation and variant-aware scoring."""

from __future__ import annotations

import sys
from pathlib import Path

import networkx as nx
import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from graph_partitioning.agents.phase5d import (VARIANTS, expected_dqn_updates, phase5d_run_matrix,
                                               select_phase5d_checkpoint, paired_seed_differences,
                                               observed_nondominated_seed_points, build_protocol_body)
from graph_partitioning.agents.training import model_config
from graph_partitioning.baselines.common import PartitionConfig
from graph_partitioning.data.preprocess import load_config
from graph_partitioning.env.partition_env import GraphPartitionEnv
from graph_partitioning.evaluation.learned import rollout_model
from graph_partitioning.evaluation.metrics import PartitionGraph, evaluate_partition
from graph_partitioning.evaluation.objective import ObjectiveWeights
from graph_partitioning.evaluation.phase5d import (completed_evaluation_row, outcome_row,
                                                    score_completed_assignment, summarize_checkpoint,
                                                    variant_partition_config)
from graph_partitioning.models.q_network import ModelSpec


@pytest.fixture(scope="module")
def configs():
    experiment = load_config(ROOT / "configs/experiments.yaml")
    defaults = load_config(ROOT / "configs/default.yaml")
    common = load_config(ROOT / "configs/default.yaml")
    return experiment, defaults, common


@pytest.fixture(scope="module")
def graph():
    instance = nx.empty_graph(4)
    nx.set_node_attributes(instance, 1, "load")
    return PartitionGraph.from_networkx(instance)


class AlwaysPartitionZero(nn.Module):
    def forward(self, batch):
        return batch.decision.new_tensor([1.0, 0.0]).repeat(batch.decision.shape[0], 1)


def test_frozen_variant_matrix_and_exact_update_budget():
    assert VARIANTS == ("no_overload_mask", "no_balance_reward", "sensitivity_02", "sensitivity_08")
    assert len(phase5d_run_matrix()) == 20
    assert expected_dqn_updates(30000) == 7250
    assert expected_dqn_updates(30000, 1000, 4) == 7250


def test_protocol_body_freezes_full_cohort_variants_and_exact_runtime():
    body = build_protocol_body(ROOT, require_smoke=True)
    assert len(body["training_pool"]["graph_ids"]) == 900
    assert len(body["validation"]["graph_ids"]) == 180
    assert len(body["run_matrix"]) == 20
    assert body["dqn"]["environment_steps_per_seed"] == 30000
    assert body["dqn"]["expected_learner_updates"] == 7250
    assert body["software"]["torch"] == "2.5.1+cu121"
    assert body["software"]["torch_geometric"] == "2.7.0"
    assert body["software"]["requirements_lock_sha256"]
    assert body["software"]["cuda_verification_lock_sha256"]
    assert len(body["software"]["installed_distributions"]) > 10
    assert set(body["initial_model_hashes"]) == {"11", "22", "33", "44", "55"}
    assert body["reserved_splits"] == ["test", "exact_benchmark", "size_generalization", "snap_email_eu_core"]


def test_existing_model_config_propagates_only_intended_variant(configs):
    experiment, defaults, common = configs
    expected = {
        "no_overload_mask": (False, (0.5, 0.5, 10.0)),
        "no_balance_reward": (True, (1.0, 0.0, 10.0)),
        "sensitivity_02": (True, (0.2, 0.8, 10.0)),
        "sensitivity_08": (True, (0.8, 0.2, 10.0)),
    }
    for variant, (mask, weights) in expected.items():
        method, config, reward = model_config("graphsage_dqn", variant, experiment, defaults, common)
        assert method == "graphsage_dqn"
        assert config.partitions == 2
        assert config.mask_overload is mask
        assert defaults["environment"]["enforce_nonempty"] is True
        assert (reward.lambda_cut, reward.lambda_balance, reward.lambda_violation) == pytest.approx(weights)


def test_variant_evaluator_uses_no_overload_mask_without_repair(configs, graph):
    experiment, defaults, common = configs
    full = model_config("graphsage_dqn", "full", experiment, defaults, common)[1]
    no_mask = model_config("graphsage_dqn", "no_overload_mask", experiment, defaults, common)[1]
    rewards = model_config("graphsage_dqn", "no_overload_mask", experiment, defaults, common)[2]
    protocol = {"variant_configurations": {
        "full": {"method": "graphsage_dqn", "mask_overload": True, "enforce_nonempty": True,
                 "training_reward_weights": {"lambda_cut": 0.5, "lambda_balance": 0.5,
                                             "lambda_violation": 10.0}},
        "no_overload_mask": {"method": "graphsage_dqn", "mask_overload": False,
                 "enforce_nonempty": True,
                 "training_reward_weights": {"lambda_cut": 0.5, "lambda_balance": 0.5,
                                             "lambda_violation": 10.0}}},
        "common_evaluation_weights": {"lambda_cut": 0.5, "lambda_balance": 0.5,
                                      "lambda_violation": 10.0}}
    full_config, _ = variant_partition_config("full", experiment, defaults, common, protocol)
    no_mask_config, no_mask_reward = variant_partition_config(
        "no_overload_mask", experiment, defaults, common, protocol)
    assert full_config.mask_overload is True
    assert no_mask_config.mask_overload is False
    assert full_config.mask_overload == full.mask_overload
    assert no_mask_config.mask_overload == no_mask.mask_overload

    spec = ModelSpec("graphsage_dqn", hidden_channels=64, dropout=0.1,
                     layers=2, aggregation="mean", activation="relu")
    policy = AlwaysPartitionZero().eval()
    full_assignment, full_info, _ = rollout_model(policy, spec, graph, full_config,
                                                  torch.device("cpu"), 10, "tiny")
    no_mask_assignment, no_mask_info, _ = rollout_model(policy, spec, graph, no_mask_config,
                                                        torch.device("cpu"), 10, "tiny")
    full_metrics = evaluate_partition(graph, full_assignment, weights=full_config.weights)
    no_mask_metrics = evaluate_partition(graph, no_mask_assignment, weights=no_mask_config.weights)

    assert full_metrics.feasible
    assert full_metrics.total_overload == 0
    assert not no_mask_metrics.feasible
    assert no_mask_metrics.total_overload == 1
    assert full_info["genuine_decisions"] + full_info["forced_nonempty_preserving_decisions"] == 4
    assert no_mask_info["genuine_decisions"] + no_mask_info["forced_nonempty_preserving_decisions"] == 4
    assert no_mask_info["forced_nonempty_preserving_decisions"] >= 1
    assert all(load > 0 for load in no_mask_metrics.partition_loads)

    candidate = {"variant": "no_overload_mask", "seed": 11, "point": 5000,
                 "checkpoint": "synthetic.pt", "checkpoint_sha256": "synthetic-sha",
                 "parameter_sha256": "synthetic-parameters", "mask_overload": False}
    record = {"graph_id": "validation-tiny", "family": "er", "nodes": 4, "seed": 99}
    row = completed_evaluation_row(candidate=candidate, record=record,
                                   assignment=no_mask_assignment, graph=graph,
                                   config=no_mask_config, reward_weights=no_mask_reward,
                                   inference_seconds=0.001, fallback_count=0,
                                   genuine_decisions=no_mask_info["genuine_decisions"],
                                   forced_decisions=no_mask_info["forced_nonempty_preserving_decisions"],
                                   node_order=tuple(range(4)))
    assert row["status"] == "completed_infeasible"
    assert row["feasible"] is False
    assert row["total_overload"] == 1
    assert row["common_evaluation_lambda_cut"] == 0.5
    assert row["training_lambda_cut"] == 0.5
    summary = summarize_checkpoint([row], candidate, ["validation-tiny"])
    assert summary["evaluation_complete"]
    assert summary["completed_infeasible"] == 1
    assert summary["feasibility_rate"] == 0.0  # denominator is the expected cohort
    assert summary["mean_common_objective"] == row["common_objective"]


@pytest.mark.parametrize("variant,expected", [
    ("full", (0.5, 0.5, 10.0)),
    ("no_overload_mask", (0.5, 0.5, 10.0)),
    ("no_balance_reward", (1.0, 0.0, 10.0)),
    ("sensitivity_02", (0.2, 0.8, 10.0)),
    ("sensitivity_08", (0.8, 0.2, 10.0)),
])
def test_training_reward_return_identity_for_feasible_and_infeasible_episodes(configs, graph, variant, expected):
    experiment, defaults, common = configs
    _, partition_config, reward_weights = model_config("graphsage_dqn", variant, experiment, defaults, common)
    assert (reward_weights.lambda_cut, reward_weights.lambda_balance,
            reward_weights.lambda_violation) == pytest.approx(expected)
    # The no-mask policy chooses partition 0 whenever possible and creates a completed
    # infeasible episode; the capacity-masked variants stay feasible on this fixture.
    env = GraphPartitionEnv(graph, tolerance=partition_config.tolerance,
                            reward_weights=reward_weights, evaluation_weights=partition_config.weights,
                            mask_overload=partition_config.mask_overload)
    obs, info = env.reset(seed=3, options={"node_order": tuple(range(4))})
    total = 0.0
    terminated = False
    while not terminated:
        mask = obs["action_mask"]
        action = 0 if mask[0] else 1
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        assert not truncated
    assert total == pytest.approx(-info["reward_objective"], abs=1e-12)
    assert info["evaluation_objective"] == pytest.approx(
        partition_config.weights.score(info["metrics"].cut_ratio, info["metrics"].imbalance,
                                       info["metrics"].normalized_violation))
    if variant == "no_overload_mask":
        assert not info["metrics"].feasible
    else:
        assert info["metrics"].feasible


def test_completed_infeasible_rows_are_valid_and_missing_outcomes_block_selection():
    candidate = {"variant": "no_overload_mask", "seed": 11, "point": 0,
                 "checkpoint": "candidate.pt", "checkpoint_sha256": "a", "mask_overload": False}
    infeasible = {"graph_id": "a", "status": "completed_infeasible", "feasible": False,
                  "common_objective": 11.0, "training_objective": 11.0,
                  "raw_cut_ratio": 0.2, "raw_imbalance": 0.2, "normalized_violation": 1.0,
                  "total_overload": 1, "overloaded_partitions": 1, "empty_partitions": 0,
                  "inference_seconds": 0.01}
    feasible = {**infeasible, "graph_id": "b", "status": "completed_feasible", "feasible": True,
                "common_objective": 0.1, "training_objective": 0.1, "normalized_violation": 0.0,
                "total_overload": 0, "overloaded_partitions": 0}
    all_rows = [infeasible] + [{**feasible, "graph_id": f"g-{index:03d}"} for index in range(179)]
    expected_ids = [row["graph_id"] for row in all_rows]
    summary = summarize_checkpoint(all_rows, candidate, expected_ids)
    assert summary["completed_infeasible"] == 1
    assert summary["completed_feasible"] == 179
    assert summary["mean_common_objective"] == pytest.approx((11.0 + 179 * 0.1) / 180)
    selected = select_phase5d_checkpoint([summary], objective_field="mean_common_objective")
    assert selected["point"] == 0
    partial = summarize_checkpoint(all_rows[:-1], candidate, expected_ids)
    with pytest.raises(ValueError, match="complete evaluation coverage"):
        select_phase5d_checkpoint([partial], objective_field="mean_common_objective")
    for status in ("timeout", "error", "unavailable"):
        item = outcome_row(candidate, {"graph_id": "a", "family": "er", "nodes": 20, "seed": 99}, status,
                           error="synthetic")
        assert item["status"] == status
        assert item.get("common_objective") is None


def test_pairing_and_observed_seed_level_pareto_duplicates():
    paired = paired_seed_differences({11: 0.3, 22: 0.2}, {11: 0.2, 22: 0.1})
    assert paired["mean_difference"] == pytest.approx(0.1)
    with pytest.raises(ValueError, match="identical nonempty"):
        paired_seed_differences({11: 0.3}, {22: 0.2})
    points = observed_nondominated_seed_points([
        {"seed": 11, "point": 1, "feasibility_rate": 1.0, "mean_cut_ratio": 0.2, "mean_imbalance": 0.1},
        {"seed": 22, "point": 1, "feasibility_rate": 1.0, "mean_cut_ratio": 0.2, "mean_imbalance": 0.1},
        {"seed": 33, "point": 1, "feasibility_rate": 1.0, "mean_cut_ratio": 0.3, "mean_imbalance": 0.2},
        {"seed": 44, "point": 1, "feasibility_rate": 0.8, "mean_cut_ratio": 0.1, "mean_imbalance": 0.0},
    ])
    assert len(points) == 1
    assert points[0]["seed"] == 11
