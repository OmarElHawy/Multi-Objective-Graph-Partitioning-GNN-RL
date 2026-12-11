"""Verify cut accounting and the finite-horizon reward identity."""

from math import fsum
from random import Random

import networkx as nx
import pytest

from graph_partitioning.env.partition_env import GraphPartitionEnv
from graph_partitioning.evaluation.metrics import evaluate_partition
from graph_partitioning.evaluation.objective import DEFAULT_WEIGHTS, ObjectiveWeights


def test_hand_worked_episode_counts_an_edge_when_its_second_endpoint_is_assigned() -> None:
    graph = nx.path_graph(4)
    env = GraphPartitionEnv(graph)
    _, reset_info = env.reset()
    assert reset_info["node_order"] == (1, 2, 0, 3)
    rewards, cut_increments = [], []
    for action in (0, 1, 0, 1):
        obs, reward, _, _, info = env.step(action)
        rewards.append(reward)
        cut_increments.append(info["newly_cut_weight"])
    assert cut_increments == [0, 1, 0, 0]
    assert rewards == pytest.approx([0, -1 / 6, 0, 0])
    independent = evaluate_partition(graph, obs["assignment"])
    assert info["metrics"] == independent
    assert fsum(cut_increments) == info["accumulated_cut_weight"] == independent.edge_cut
    assert fsum(rewards) == pytest.approx(-independent.objective)


@pytest.mark.parametrize("cut,balance", [(0.2, 0.8), (0.5, 0.5), (0.8, 0.2), (1, 0), (0.5, 0)])
def test_reward_identity_under_planned_and_explicit_nonrenormalized_weights(cut, balance) -> None:
    graph = nx.path_graph(5)
    weights = ObjectiveWeights(lambda_cut=cut, lambda_balance=balance)
    env = GraphPartitionEnv(graph, reward_weights=weights)
    env.reset(options={"node_order": tuple(range(5))})
    rewards = []
    for action in (0, 0, 1, 1, 1):
        obs, reward, _, _, info = env.step(action)
        rewards.append(reward)
    assert obs["partition_loads"].tolist() == [2, 3]
    assert info["terminal_reward"] == pytest.approx(-balance * 0.2)
    assert fsum(rewards) == pytest.approx(-(cut / 4 + balance * 0.2))
    assert info["episode_return"] == pytest.approx(-info["reward_objective"])
    common = evaluate_partition(graph, obs["assignment"], weights=DEFAULT_WEIGHTS)
    assert info["metrics"] == common
    assert info["evaluation_objective"] == pytest.approx(0.225)


def test_zero_weight_edges_contribute_no_cut_reward() -> None:
    graph = nx.path_graph(3)
    nx.set_edge_attributes(graph, 0, "weight")
    env = GraphPartitionEnv(graph)
    env.reset()
    rewards = []
    for action in (0, 1, 1):
        _, reward, _, _, info = env.step(action)
        assert info["cut_reward"] == info["newly_cut_weight"] == 0
        rewards.append(reward)
    assert rewards == pytest.approx([0, 0, -1 / 6])
    assert info["metrics"].cut_ratio == 0 and info["metrics"].imbalance == pytest.approx(1 / 3)


def test_mask_ablation_preserves_nonempty_rule_and_scores_terminal_violation() -> None:
    graph = nx.path_graph(4)
    ordinary = GraphPartitionEnv(graph)
    ablated = GraphPartitionEnv(graph, mask_overload=False)
    for env in (ordinary, ablated):
        env.reset()
        env.step(0)
        obs, _, _, _, _ = env.step(0)
        if env is ordinary:
            assert obs["action_mask"].tolist() == [0, 1]
        else:
            assert obs["action_mask"].tolist() == [1, 1]
    obs, _, _, _, info = ablated.step(0)
    assert obs["action_mask"].tolist() == [0, 1]
    assert info["fallback_count"] == 0
    with pytest.raises(ValueError, match="masked"):
        ablated.step(0)
    obs, reward, terminated, truncated, info = ablated.step(1)
    assert terminated and not truncated
    assert obs["partition_loads"].tolist() == [3, 1]
    assert info["metrics"].empty_partitions == 0 and info["metrics"].total_overload == 1
    assert info["terminal_reward"] == pytest.approx(-(0.5 * 0.5 + 10 * 0.25))
    assert reward == pytest.approx(-1 / 6 - 0.25 - 2.5)
    assert info["episode_return"] == pytest.approx(-info["evaluation_objective"])


def test_randomized_small_graphs_preserve_incremental_cut_and_feasibility() -> None:
    rng = Random(62000)
    for seed in range(32):
        nodes = 2 + seed % 12
        graph = nx.fast_gnp_random_graph(nodes, rng.random(), seed=seed)
        nx.set_edge_attributes(graph, {edge: rng.randrange(0, 20) / 4 for edge in graph.edges}, "weight")
        env = GraphPartitionEnv(graph, node_order="shuffled")
        obs, _ = env.reset(seed=seed)
        increments, rewards, visited = [], [], []
        for step in range(nodes):
            action = rng.choice([i for i, allowed in enumerate(obs["action_mask"]) if allowed])
            obs, reward, terminated, truncated, info = env.step(action)
            assert terminated is (step == nodes - 1) and not truncated
            assert info["fallback_count"] == 0
            increments.append(info["newly_cut_weight"])
            rewards.append(reward)
            visited.append(info["assigned_node"])
            assert env.observation_space.contains(obs)
        assert sorted(visited) == list(range(nodes))
        metrics = evaluate_partition(graph, obs["assignment"])
        assert metrics.feasible and info["metrics"] == metrics
        assert fsum(increments) == pytest.approx(metrics.edge_cut)
        assert fsum(rewards) == pytest.approx(-metrics.objective)
