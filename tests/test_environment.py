"""Verify the Gymnasium API, time evolution, seeding, and observation ownership."""

import gymnasium as gym
import networkx as nx
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from graph_partitioning.env.partition_env import GraphPartitionEnv


@pytest.mark.parametrize("graph,order", [(nx.path_graph(4), "descending_degree_then_node_id"),
                                         (nx.empty_graph(5), "shuffled")])
def test_gymnasium_checker_accepts_composite_variable_observations(graph, order) -> None:
    env = GraphPartitionEnv(graph, node_order=order)
    check_env(env, skip_render_check=True)
    observation, _ = env.reset(seed=11)
    assert env.observation_space.contains(observation)


def test_default_order_actions_and_terminal_state() -> None:
    env = GraphPartitionEnv(nx.path_graph(4))
    with pytest.raises(gym.error.ResetNeeded, match="reset"):
        env.step(0)
    obs, info = env.reset(seed=11)
    assert env.action_space.n == 2
    assert env.observation_space.contains(obs)
    assert info["node_order"] == (1, 2, 0, 3)
    assert obs["current_node"] == 1
    assert obs["assignment"].tolist() == [-1] * 4
    assert obs["partition_loads"].tolist() == [0, 0]
    assert obs["remaining_fraction"] == 1
    assert obs["action_mask"].tolist() == [1, 1]
    assigned = []
    for step, action in enumerate((0, 1, 0, 1), start=1):
        obs, _, terminated, truncated, info = env.step(action)
        assigned.append(info["assigned_node"])
        assert env.observation_space.contains(obs)
        assert np.count_nonzero(obs["assignment"] >= 0) == step
        assert obs["remaining_fraction"] == pytest.approx((4 - step) / 4)
        assert terminated is (step == 4) and truncated is False
        assert info["assignments_made"] == step
    assert assigned == [1, 2, 0, 3]
    assert obs["assignment"].tolist() == [0, 0, 1, 1]
    assert obs["current_node"] == -1 and obs["remaining_fraction"] == 0
    assert obs["action_mask"].tolist() == obs["assigned_neighbor_counts"].tolist() == [0, 0]
    assert info["metrics"].complete and info["metrics"].feasible
    with pytest.raises(gym.error.ResetNeeded, match="reset"):
        env.step(0)
    obs, info = env.reset()
    assert obs["assignment"].tolist() == [-1] * 4
    assert info["accumulated_cut_weight"] == info["episode_return"] == info["fallback_count"] == 0


def test_invalid_actions_never_change_episode_state() -> None:
    env = GraphPartitionEnv(nx.path_graph(4))
    env.reset()
    for invalid in (-1, 2, 0.5, False, np.bool_(True), "0"):
        with pytest.raises(ValueError, match="Invalid partition action"):
            env.step(invalid)
    for action in (0, 1, 0):
        obs, _, _, _, info = env.step(action)
    assert obs["action_mask"].tolist() == [0, 1]
    assert info["assignments_made"] == 3
    with pytest.raises(ValueError, match="masked at step 4"):
        env.step(0)
    obs, _, terminated, _, final = env.step(1)
    assert terminated and final["assignments_made"] == 4
    assert obs["assignment"].tolist() == [0, 0, 1, 1]
    assert final["accumulated_cut_weight"] == 1


def test_graph_features_and_dynamic_observations_are_independent_snapshots() -> None:
    graph = nx.Graph()
    graph.add_nodes_from(range(4))
    nx.set_node_attributes(graph, dict(enumerate([2, 1, 5, 2])), "load")
    nx.set_node_attributes(graph, {0: 99}, "block")
    graph.graph["split"] = "private_metadata"
    graph.add_weighted_edges_from([(1, 0, 2.0), (1, 2, 0.0)])
    env = GraphPartitionEnv(graph)
    first, _ = env.reset()
    assert first["node_loads"].tolist() == [2, 1, 5, 2]
    assert first["graph"].edge_links.tolist() == [[0, 1], [1, 2]]
    assert first["graph"].edges.tolist() == [[2.0], [0.0]]
    np.testing.assert_allclose(first["graph"].nodes,
                               [[0.4, 0.5, 1], [0.2, 1, 1], [1, 0.5, 0], [0.4, 0, 0]])
    graph.remove_edge(0, 1)
    graph.nodes[0]["load"] = 50
    second, _, _, _, _ = env.step(0)
    assert first["graph"] is second["graph"] and first["node_loads"] is second["node_loads"]
    assert not np.shares_memory(first["assignment"], second["assignment"])
    assert first["assignment"].tolist() == [-1] * 4
    assert second["assigned_neighbor_counts"].tolist() == [1, 0]
    first["assignment"][:] = 1
    second["partition_loads"][:] = 99
    second["action_mask"][:] = 0
    for array in (first["graph"].nodes, first["graph"].edge_links,
                  first["graph"].edges, second["node_loads"]):
        with pytest.raises(ValueError):
            array.setflags(write=True)
    third, _, _, _, _ = env.step(0)
    assert third["assignment"].tolist() == [0, 0, -1, -1]
    assert third["partition_loads"].tolist() == [3, 0]
    assert third["normalized_partition_loads"].tolist() == pytest.approx([0.6, 0])


def test_reset_selects_different_sizes_and_replays_a_seeded_or_saved_order() -> None:
    env = GraphPartitionEnv()
    with pytest.raises(ValueError, match="Supply a graph"):
        env.reset()
    obs, info = env.reset(seed=22, options={"graph": nx.empty_graph(7), "node_order": "shuffled"})
    order = info["node_order"]
    again, rerun = env.reset(seed=22, options={"node_order": "shuffled"})
    assert rerun["node_order"] == order and set(order) == set(range(7))
    assert obs["graph"] is again["graph"]
    assert again["graph"].edge_links.shape == (0, 2)
    assert again["graph"].edges.shape == (0, 1)
    assert np.all(again["graph"].nodes[:, 1:] == 0)
    assert env.observation_space.contains(again)
    _, different = env.reset(seed=23, options={"node_order": "shuffled"})
    assert different["node_order"] != order
    _, replay = env.reset(seed=999, options={"node_order": order})
    assert replay["node_order"] == order
    with pytest.raises(ValueError, match="each node ID exactly once"):
        env.reset(options={"node_order": [0] * 7})
    obs, info = env.reset(options={"graph": nx.path_graph(21)})
    assert len(obs["assignment"]) == len(obs["node_loads"]) == 21
    assert obs["graph"].edge_links.shape == (20, 2)
    assert env.observation_space.contains(obs)
    assert info["node_order"][:3] == (1, 2, 3)
