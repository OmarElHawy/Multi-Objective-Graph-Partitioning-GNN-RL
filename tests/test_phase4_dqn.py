"""Hand-check replay, target masking, scheduling, and controlled DQN learning."""

from dataclasses import replace

import networkx as nx
import numpy as np
import pytest
import torch

from graph_partitioning.agents.dqn import DQNAgent, DQNConfig, bellman_targets, huber_loss, masked_values
from graph_partitioning.agents.replay_buffer import ReplayBuffer, Transition
from graph_partitioning.env.partition_env import GraphPartitionEnv
from graph_partitioning.models.inputs import GraphStore
from graph_partitioning.models.q_network import ModelSpec


def known_actions(store):
    transitions = []
    for last_action in (0, 1):
        env = GraphPartitionEnv(nx.path_graph(3))
        obs, info = env.reset(options={"node_order": (0, 1, 2)})
        order = info["node_order"]
        for action in (0, 1, last_action):
            state = store.snapshot("tiny", obs, order)
            obs, reward, terminated, truncated, _ = env.step(action)
            next_state = store.snapshot("tiny", obs, order)
            transitions.append(Transition(state, action, reward, next_state, terminated, truncated))
    return transitions


def test_replay_eviction_and_lossless_real_observations():
    env = GraphPartitionEnv(nx.path_graph(4))
    store = GraphStore()
    obs, info = env.reset(options={"node_order": (3, 1, 2, 0)})
    initial = obs
    replay = ReplayBuffer(2, 17)
    second = ReplayBuffer(2, 17)
    rows = []
    for action in (0, 1, 0, 1):
        previous = store.snapshot("path", obs, info["node_order"])
        obs, reward, term, trunc, _ = env.step(action)
        current = store.snapshot("path", obs, info["node_order"])
        reconstructed = store.observation(current)
        assert reconstructed["graph"] is obs["graph"]
        for key in obs.keys() - {"graph"}:
            np.testing.assert_array_equal(reconstructed[key], obs[key])
        transition = Transition(previous, action, reward, current, term, trunc)
        rows.append(transition)
        replay.append(transition)
        second.append(transition)
    initial["assignment"][:] = 1
    assert list(rows[0].state.assignment) == [255] * 4
    assert rows[-1].next_state.node_order == (3, 1, 2, 0)
    assert rows[-1].next_state.terminal and not any(rows[-1].next_state.action_mask)
    assert replay.sample(2) == second.sample(2)
    assert set(replay.items) == set(rows[-2:])
    assert len(store.graphs) == 1 and replay.measured_bytes() > 0


def test_masked_target_terminal_and_truncation_hand_example():
    rewards = torch.tensor([-0.2, -0.3, 0.1])
    active = torch.tensor([True, False, True])
    q = torch.tensor([[10.0, 1.2], [0.4, 20.0]], requires_grad=True)
    mask = torch.tensor([[False, True], [True, False]])
    result = bellman_targets(rewards, active, q, mask, gamma=1.0)
    torch.testing.assert_close(result, torch.tensor([1.0, -0.3, 0.5]))
    assert result.grad_fn is None and result.isfinite().all()
    all_terminal = bellman_targets(rewards, torch.zeros(3, dtype=torch.bool), None, None, 1.0)
    torch.testing.assert_close(all_terminal, rewards)
    with pytest.raises(ValueError, match="valid action"):
        masked_values(q, torch.zeros_like(mask))
    store = GraphStore()
    live = known_actions(store)[0]
    assert replace(live, truncated=True).next_state.terminal is False
    with pytest.raises(ValueError, match="terminated"):
        replace(known_actions(store)[2], terminated=False, truncated=True)


def test_huber_clipping_and_epsilon_schedule(phase4_settings):
    loss = huber_loss(torch.tensor([0.0, 2.0, 5.0]), torch.tensor([0.0, 0.5, 0.0]))
    assert loss.item() == pytest.approx(5.5 / 3)
    cfg = DQNConfig(**phase4_settings["dqn"])
    assert cfg.epsilon(0, 5000) == 1.0
    assert cfg.epsilon(1500, 5000) == pytest.approx(0.525)
    assert cfg.epsilon(3000, 5000) == cfg.epsilon(5000, 5000) == 0.05
    assert not any(cfg.should_update(i, i) for i in range(1, 1001))
    assert cfg.should_update(1004, 1004)
    assert sum(cfg.should_update(i, i) for i in range(1, 5001)) == 1000
    assert not cfg.should_update(1004, 63)


def test_mixed_update_filters_terminals_and_syncs_frozen_target(phase4_settings):
    torch.manual_seed(11)
    cfg = replace(DQNConfig(**phase4_settings["dqn"]), target_update_learner_steps=2, gradient_clip=0.01)
    spec = ModelSpec("graphsage_dqn", **phase4_settings["graphsage"])
    store = GraphStore()
    seq = known_actions(store)
    agent = DQNAgent(spec, cfg, "cpu", 11)
    seen = []
    agent.target.register_forward_pre_hook(
        lambda module, inputs: seen.append((module.training, inputs[0].decision.shape[0])))
    encoder = [p.detach().clone() for p in agent.online.encoder.parameters()]
    target = [p.detach().clone() for p in agent.target.parameters()]
    result = agent.learn(store, [replace(seq[0], truncated=True), seq[2]])
    assert seen == [(False, 1)]
    assert np.isfinite(result["loss"])
    assert all(p.grad is None for p in agent.target.parameters())
    assert all(torch.equal(old, current) for old, current in zip(target, agent.target.parameters(), strict=True))
    assert any(not torch.equal(old, current)
               for old, current in zip(encoder, agent.online.encoder.parameters(), strict=True))
    norm = torch.linalg.vector_norm(torch.cat([p.grad.flatten() for p in agent.online.parameters()]))
    assert norm.item() <= 0.010001
    agent.learn(store, [seq[2]])
    assert seen == [(False, 1)] and agent.updates == 2
    assert all(torch.equal(online, target) for online, target in zip(agent.online.parameters(), agent.target.parameters()))


def test_controlled_graphsage_learns_real_action_preference_reproducibly(phase4_settings):
    store = GraphStore()
    seq = known_actions(store)
    last = [seq[2], seq[5]]
    assert last[1].reward > last[0].reward
    cfg = DQNConfig(**phase4_settings["dqn"])
    spec = ModelSpec("graphsage_dqn", **phase4_settings["graphsage"])
    values = []
    for _ in range(2):
        torch.manual_seed(11)
        agent = DQNAgent(spec, cfg, "cpu", 11)
        for i in range(90):
            agent.learn(store, last)
        assert agent.action(last[0].state, store, epsilon=0) == 1
        assert agent.action(last[0].state, store, epsilon=0) == 1
        assert {agent.action(last[0].state, store, epsilon=1) for _ in range(50)} == {0, 1}
        values.append([p.detach().clone() for p in agent.online.parameters()])
    for left, right in zip(*values, strict=True):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
