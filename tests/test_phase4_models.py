"""Verify shapes, batch offsets, immutable features, and gradient flow."""

import copy

import networkx as nx
import numpy as np
import pytest
import torch

from graph_partitioning.agents.dqn import DQNAgent, DQNConfig
from graph_partitioning.agents.replay_buffer import Transition
from graph_partitioning.env.partition_env import GraphPartitionEnv
from graph_partitioning.models.inputs import GraphStore, model_batch
from graph_partitioning.models.q_network import ModelSpec, build_model


def states(store):
    first = nx.Graph()
    first.add_nodes_from(range(5))
    first.add_edges_from([(0, 1), (1, 2), (3, 4)])
    a = GraphPartitionEnv(first)
    b = GraphPartitionEnv(nx.empty_graph(7))
    oa, ia = a.reset()
    ob, ib = b.reset()
    oa, *_ = a.step(0)
    return [store.snapshot("a", oa, ia["node_order"]), store.snapshot("b", ob, ib["node_order"])]


@pytest.mark.parametrize("method", ["graphsage_dqn", "mlp_dqn", "imitation"])
def test_individual_and_batched_outputs_match(method, phase4_settings):
    store = GraphStore()
    examples = states(store)
    spec = ModelSpec(method, **phase4_settings["graphsage"])
    model = build_model(spec).eval()
    whole = model_batch(examples, store, graph=spec.uses_graph, device="cpu")
    parts = [model_batch([s], store, graph=spec.uses_graph, device="cpu") for s in examples]
    assert whole.decision.shape == (2, 8)
    assert whole.mask.shape == (2, 2)
    if spec.uses_graph:
        assert whole.graph.x.shape == (12, 6)
        assert whole.graph.ptr.tolist() == [0, 5, 12]
        assert whole.current_indices.tolist() == [examples[0].current_node, 5 + examples[1].current_node]
        assert parts[1].graph.edge_index.shape == (2, 0)
        assert parts[1].graph.edge_index.dtype == torch.long
    output = model(whole)
    assert output.shape == (2, 2)
    assert output.isfinite().all()
    torch.testing.assert_close(output, torch.cat([model(p) for p in parts]), atol=1e-6, rtol=1e-5)
    output.sum().backward()
    assert all(p.grad is not None for p in model.encoder.parameters())
    assert all(p.grad is not None for p in model.head.parameters())


def test_features_are_exact_and_never_contain_graph_identifiers(phase4_settings):
    store = GraphStore()
    env = GraphPartitionEnv(nx.path_graph(4))
    obs, info = env.reset()
    before = store.snapshot("graph_identity_only", obs, info["node_order"])
    obs, *_ = env.step(0)
    after = store.snapshot("graph_identity_only", obs, info["node_order"])
    a = model_batch([before], store, graph=True, device="cpu")
    b = model_batch([after], store, graph=True, device="cpu")
    assert a.graph.edge_index.tolist() == [[0, 1, 2, 1, 2, 3], [1, 2, 3, 0, 1, 2]]
    assert a.graph.x[:, 3:].tolist() == [[1, 0, 0]] * 4
    assert b.graph.x[1, 3:].tolist() == [0, 1, 0]
    torch.testing.assert_close(b.decision[0], torch.tensor([1, 1, 1, 0.5, 0, 0.75, 0.5, 0]))
    assert not obs["graph"].nodes.flags.writeable
    assert b.current_indices.item() == 2
    for action in (1, 0, 1):
        obs, *_ = env.step(action)
    terminal = store.snapshot("graph_identity_only", obs)
    with pytest.raises(ValueError, match="Terminal"):
        model_batch([terminal], store, graph=True, device="cpu")


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_batch_and_dqn_optimizer_update(phase4_settings):
    torch.manual_seed(11)
    store = GraphStore()
    examples = states(store)
    spec = ModelSpec("graphsage_dqn", **phase4_settings["graphsage"])
    cpu = build_model(spec).eval()
    gpu = copy.deepcopy(cpu).cuda()
    expected = cpu(model_batch(examples, store, graph=True, device="cpu"))
    actual = gpu(model_batch(examples, store, graph=True, device="cuda"))
    torch.testing.assert_close(actual.cpu(), expected, rtol=2e-4, atol=2e-5)
    expected.square().sum().backward()
    actual.square().sum().backward()
    for left, right in zip(cpu.parameters(), gpu.parameters(), strict=True):
        assert right.grad is not None
        torch.testing.assert_close(right.grad.cpu(), left.grad, rtol=4e-4, atol=3e-5)

    agent = DQNAgent(spec, DQNConfig(**phase4_settings["dqn"]), "cuda", 11)
    env = GraphPartitionEnv(nx.path_graph(4))
    obs, info = env.reset()
    transition_store = GraphStore()
    state = transition_store.snapshot("gpu-fixture", obs, info["node_order"])
    obs, reward, term, trunc, _ = env.step(0)
    after = transition_store.snapshot("gpu-fixture", obs, info["node_order"])
    before = [p.detach().clone() for p in agent.online.encoder.parameters()]
    target_before = [p.detach().clone() for p in agent.target.parameters()]
    result = agent.learn(transition_store, [Transition(state, 0, reward, after, term, trunc)])
    assert np.isfinite(result["loss"])
    assert any(not torch.equal(old, now) for old, now in zip(before, agent.online.encoder.parameters(), strict=True))
    assert all(torch.equal(old, now) for old, now in zip(target_before, agent.target.parameters(), strict=True))
