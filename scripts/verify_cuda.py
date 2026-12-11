"""Verify actual CUDA GraphSAGE computations and a DQN optimizer update."""

import copy
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import networkx as nx
import torch
import torch_geometric

from graph_partitioning.agents.dqn import DQNAgent, DQNConfig
from graph_partitioning.agents.replay_buffer import Transition
from graph_partitioning.data.preprocess import load_config
from graph_partitioning.env.partition_env import GraphPartitionEnv
from graph_partitioning.models.checkpoint import read_checkpoint, save_checkpoint
from graph_partitioning.models.inputs import GraphStore, model_batch
from graph_partitioning.models.q_network import ModelSpec, build_model

from _dataset_cli import ROOT, dataset_parser, settings


def main():
    parser = dataset_parser(__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/phase4/cuda-verification.json"))
    parser.add_argument("--cpu-checkpoint", type=Path, help="Optional trusted Phase 4 smoke checkpoint")
    args = parser.parse_args()
    hyper = load_config((ROOT / args.config).parent / settings(args.config)["training_config"])
    torch.set_num_threads(hyper["phase4"]["cpu_threads"])
    torch.manual_seed(11)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    torch.cuda.reset_peak_memory_stats()
    x = torch.randn(128, 96)
    y = torch.randn(96, 64)
    expected = x @ y
    actual = x.cuda() @ y.cuda()
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-4, atol=3e-5)
    assert ((torch.arange(8, device="cuda") + 1).square()).sum().item() == 204

    spec = ModelSpec("graphsage_dqn", **hyper["graphsage"])
    store = GraphStore()
    states, transitions = [], []
    for n, graph in [(4, nx.path_graph(4)), (7, nx.empty_graph(7))]:
        env = GraphPartitionEnv(graph)
        obs, info = env.reset()
        state = store.snapshot(str(n), obs, info["node_order"])
        next_obs, reward, terminated, truncated, _ = env.step(0)
        after = store.snapshot(str(n), next_obs, info["node_order"])
        states.append(state)
        transitions.append(Transition(state, 0, reward, after, terminated, truncated))

    cpu = build_model(spec).eval()
    gpu = copy.deepcopy(cpu).cuda()
    cpu_batch = model_batch(states, store, graph=True, device="cpu")
    gpu_batch = model_batch(states, store, graph=True, device="cuda")
    cpu_q, gpu_q = cpu(cpu_batch), gpu(gpu_batch)
    torch.testing.assert_close(cpu_q, gpu_q.cpu(), atol=2e-5, rtol=2e-4)
    cpu_q.square().sum().backward()
    gpu_q.square().sum().backward()
    gradient_error = 0.0
    for expected_param, actual_param in zip(cpu.parameters(), gpu.parameters(), strict=True):
        torch.testing.assert_close(expected_param.grad, actual_param.grad.cpu(), atol=3e-5, rtol=4e-4)
        gradient_error = max(gradient_error, (expected_param.grad - actual_param.grad.cpu()).abs().max().item())

    agent = DQNAgent(spec, DQNConfig(**hyper["dqn"]), "cuda", 11)
    online_before = [p.detach().clone() for p in agent.online.encoder.parameters()]
    target_before = [p.detach().clone() for p in agent.target.parameters()]
    update = agent.learn(store, transitions)
    changed = sum(not torch.equal(a, b) for a, b in zip(online_before, agent.online.encoder.parameters()))
    assert changed > 0 and all(torch.equal(a, b) for a, b in zip(target_before, agent.target.parameters()))
    with TemporaryDirectory(prefix="phase4-cuda-") as tmp:
        target = Path(tmp) / "diagnostic.pt"
        digest = save_checkpoint(target, {"model_spec": asdict(spec), "online": agent.online.state_dict(),
                                           "target": agent.target.state_dict(), "optimizer": agent.optimizer.state_dict()})
        loaded, _ = read_checkpoint(target, digest)
        fresh = build_model(spec).cuda().eval()
        fresh.load_state_dict(loaded["online"])
        agent.online.eval()
        torch.testing.assert_close(fresh(gpu_batch), agent.online(gpu_batch))
    cross_stack_checkpoint = False
    if args.cpu_checkpoint:
        loaded, _ = read_checkpoint(ROOT / args.cpu_checkpoint)
        checkpoint_spec = ModelSpec(**loaded["model_spec"])
        if not checkpoint_spec.uses_graph:
            raise ValueError("The optional diagnostic checkpoint must use GraphSAGE")
        verifier = build_model(checkpoint_spec).eval()
        verifier.load_state_dict(loaded["online"])
        reference = verifier(cpu_batch)
        verifier.cuda()
        torch.testing.assert_close(verifier(gpu_batch).cpu(), reference, atol=2e-5, rtol=2e-4)
        cross_stack_checkpoint = True

    # Probe a default-sized DQN batch with near-upper-density 100-node fixtures.
    stress_graph = nx.fast_gnp_random_graph(100, 0.19, seed=11)
    stress_env = GraphPartitionEnv(stress_graph)
    obs, info = stress_env.reset(seed=11)
    order = info["node_order"]
    batch_transitions = []
    for index in range(hyper["dqn"]["batch_size"]):
        state = store.snapshot("stress", obs, order)
        action = index % 2 if obs["action_mask"].all() else int(obs["action_mask"].argmax())
        obs, reward, terminated, truncated, _ = stress_env.step(action)
        after = store.snapshot("stress", obs, order)
        batch_transitions.append(Transition(state, action, reward, after, terminated, truncated))
    torch.cuda.reset_peak_memory_stats()
    stress_update = agent.learn(store, batch_transitions)
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    metrics = {"torch": str(torch.__version__), "cuda": torch.version.cuda,
               "pyg": torch_geometric.__version__, "gpu": torch.cuda.get_device_name(),
               "matrix_max_abs_error": (expected - actual.cpu()).abs().max().item(),
               "qx_max_abs_error": (cpu_q - gpu_q.cpu()).abs().max().item(),
               "max_abs_gradient_error": gradient_error, "changed_online_encoder_tensors": changed,
               "target_unchanged": True, "checkpoint_roundtrip": True, "batch_sizes": [4, 7],
               "cross_stack_cpu_checkpoint": cross_stack_checkpoint,
               "device_free_bytes": free, "device_total_bytes": total,
               "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "dqn_update": update,
               "stress_update": stress_update, "stress_batch_size": len(batch_transitions),
               "stress_graph_nodes": 100, "stress_graph_edges": stress_graph.number_of_edges()}
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
