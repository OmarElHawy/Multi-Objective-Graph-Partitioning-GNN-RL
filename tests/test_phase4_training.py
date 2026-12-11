"""Check teacher provenance, checkpoint identity, and ablation independence."""

from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import pytest
import torch

from graph_partitioning.agents.dqn import DQNAgent, DQNConfig
from graph_partitioning.agents.phase5b import parameter_sha256
from graph_partitioning.agents.training import model_config
from graph_partitioning.baselines.common import PartitionConfig
from graph_partitioning.baselines.exact_solver import exact_solver
from graph_partitioning.baselines.greedy import select_greedy_action
from graph_partitioning.data.preprocess import load_config
from graph_partitioning.data.teacher import collect_teacher, frozen_teacher
from graph_partitioning.env.partition_env import GraphPartitionEnv
from graph_partitioning.evaluation.learned import load_worker_model, rollout_model
from graph_partitioning.evaluation.metrics import PartitionGraph
from graph_partitioning.evaluation.runner import prepare_instance, select_records
from graph_partitioning.models.checkpoint import read_checkpoint, save_checkpoint
from graph_partitioning.models.imitation_policy import masked_cross_entropy
from graph_partitioning.models.inputs import GraphStore, model_batch
from graph_partitioning.models.q_network import ModelSpec, build_model

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "data" / "processed" / "phase1"


def test_teacher_artifact_matches_valid_actions_and_training_manifest(phase4_settings):
    path = ROOT / "results/phase3/tuning/selection.json"
    saved = frozen_teacher(path, BUNDLE)
    assert saved["coefficient"] == 0.05
    training = select_records(BUNDLE, "train", allowed_splits={"train"})[:1]
    validation = select_records(BUNDLE, "validation", allowed_splits={"validation"})[:1]
    store = GraphStore()
    examples = collect_teacher(BUNDLE, training, saved["coefficient"], PartitionConfig(), store)
    graph = prepare_instance(BUNDLE, training[0])
    assert len(examples) == training[0]["nodes"]
    for example in examples:
        assert example.state.graph_id == training[0]["graph_id"]
        assert example.state.action_mask[example.action]
        obs = store.observation(example.state)
        assert example.action == select_greedy_action(graph, obs, saved["coefficient"], graph.total_node_load / 2)
    with pytest.raises(ValueError, match="restricted"):
        collect_teacher(BUNDLE, validation, saved["coefficient"], PartitionConfig(), store)
    fabricated = [{**training[0], "graph_id": validation[0]["graph_id"]}]
    with pytest.raises(ValueError, match="authentic"):
        collect_teacher(BUNDLE, fabricated, saved["coefficient"], PartitionConfig(), store)
    for split in ("test", "size_generalization", "exact", "external"):
        with pytest.raises(ValueError, match="reserved"):
            select_records(BUNDLE, split, allowed_splits={"train", "validation"})


def test_imitation_loss_autonomous_rollout_and_trusted_checkpoint(tmp_path, phase4_settings):
    logits = torch.tensor([[0.0, 100.0], [1.0, 2.0]], requires_grad=True)
    labels = torch.tensor([0, 1])
    mask = torch.tensor([[True, False], [True, True]])
    loss = masked_cross_entropy(logits, labels, mask)
    assert loss.item() == pytest.approx(0.15663084)
    loss.backward()
    assert logits.grad[0, 1] == 0
    with pytest.raises(ValueError, match="valid"):
        masked_cross_entropy(logits, torch.tensor([1, 1]), mask)

    spec = ModelSpec("imitation", **phase4_settings["graphsage"])
    model = build_model(spec)
    env = GraphPartitionEnv(nx.path_graph(4))
    obs, info = env.reset()
    store = GraphStore()
    s = store.snapshot("fixture", obs, info["node_order"])
    inputs = model_batch([s], store, graph=True, device="cpu")
    optimizer = torch.optim.Adam(model.parameters(), lr=phase4_settings["dqn"]["learning_rate"])
    masked_cross_entropy(model(inputs), torch.tensor([1]), inputs.mask).backward()
    assert any(p.grad.abs().sum() > 0 for p in model.encoder.parameters())
    assert any(p.grad.abs().sum() > 0 for p in model.head.parameters())
    optimizer.step()
    payload = {"model_spec": asdict(spec), "online": model.state_dict(), "training_seed": 11,
               "training_seconds": 0.1, "run_id": "tiny-fixture", "optimizer": optimizer.state_dict()}
    path = tmp_path / "model.pt"
    digest = save_checkpoint(path, payload)
    stored, _ = read_checkpoint(path, digest)
    assert stored["optimizer"]["state"]
    parameter_digest = parameter_sha256(payload["online"])
    restored, _, metadata, _, _ = load_worker_model(
        path, digest, asdict(spec), torch.device("cpu"), parameter_digest)
    assert metadata["parameter_sha256"] == parameter_digest
    with pytest.raises(ValueError, match="parameter"):
        load_worker_model(path, digest, asdict(spec), torch.device("cpu"), "0" * 64)
    cached, _, _, load_time, _ = load_worker_model(
        path, digest, asdict(spec), torch.device("cpu"), parameter_digest)
    assert cached is restored and load_time == 0.0
    assignment, result, order = rollout_model(cached, spec, nx.path_graph(4), PartitionConfig(),
                                              torch.device("cpu"), 60000, "fixture")
    assert len(assignment) == len(order) == 4 and result["metrics"].feasible
    changed = save_checkpoint(path, {**payload, "training_seconds": 0.2})
    assert changed != digest
    with pytest.raises(ValueError, match="hash changed"):
        load_worker_model(path, digest, asdict(spec), torch.device("cpu"))
    assert load_worker_model(path, changed, asdict(spec), torch.device("cpu"))[0] is not restored


@pytest.mark.parametrize("variant,method,mask,weights", [
    ("full", "graphsage_dqn", True, (0.5, 0.5, 10.0)),
    ("no_graphsage", "mlp_dqn", True, (0.5, 0.5, 10.0)),
    ("no_overload_mask", "graphsage_dqn", False, (0.5, 0.5, 10.0)),
    ("no_balance_reward", "graphsage_dqn", True, (1.0, 0.0, 10.0)),
    ("sensitivity_02", "graphsage_dqn", True, (0.2, 0.8, 10.0)),
    ("sensitivity_05", "graphsage_dqn", True, (0.5, 0.5, 10.0)),
    ("sensitivity_08", "graphsage_dqn", True, (0.8, 0.2, 10.0)),
])
def test_ablations_only_change_prescribed_fields(variant, method, mask, weights):
    defaults = load_config(ROOT / "configs/default.yaml")
    experiment = load_config(ROOT / "configs/experiments.yaml")
    family, config, reward = model_config("graphsage_dqn", variant, experiment, defaults, defaults)
    assert family == method and config.mask_overload is mask
    assert tuple(asdict(reward).values()) == weights
    assert tuple(asdict(config.weights).values()) == (0.5, 0.5, 10.0)


def test_forced_action_and_exact_partition_scope(phase4_settings):
    env = GraphPartitionEnv(nx.path_graph(3))
    _, _ = env.reset()
    env.step(0)
    obs, *_ = env.step(0)
    assert obs["action_mask"].tolist() == [0, 1]
    store = GraphStore()
    state = store.snapshot("force", obs)
    agent = DQNAgent(ModelSpec("mlp_dqn", **phase4_settings["graphsage"]),
                     DQNConfig(**phase4_settings["dqn"]), "cpu", 11)
    assert agent.action(state, store, epsilon=1) == agent.action(state, store, epsilon=0) == 1
    with pytest.raises(ValueError, match="K=2"):
        exact_solver(PartitionGraph.from_networkx(nx.path_graph(4)), SimpleNamespace(partitions=4), 11, {})
