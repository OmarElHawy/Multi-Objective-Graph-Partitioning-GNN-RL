"""Correctness tests for the two isolated Phase 5C DQN improvements."""

from dataclasses import replace
from pathlib import Path
import hashlib
import random

import networkx as nx
import numpy as np
import pytest
import torch

import graph_partitioning.agents.dqn as dqn_module
from graph_partitioning.agents.dqn import DQNAgent, DQNConfig, bellman_targets, double_bellman_targets
from graph_partitioning.agents.phase5b import parameter_sha256, require_validation_only, source_inventory
from graph_partitioning.agents.phase5c import (
    augment_transitions, expected_dqn_updates, phase5c_run_matrix, read_phase5c_config,
    swap_partition_labels, swap_transition_labels, verify_phase5c_protocol,
)
from graph_partitioning.agents.replay_buffer import Transition
from graph_partitioning.env.partition_env import GraphPartitionEnv
from graph_partitioning.evaluation.metrics import evaluate_partition
from graph_partitioning.models.inputs import GraphStore, model_batch
from graph_partitioning.models.q_network import ModelSpec
from graph_partitioning.utils.seed import seed_everything

ROOT = Path(__file__).resolve().parents[1]


def _transitions(store):
    rows = []
    env = GraphPartitionEnv(nx.path_graph(4))
    obs, info = env.reset(options={"node_order": (0, 1, 2, 3)})
    order = info["node_order"]
    for action in (0, 1, 0, 1):
        state = store.snapshot("path", obs, order)
        obs, reward, terminated, truncated, _ = env.step(action)
        next_state = store.snapshot("path", obs, order)
        rows.append(Transition(state, action, reward, next_state, terminated, truncated))
    return rows


def _spec_and_config(phase4_settings):
    return (ModelSpec("graphsage_dqn", **phase4_settings["graphsage"]),
            DQNConfig(**phase4_settings["dqn"]))


def test_double_dqn_selects_with_online_and_evaluates_with_target():
    rewards = torch.tensor([-0.25, -0.75, -0.5])
    bootstrap = torch.tensor([True, False, True])
    online = torch.tensor([[5.0, 4.0], [100.0, 200.0]])
    target = torch.tensor([[1.0, 7.0], [9.0, 3.0]], requires_grad=True)
    mask = torch.tensor([[True, True], [False, True]])

    double = double_bellman_targets(rewards, bootstrap, online, target, mask, gamma=1.0)
    standard = bellman_targets(rewards, bootstrap, target, mask, gamma=1.0)

    torch.testing.assert_close(double, torch.tensor([0.75, -0.75, 2.5]))
    torch.testing.assert_close(standard, torch.tensor([6.75, -0.75, 2.5]))
    assert double.grad_fn is None and not target.grad
    with pytest.raises(ValueError, match="valid action"):
        double_bellman_targets(rewards[:1], bootstrap[:1], online[:1], target[:1],
                               torch.zeros((1, 2), dtype=torch.bool), 1.0)
    terminal = double_bellman_targets(rewards, torch.zeros(3, dtype=torch.bool), None, None, None, 1.0)
    torch.testing.assert_close(terminal, rewards)


def test_double_agent_filters_terminal_rows_and_restores_online_mode(phase4_settings):
    torch.manual_seed(41)
    store = GraphStore()
    rows = _transitions(store)
    spec, config = _spec_and_config(phase4_settings)
    agent = DQNAgent(spec, config, "cpu", 41, target_algorithm="double")
    target_batch_sizes = []
    agent.online.train()
    agent.target.register_forward_pre_hook(lambda _m, inputs: target_batch_sizes.append(inputs[0].decision.shape[0]))
    target_before = [parameter.detach().clone() for parameter in agent.target.parameters()]
    online_before = [parameter.detach().clone() for parameter in agent.online.parameters()]

    result = agent.learn(store, [replace(rows[0], truncated=True), rows[-1]])

    assert np.isfinite(result["loss"])
    assert target_batch_sizes == [1]
    assert agent.online.training
    assert all(parameter.grad is None for parameter in agent.target.parameters())
    assert all(torch.equal(old, current)
               for old, current in zip(target_before, agent.target.parameters(), strict=True))
    assert any(not torch.equal(old, current)
               for old, current in zip(online_before, agent.online.parameters(), strict=True))
    assert agent.updates == 1


def test_swap_twice_is_identity_and_preserves_objective_reward_and_snapshots():
    store = GraphStore()
    transition = _transitions(store)[-1]
    before = (transition.state.assignment, transition.state.partition_loads,
              transition.state.assigned_neighbor_counts, transition.state.action_mask,
              transition.next_state.assignment, transition.next_state.partition_loads,
              transition.next_state.assigned_neighbor_counts, transition.next_state.action_mask)
    swapped = swap_transition_labels(transition)
    restored = swap_transition_labels(swapped)

    assert restored == transition
    assert swapped.action == 1 - transition.action
    assert swapped.reward == transition.reward
    assert swapped.terminated == transition.terminated and swapped.truncated == transition.truncated
    np.testing.assert_array_equal(
        np.frombuffer(swapped.state.assignment, dtype=np.int8),
        np.where(np.frombuffer(transition.state.assignment, dtype=np.int8) < 0,
                 np.frombuffer(transition.state.assignment, dtype=np.int8),
                 1 - np.frombuffer(transition.state.assignment, dtype=np.int8)))
    graph = nx.path_graph(4)
    labels = np.frombuffer(transition.next_state.assignment, dtype=np.int8)
    swapped_labels = np.frombuffer(swapped.next_state.assignment, dtype=np.int8)
    original_metrics = evaluate_partition(graph, labels)
    swapped_metrics = evaluate_partition(graph, swapped_labels)
    assert swapped_metrics.objective == pytest.approx(original_metrics.objective)
    assert swapped_metrics.feasible == original_metrics.feasible
    assert before == (transition.state.assignment, transition.state.partition_loads,
                      transition.state.assigned_neighbor_counts, transition.state.action_mask,
                      transition.next_state.assignment, transition.next_state.partition_loads,
                      transition.next_state.assigned_neighbor_counts, transition.next_state.action_mask)


def test_swap_handles_unassigned_forced_and_terminal_states():
    store = GraphStore()
    transition = _transitions(store)[0]
    state = transition.state
    forced = replace(state, action_mask=bytes((1, 0)))
    swapped_forced = swap_partition_labels(forced)
    assert swapped_forced.action_mask == bytes((0, 1))
    assert np.frombuffer(swapped_forced.assignment, dtype=np.int8)[state.current_node] == -1
    terminal = transition.next_state
    terminal = replace(terminal, current_node=-1, action_mask=bytes((0, 0)))
    swapped_terminal = swap_partition_labels(terminal)
    assert swapped_terminal.terminal and swapped_terminal.action_mask == bytes((0, 0))
    assert swapped_terminal.partition_loads == terminal.partition_loads[::-1]

    forced_transition = Transition(forced, 0, transition.reward,
                                   replace(transition.next_state, action_mask=bytes((0, 1))),
                                   False, False)
    swapped_transition = swap_transition_labels(forced_transition)
    assert swapped_transition.action == 1 and swapped_transition.state.action_mask == bytes((0, 1))
    assert swapped_transition.next_state.action_mask == bytes((1, 0))


def test_augmentation_rng_isolated_reproducible_and_snapshot_safe():
    store = GraphStore()
    rows = _transitions(store)
    frozen = [(row.state.assignment, row.next_state.assignment, row.action) for row in rows]
    first = augment_transitions(rows, random.Random(817), probability=0.5)
    second = augment_transitions(rows, random.Random(817), probability=0.5)
    assert first == second
    assert [(row.state.assignment, row.next_state.assignment, row.action) for row in rows] == frozen
    assert len(first) == len(rows)
    assert augment_transitions(rows, random.Random(1), probability=0.0) == rows
    assert augment_transitions(rows, random.Random(1), probability=1.0) == [
        swap_transition_labels(row) for row in rows]


def test_augmented_states_reconstruct_consistent_shared_features():
    store = GraphStore()
    transition = _transitions(store)[1]
    swapped = swap_transition_labels(transition)
    original_obs = store.observation(transition.state)
    swapped_obs = store.observation(swapped.state)
    np.testing.assert_array_equal(swapped_obs["assignment"],
                                  np.where(original_obs["assignment"] < 0, original_obs["assignment"],
                                           1 - original_obs["assignment"]))
    np.testing.assert_array_equal(swapped_obs["partition_loads"], original_obs["partition_loads"][::-1])
    np.testing.assert_array_equal(swapped_obs["assigned_neighbor_counts"],
                                  original_obs["assigned_neighbor_counts"][::-1])
    np.testing.assert_array_equal(swapped_obs["action_mask"], original_obs["action_mask"][::-1])
    original_batch = model_batch([transition.state], store, graph=True, device="cpu")
    swapped_batch = model_batch([swapped.state], store, graph=True, device="cpu")
    assert swapped_batch.current_indices.tolist() == original_batch.current_indices.tolist()
    torch.testing.assert_close(swapped_batch.decision[:, :3], original_batch.decision[:, :3])
    torch.testing.assert_close(swapped_batch.decision[:, 3:5], original_batch.decision[:, [4, 3]])
    torch.testing.assert_close(swapped_batch.decision[:, 5:6], original_batch.decision[:, 5:6])
    torch.testing.assert_close(swapped_batch.decision[:, 6:8], original_batch.decision[:, [7, 6]])


def test_initial_graphsage_weights_match_across_phase5c_variants(phase4_settings):
    spec, config = _spec_and_config(phase4_settings)
    hashes = []
    for algorithm, augmentation in (("standard", False), ("double", False), ("standard", True)):
        seed_everything(55, torch.device("cpu"))
        agent = DQNAgent(spec, config, "cpu", 56, target_algorithm=algorithm,
                         label_swap_augmentation=augmentation, augmentation_seed=90055)
        hashes.append({key: value.detach().cpu().clone() for key, value in agent.online.state_dict().items()})
    for left, right in zip(hashes, hashes[1:], strict=False):
        assert left.keys() == right.keys()
        assert all(torch.equal(left[key], right[key]) for key in left)
    import json
    registry = json.loads((ROOT / "results/phase5b/checkpoint-registry.json").read_bytes())
    phase5b_hash = next(row["parameter_sha256"] for row in registry["candidates"]
                        if row["method"] == "graphsage_dqn" and row["seed"] == 55 and row["point"] == 0)
    assert parameter_sha256(hashes[0]) == phase5b_hash


def test_standard_dqn_never_calls_optional_augmentation(phase4_settings, monkeypatch):
    store = GraphStore()
    rows = _transitions(store)
    spec, config = _spec_and_config(phase4_settings)
    torch.manual_seed(22)
    agent = DQNAgent(spec, config, "cpu", 22)
    monkeypatch.setattr(dqn_module, "augment_transitions",
                        lambda *_args, **_kwargs: pytest.fail("standard DQN invoked augmentation"))
    result = agent.learn(store, [rows[0]])
    assert np.isfinite(result["loss"])


def test_phase5c_run_matrix_budget_and_reserved_splits(phase4_settings):
    options = read_phase5c_config(ROOT)
    matrix = phase5c_run_matrix(options)
    assert len(matrix) == 10
    assert len({(row["variant"], row["seed"]) for row in matrix}) == 10
    assert expected_dqn_updates(30000, phase4_settings["dqn"]["warmup_transitions"],
                                phase4_settings["dqn"]["update_every_environment_steps"]) == 7250
    assert options["dqn"]["target_sync_updates"] == list(range(500, 7001, 500))
    assert options["dqn"]["checkpoint_steps"] == [0, 5000, 10000, 15000, 20000, 25000, 30000]
    assert set(options["reserved_evaluation_splits"]) == {
        "test", "exact_benchmark", "size_generalization", "snap_email_eu_core"}
    require_validation_only([{"split": "validation"}])
    with pytest.raises(ValueError, match="validation-only"):
        require_validation_only([{"split": "test"}])


def test_frozen_phase5c_protocol_round_trip_and_source_identity(tmp_path):
    import json
    import zipfile
    from graph_partitioning.data.serialization import json_bytes, json_hash
    from graph_partitioning.agents.phase5b import source_inventory

    # Phase 5D adds source files, so rebuild the historical inventory from the
    # immutable pre-Phase-5D manifest plus the archived pre-Phase-5D bytes.
    snapshot_root = tmp_path / "phase5c-snapshot"
    snapshot_root.mkdir()
    frozen_files = json.loads((ROOT / "results/phase5d/pre-phase5d-source-inventory.json").read_bytes())[
        "source_inventory"]["files"]
    with zipfile.ZipFile(ROOT / "PHASE5C_CODE_REVIEW.zip") as archive:
        archived = set(archive.namelist())
        for relative, expected_hash in frozen_files.items():
            destination = snapshot_root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            source = ROOT / relative
            current = source.read_bytes() if source.is_file() else b""
            if hashlib.sha256(current).hexdigest() == expected_hash:
                destination.write_bytes(current)
            else:
                if relative not in archived:
                    raise AssertionError(f"Historical bytes are missing from both workspace and archive: {relative}")
                historical = archive.read(relative)
                assert hashlib.sha256(historical).hexdigest() == expected_hash
                destination.write_bytes(historical)
    for relative in ("results/phase5c/protocol.json", "results/phase5c/evaluation-code-attestation.json"):
        destination = snapshot_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT / relative).read_bytes())
    historical_protocol = snapshot_root / "results/phase5c/protocol.json"
    with pytest.raises(ValueError, match="source inventory changed"):
        verify_phase5c_protocol(historical_protocol, snapshot_root)
    protocol = verify_phase5c_protocol(historical_protocol, snapshot_root,
                                        allow_posttraining_evaluation_patch=True)
    round_trip = json.loads(json_bytes(protocol))
    expected = round_trip.pop("protocol_sha256")
    assert json_hash(round_trip) == expected
    assert protocol["phase5b_protocol_sha256"] == "098a205b730b8de726a2415dc58658fda816ef7b81bc43e421b252f1f873c7d7"
    attestation = json.loads((snapshot_root / "results/phase5c/evaluation-code-attestation.json").read_bytes())
    assert attestation["source_inventory"] == source_inventory(snapshot_root)
    assert attestation["frozen_source_inventory_sha256"] == protocol["source_inventory"]["sha256"]
    assert len(protocol["development_smoke_checks"]) == 2
