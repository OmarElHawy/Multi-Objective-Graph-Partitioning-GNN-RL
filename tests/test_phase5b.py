"""Regression checks for the frozen Phase 5B protocol and training schedule."""

import random
from pathlib import Path

import pytest

from graph_partitioning.agents.phase5b import (
    checked_cohorts,
    configuration_hash,
    expected_dqn_updates,
    imitation_update_budget,
    phase5b_run_matrix,
    parameter_sha256,
    protocol_hash,
    read_phase5b_config,
    require_validation_only,
    sample_episode_graph,
    select_checkpoint,
    target_sync_schedule,
    validate_checkpoint_schedule,
    verify_frozen_settings,
)
from graph_partitioning.agents.training import TrainingRun
from graph_partitioning.data.preprocess import load_config
from graph_partitioning.data.serialization import json_bytes
import json

ROOT = Path(__file__).resolve().parents[1]


def test_full_manifest_pool_and_validation_are_disjoint():
    options = read_phase5b_config(ROOT)
    bundle, train, validation, identity = checked_cohorts(ROOT, options)
    assert bundle == ROOT / "data/processed/phase1"
    assert len(train) == 900 and len(validation) == 180
    assert not ({row["graph_id"] for row in train} & {row["graph_id"] for row in validation})
    assert set(identity["reserved_manifest_split_counts"]) == {
        "exact", "external", "size_generalization", "test"
    }
    assert all(row["split"] == "train" for row in train)
    assert all(row["split"] == "validation" for row in validation)


def test_fifteen_run_matrix_and_matched_graph_sampling():
    options = read_phase5b_config(ROOT)
    matrix = phase5b_run_matrix(options["methods"], options["training_seeds"])
    assert len(matrix) == 15
    assert len({(row["method"], row["seed"]) for row in matrix}) == 15
    _, train, _, _ = checked_cohorts(ROOT, options)
    left, right = random.Random(33), random.Random(33)
    left_ids = [sample_episode_graph(left, train)["graph_id"] for _ in range(1000)]
    right_ids = [sample_episode_graph(right, train)["graph_id"] for _ in range(1000)]
    assert left_ids == right_ids
    assert len(set(left_ids)) > 500


def test_final_dqn_update_epsilon_and_target_sync_schedule():
    options = read_phase5b_config(ROOT)
    hyper = load_config(ROOT / "configs/train_dqn.yaml")["dqn"]
    updates = expected_dqn_updates(30000, hyper["warmup_transitions"],
                                   hyper["update_every_environment_steps"])
    assert updates == 7250
    assert target_sync_schedule(updates, hyper["target_update_learner_steps"]) == list(range(500, 7001, 500))
    validate_checkpoint_schedule("graphsage_dqn", options["dqn"]["checkpoint_steps"], options)
    validate_checkpoint_schedule("mlp_dqn", options["dqn"]["checkpoint_steps"], options)
    validate_checkpoint_schedule("imitation", options["imitation"]["checkpoint_updates"], options)
    with pytest.raises(ValueError, match="schedule mismatch"):
        validate_checkpoint_schedule("mlp_dqn", [0, 5000, 30000], options)
    from graph_partitioning.agents.dqn import DQNConfig
    dqn = DQNConfig(**hyper)
    assert dqn.epsilon(0, 30000) == 1.0
    assert dqn.epsilon(18000, 30000) == pytest.approx(0.05)
    assert dqn.epsilon(30000, 30000) == pytest.approx(0.05)


def test_approved_architecture_and_objective_are_frozen():
    options = read_phase5b_config(ROOT)
    training = load_config(ROOT / "configs/train_dqn.yaml")
    defaults = load_config(ROOT / "configs/default.yaml")
    assert defaults["problem"]["partitions"] == 2
    assert training["graphsage"] == {"aggregation": "mean", "layers": 2,
                                      "hidden_channels": 64, "activation": "relu", "dropout": 0.1}
    assert (defaults["objective"]["lambda_cut"], defaults["objective"]["lambda_balance"],
            defaults["objective"]["lambda_violation"]) == (0.5, 0.5, 10.0)
    assert options["dqn"]["environment_steps_per_seed"] == 30000
    assert options["training_pool"]["expected_graphs"] == 900
    assert options["validation"]["expected_graphs"] == 180
    verify_frozen_settings(options, defaults, training, {"coefficient": 0.05})


def test_imitation_budget_preserves_phase5a_effective_exposure():
    budget = imitation_update_budget(51000, 64, 40960, 10200)
    assert budget["optimizer_updates"] == 3200
    assert budget["sampled_examples"] == 204800
    assert budget["effective_dataset_passes"] == pytest.approx(4.0156862745)


def test_checkpoint_selection_uses_feasibility_then_objective_then_earliest():
    candidates = [
        {"successful": 180, "expected_graphs": 180, "point": 5000,
         "feasibility_rate": 0.95, "mean_common_objective": 0.2},
        {"successful": 180, "expected_graphs": 180, "point": 10000,
         "feasibility_rate": 1.0, "mean_common_objective": 0.3},
        {"successful": 180, "expected_graphs": 180, "point": 15000,
         "feasibility_rate": 1.0, "mean_common_objective": 0.25},
        {"successful": 179, "expected_graphs": 180, "point": 20000,
         "feasibility_rate": 1.0, "mean_common_objective": 0.01},
    ]
    assert select_checkpoint(candidates)["point"] == 15000
    candidates.append({"successful": 180, "expected_graphs": 180, "point": 10000,
                       "feasibility_rate": 1.0, "mean_common_objective": 0.25})
    assert select_checkpoint(candidates)["point"] == 10000


def test_protocol_and_configuration_hashes_survive_canonical_round_trip():
    protocol = {"schema_version": 1, "phase": "phase5b", "seeds": [11, 22, 33, 44, 55],
                "yaml_integer_keys": {20: "small", 50: "medium", 100: "large"}}
    round_trip = json.loads(json_bytes({**protocol, "protocol_sha256": protocol_hash(protocol)}))
    saved = round_trip.pop("protocol_sha256")
    assert protocol_hash(round_trip) == saved
    config = {"files": {"configs/phase5b.yaml": "a" * 64}, "device": "cpu"}
    assert configuration_hash(config) == configuration_hash(json.loads(json.dumps(config)))
    assert configuration_hash(config) != configuration_hash({**config, "device": "cuda"})


def test_parameter_hash_is_order_independent_and_content_sensitive():
    import torch
    left = {"weight": torch.tensor([[1.0, 2.0]]), "bias": torch.tensor([0.5])}
    right = {"bias": left["bias"].clone(), "weight": left["weight"].clone()}
    assert parameter_sha256(left) == parameter_sha256(right)
    right["weight"][0, 0] = 1.25
    assert parameter_sha256(left) != parameter_sha256(right)


def test_phase5b_validation_guard_and_restart_only_policy(tmp_path):
    require_validation_only([{"split": "validation"}])
    with pytest.raises(ValueError, match="validation-only"):
        require_validation_only([{"split": "test"}])
    with pytest.raises(ValueError, match="fresh full-method"):
        TrainingRun(root=tmp_path, config_path=tmp_path / "missing.yaml", bundle=tmp_path / "data",
                    output=tmp_path / "runs", method="graphsage_dqn", preset="phase5b", variant="full",
                    seed=11, device="cpu", teacher=tmp_path / "teacher.json",
                    resume=tmp_path / "inference-only.pt")
