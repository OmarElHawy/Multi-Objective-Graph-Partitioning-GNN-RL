"""Regression checks for pilot isolation, scheduling and restart-only checkpoints."""

import json
from collections import Counter
from pathlib import Path

import pytest
import torch
import yaml

from graph_partitioning.agents.dqn import DQNConfig
from graph_partitioning.agents.pilot import checkpoint_rank, make_cohorts, protocol_core, require_fresh_pilot
from graph_partitioning.agents.training import TrainingRun
from graph_partitioning.data.serialization import json_hash
from graph_partitioning.utils.profile import Profile

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiments.yaml"
BUNDLE = ROOT / "data/processed/phase1"


def test_pilot_cohorts_are_deterministic_balanced_and_disjoint():
    manifest, train, monitor = make_cohorts(CONFIG, BUNDLE)
    assert make_cohorts(CONFIG, BUNDLE)[0] == manifest
    assert len(set(manifest["training_ids"])) == 180
    assert len(manifest["validation_ids"]) == 180
    assert not set(manifest["training_ids"]) & set(manifest["validation_ids"])
    assert set(manifest["monitor_ids"]) <= set(manifest["validation_ids"])
    assert {row["split"] for row in train} == {"train"}
    assert {row["split"] for row in monitor} == {"validation"}
    assert Counter((r["family"], r["nodes"]) for r in train) == Counter(
        {(family, n): 20 for family in ("er", "ba", "sbm") for n in (20, 50, 100)})
    assert len({(r["family"], r["nodes"]) for r in monitor}) == 9
    assert json_hash(manifest["training_ids"]) == manifest["training_subset_sha256"]


def test_frozen_protocol_canonicalizes_yaml_integer_keys():
    manifest, _, _ = make_cohorts(CONFIG, BUNDLE)
    core = protocol_core(CONFIG, manifest)
    assert core == json.loads(json.dumps(core))
    assert core["training_seeds"] == [11, 22]


def test_pilot_rejects_resume_before_creating_artifacts(tmp_path):
    with pytest.raises(ValueError, match="fresh run"):
        TrainingRun(root=tmp_path, config_path=CONFIG, bundle=BUNDLE, output=tmp_path / "runs",
                    method="graphsage_dqn", preset="pilot", variant="full", seed=11, device="cpu",
                    teacher=tmp_path / "unused", resume=tmp_path / "phase4.pt")
    assert not (tmp_path / "runs").exists()
    with pytest.raises(ValueError, match="full variant"):
        require_fresh_pilot("pilot", "no_overload_mask", None)
    require_fresh_pilot("smoke", "full", tmp_path / "legacy.pt")


def test_pilot_and_planned_update_counts():
    data = yaml.safe_load((ROOT / "configs/train_dqn.yaml").read_text(encoding="utf-8"))
    config = DQNConfig(**data["dqn"])
    steps = [i for i in range(1, 30_001) if config.should_update(i, min(i, config.replay_capacity))]
    pilot = [step for step in steps if step <= 10_000]
    assert pilot[0] == 1004
    assert len(pilot) == 2250 and len(steps) == 7250
    assert [step for i, step in enumerate(pilot, 1) if i % config.target_update_learner_steps == 0] == [
        3000, 5000, 7000, 9000]


def test_checkpoint_selection_prioritizes_feasibility_then_objective_then_earliest():
    candidates = [{"feasible_rate": 0.99, "objective": 0.1, "point": 0},
                  {"feasible_rate": 1.0, "objective": 0.2, "point": 2500},
                  {"feasible_rate": 1.0, "objective": 0.15, "point": 7500},
                  {"feasible_rate": 1.0, "objective": 0.15, "point": 5000}]
    assert min(candidates, key=checkpoint_rank)["point"] == 5000


def test_normal_profiling_avoids_per_operation_cuda_sync(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "synchronize", calls.append)
    for mode in ("normal", "detailed"):
        profile = Profile("cuda", mode)
        with profile.measure("forward", synchronize=True):
            pass
        assert profile.as_dict()["forward"]["calls"] == 1
        assert len(calls) == (0 if mode == "normal" else 2)
