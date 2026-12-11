"""Run short training-split-only wiring checks for both Phase 5C variants."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from _dataset_cli import ROOT
from graph_partitioning.agents.dqn import DQNAgent, DQNConfig
from graph_partitioning.agents.phase5b import checked_cohorts
from graph_partitioning.agents.phase5c import read_phase5c_config
from graph_partitioning.agents.replay_buffer import Transition
from graph_partitioning.agents.training import model_config
from graph_partitioning.data.preprocess import load_config
from graph_partitioning.data.serialization import json_bytes
from graph_partitioning.evaluation.runner import prepare_instance
from graph_partitioning.env.partition_env import GraphPartitionEnv
from graph_partitioning.models.inputs import GraphStore
from graph_partitioning.models.q_network import ModelSpec
from graph_partitioning.utils.seed import seed_everything
from graph_partitioning.agents.phase5b import parameter_sha256


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(json_bytes(value))
    temp.replace(path)


def run_variant(variant: str, record: dict, bundle: Path, experiment: dict,
                defaults: dict, common: dict, hyper: dict, settings: dict) -> dict:
    seed = 11
    device = torch.device("cpu")
    torch.set_num_threads(settings["cpu_threads"])
    seed_everything(seed, device)
    method, partition, reward = model_config("graphsage_dqn", "full", experiment, defaults, common)
    spec = ModelSpec(method, **hyper["graphsage"])
    dqn = DQNConfig(**hyper["dqn"])
    target_algorithm = settings["variants"][variant]["target_algorithm"]
    augmentation = settings["variants"][variant]["label_swap_augmentation"]
    agent = DQNAgent(spec, dqn, device, seed + 1, target_algorithm=target_algorithm,
                     label_swap_augmentation=augmentation,
                     augmentation_seed=seed + 2_000_003)
    agent.diagnostics = True
    init_hash = parameter_sha256(agent.online.state_dict())
    graph = prepare_instance(bundle, record)
    env = GraphPartitionEnv(graph, tolerance=partition.tolerance, reward_weights=reward,
                            evaluation_weights=partition.weights, mask_overload=partition.mask_overload,
                            node_order=partition.node_order)
    store = GraphStore()
    observation = None
    state = None
    steps = updates = completed = 0
    valid_actions = 0
    start = time.perf_counter()
    limit = settings["smoke"]["max_seconds_per_variant"]
    while steps < settings["smoke"]["environment_steps_per_variant"]:
        if observation is None:
            observation, info = env.reset(seed=seed + completed,
                                          options={"node_order": partition.node_order})
            order = info["node_order"]
        state = store.snapshot(record["graph_id"], observation, order)
        epsilon = dqn.epsilon(steps, settings["smoke"]["environment_steps_per_variant"])
        action = agent.action(state, store, epsilon)
        if not state.action_mask[action]:
            raise RuntimeError("Smoke policy selected an invalid action")
        valid_actions += 1
        next_obs, reward_value, terminated, truncated, info = env.step(action)
        next_state = store.snapshot(record["graph_id"], next_obs, order)
        agent.replay.append(Transition(state, action, reward_value, next_state, terminated, truncated))
        steps += 1
        if dqn.should_update(steps, len(agent.replay)):
            agent.learn(store)
            updates = agent.updates
        if terminated or truncated:
            if not terminated or truncated:
                raise RuntimeError("Training-only smoke episode did not terminate naturally")
            if abs(info["episode_return"] + info["reward_objective"]) > 1e-9:
                raise RuntimeError("Smoke reward-return identity failed")
            completed += 1
            observation = None
        else:
            observation = next_obs
        if time.perf_counter() - start > limit:
            raise TimeoutError(f"Smoke run exceeded its {limit}-second cap")
    elapsed = time.perf_counter() - start
    result = {"variant": variant, "seed": seed, "graph_id": record["graph_id"],
              "split": record["split"], "training_graph_pool_size": 900,
              "environment_steps": steps, "learner_updates": updates,
              "expected_learner_updates": settings["smoke"]["learner_updates_expected"],
              "completed_episodes": completed, "valid_action_count": valid_actions,
              "replay_size": len(agent.replay), "initial_parameter_sha256": init_hash,
              "final_parameter_sha256": parameter_sha256(agent.online.state_dict()),
              "training_seconds": elapsed, "peak_process_rss_bytes": psutil.Process().memory_info().rss,
              "target_algorithm": target_algorithm, "label_swap_augmentation": augmentation,
              "weights_reused_for_full_run": False}
    if steps != settings["smoke"]["environment_steps_per_variant"] or updates != result["expected_learner_updates"]:
        raise RuntimeError("Smoke environment-step or learner-update count differs from the frozen configuration")
    return result


def main() -> None:
    settings = read_phase5c_config(ROOT)
    _, training, _, _ = checked_cohorts(ROOT, load_config(ROOT / "configs/phase5b.yaml"))
    experiment = load_config(ROOT / "configs/experiments.yaml")
    defaults = load_config(ROOT / "configs/default.yaml")
    common = load_config(ROOT / "configs/default.yaml")
    hyper = load_config(ROOT / "configs/train_dqn.yaml")
    record = next(row for row in training if row["family"] == "er" and row["nodes"] == 20)
    results = []
    for variant in settings["variants"]:
        result = run_variant(variant, record, ROOT / experiment["phase1"]["dataset_path"],
                             experiment, defaults, common, hyper, settings)
        results.append(result)
        atomic_json(ROOT / f"results/phase5c/smoke/{variant}.json", result)
        print(json.dumps(result, sort_keys=True), flush=True)
    if results[0]["initial_parameter_sha256"] != results[1]["initial_parameter_sha256"]:
        raise RuntimeError("Smoke variants do not have matched seeded initial parameters")


if __name__ == "__main__":
    main()
