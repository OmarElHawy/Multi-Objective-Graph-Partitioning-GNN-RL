"""Verify full episodes on saved graphs using the first allowed action as a fixture."""

import gc
import json
import tracemalloc
from math import isclose
from pathlib import Path
from statistics import mean, quantiles
from time import perf_counter_ns

import networkx as nx
import numpy as np

from graph_partitioning.data.preprocess import load_config, read_manifest
from graph_partitioning.data.serialization import read_graph
from graph_partitioning.env.partition_env import GraphPartitionEnv
from graph_partitioning.evaluation.objective import ObjectiveWeights

from _dataset_cli import ROOT, dataset_parser, settings


def _run_episode(env: GraphPartitionEnv, seed: int, *, verify: bool) -> tuple[dict, int, list[int], int]:
    started = perf_counter_ns()
    initial, reset_info = env.reset(seed=seed)
    reset_time = perf_counter_ns() - started
    obs = initial
    step_times = []
    for _ in reset_info["node_order"]:
        # A fixed valid action exercises the environment, independently of cuts.
        action = 0 if obs["action_mask"][0] else 1
        step_started = perf_counter_ns()
        obs, _, terminated, truncated, info = env.step(action)
        step_times.append(perf_counter_ns() - step_started)
    episode_time = perf_counter_ns() - started

    metrics = info["metrics"]
    error = abs(info["episode_return"] + info["reward_objective"])
    if verify:
        nodes = len(initial["assignment"])
        if not (terminated and not truncated and metrics.complete and metrics.feasible
                and info["assignments_made"] == metrics.assigned_nodes == nodes
                and info["fallback_count"] == 0 and not obs["action_mask"].any()
                and np.all(obs["assignment"] >= 0)):
            raise RuntimeError("Unit-load episode did not terminate with a feasible assignment")
        if not (initial["graph"] is obs["graph"] and initial["node_loads"] is obs["node_loads"]
                and np.all(initial["assignment"] == -1) and np.all(initial["partition_loads"] == 0)
                and env.observation_space.contains(initial) and env.observation_space.contains(obs)):
            raise RuntimeError("Observation snapshots or variable-size spaces failed validation")
        if not isclose(info["episode_return"], -info["reward_objective"], rel_tol=1e-12, abs_tol=1e-12):
            raise RuntimeError("Episode return does not equal the negative reward objective")
    static = initial["graph"]
    shared_bytes = sum(array.nbytes for array in (*static, initial["node_loads"]))
    dynamic_bytes = sum(value.nbytes for key, value in obs.items()
                        if key not in ("graph", "node_loads"))
    return {
        "steps": len(step_times), "feasible": metrics.feasible,
        "fallback_events": info["fallback_count"], "absolute_reward_identity_error": error,
        "static_observation_bytes": shared_bytes, "dynamic_snapshot_bytes": dynamic_bytes,
    }, reset_time, step_times, episode_time


def _benchmark(row: dict, graph: nx.Graph, kwargs: dict, seed: int, repeats: int) -> dict:
    env = GraphPartitionEnv(graph, **kwargs)
    cold, cold_reset, _, cold_episode = _run_episode(env, seed, verify=True)
    warm = [_run_episode(env, seed, verify=False) for _ in range(repeats)]
    steps = [step for _, _, times, _ in warm for step in times]
    gc.collect()
    tracemalloc.start()
    try:
        # Measure memory on a separate cold episode so tracing cannot bias timings.
        _run_episode(GraphPartitionEnv(graph, **kwargs), seed, verify=False)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return {
        "graph_id": row["graph_id"], "family": row["family"], "nodes": row["nodes"],
        "edges": row["edges"], "components": row["connected_components"],
        "isolated_nodes": row["isolated_nodes"], **cold,
        "cold_reset_ms": round(cold_reset / 1e6, 3),
        "cold_episode_ms": round(cold_episode / 1e6, 3),
        "mean_warm_reset_ms": round(mean(reset for _, reset, _, _ in warm) / 1e6, 3),
        "mean_warm_step_us": round(mean(steps) / 1e3, 3),
        "p95_warm_step_us": round(quantiles(steps, n=20, method="inclusive")[-1] / 1e3, 3),
        "mean_warm_episode_ms": round(mean(episode for _, _, _, episode in warm) / 1e6, 3),
        "peak_traced_bytes": peak,
    }


def main() -> None:
    parser = dataset_parser(__doc__)
    parser.add_argument("--dataset", type=Path, help="Override the saved dataset bundle path")
    parser.add_argument("--suite", choices=("training", "larger", "snap"), default="training")
    parser.add_argument("--repeats", type=int, default=3, help="Number of timed warm episodes per graph")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    config = settings(args.config)
    config_directory = (ROOT / args.config).parent
    defaults = load_config(config_directory / config["defaults"])
    training = load_config(config_directory / config["training_config"])
    evaluation = load_config(config_directory / config["evaluation"]["common_objective_config"])
    if training["dqn"]["discount"] != 1 or not defaults["environment"]["enforce_nonempty"]:
        parser.error("Phase 2 requires gamma=1 and nonempty partitions")
    kwargs = {
        "partitions": defaults["problem"]["partitions"],
        "tolerance": defaults["problem"]["capacity_tolerance"],
        "reward_weights": ObjectiveWeights(**defaults["objective"]),
        "evaluation_weights": ObjectiveWeights(**evaluation["objective"]),
        "mask_overload": defaults["environment"]["mask_overload"],
        "node_order": defaults["environment"]["node_order"],
    }
    bundle = ROOT / (args.dataset or config["phase1"]["dataset_path"])
    split = {"training": "train", "larger": "size_generalization", "snap": "external"}[args.suite]
    examples = {}
    for row in read_manifest(bundle):
        if row["split"] == split:
            examples.setdefault((row["family"], row["nodes"]), row)
    if not examples:
        parser.error(f"No saved graphs for split {split!r}")
    results = [_benchmark(row, read_graph(bundle / row["path"]), kwargs,
                          defaults["runtime"]["setup_seed"], args.repeats)
               for row in examples.values()]
    report = {"purpose": "environment verification", "dataset_split": split,
              "warm_episodes_per_graph": args.repeats, "graphs": results}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
