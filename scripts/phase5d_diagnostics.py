"""Measure Phase 5D representation, Q calibration, symmetry, and training behavior."""

from __future__ import annotations

import csv
import json
import math
import random
import sys
import time
from collections import defaultdict
from statistics import mean, stdev
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _dataset_cli import ROOT
sys.path.insert(0, str(ROOT / "scripts"))
import phase5a_diagnostics as p5a_diag
import phase5b_diagnostics as p5b_diag
from graph_partitioning.agents.phase5d import VARIANTS
from graph_partitioning.agents.phase5d_postrun import verify_phase5d_postrun_protocol
from graph_partitioning.agents.training import model_config
from graph_partitioning.data.preprocess import load_config
from graph_partitioning.data.serialization import json_bytes
from graph_partitioning.evaluation.metrics import evaluate_partition
from graph_partitioning.evaluation.runner import prepare_instance, select_records
from graph_partitioning.env.partition_env import GraphPartitionEnv
from graph_partitioning.models.inputs import GraphStore, model_batch

RESULTS = ROOT / "results/phase5d"
DIAGNOSTICS = RESULTS / "diagnostics"
FIGURES = RESULTS / "figures"
CPU = torch.device("cpu")
NEAR_TIE = 0.001
TD_RESERVOIR_CAPACITY = 5000


def atomic_bytes(path: Path, body: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(body)
    temp.replace(path)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty measured diagnostics table: {path}")
    fields = sorted(set().union(*(row.keys() for row in rows)))
    from io import StringIO
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(path, stream.getvalue().encode("utf-8"))


def objective_from_episode(row: dict, weights: dict) -> float:
    return (weights["lambda_cut"] * float(row["cut_ratio"])
            + weights["lambda_balance"] * float(row["imbalance"])
            + weights["lambda_violation"] * float(row["normalized_violation"]))


def summarize_q_calibration(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        key = (row["variant"], int(row["seed"]), int(row["point"]), row["family"],
               int(row["nodes"]), float(row["remaining_bin"]))
        groups[key].append(row)
    output = []
    for key, group in sorted(groups.items()):
        predicted = [float(row["predicted_q"]) for row in group]
        returns = [float(row["realized_policy_continuation_return"]) for row in group]
        errors = [float(row["signed_calibration_error"]) for row in group]
        output.append({"variant": key[0], "seed": key[1], "point": key[2], "family": key[3],
                       "nodes": key[4], "remaining_bin": key[5], "valid_action_count": len(group),
                       "predicted_q_mean": mean(predicted), "predicted_q_min": min(predicted),
                       "predicted_q_max": max(predicted),
                       "positive_q_fraction": mean(float(value > 0) for value in predicted),
                       "positive_q_mean": mean([value for value in predicted if value > 0])
                       if any(value > 0 for value in predicted) else None,
                       "realized_policy_return_mean": mean(returns),
                       "realized_policy_return_max": max(returns),
                       "signed_calibration_error_mean": mean(errors),
                       "mean_absolute_calibration_error": mean(abs(value) for value in errors),
                       "continuation_return_is_policy_specific": True})
    return output


def continuation_return(graph, graph_id: str, order: tuple[int, ...], prefix: tuple[int, ...],
                        expected_assignment: bytes, first_action: int, model, spec, store: GraphStore,
                        partition_config, training_weights: dict, evaluation_seed: int) -> tuple[float, dict]:
    """Return a frozen-policy continuation under the checkpoint's variant semantics."""
    from graph_partitioning.evaluation.objective import ObjectiveWeights

    reward_weights = ObjectiveWeights(**training_weights)
    env = GraphPartitionEnv(graph, tolerance=partition_config.tolerance,
                           reward_weights=reward_weights, evaluation_weights=partition_config.weights,
                           mask_overload=partition_config.mask_overload,
                           node_order=partition_config.node_order)
    obs, _ = env.reset(seed=evaluation_seed, options={"node_order": order})
    for action in prefix:
        obs, _, terminated, truncated, _ = env.step(int(action))
        if terminated or truncated:
            raise ValueError("Diagnostic prefix terminated before the forced first action")
    state = store.snapshot(graph_id, obs, order)
    if not np.array_equal(obs["assignment"], np.frombuffer(expected_assignment, dtype=np.int8)):
        raise RuntimeError("Diagnostic prefix did not reconstruct the recorded assignment snapshot")
    if state.current_node != order[len(prefix)]:
        raise RuntimeError("Diagnostic prefix did not reconstruct the current node")
    if not state.action_mask[first_action]:
        raise ValueError("Q calibration attempted an invalid forced action")
    obs, reward, terminated, truncated, info = env.step(first_action)
    total = float(reward)
    while not (terminated or truncated):
        state = store.snapshot(graph_id, obs, order)
        inputs = model_batch([state], store, graph=spec.uses_graph, device=CPU)
        with torch.inference_mode():
            q_values = model(inputs)
            action = int(q_values.masked_fill(~inputs.mask, -torch.inf).argmax(dim=1).item())
        obs, reward, terminated, truncated, info = env.step(action)
        total += float(reward)
    if truncated or not terminated:
        raise RuntimeError("Fixed-policy continuation did not complete naturally")
    if total > 1e-12:
        raise RuntimeError("Approved variant reward produced a positive continuation return")
    return total, {"objective": float(info["metrics"].objective),
                   "feasible": bool(info["metrics"].feasible),
                   "total_overload": float(info["metrics"].total_overload)}


def _sample_add(accumulator: dict, name: str, values: list[float], rng: random.Random) -> None:
    state = accumulator.setdefault(name, {"count": 0, "sum": 0.0, "sum_sq": 0.0,
                                          "minimum": None, "maximum": None, "sample": []})
    for raw in values:
        value = float(raw)
        state["count"] += 1
        state["sum"] += value
        state["sum_sq"] += value * value
        state["minimum"] = value if state["minimum"] is None else min(state["minimum"], value)
        state["maximum"] = value if state["maximum"] is None else max(state["maximum"], value)
        sample = state["sample"]
        if len(sample) < TD_RESERVOIR_CAPACITY:
            sample.append(value)
        else:
            slot = rng.randrange(state["count"])
            if slot < TD_RESERVOIR_CAPACITY:
                sample[slot] = value


def training_diagnostics(protocol: dict, registry: dict) -> tuple[list[dict], list[dict], dict]:
    """Stream logs into bounded window statistics and verify variant reward-return identity."""
    runs = {(row["variant"], int(row["seed"])): row for row in protocol["run_matrix"]}
    candidate_by_run = {(row["variant"], int(row["seed"])): row for row in registry["candidates"]
                        if int(row["point"]) == 30000}
    output, td_output = [], []
    max_reward_identity_error, total_completed_episodes = 0.0, 0
    for variant, seed in sorted(runs):
        candidate = candidate_by_run[variant, seed]
        run_dir = ROOT / candidate["run_directory"]
        summary = json.loads((run_dir / "summary.json").read_bytes())
        steps_path, episodes_path = run_dir / "steps.jsonl", run_dir / "episodes.jsonl"
        windows: dict[int, dict] = {}
        rngs = {point: random.Random(700000 + seed * 31 + point + index * 1009)
                for index, point in enumerate(range(5000, 30001, 5000))}

        def get_window(step: int) -> dict:
            point = min(30000, ((int(step) + 4999) // 5000) * 5000)
            return windows.setdefault(point, {"step_count": 0, "epsilon": [], "actions": [0, 0],
                "valid": {1: 0, 2: 0}, "updates": 0, "loss": [], "encoder_grad": [],
                "head_grad": [], "global_grad": [], "q0": [], "q1": [], "q_gap": [],
                "target_syncs": 0, "td": {"terminal": {}, "nonterminal": {}},
                "episode_returns": [], "episode_cut": [], "episode_imbalance": [],
                "episode_feasibility": [], "episode_violation": [], "episode_lengths": []})

        with steps_path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                point = min(30000, ((int(row["environment_steps"]) + 4999) // 5000) * 5000)
                data = get_window(int(row["environment_steps"]))
                data["step_count"] += 1
                data["epsilon"].append(float(row["epsilon"]))
                if row.get("action") in (0, 1):
                    data["actions"][int(row["action"])] += 1
                valid_count = int(row.get("valid_action_count", 0))
                if valid_count in data["valid"]:
                    data["valid"][valid_count] += 1
                if "loss" not in row:
                    continue
                data["updates"] += 1
                data["loss"].append(float(row["loss"]))
                if row.get("encoder_gradient_norm") is not None:
                    data["encoder_grad"].append(float(row["encoder_gradient_norm"]))
                if row.get("head_gradient_norm") is not None:
                    data["head_grad"].append(float(row["head_gradient_norm"]))
                if row.get("gradient_norm_before_clip") is not None:
                    data["global_grad"].append(float(row["gradient_norm_before_clip"]))
                if row.get("q_mean"):
                    data["q0"].append(float(row["q_mean"][0]))
                    data["q1"].append(float(row["q_mean"][1]))
                if row.get("q_gap_abs_mean") is not None:
                    data["q_gap"].append(float(row["q_gap_abs_mean"]))
                data["target_syncs"] += int(bool(row.get("target_synchronized")))
                _sample_add(data["td"]["terminal"], "values", row.get("td_terminal") or [], rngs[point])
                _sample_add(data["td"]["nonterminal"], "values", row.get("td_nonterminal") or [], rngs[point])

        training_weights = protocol["variant_configurations"][variant]["training_reward_weights"]
        with episodes_path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                total_completed_episodes += 1
                training_score = objective_from_episode(row, training_weights)
                identity_error = abs(float(row["reward"]) + training_score)
                max_reward_identity_error = max(max_reward_identity_error, identity_error)
                if identity_error > 1e-9:
                    raise RuntimeError(f"Reward-return identity failed in {variant}/seed-{seed}: {identity_error}")
                data = get_window(int(row["environment_steps"]))
                data["episode_returns"].append(float(row["reward"]))
                data["episode_cut"].append(float(row["cut_ratio"]))
                data["episode_imbalance"].append(float(row["imbalance"]))
                data["episode_feasibility"].append(float(bool(row["feasible"])))
                data["episode_violation"].append(float(row["normalized_violation"]))
                data["episode_lengths"].append(float(row["length"]))

        sync_schedule = list(summary.get("target_syncs", []))
        sync_interval = int(protocol["dqn"]["target_update_learner_steps"])
        expected_syncs = list(range(sync_interval,
                                    int(protocol["dqn"]["expected_learner_updates"]) + 1,
                                    sync_interval))
        if summary["learner_updates"] != 7250 or sync_schedule != expected_syncs:
            raise RuntimeError(f"Update/target schedule mismatch for {variant}/seed-{seed}")
        previous_update_limit = 0
        for point in range(5000, 30001, 5000):
            update_limit = max(0, (point - 1000) // 4)
            data = windows.get(point, get_window(point))
            output.append({"variant": variant, "seed": seed, "window_end_environment_steps": point,
                "environment_transitions": data["step_count"], "learner_updates": data["updates"],
                "completed_episodes": len(data["episode_returns"]),
                "episode_return_mean": mean(data["episode_returns"]) if data["episode_returns"] else None,
                "episode_return_sample_sd": stdev(data["episode_returns"]) if len(data["episode_returns"]) > 1 else None,
                "episode_length_mean": mean(data["episode_lengths"]) if data["episode_lengths"] else None,
                "episode_cut_ratio_mean": mean(data["episode_cut"]) if data["episode_cut"] else None,
                "episode_imbalance_mean": mean(data["episode_imbalance"]) if data["episode_imbalance"] else None,
                "episode_feasibility_rate": mean(data["episode_feasibility"]) if data["episode_feasibility"] else None,
                "episode_normalized_violation_mean": mean(data["episode_violation"]) if data["episode_violation"] else None,
                "epsilon_mean": mean(data["epsilon"]) if data["epsilon"] else None,
                "epsilon_last": data["epsilon"][-1] if data["epsilon"] else None,
                "action_0_count": data["actions"][0], "action_1_count": data["actions"][1],
                "genuine_two_action_transitions": data["valid"][2],
                "forced_nonempty_preserving_transitions": data["valid"][1],
                "loss_mean": mean(data["loss"]) if data["loss"] else None,
                "loss_sample_sd": stdev(data["loss"]) if len(data["loss"]) > 1 else None,
                "encoder_gradient_norm_mean": mean(data["encoder_grad"]) if data["encoder_grad"] else None,
                "action_head_gradient_norm_mean": mean(data["head_grad"]) if data["head_grad"] else None,
                "preclip_gradient_norm_mean": mean(data["global_grad"]) if data["global_grad"] else None,
                "training_q_action_0_mean": mean(data["q0"]) if data["q0"] else None,
                "training_q_action_1_mean": mean(data["q1"]) if data["q1"] else None,
                "training_abs_q_gap_mean": mean(data["q_gap"]) if data["q_gap"] else None,
                "target_syncs_in_window": sum(previous_update_limit < update <= update_limit
                                              for update in sync_schedule),
                "cumulative_target_syncs": sum(update <= update_limit for update in sync_schedule),
                "training_seconds_total": float(summary["training_seconds"]),
                "peak_process_rss_bytes": summary.get("peak_sampled_rss_bytes"),
                "incomplete_final_episode_steps": int(summary.get("incomplete_episode_steps", 0)),
                "reward_return_identity_max_abs_error": max_reward_identity_error,
                "episode_return_identity_weights": json.dumps(training_weights, sort_keys=True)})
            for terminal_name in ("terminal", "nonterminal"):
                td = data["td"][terminal_name]["values"]
                sample = td["sample"]
                td_output.append({"variant": variant, "seed": seed, "window_end_environment_steps": point,
                    "transition_type": terminal_name, "count": td["count"],
                    "mean_td_error": td["sum"] / td["count"] if td["count"] else None,
                    "mean_absolute_td_error_reservoir": mean(abs(value) for value in sample) if sample else None,
                    "sample_median_td_error": float(np.median(sample)) if sample else None,
                    "sample_p90_absolute_td_error": float(np.quantile(np.abs(sample), 0.9)) if sample else None,
                    "maximum_absolute_td_error": max(abs(td["minimum"] or 0), abs(td["maximum"] or 0))
                    if td["count"] else None,
                    "quantile_sample_size": len(sample), "quantiles_use_deterministic_bounded_reservoir": True})
            previous_update_limit = update_limit
    return output, td_output, {"completed_episodes": total_completed_episodes,
                               "max_reward_return_identity_abs_error": max_reward_identity_error}


def checkpoint_metric_by_seed(rows: list[dict], metric: str) -> list[dict]:
    by_seed: dict[tuple[str, int, int], list[float]] = defaultdict(list)
    for row in rows:
        value = row.get(metric)
        if value not in (None, ""):
            by_seed[row["variant"], int(row["seed"]), int(row["point"])].append(float(value))
    per_seed = [{"variant": key[0], "seed": key[1], "point": key[2], "value": mean(values)}
                for key, values in sorted(by_seed.items())]
    by_checkpoint: dict[tuple[str, int], list[float]] = defaultdict(list)
    for row in per_seed:
        by_checkpoint[row["variant"], row["point"]].append(row["value"])
    return [{"variant": key[0], "point": key[1], "mean_across_seeds": mean(values),
             "sample_sd_across_seeds": stdev(values) if len(values) > 1 else 0.0,
             "seed_count": len(values)} for key, values in sorted(by_checkpoint.items())]


def plot_diagnostics(health: list[dict], q_summary: list[dict], symmetry: list[dict],
                     contribution: list[dict], training: list[dict]) -> list[str]:
    FIGURES.mkdir(parents=True, exist_ok=True)
    artifacts = []

    def save(name: str, data: list[dict], plot) -> None:
        write_csv(FIGURES / f"{name}.csv", data)
        fig, ax = plt.subplots(figsize=(9, 5.2), constrained_layout=True)
        plot(ax)
        ax.set_xlabel("Training checkpoint (environment steps)")
        fig.savefig(FIGURES / f"{name}.png", dpi=180)
        plt.close(fig)
        artifacts.extend((f"figures/{name}.png", f"figures/{name}.csv"))

    def draw_series(ax, series, title, ylabel):
        for variant in VARIANTS:
            points = sorted((row for row in series if row["variant"] == variant),
                            key=lambda row: row["point"])
            if points:
                ax.errorbar([r["point"] for r in points], [r["mean_across_seeds"] for r in points],
                            yerr=[r["sample_sd_across_seeds"] for r in points],
                            marker="o", capsize=3, label=variant)
        ax.set_ylabel(ylabel)
        ax.set_title(title + "; error bars are sample SD across training seeds (n=5)")
        ax.legend(fontsize=8)

    rep_data = []
    for metric in ("embedding_variance", "embedding_effective_rank"):
        rep_data.extend({**row, "metric": metric} for row in checkpoint_metric_by_seed(health, metric))
    def draw_rep(ax):
        for variant in VARIANTS:
            for metric, style in (("embedding_variance", "-"), ("embedding_effective_rank", "--")):
                points = [r for r in rep_data if r["variant"] == variant and r["metric"] == metric]
                points.sort(key=lambda row: row["point"])
                if points:
                    ax.plot([r["point"] for r in points], [r["mean_across_seeds"] for r in points],
                            style, marker="o", label=f"{variant}: {metric}")
        ax.set_ylabel("Seed mean; metrics have separate scales")
        ax.set_title("Representation variance and effective rank")
        ax.legend(fontsize=7)
    save("representation_health", rep_data, draw_rep)

    q_data = []
    for metric in ("positive_q_fraction", "mean_absolute_calibration_error"):
        q_data.extend({**row, "metric": metric} for row in checkpoint_metric_by_seed(q_summary, metric))
    def draw_q(ax):
        for variant in VARIANTS:
            for metric, style in (("positive_q_fraction", "-"),
                                  ("mean_absolute_calibration_error", "--")):
                points = [r for r in q_data if r["variant"] == variant and r["metric"] == metric]
                points.sort(key=lambda row: row["point"])
                if points:
                    ax.plot([r["point"] for r in points], [r["mean_across_seeds"] for r in points],
                            style, marker="o", label=f"{variant}: {metric}")
        ax.set_ylabel("Seed mean; positive fraction and error have separate scales")
        ax.set_title("Q scores versus forced-action policy-specific continuation returns")
        ax.legend(fontsize=7)
    save("q_calibration", q_data, draw_q)

    fixed_sym = [row for row in symmetry if row.get("scope") == "fixed_training_observation"]
    equiv_data = []
    groups: dict[tuple[str, int, int], list[dict]] = defaultdict(list)
    for row in fixed_sym:
        groups[row["variant"], int(row["seed"]), int(row["point"])].append(row)
    for key, rows in sorted(groups.items()):
        eligible = [row for row in rows if row["equivariance_eligible"]]
        equiv_data.append({"variant": key[0], "seed": key[1], "point": key[2],
            "genuine_states": len(rows), "near_tie_or_excluded": len(rows) - len(eligible),
            "equivariance_eligible_states": len(eligible),
            "action_equivariance_rate": mean(float(row["equivariant"]) for row in eligible)
            if eligible else None,
            "swapped_q_max_abs_error_mean": mean(float(row["swapped_q_max_abs_error"]) for row in rows)})
    sym_plot = []
    for metric in ("action_equivariance_rate", "swapped_q_max_abs_error_mean"):
        sym_plot.extend({**row, "metric": metric} for row in checkpoint_metric_by_seed(equiv_data, metric))
    def draw_sym(ax):
        for variant in VARIANTS:
            for metric, style in (("action_equivariance_rate", "-"),
                                  ("swapped_q_max_abs_error_mean", "--")):
                points = [r for r in sym_plot if r["variant"] == variant and r["metric"] == metric]
                points.sort(key=lambda row: row["point"])
                if points:
                    ax.plot([r["point"] for r in points], [r["mean_across_seeds"] for r in points],
                            style, marker="o", label=f"{variant}: {metric}")
        ax.set_ylabel("Rate and Q error have separate scales")
        ax.set_title("Fixed training-state partition-label symmetry")
        ax.legend(fontsize=7)
    save("partition_symmetry", sym_plot, draw_sym)

    contribution_data = []
    for metric in ("zero_embedding_action_change_rate", "encoder_parameter_delta_l2_from_initial",
                   "q_gap_embedding_gradient_norm", "q_gap_decision_gradient_norm"):
        contribution_data.extend({**row, "metric": metric}
                                  for row in checkpoint_metric_by_seed(contribution, metric))
    def draw_contribution(ax):
        for variant in VARIANTS:
            for metric, style in (("zero_embedding_action_change_rate", "-"),
                                  ("encoder_parameter_delta_l2_from_initial", "--")):
                points = [r for r in contribution_data if r["variant"] == variant and r["metric"] == metric]
                points.sort(key=lambda row: row["point"])
                if points:
                    ax.plot([r["point"] for r in points], [r["mean_across_seeds"] for r in points],
                            style, marker="o", label=f"{variant}: {metric}")
        ax.set_ylabel("Action-change rate and parameter delta have separate scales")
        ax.set_title("Embedding bypass and encoder drift; descriptive, not causal")
        ax.legend(fontsize=7)
    save("encoder_contribution", contribution_data, draw_contribution)

    for metric, name, title, ylabel in (
        ("episode_return_mean", "training_episode_return", "Completed training episode return", "Return"),
        ("loss_mean", "training_dqn_loss", "DQN Huber loss", "Mean loss per learner update"),
        ("encoder_gradient_norm_mean", "training_encoder_gradient", "Online encoder gradient norm", "Gradient norm"),
    ):
        data = checkpoint_metric_by_seed([
            {"variant": row["variant"], "seed": row["seed"],
             "point": row["window_end_environment_steps"], metric: row.get(metric)}
            for row in training], metric)
        save(name, data, lambda ax, data=data, title=title, ylabel=ylabel:
             draw_series(ax, data, title, ylabel))
    return artifacts


def main() -> None:
    started = time.perf_counter()
    protocol, attestation = verify_phase5d_postrun_protocol(RESULTS / "protocol.json", ROOT)
    torch.set_num_threads(int(protocol["software"]["cpu_threads"]))
    experiment = load_config(ROOT / "configs/experiments.yaml")
    defaults = load_config(ROOT / "configs/default.yaml")
    common = load_config(ROOT / "configs" / experiment["evaluation"]["common_objective_config"])
    bundle = ROOT / experiment["phase1"]["dataset_path"]
    train_rows = select_records(bundle, "train", allowed_splits={"train"})
    if [row["graph_id"] for row in train_rows] != protocol["training_pool"]["graph_ids"]:
        raise RuntimeError("Diagnostics must use the frozen training split only")
    train_by_id = {row["graph_id"]: row for row in train_rows}
    fixed_rows, states, store, _ = p5b_diag.build_fixed_states(
        bundle, train_rows, protocol, defaults, experiment)
    if len(fixed_rows) != 27 or any(row["graph_id"] not in train_by_id for row in fixed_rows):
        raise RuntimeError("Expected 27 fixed genuine-action states from training graphs only")
    graph_ids = sorted({state.graph_id for state in states})
    graph_cache = {graph_id: prepare_instance(bundle, train_by_id[graph_id]) for graph_id in graph_ids}
    state_map = {(row["graph_id"], int(row["state_id"])): (row, state)
                 for row, state in zip(fixed_rows, states, strict=True)}
    registry = json.loads((RESULTS / "checkpoint-registry.json").read_bytes())
    candidates = sorted(registry["candidates"], key=lambda row: (
        VARIANTS.index(row["variant"]), int(row["seed"]), int(row["point"])))
    health_rows, q_rows, contribution_rows, contribution_detail_rows, symmetry_rows = [], [], [], [], []
    calibration_rows = []

    for variant in VARIANTS:
        refs, previous_actions = {}, {}
        for candidate in (row for row in candidates if row["variant"] == variant):
            checkpoint, model, spec, checkpoint_sha = p5b_diag.load_candidate_model(
                {**candidate, "method": "graphsage_dqn"})
            if checkpoint_sha != candidate["checkpoint_sha256"]:
                raise RuntimeError("Loaded a checkpoint with a different SHA-256")
            key = ("graphsage_dqn", int(candidate["seed"]))
            if int(candidate["point"]) == 0:
                refs[key] = {"all": p5b_diag.module_parameters(model),
                             "encoder": p5b_diag.module_parameters(model.encoder),
                             "head": p5b_diag.module_parameters(model.head)}
            health, qvalues, contribution, symmetry = p5b_diag.update_rows(
                {**candidate, "method": "graphsage_dqn"}, checkpoint, model, spec,
                states, store, fixed_rows, refs, previous_actions)
            health_rows.append({**health, "variant": variant, "fixed_state_split": "training",
                                "fixed_observations": len(fixed_rows),
                                "checkpoint_sha256": checkpoint_sha})
            q_rows.extend({**row, "variant": variant} for row in qvalues)
            contribution_rows.append({**health, "variant": variant,
                                      "fixed_state_split": "training",
                                      "checkpoint_sha256": checkpoint_sha})
            contribution_detail_rows.extend({**row, "variant": variant,
                                             "checkpoint_sha256": checkpoint_sha}
                                            for row in contribution)
            symmetry_rows.extend({**row, "variant": variant,
                                  "checkpoint_sha256": checkpoint_sha} for row in symmetry)
            config, reward = model_config("graphsage_dqn", variant, experiment, defaults, common)[1:]
            weights = {"lambda_cut": reward.lambda_cut, "lambda_balance": reward.lambda_balance,
                       "lambda_violation": reward.lambda_violation}
            for fixed in fixed_rows:
                row, state = state_map[fixed["graph_id"], int(fixed["state_id"])]
                if tuple(state.action_mask) != (1, 1):
                    raise RuntimeError("Q calibration states must have both actions valid")
                position = state.node_order.index(state.current_node)
                labels = np.frombuffer(state.assignment, dtype=np.int8)
                prefix = tuple(int(labels[node]) for node in state.node_order[:position])
                batch = model_batch([state], store, graph=True, device=CPU)
                with torch.inference_mode():
                    predicted = model(batch).squeeze(0).tolist()
                for action in (0, 1):
                    realized, outcome = continuation_return(
                        graph_cache[state.graph_id], state.graph_id, state.node_order, prefix,
                        state.assignment, action, model, spec, store, config, weights,
                        int(protocol["validation"]["evaluation_seed"]))
                    value = float(predicted[action])
                    calibration_rows.append({"variant": variant, "seed": int(candidate["seed"]),
                        "point": int(candidate["point"]), "graph_id": state.graph_id,
                        "state_id": int(row["state_id"]), "family": row["family"],
                        "nodes": int(row["nodes"]), "remaining_fraction": float(row["remaining_fraction"]),
                        "remaining_bin": round(float(row["remaining_fraction"]) * 4) / 4,
                        "action": action, "predicted_q": value,
                        "realized_policy_continuation_return": realized,
                        "signed_calibration_error": value - realized,
                        "absolute_calibration_error": abs(value - realized),
                        "positive_q_prediction": value > 0,
                        "positive_realized_return": realized > 1e-12,
                        "continuation_objective_common": outcome["objective"],
                        "continuation_feasible": outcome["feasible"],
                        "continuation_total_overload": outcome["total_overload"],
                        "continuation_return_is_policy_specific": True,
                        "checkpoint_sha256": checkpoint_sha})
            print(json.dumps({"task": "fixed_diagnostics", "variant": variant,
                              "seed": candidate["seed"], "point": candidate["point"]}), flush=True)

    teacher = json.loads((ROOT / "results/phase3/tuning/selection.json").read_bytes())
    coefficient = float(teacher["coefficient"])
    selected = registry["selected_primary"]
    for candidate in selected:
        _checkpoint, model, spec, checkpoint_sha = p5b_diag.load_candidate_model(
            {**candidate, "method": "graphsage_dqn"})
        config = model_config("graphsage_dqn", candidate["variant"], experiment, defaults, common)[1]
        for graph_id in graph_ids:
            graph = graph_cache[graph_id]
            first = p5a_diag.path_states(graph, graph_id, GraphStore(), config,
                int(protocol["validation"]["evaluation_seed"]), coefficient=coefficient,
                mode="policy", model=model, spec=spec, prefix=0)
            second = p5a_diag.path_states(graph, graph_id, GraphStore(), config,
                int(protocol["validation"]["evaluation_seed"]), coefficient=coefficient,
                mode="policy", model=model, spec=spec, prefix=1)
            assignment, alternate = first[3], second[3]
            swapped = [1 - int(value) for value in assignment]
            metrics = evaluate_partition(graph, assignment, partitions=2, tolerance=config.tolerance,
                                         weights=config.weights)
            swapped_metrics = evaluate_partition(graph, swapped, partitions=2,
                tolerance=config.tolerance, weights=config.weights)
            if not math.isclose(metrics.objective, swapped_metrics.objective, rel_tol=0, abs_tol=1e-12):
                raise RuntimeError("Global label swap changed the common objective")
            if metrics.feasible != swapped_metrics.feasible:
                raise RuntimeError("Global label swap changed feasibility")
            symmetry_rows.append({"variant": candidate["variant"], "seed": int(candidate["seed"]),
                "point": int(candidate["point"]), "scope": "autonomous_training_rollout",
                "graph_id": graph_id, "family": train_by_id[graph_id]["family"],
                "nodes": int(train_by_id[graph_id]["nodes"]),
                "genuine_decisions": sum(sum(state.action_mask) == 2 for state in first[0]),
                "forced_decisions": sum(sum(state.action_mask) == 1 for state in first[0]),
                "preferred_action_0_count": first[1].count(0),
                "preferred_action_1_count": first[1].count(1),
                "partition_label_invariant_distance": p5a_diag.structure_distance(assignment, alternate),
                "objective_invariance_error": abs(metrics.objective - swapped_metrics.objective),
                "feasibility_invariant": metrics.feasible == swapped_metrics.feasible,
                "original_feasible": metrics.feasible,
                "original_common_objective": metrics.objective,
                "checkpoint_sha256": checkpoint_sha})

    calibration_summary = summarize_q_calibration(calibration_rows)
    training_rows, td_rows, training_meta = training_diagnostics(protocol, registry)
    write_csv(DIAGNOSTICS / "representation_health.csv", health_rows)
    write_csv(DIAGNOSTICS / "q_calibration.csv", calibration_rows)
    write_csv(DIAGNOSTICS / "q_calibration_summary.csv", calibration_summary)
    write_csv(DIAGNOSTICS / "partition_symmetry.csv", symmetry_rows)
    write_csv(DIAGNOSTICS / "encoder_contribution.csv", contribution_rows)
    write_csv(DIAGNOSTICS / "encoder_contribution_states.csv", contribution_detail_rows)
    write_csv(DIAGNOSTICS / "fixed_q_values.csv", q_rows)
    write_csv(DIAGNOSTICS / "training_learning.csv", training_rows)
    write_csv(DIAGNOSTICS / "td_error_summary.csv", td_rows)
    figures = plot_diagnostics(health_rows, calibration_summary, symmetry_rows,
                               contribution_rows, training_rows)

    fixed_symmetry = [row for row in symmetry_rows if row.get("scope") == "fixed_training_observation"]
    eligible = [row for row in fixed_symmetry if row.get("equivariance_eligible")]
    findings = {"schema_version": 1, "protocol_sha256": protocol["protocol_sha256"],
        "postrun_source_attestation_sha256": attestation["attestation_sha256"],
        "fixed_observations": len(fixed_rows), "fixed_graphs": len(graph_ids),
        "fixed_observation_split": "training only", "checkpoint_count": len(candidates),
        "q_calibration_rows": len(calibration_rows),
        "selected_autonomous_label_symmetry_rollouts": len(selected) * len(graph_ids),
        "fixed_symmetry_action_equivariance_rate_excluding_near_ties":
            mean(float(row["equivariant"]) for row in eligible) if eligible else None,
        "fixed_symmetry_eligible_observations": len(eligible),
        "fixed_symmetry_near_tie_or_excluded_observations": len(fixed_symmetry) - len(eligible),
        "training_log_diagnostics": training_meta,
        "q_continuation_semantics": "Forced valid first action, then deterministic greedy policy of the same checkpoint under its variant-specific mask and reward weights; policy-specific return, not an optimal action value.",
        "representation_interpretation": "Variance, rank, norms, inactive channels, cosine similarity and diversity are descriptive; no individual statistic proves collapse or oversmoothing.",
        "embedding_zeroing_interpretation": "Bypassing the action-head embedding input is not a causal intervention on message passing.",
        "partition_symmetry_interpretation": "Objective and feasibility are checked under global label swaps; learned action equivariance is measured and is not guaranteed.",
        "reserved_learned_evaluation_splits_used": [], "figures": figures,
        "diagnostic_elapsed_seconds": time.perf_counter() - started}
    atomic_bytes(DIAGNOSTICS / "diagnostic-summary.json", json_bytes(findings))
    finding_md = f"""# Phase 5D scientific diagnostics

Protocol: {protocol["protocol_sha256"]}. Diagnostics use {len(fixed_rows)} fixed two-action observations from {len(graph_ids)} training graphs, with all {len(candidates)} checkpoints. Fixed observations and autonomous symmetry rollouts use training graphs only.

- Q calibration forces each valid action, then follows the same frozen checkpoint greedily under its variant-specific action mask and reward weights. The continuation return is policy-specific, not the optimal action value.
- Fixed-state symmetry excludes states whose original or swapped action gap is within the prespecified {NEAR_TIE:g} near-tie threshold. Complete assignments are compared without regard to a global partition-label swap.
- Embedding variance, norms, inactive channels, effective rank, cosine similarity, and diversity are descriptive. Embedding zeroing bypasses the action-head input and is not causal proof about message passing.
- TD quantiles use a deterministic reservoir capped at {TD_RESERVOIR_CAPACITY} values per run, window and terminality group. Counts, means and extrema cover all recorded TD errors.
- Episode returns were checked against each run's frozen training reward weights. Maximum absolute identity error: {training_meta["max_reward_return_identity_abs_error"]:.3g}.
- Reserved test, exact benchmark, size-generalization and SNAP learned-policy evaluations were not performed.
"""
    atomic_bytes(DIAGNOSTICS / "scientific_findings.md", finding_md.encode("utf-8"))
    print(json.dumps({"diagnostics": str(DIAGNOSTICS), "fixed_states": len(fixed_rows),
        "fixed_graphs": len(graph_ids), "checkpoints": len(candidates),
        "q_calibration_rows": len(calibration_rows), "training_windows": len(training_rows),
        "figure_count": len(figures) // 2, "elapsed_seconds": findings["diagnostic_elapsed_seconds"],
        "protocol_sha256": protocol["protocol_sha256"], "reserved_splits_used": []}, indent=2))


if __name__ == "__main__":
    main()
