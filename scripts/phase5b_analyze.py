"""Aggregate Phase 5B validation results and build measured figures."""

from __future__ import annotations

import csv
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from _dataset_cli import ROOT
from graph_partitioning.agents.phase5b import phase5b_run_matrix, read_phase5b_config, verify_protocol
from graph_partitioning.data.serialization import json_bytes
from graph_partitioning.evaluation.runner import read_jsonl
from phase5b_run_matrix import update_handoff


RESULTS = ROOT / "results/phase5b"
FIGURES = RESULTS / "figures"
DIAGNOSTICS = RESULTS / "diagnostics"
METHODS = ("graphsage_dqn", "mlp_dqn", "imitation")
METHOD_LABELS = {"graphsage_dqn": "GraphSAGE-DQN", "mlp_dqn": "MLP-DQN",
                 "imitation": "GraphSAGE imitation", "random_feasible": "Random Feasible",
                 "greedy": "Greedy", "kernighan_lin": "Kernighan–Lin", "metis": "METIS"}
COLORS = {"graphsage_dqn": "#2563eb", "mlp_dqn": "#f97316", "imitation": "#16a34a",
          "random_feasible": "#8b5cf6", "greedy": "#0f766e", "kernighan_lin": "#111827",
          "metis": "#9ca3af"}


def csv_bytes(rows: list[dict]) -> bytes:
    if not rows:
        return b""
    stream = io.StringIO(newline="")
    fields = sorted(set().union(*(row.keys() for row in rows)))
    writer = csv.DictWriter(stream, fields, lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def write(path: Path, body: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(body)
    temporary.replace(path)


def graph_mean(rows: list[dict]) -> dict:
    successful = [row for row in rows if row["status"] == "ok"]
    count = Counter(row["status"] for row in rows)
    def avg(key):
        values = [float(row[key]) for row in successful if row.get(key) is not None]
        return mean(values) if values else None
    return {"attempted": len(rows), "successful": len(successful), "unavailable": count["unavailable"],
            "errors": count["error"], "timeouts": count["timeout"],
            "feasible": sum(bool(row.get("feasible")) for row in successful),
            "feasibility_rate": (sum(bool(row.get("feasible")) for row in successful) / len(successful)
                                 if successful else None),
            "mean_common_objective": avg("objective"), "cut_ratio": avg("cut_ratio"),
            "imbalance": avg("imbalance"), "normalized_violation": avg("normalized_violation"),
            "fallback_count": avg("fallback_count"), "inference_seconds": avg("inference_seconds"),
            "inference_seconds_total": sum(float(row["inference_seconds"]) for row in successful
                                            if row.get("inference_seconds") is not None)}


def five_seed_stats(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    return mean(values), stdev(values) if len(values) > 1 else None


def aggregate_rows(all_candidates: list[dict], baseline_rows: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    raw_eval = read_jsonl(RESULTS / "validation-results.jsonl") if (RESULTS / "validation-results.jsonl").exists() else []
    # The runner writes CSV as the public schema; load it without losing numeric values.
    with (RESULTS / "validation-results.csv").open(newline="", encoding="utf-8") as stream:
        raw_eval = list(csv.DictReader(stream))
    for row in raw_eval:
        for key in ("objective", "cut_ratio", "imbalance", "normalized_violation", "inference_seconds",
                    "fallback_count", "feasible", "n", "k", "lambda_cut", "lambda_balance",
                    "lambda_violation", "train_seed", "point"):
            if row.get(key) not in (None, ""):
                try:
                    row[key] = float(row[key])
                except ValueError:
                    pass
        row["feasible"] = str(row.get("feasible")).lower() == "true"
    per_seed_rows, breakdown_rows = [], []
    by_method_seed = defaultdict(list)
    for row in all_candidates:
        by_method_seed[row["method"], int(row["seed"])].append(row)
    for (method, seed), checkpoints in sorted(by_method_seed.items()):
        selected = next(row for row in checkpoints if "selected" in row.get("roles", []))
        for role in ("initial", "selected", "final"):
            candidate = next((row for row in checkpoints if role in row.get("roles", [])), None)
            if candidate is None:
                continue
            rows = [row for row in raw_eval if row["method"] == method and int(row["train_seed"]) == seed
                    and int(row["point"]) == int(candidate["point"])]
            summary = graph_mean(rows)
            per_seed_rows.append({**summary, "method": method, "seed": seed, "checkpoint_role": role,
                                  "point": candidate["point"], "checkpoint": candidate["checkpoint"],
                                  "checkpoint_sha256": candidate["checkpoint_sha256"],
                                  "training_seconds": candidate["training_seconds"],
                                  "parameters": candidate["parameters"], "device": "cpu"})
            if role != "selected":
                continue
            for group_name, field in (("family", "family"), ("size", "n")):
                categories = sorted({row[field] for row in rows})
                for category in categories:
                    subset = [row for row in rows if row[field] == category]
                    breakdown_rows.append({**graph_mean(subset), "method": method, "seed": seed,
                                           "checkpoint_role": role, "scope": group_name,
                                           "group": str(category)})
    aggregate = []
    for (method, role), rows in _group(per_seed_rows, "method", "checkpoint_role").items():
        for metric in ("mean_common_objective", "cut_ratio", "imbalance", "feasibility_rate",
                       "normalized_violation", "fallback_count", "inference_seconds", "training_seconds",
                       "parameters"):
            values = [float(row[metric]) for row in rows if row.get(metric) is not None]
            avg, sd = five_seed_stats(values)
            aggregate.append({"method": method, "checkpoint_role": role, "scope": "overall",
                              "group": "all_validation_graphs", "metric": metric,
                              "mean_across_seed_means": avg, "sample_sd_across_seeds": sd,
                              "seed_count": len(values), "evaluation_graphs_per_seed": 180,
                              "variation_unit": "training_seed"})
    groups = _group(breakdown_rows, "method", "scope", "group")
    for (method, scope, group), rows in groups.items():
        for metric in ("mean_common_objective", "cut_ratio", "imbalance", "feasibility_rate",
                       "normalized_violation", "fallback_count", "inference_seconds"):
            values = [float(row[metric]) for row in rows if row.get(metric) is not None]
            avg, sd = five_seed_stats(values)
            aggregate.append({"method": method, "checkpoint_role": "selected", "scope": scope,
                              "group": group, "metric": metric, "mean_across_seed_means": avg,
                              "sample_sd_across_seeds": sd, "seed_count": len(values),
                              "evaluation_graphs_per_seed": 60 if scope == "family" else 60,
                              "variation_unit": "training_seed"})
    for method in ("random_feasible", "greedy", "kernighan_lin", "metis"):
        rows = [row for row in baseline_rows if row["method"] == method]
        summary = graph_mean(rows)
        aggregate.append({"method": method, "checkpoint_role": "classical", "scope": "overall",
                          "group": "all_validation_graphs", "metric": "mean_common_objective",
                          "mean_across_seed_means": summary["mean_common_objective"],
                          "sample_sd_across_seeds": None, "seed_count": 0,
                          "evaluation_graphs_per_seed": 180, "variation_unit": "graph_instance",
                          "attempted": summary["attempted"], "successful": summary["successful"],
                          "unavailable": summary["unavailable"], "errors": summary["errors"],
                          "timeouts": summary["timeouts"], "feasibility_rate": summary["feasibility_rate"]})
    return per_seed_rows, breakdown_rows, aggregate


def _group(rows: list[dict], *keys: str) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    return groups


def paired_seed_differences(per_seed_rows: list[dict]) -> list[dict]:
    selected = [row for row in per_seed_rows if row["checkpoint_role"] == "selected"]
    # Per-validation-graph paired differences use the selected checkpoint for each matched training seed.
    with (RESULTS / "validation-results.csv").open(newline="", encoding="utf-8") as stream:
        result_rows = list(csv.DictReader(stream))
    chosen = {}
    registry = json.loads((RESULTS / "checkpoint-registry.json").read_bytes())
    points = {(row["method"], int(row["seed"])): int(row["point"])
              for row in registry["selected"]}
    for row in result_rows:
        key = row["method"], int(row["train_seed"])
        if key in points and int(row["point"]) == points[key] and row["status"] == "ok":
            chosen[key, row["graph_id"]] = float(row["objective"])
    output = []
    seed_diffs = []
    for seed in sorted({int(row["seed"]) for row in selected if row["method"] == "graphsage_dqn"}):
        ids = sorted(graph_id for method, row_seed, graph_id in chosen
                     if method == "graphsage_dqn" and row_seed == seed
                     and ("mlp_dqn", seed, graph_id) in chosen)
        differences = [chosen["graphsage_dqn", seed, graph_id] - chosen["mlp_dqn", seed, graph_id]
                       for graph_id in ids]
        if len(differences) != 180:
            raise RuntimeError(f"Paired validation cohort incomplete for seed {seed}")
        seed_mean = mean(differences)
        seed_sd_graph = stdev(differences)
        seed_diffs.append(seed_mean)
        output.append({"comparison": "GraphSAGE-DQN minus MLP-DQN", "seed": seed,
                       "paired_graphs": len(ids), "mean_objective_difference": seed_mean,
                       "sample_sd_across_graph_differences": seed_sd_graph,
                       "standardized_paired_effect_dz": seed_mean / seed_sd_graph if seed_sd_graph else None,
                       "variation_unit": "graph_instances_within_training_seed"})
    avg, sd = five_seed_stats(seed_diffs)
    half = 2.7764451051977987 * sd / math.sqrt(5) if sd is not None else None
    output.append({"comparison": "GraphSAGE-DQN minus MLP-DQN", "seed": "five-seed summary",
                   "paired_graphs": 180, "mean_objective_difference": avg,
                   "sample_sd_across_training_seed_differences": sd,
                   "descriptive_95pct_t_interval_low": avg - half if half is not None else None,
                   "descriptive_95pct_t_interval_high": avg + half if half is not None else None,
                   "standardized_paired_effect_dz": avg / sd if sd else None,
                   "variation_unit": "training_seed",
                   "qualification": "Descriptive interval with five seeds; not a claim of significance."})
    return output


def run_matrix(protocol: dict) -> list[dict]:
    matrix = phase5b_run_matrix(protocol["methods"], protocol["training_seeds"])
    rows = []
    for entry in matrix:
        method, seed = entry["method"], entry["seed"]
        base = ROOT / "experiments/phase5b/runs" / f"{method}-seed-{seed}"
        candidates = []
        for path in base.rglob("summary.json") if base.exists() else []:
            summary = json.loads(path.read_bytes())
            if summary.get("protocol_sha256") == protocol["protocol_sha256"]:
                candidates.append((path, summary))
        completed = [(path, row) for path, row in candidates if row.get("status") == "completed"]
        if len(completed) > 1:
            raise RuntimeError(f"Duplicate completed run for {method}/seed{seed}")
        path, summary = completed[0] if completed else (candidates[-1] if candidates else (None, {}))
        logs = path.parent / "episodes.jsonl" if path is not None else None
        episodes = read_jsonl(logs) if logs and logs.exists() else []
        steps_path = path.parent / "steps.jsonl" if path is not None else None
        steps = read_jsonl(steps_path) if steps_path and steps_path.exists() else []
        visited = {row.get("graph_id") for row in steps if row.get("graph_id")}
        supervision = summary.get("supervision") or {}
        rows.append({"method": method, "seed": seed, "status": summary.get("status", "pending"),
                     "environment_steps": summary.get("environment_steps", 0),
                     "learner_updates": summary.get("learner_updates", 0),
                     "completed_episodes": summary.get("completed_episodes", len(episodes)),
                     "incomplete_final_episode_steps": summary.get("incomplete_episode_steps", 0),
                     "unique_training_graphs_visited": len(visited) if method != "imitation" else None,
                     "training_graphs_used": supervision.get("teacher_graphs") if method == "imitation" else len(visited),
                     "training_seconds": summary.get("training_seconds"),
                     "peak_process_rss_bytes": summary.get("peak_sampled_rss_bytes"),
                     "env_steps_per_second": summary.get("env_steps_per_second"),
                     "learner_updates_per_second": summary.get("learner_updates_per_second"),
                     "parameters": summary.get("parameters"),
                     "teacher_graphs": supervision.get("teacher_graphs"),
                     "unique_teacher_decisions": supervision.get("unique_decisions"),
                     "teacher_optimizer_updates": supervision.get("optimizer_updates"),
                     "teacher_sampled_examples": supervision.get("sampled_examples"),
                     "teacher_effective_dataset_passes": supervision.get("effective_dataset_passes"),
                     "run_id": summary.get("run_id"),
                     "run_directory": path.parent.relative_to(ROOT).as_posix() if path else None,
                     "protocol_sha256": protocol["protocol_sha256"]})
    return rows


def generate_figures(per_seed: list[dict], aggregate: list[dict], breakdown: list[dict],
                     all_candidates: list[dict], baseline_rows: list[dict], paired: list[dict],
                     run_rows: list[dict], diagnostics: dict) -> list[str]:
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10,
                         "figure.dpi": 120, "savefig.dpi": 200, "axes.spines.top": False,
                         "axes.spines.right": False})
    files = []

    def save(name: str, fig, numeric: list[dict]):
        fig.tight_layout()
        fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight")
        fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)
        (FIGURES / f"{name}.csv").write_bytes(csv_bytes(numeric))
        files.extend([f"results/phase5b/figures/{name}.png", f"results/phase5b/figures/{name}.pdf",
                      f"results/phase5b/figures/{name}.csv"])

    selected = [row for row in per_seed if row["checkpoint_role"] == "selected"]
    overall = {row["method"]: row for row in aggregate if row["checkpoint_role"] == "selected"
               and row["scope"] == "overall" and row["metric"] == "mean_common_objective"}
    classical = {method: graph_mean([row for row in baseline_rows if row["method"] == method])
                 for method in ("random_feasible", "greedy", "kernighan_lin", "metis")}
    fig, ax = plt.subplots(figsize=(8, 4.8))
    numeric = []
    for method in METHODS:
        row = overall[method]
        avg, sd = row["mean_across_seed_means"], row["sample_sd_across_seeds"]
        ax.errorbar(METHOD_LABELS[method], avg, yerr=sd, fmt="o", capsize=5,
                    color=COLORS[method], label=f"{METHOD_LABELS[method]} (n=5 seeds)")
        numeric.append({"method": method, "mean": avg, "sample_sd_across_seed_means": sd,
                        "seed_count": row["seed_count"]})
    for method in ("random_feasible", "greedy", "kernighan_lin"):
        val = classical[method]["mean_common_objective"]
        ax.axhline(val, color=COLORS[method], linestyle="--", linewidth=1.1, label=METHOD_LABELS[method])
        numeric.append({"method": method, "mean": val, "sample_sd_across_seed_means": None, "seed_count": 0})
    ax.set_ylabel("Common objective J (lower is better)")
    ax.set_title("Phase 5B validation: five-seed selected checkpoints")
    ax.legend(ncol=2, frameon=False)
    save("overall_five_seed_comparison", fig, numeric)

    fig, ax = plt.subplots(figsize=(10, 5))
    numeric = []
    x = np.arange(5)
    width = 0.24
    for index, method in enumerate(METHODS):
        values = [next(row["mean_common_objective"] for row in selected
                       if row["method"] == method and row["seed"] == seed) for seed in (11, 22, 33, 44, 55)]
        ax.bar(x + (index - 1) * width, values, width, label=METHOD_LABELS[method], color=COLORS[method])
        numeric.extend({"method": method, "seed": seed, "objective": value} for seed, value in
                       zip((11, 22, 33, 44, 55), values, strict=True))
    ax.set_xticks(x, ["11", "22", "33", "44", "55"])
    ax.set_xlabel("Training seed")
    ax.set_ylabel("Mean common objective J")
    ax.set_title("Selected checkpoint objective by seed (180 validation graphs per seed)")
    ax.legend(frameon=False)
    save("individual_seed_objective", fig, numeric)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    numeric = []
    for method in ("graphsage_dqn", "mlp_dqn", "imitation"):
        for seed in (11, 22, 33, 44, 55):
            rows = sorted((row for row in all_candidates if row["method"] == method and row["seed"] == seed),
                          key=lambda row: row["point"])
            x_values = [row["point"] for row in rows]
            y_values = [row["mean_common_objective"] for row in rows]
            axes[0].plot(x_values, y_values, marker="o", alpha=0.45, linewidth=1,
                         color=COLORS[method], label=METHOD_LABELS[method] if seed == 11 else None)
            axes[1].plot(x_values, [row["feasibility_rate"] for row in rows], marker="o", alpha=0.45,
                         linewidth=1, color=COLORS[method], label=METHOD_LABELS[method] if seed == 11 else None)
            numeric.extend({"method": method, "seed": seed, "point": row["point"],
                            "objective": row["mean_common_objective"],
                            "feasibility_rate": row["feasibility_rate"]} for row in rows)
    axes[0].set_ylabel("Mean common objective J")
    axes[0].set_xlabel("DQN environment steps / imitation optimizer updates")
    axes[0].set_title("Full validation objective by checkpoint")
    axes[1].set_ylabel("Feasibility rate")
    axes[1].set_xlabel("DQN steps / imitation updates")
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].set_title("Full validation feasibility")
    axes[0].legend(frameon=False)
    save("validation_learning_curves", fig, numeric)

    fig, ax = plt.subplots(figsize=(10, 5))
    numeric = []
    for method in METHODS:
        for seed in (11, 22, 33, 44, 55):
            rows = sorted((row for row in per_seed if row["method"] == method and row["seed"] == seed
                           and row["checkpoint_role"] in {"initial", "selected", "final"}),
                          key=lambda row: row["point"])
            ax.plot([str(row["point"]) for row in rows], [row["mean_common_objective"] for row in rows],
                    marker="o", alpha=0.55, color=COLORS[method],
                    label=METHOD_LABELS[method] if seed == 11 else None)
            numeric.extend({"method": method, "seed": seed, "role": row["checkpoint_role"],
                            "point": row["point"], "objective": row["mean_common_objective"]} for row in rows)
    ax.set_ylabel("Mean common objective J")
    ax.set_xlabel("Checkpoint (method-specific training units)")
    ax.set_title("Initial, selected, and final checkpoint comparison")
    ax.legend(frameon=False)
    save("initial_selected_final", fig, numeric)

    for metric, filename, ylabel in (("cut_ratio", "cut_ratio_comparison", "Mean cut ratio"),
                                     ("imbalance", "imbalance_comparison", "Mean imbalance"),
                                     ("feasibility_rate", "feasibility_comparison", "Feasibility rate")):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        numeric = []
        for method in METHODS:
            row = next(item for item in aggregate if item["method"] == method and item["checkpoint_role"] == "selected"
                       and item["scope"] == "overall" and item["metric"] == metric)
            ax.errorbar(METHOD_LABELS[method], row["mean_across_seed_means"],
                        yerr=row["sample_sd_across_seeds"], fmt="o", capsize=4, color=COLORS[method])
            numeric.append({"method": method, "metric": metric,
                            "mean": row["mean_across_seed_means"], "sample_sd": row["sample_sd_across_seeds"],
                            "seed_count": row["seed_count"]})
        for method in ("random_feasible", "greedy", "kernighan_lin"):
            summary = classical[method]
            ax.axhline(summary[metric], linestyle="--", color=COLORS[method], linewidth=1)
            numeric.append({"method": method, "metric": metric, "mean": summary[metric],
                            "sample_sd": None, "seed_count": 0})
        ax.set_ylabel(ylabel)
        ax.set_title(f"Phase 5B selected checkpoints: {ylabel.lower()}")
        save(filename, fig, numeric)

    for scope in ("family", "size"):
        fig, ax = plt.subplots(figsize=(9, 5))
        categories = sorted({row["group"] for row in breakdown if row["scope"] == scope})
        positions = np.arange(len(categories))
        width = 0.24
        numeric = []
        for index, method in enumerate(METHODS):
            means, errors = [], []
            for category in categories:
                values = [row["mean_common_objective"] for row in breakdown
                          if row["method"] == method and row["scope"] == scope and row["group"] == category]
                avg, sd = five_seed_stats(values)
                means.append(avg)
                errors.append(sd or 0.0)
                numeric.append({"method": method, "scope": scope, "group": category,
                                "mean_across_seed_means": avg, "sample_sd_across_seeds": sd,
                                "seed_count": len(values)})
            ax.bar(positions + (index - 1) * width, means, width, yerr=errors, capsize=3,
                   color=COLORS[method], label=METHOD_LABELS[method])
        ax.set_xticks(positions, categories)
        ax.set_ylabel("Mean common objective J")
        ax.set_title(f"Selected validation objective by graph {scope} (n=5 seeds)")
        ax.legend(frameon=False)
        save(f"validation_by_{scope}", fig, numeric)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    numeric = []
    for method in METHODS:
        subset = [row for row in run_rows if row["method"] == method and row["status"] == "completed"]
        xs = np.array([row["training_seconds"] for row in subset], dtype=float)
        ys = np.array([row["peak_process_rss_bytes"] / (1024 ** 3) for row in subset], dtype=float)
        axes[0].scatter([METHOD_LABELS[method]] * len(xs), xs, color=COLORS[method])
        axes[1].scatter([METHOD_LABELS[method]] * len(ys), ys, color=COLORS[method])
        numeric.extend({"method": method, "seed": row["seed"], "training_seconds": row["training_seconds"],
                        "peak_process_rss_gib": row["peak_process_rss_bytes"] / (1024 ** 3)} for row in subset)
    axes[0].set_ylabel("Training wall time (s)")
    axes[0].set_title("Per-run training time")
    axes[1].set_ylabel("Peak sampled process RAM (GiB)")
    axes[1].set_title("Per-run peak RAM")
    save("runtime_memory", fig, numeric)

    representation = read_csv(DIAGNOSTICS / "representation_health.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    numeric = []
    for method in ("graphsage_dqn", "imitation"):
        for seed in (11, 22, 33, 44, 55):
            rows = sorted((row for row in representation if row["method"] == method and int(row["seed"]) == seed),
                          key=lambda row: int(row["point"]))
            axes[0].plot([int(row["point"]) for row in rows], [float(row["embedding_variance"]) for row in rows],
                         alpha=0.5, color=COLORS[method], label=METHOD_LABELS[method] if seed == 11 else None)
            axes[1].plot([int(row["point"]) for row in rows], [float(row["encoder_gradient_norm_mean"] or 0)
                         for row in rows], alpha=0.5, color=COLORS[method],
                         label=METHOD_LABELS[method] if seed == 11 else None)
            numeric.extend({"method": method, "seed": seed, "point": int(row["point"]),
                            "embedding_variance": float(row["embedding_variance"]),
                            "encoder_gradient_norm_mean": row["encoder_gradient_norm_mean"]} for row in rows)
    axes[0].set_ylabel("Mean embedding variance")
    axes[0].set_xlabel("Environment steps / supervised updates")
    axes[0].set_title("GraphSAGE representation health")
    axes[1].set_ylabel("Mean encoder gradient norm")
    axes[1].set_xlabel("Environment steps / supervised updates")
    axes[1].set_title("Encoder gradient diagnostic")
    axes[0].legend(frameon=False)
    save("representation_and_gradients", fig, numeric)

    imitation_accuracy = read_csv(DIAGNOSTICS / "imitation_teacher_forced.csv")
    imitation_autonomous = read_csv(DIAGNOSTICS / "imitation_autonomous.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    numeric = []
    for split in ("train", "validation"):
        rows = [row for row in imitation_accuracy if row["split"] == split and row["decision_type"] == "genuine"]
        vals = [float(row["accuracy"]) for row in rows]
        avg, sd = five_seed_stats(vals)
        axes[0].errorbar(split, avg, yerr=sd, fmt="o", capsize=4, color="#16a34a" if split == "train" else "#2563eb")
        numeric.extend({"split": split, "seed": row["seed"], "genuine_teacher_accuracy": row["accuracy"]}
                       for row in rows)
    auton_by_seed = defaultdict(list)
    for row in imitation_autonomous:
        auton_by_seed[int(row["seed"])].append(float(row["objective"]))
    for split in ("train", "validation"):
        vals = [mean(values) for values in auton_by_seed.values()] if split == "validation" else []
        avg, sd = five_seed_stats(vals)
        if vals:
            axes[1].errorbar(split, avg, yerr=sd, fmt="o", capsize=4, color="#2563eb")
            numeric.extend({"scope": "autonomous_validation", "seed": seed,
                            "mean_autonomous_objective": mean(values)}
                           for seed, values in sorted(auton_by_seed.items()))
    axes[0].set_ylabel("Genuine two-action teacher accuracy")
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Teacher-forced imitation accuracy")
    axes[1].set_ylabel("Autonomous mean objective J")
    axes[1].set_title("Autonomous rollout objective (validation)")
    save("imitation_accuracy_autonomous", fig, numeric)

    phase5a = json.loads((ROOT / "results/phase5a/validation/comparison.json").read_bytes())
    p5a_selected = [row for row in phase5a if row.get("checkpoint_role") == "selected"
                    and row.get("method") in METHODS]
    p5a_by_method = defaultdict(list)
    for row in p5a_selected:
        p5a_by_method[row["method"]].append(float(row["objective"]))
    fig, ax = plt.subplots(figsize=(8, 4.7))
    numeric = []
    for method in METHODS:
        p5a_avg, p5a_sd = five_seed_stats(p5a_by_method[method])
        p5b_avg, p5b_sd = five_seed_stats([row["mean_common_objective"] for row in selected if row["method"] == method])
        ax.errorbar(METHOD_LABELS[method], p5a_avg, yerr=p5a_sd, fmt="o", color="#9ca3af", capsize=4,
                    label="Phase 5A (n=2 pilot seeds)" if method == METHODS[0] else None)
        ax.errorbar(METHOD_LABELS[method], p5b_avg, yerr=p5b_sd, fmt="s", color=COLORS[method], capsize=4,
                    label="Phase 5B (n=5 seeds)" if method == METHODS[0] else None)
        numeric.extend([{"method": method, "phase": "phase5a", "mean": p5a_avg,
                         "sample_sd_across_seeds": p5a_sd, "seed_count": len(p5a_by_method[method])},
                        {"method": method, "phase": "phase5b", "mean": p5b_avg,
                         "sample_sd_across_seeds": p5b_sd, "seed_count": 5}])
    ax.set_ylabel("Mean common objective J (lower is better)")
    ax.set_title("Phase 5A and Phase 5B validation (descriptive; both training pool and budget changed)")
    ax.legend(frameon=False)
    save("phase5a_phase5b_comparison", fig, numeric)

    episode_curve, loss_curve = [], []
    for run in run_rows:
        if run["status"] != "completed" or not run["run_directory"]:
            continue
        directory = ROOT / run["run_directory"]
        episode_path = directory / "episodes.jsonl"
        if episode_path.exists():
            for row in read_jsonl(episode_path):
                episode_curve.append({"method": run["method"], "seed": run["seed"],
                                      "environment_steps": row["environment_steps"],
                                      "episode_return": row["reward"], "episode_length": row["length"],
                                      "objective": row["objective"], "feasible": row["feasible"]})
        steps_path = directory / "steps.jsonl"
        if steps_path.exists():
            for row in read_jsonl(steps_path):
                if "loss" in row:
                    loss_curve.append({"method": run["method"], "seed": run["seed"],
                                       "environment_steps": row["environment_steps"],
                                       "learner_updates": row["learner_updates"], "loss": row["loss"],
                                       "epsilon": row.get("epsilon"),
                                       "q_gap_abs_mean": row.get("q_gap_abs_mean")})
    write(RESULTS / "training-curves.csv", csv_bytes(episode_curve + loss_curve))
    fig, ax = plt.subplots(figsize=(10, 5))
    for method in ("graphsage_dqn", "mlp_dqn"):
        for seed in (11, 22, 33, 44, 55):
            rows = [row for row in episode_curve if row["method"] == method and row["seed"] == seed]
            ax.scatter([row["environment_steps"] for row in rows], [row["episode_return"] for row in rows],
                       s=7, alpha=0.28, color=COLORS[method],
                       label=METHOD_LABELS[method] if seed == 11 else None)
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Completed episode return")
    ax.set_title("Training returns (raw completed-episode measurements; five seeds)")
    ax.legend(frameon=False)
    save("training_episode_returns", fig, episode_curve)

    fig, ax = plt.subplots(figsize=(10, 5))
    for method in ("graphsage_dqn", "mlp_dqn"):
        for seed in (11, 22, 33, 44, 55):
            rows = [row for row in loss_curve if row["method"] == method and row["seed"] == seed]
            ax.plot([row["environment_steps"] for row in rows], [row["loss"] for row in rows],
                    alpha=0.3, linewidth=0.7, color=COLORS[method],
                    label=METHOD_LABELS[method] if seed == 11 else None)
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Huber TD loss")
    ax.set_title("DQN training loss (raw learner updates; five seeds)")
    ax.legend(frameon=False)
    save("dqn_loss_curves", fig, loss_curve)

    imitation_loss = [row for row in loss_curve if row["method"] == "imitation"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for seed in (11, 22, 33, 44, 55):
        rows = sorted((row for row in imitation_loss if row["seed"] == seed),
                      key=lambda row: row["learner_updates"])
        ax.plot([row["learner_updates"] for row in rows], [row["loss"] for row in rows],
                alpha=0.5, linewidth=0.8, label=f"seed {seed}")
    ax.set_xlabel("Supervised optimizer updates")
    ax.set_ylabel("Masked cross-entropy loss")
    ax.set_title("GraphSAGE imitation training loss (five seeds)")
    ax.legend(frameon=False, ncol=2)
    save("imitation_loss_curves", fig, imitation_loss)

    training_metrics = read_csv(DIAGNOSTICS / "training_diagnostics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    numeric = []
    for method in ("graphsage_dqn", "mlp_dqn"):
        rows = [row for row in training_metrics if row["method"] == method]
        genuine = [float(row["genuine_decision_transitions"]) for row in rows]
        forced = [float(row["forced_decision_transitions"]) for row in rows]
        actions0 = [float(row["action_0_frequency"]) for row in rows]
        actions1 = [float(row["action_1_frequency"]) for row in rows]
        axes[0].bar(METHOD_LABELS[method], mean(genuine), color=COLORS[method], label="Genuine, both valid")
        axes[0].bar(METHOD_LABELS[method], mean(forced), bottom=mean(genuine), color="#d1d5db",
                    label="Forced, one valid")
        axes[1].bar(METHOD_LABELS[method], mean(actions0), color=COLORS[method], label="Action 0")
        axes[1].bar(METHOD_LABELS[method], mean(actions1), bottom=mean(actions0), color="#d1d5db",
                    label="Action 1")
        numeric.extend({"method": method, "seed": row["seed"],
                        "genuine_decision_transitions": row["genuine_decision_transitions"],
                        "forced_decision_transitions": row["forced_decision_transitions"],
                        "action_0_frequency": row["action_0_frequency"],
                        "action_1_frequency": row["action_1_frequency"]} for row in rows)
    axes[0].set_ylabel("Mean transitions per run")
    axes[0].set_title("Genuine and forced DQN decisions")
    axes[1].set_ylabel("Mean action selections per run")
    axes[1].set_title("Training action distribution")
    axes[0].legend(frameon=False)
    axes[1].legend(frameon=False)
    save("decision_action_diagnostics", fig, numeric)

    fixed_q = read_csv(DIAGNOSTICS / "fixed_q_values.csv")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    numeric = []
    for method in ("graphsage_dqn", "mlp_dqn"):
        for seed in (11, 22, 33, 44, 55):
            rows = sorted((row for row in fixed_q if row["method"] == method and int(row["seed"]) == seed),
                          key=lambda row: int(row["point"]))
            grouped = defaultdict(list)
            for row in rows:
                grouped[int(row["point"])].append(float(row["absolute_gap"]))
            points = sorted(grouped)
            ax.plot(points, [mean(grouped[point]) for point in points], marker="o", alpha=0.45,
                    color=COLORS[method], label=METHOD_LABELS[method] if seed == 11 else None)
            numeric.extend({"method": method, "seed": seed, "point": point,
                            "mean_absolute_action_gap": mean(grouped[point]),
                            "genuine_fixed_states": len(grouped[point])} for point in points)
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Mean absolute Q-value/action-score gap")
    ax.set_title("Fixed training-state action gaps across checkpoints")
    ax.legend(frameon=False)
    save("fixed_state_action_gaps", fig, numeric)
    return files


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    started = perf_counter()
    options = read_phase5b_config(ROOT)
    torch.set_num_threads(options["cpu_threads"])
    protocol = verify_protocol(RESULTS / "protocol.json", ROOT)
    registry_file = RESULTS / "checkpoint-registry.json"
    if not registry_file.exists():
        raise FileNotFoundError("Run scripts/phase5b_evaluate.py before final aggregation")
    registry = json.loads(registry_file.read_bytes())
    if len(registry.get("candidates", [])) != 105 or len(registry.get("selected", [])) != 15:
        raise RuntimeError("The checkpoint registry must contain 105 candidates and 15 selected checkpoints")
    with (RESULTS / "validation-results.csv").open(newline="", encoding="utf-8") as stream:
        validation_rows = list(csv.DictReader(stream))
    if len(validation_rows) != 105 * 180 or any(row.get("split") != "validation" for row in validation_rows):
        raise RuntimeError("The checkpoint evaluation table must contain only the full 180-graph validation groups")
    if any(row.get("status") != "ok" for row in validation_rows):
        raise RuntimeError("At least one candidate checkpoint validation record failed; do not aggregate as complete")
    per_seed, breakdown, aggregate = aggregate_rows(
        registry["candidates"], read_jsonl(RESULTS / "classical-baselines.jsonl"))
    # Include train/validation splits and selected checkpoint link identities for all rows.
    paired = paired_seed_differences(per_seed)
    pair_seed_rows = [row for row in paired if isinstance(row["seed"], int)]
    pair_summary = paired[-1]
    aggregate.append({"method": "graphsage_dqn_vs_mlp_dqn", "checkpoint_role": "selected",
                      "scope": "paired_seed_difference", "group": "all_validation_graphs",
                      "metric": "mean_common_objective_difference_sage_minus_mlp",
                      "mean_across_seed_means": pair_summary["mean_objective_difference"],
                      "sample_sd_across_seeds": pair_summary["sample_sd_across_training_seed_differences"],
                      "seed_count": 5, "evaluation_graphs_per_seed": 180, "variation_unit": "training_seed"})
    run_rows = run_matrix(protocol)
    if len(run_rows) != 15:
        raise RuntimeError("Expected all 15 Phase 5B run-matrix rows")
    if not all(row["status"] == "completed" for row in run_rows):
        raise RuntimeError("At least one run remains incomplete; publish complete and incomplete statuses before analysis")
    training_diagnostics = read_csv(DIAGNOSTICS / "training_diagnostics.csv")
    selected_rows = [row for row in per_seed if row["checkpoint_role"] == "selected"]
    classical = read_jsonl(RESULTS / "classical-baselines.jsonl")
    random_score = graph_mean([row for row in classical if row["method"] == "random_feasible"])["mean_common_objective"]
    sage_selected = {row["seed"]: row for row in selected_rows if row["method"] == "graphsage_dqn"}
    sage_initial = {row["seed"]: row for row in per_seed if row["method"] == "graphsage_dqn"
                    and row["checkpoint_role"] == "initial"}
    mlp_selected = {row["seed"]: row for row in selected_rows if row["method"] == "mlp_dqn"}
    improvements = {seed: sage_initial[seed]["mean_common_objective"] - sage_selected[seed]["mean_common_objective"]
                   for seed in protocol["training_seeds"]}
    sage_vs_random = {seed: sage_selected[seed]["mean_common_objective"] < random_score
                      for seed in protocol["training_seeds"]}
    sage_vs_mlp = {seed: sage_selected[seed]["mean_common_objective"] < mlp_selected[seed]["mean_common_objective"]
                   for seed in protocol["training_seeds"]}
    sage_final = {row["seed"]: row for row in per_seed
                  if row["method"] == "graphsage_dqn" and row["checkpoint_role"] == "final"}
    final_improvements = {seed: sage_initial[seed]["mean_common_objective"]
                          - sage_final[seed]["mean_common_objective"]
                          for seed in protocol["training_seeds"]}
    rep = read_csv(DIAGNOSTICS / "representation_health.csv")
    qcal = read_csv(DIAGNOSTICS / "q_calibration_summary.csv")
    contrib = read_csv(DIAGNOSTICS / "encoder_contribution.csv")
    symmetry = read_csv(DIAGNOSTICS / "partition_symmetry.csv")
    mean_zero_change = mean(float(row["zero_embedding_action_change_rate"]) for row in rep
                            if row["method"] == "graphsage_dqn")
    selected_points = {(row["method"], int(row["seed"])): int(row["selected_point"])
                       for row in registry["selected"]}
    selected_sage_rep = [row for row in rep if row["method"] == "graphsage_dqn"
                         and int(row["point"]) == selected_points[row["method"], int(row["seed"])] ]
    selected_zero_change = mean(float(row["zero_embedding_action_change_rate"]) for row in selected_sage_rep)
    selected_encoder_sensitivity = mean(float(row["q_gap_embedding_gradient_norm"]) for row in selected_sage_rep)
    selected_shared_sensitivity = mean(float(row["q_gap_decision_gradient_norm"]) for row in selected_sage_rep)
    final_q_positive = [float(row["positive_q_fraction"]) for row in qcal
                        if row["method"] == "graphsage_dqn" and int(row["point"]) == 30000]
    equiv = [row for row in symmetry if row["scope"] == "fixed_training_observation"
             and row["method"] == "graphsage_dqn" and row["equivariance_eligible"] in (True, "True")]
    equiv_rate = (mean(row["equivariant"] in (True, "True") for row in equiv) if equiv else None)
    dqn_updates = [row for row in training_diagnostics if row["method"] in {"graphsage_dqn", "mlp_dqn"}]
    expected_ok = (len(dqn_updates) == 10 and
                   all(int(row["environment_steps"]) == 30000 and int(row["learner_updates"]) == 7250
                       for row in dqn_updates))
    plotting_started = perf_counter()
    figure_files = generate_figures(per_seed, aggregate, breakdown, registry["candidates"], classical,
                                   paired, run_rows, DIAGNOSTICS)
    plotting_seconds = perf_counter() - plotting_started
    compute = [json.loads(line) for line in (RESULTS / "compute-ledger.jsonl").read_text(encoding="utf-8").splitlines()
               if line.strip()] if (RESULTS / "compute-ledger.jsonl").exists() else []
    training_compute = sum(float(row.get("actual_wall_seconds", 0)) for row in compute
                           if row.get("event") in {"finished", "recovered_incomplete"})
    eval_seconds = float(registry["provenance"].get("evaluation_elapsed_seconds", 0))
    preparation_path = RESULTS / "preparation-metadata.json"
    preparation = json.loads(preparation_path.read_bytes()) if preparation_path.exists() else {}
    diagnostic_summary_path = DIAGNOSTICS / "diagnostic-summary.json"
    diagnostic_summary = json.loads(diagnostic_summary_path.read_bytes()) if diagnostic_summary_path.exists() else {}
    analysis_seconds = perf_counter() - started
    preparation_seconds = float(preparation.get("freeze_total_seconds", 0))
    diagnostics_seconds = float(diagnostic_summary.get("diagnostics_wall_seconds", 0))
    total_measured_work_seconds = (preparation_seconds + training_compute + eval_seconds
                                   + diagnostics_seconds + analysis_seconds)
    summary = {
        "schema_version": 1, "phase": "phase5b", "status": "complete",
        "protocol_sha256": protocol["protocol_sha256"],
        "run_count": len(run_rows), "run_statuses": {row["status"]: sum(x["status"] == row["status"] for x in run_rows)
                                                        for row in run_rows},
        "all_dqn_step_and_update_counts_verified": expected_ok,
        "training_seeds": protocol["training_seeds"], "training_methods": protocol["methods"],
        "training_pool_graphs_available": 900, "validation_graphs": 180,
        "reserved_learned_policy_evaluation_splits_used": [],
        "training_compute_seconds": training_compute, "validation_evaluation_seconds": eval_seconds,
        "plotting_seconds": plotting_seconds, "total_analysis_seconds": analysis_seconds,
        "diagnostics_seconds": diagnostics_seconds,
        "protocol_and_teacher_preparation_seconds": preparation_seconds,
        "total_measured_work_seconds": total_measured_work_seconds,
        "classical_validation": {method: graph_mean([row for row in classical if row["method"] == method])
                                 for method in ("random_feasible", "greedy", "kernighan_lin", "metis")},
        "selected_checkpoint_aggregates": [row for row in aggregate if row["checkpoint_role"] == "selected"
                                            and row["scope"] == "overall"],
        "paired_graphsage_minus_mlp_by_seed": pair_seed_rows,
        "paired_graphsage_minus_mlp_summary": pair_summary,
        "science_questions": {
            "graphsage_improves_over_initialization_by_seed": improvements,
            "graphsage_improvement_seed_count": sum(value > 0 for value in improvements.values()),
            "graphsage_final_checkpoint_improvement_over_initialization_by_seed": final_improvements,
            "graphsage_final_improvement_seed_count": sum(value > 0 for value in final_improvements.values()),
            "graphsage_beats_random_feasible_by_seed": sage_vs_random,
            "graphsage_beats_random_seed_count": sum(sage_vs_random.values()),
            "graphsage_beats_mlp_by_seed": sage_vs_mlp,
            "graphsage_beats_mlp_seed_count": sum(sage_vs_mlp.values()),
            "mean_zero_embedding_action_change_fraction": mean_zero_change,
            "selected_graphsage_zero_embedding_action_change_fraction": selected_zero_change,
            "selected_graphsage_q_gap_embedding_sensitivity_norm": selected_encoder_sensitivity,
            "selected_graphsage_q_gap_shared_feature_sensitivity_norm": selected_shared_sensitivity,
            "encoder_contribution_interpretation": "Local action-head sensitivity and zero-embedding changes are descriptive; zeroing the current embedding does not causally isolate message passing.",
            "fixed_state_graphsage_action_equivariance_rate": equiv_rate,
            "graphsage_positive_q_fraction_at_final_checkpoints": final_q_positive,
            "interpretation": "Diagnostics describe the measured checkpoints; embedding zeroing and representation-health statistics are not causal proof. The validation cohort was used for checkpoint selection, so validation is preliminary rather than an unbiased final test.",
        },
        "figures": figure_files,
        "known_scope_limitations": [
            "Five training seeds support descriptive uncertainty only; no significance claim is made.",
            "Graph instances within a training seed are paired validation observations, not independent training runs.",
            "Phase 5A-to-5B comparisons change both available training-pool size and training budget.",
            "Classical Phase 3/5A results are reused only after their exact validation IDs and objective were checked.",
        ],
        "next_experiment_candidates": [],
    }
    if any(value > 0.05 for value in final_q_positive):
        summary["next_experiment_candidates"].append({
            "candidate": "A separate Double DQN comparison",
            "evidence": "Positive valid-action Q predictions remain in fixed-state calibration despite nonpositive realized continuation returns.",
            "caveat": "This would be an algorithm change and must be approved separately; it was not used in Phase 5B."})
    if equiv_rate is not None and equiv_rate < 0.9:
        summary["next_experiment_candidates"].append({
            "candidate": "A separate partition-label augmentation experiment",
            "evidence": f"Measured fixed-state action equivariance rate was {equiv_rate:.3f} after excluding near ties.",
            "caveat": "This would change training data and must be approved separately; it was not used in Phase 5B."})
    elif mean_zero_change < 0.1:
        summary["next_experiment_candidates"].append({
            "candidate": "A controlled representation or dropout diagnostic",
            "evidence": f"Zeroing the learned embedding changed {mean_zero_change:.3f} of fixed genuine decisions on average; this is diagnostic only and not causal.",
            "caveat": "Any architecture or dropout change requires a separately approved experiment."})
    if len(summary["next_experiment_candidates"]) > 2:
        summary["next_experiment_candidates"] = summary["next_experiment_candidates"][:2]
    write(RESULTS / "run-matrix.csv", csv_bytes(run_rows))
    write(RESULTS / "per-seed-results.csv", csv_bytes(per_seed))
    write(RESULTS / "selected-per-seed-results.csv", csv_bytes(selected_rows))
    write(RESULTS / "validation-strata.csv", csv_bytes(breakdown))
    write(RESULTS / "aggregate-results.csv", csv_bytes(aggregate))
    write(RESULTS / "paired-sage-vs-mlp.csv", csv_bytes(paired))
    write(RESULTS / "phase5b-summary.json", json_bytes(summary))
    write(RESULTS / "stage-runtime.json", json_bytes({
        "protocol_sha256": protocol["protocol_sha256"],
        "protocol_and_teacher_preparation_seconds": preparation_seconds,
        "learned_method_training_seconds": training_compute,
        "full_validation_evaluation_seconds": eval_seconds,
        "diagnostics_seconds": diagnostics_seconds,
        "plotting_seconds": plotting_seconds,
        "other_analysis_seconds": max(0.0, analysis_seconds - plotting_seconds),
        "total_measured_work_seconds": total_measured_work_seconds,
        "note": "Measured active stage times; user wait or idle time between resumed work sessions is excluded."}))
    update_handoff(protocol, phase5b_run_matrix(protocol["methods"], protocol["training_seeds"]),
                   "Phase 5B training, validation, diagnostics, and analysis complete",
                   "Review the Phase 5B summary and wait for explicit approval before proceeding.")
    print(json.dumps({"summary": (RESULTS / "phase5b-summary.json").relative_to(ROOT).as_posix(),
                      "run_rows": len(run_rows), "five_seed_rows": len(per_seed),
                      "aggregate_rows": len(aggregate), "figure_count": len(figure_files) // 3,
                      "compute_seconds": training_compute,
                      "graphsage_beats_mlp_seed_count": sum(sage_vs_mlp.values()),
                      "graphsage_beats_random_seed_count": sum(sage_vs_random.values())}, indent=2))


if __name__ == "__main__":
    main()
