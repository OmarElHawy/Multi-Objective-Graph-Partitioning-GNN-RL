"""Create publication-quality plots from saved Phase 5A pilot measurements."""

import csv
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from phase5a_train import EXPERIMENTS, RESULTS


def rows(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def json_lines(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", metadata={"Description": "Phase 5A pilot"})
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", metadata={"Subject": "Phase 5A pilot"})
    plt.close(fig)


def method_label(name):
    return {"graphsage_dqn": "GraphSAGE-DQN", "mlp_dqn": "MLP-DQN", "imitation": "GraphSAGE imitation",
            "greedy": "Greedy", "kernighan_lin": "Kernighan–Lin", "random_feasible": "Random Feasible",
            "metis": "METIS (unavailable)"}[name]


def main():
    global OUT
    OUT = RESULTS / "figures"
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.titlesize": 11, "axes.labelsize": 9, "legend.fontsize": 8})
    validation = RESULTS / "validation"
    diagnostics = RESULTS / "diagnostics"
    candidate = rows(validation / "candidates.csv")
    eval_rows = json_lines(validation / "learned_results.jsonl")
    baseline = json_lines(validation / "matched_baselines.jsonl")
    comparison = rows(validation / "comparison.csv")
    strata = rows(validation / "strata.csv")
    fixed = rows(diagnostics / "fixed_state_summary.csv")
    teacher = rows(diagnostics / "imitation_teacher_forced.csv")
    autonomous = rows(diagnostics / "imitation_autonomous.csv")
    action_counts = rows(diagnostics / "forced_genuine_decisions.csv")
    benchmark = json.loads((RESULTS / "benchmark-matched.json").read_text(encoding="utf-8"))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for method in ("graphsage_dqn", "mlp_dqn"):
        for seed in (11, 22):
            part = sorted((r for r in candidate if r["method"] == method and int(r["seed"]) == seed),
                          key=lambda r: int(r["point"]))
            ax.plot([int(r["point"]) for r in part], [float(r["objective"]) for r in part],
                    marker="o", label=f"{method_label(method)}, seed {seed}")
    ax.axhline(np.mean([float(r["objective"]) for r in candidate if r["point"] == "0" and
                        r["method"] == "graphsage_dqn"]), color="0.5", ls="--", lw=1, label="Initial GraphSAGE")
    ax.set(xlabel="Environment steps", ylabel="Mean common objective J on 180 validation graphs",
           title="Phase 5A pilot validation objective")
    ax.legend(ncol=2)
    save(fig, "01_validation_objective")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for method in ("graphsage_dqn", "mlp_dqn"):
        for seed in (11, 22):
            path = next(EXPERIMENTS.glob(f"{method}-pilot-full-s{seed}-cpu-*/episodes.jsonl"))
            episode_rows = json_lines(path)
            ax.plot([r["environment_steps"] for r in episode_rows], [r["reward"] for r in episode_rows],
                    alpha=.75, label=f"{method_label(method)}, seed {seed}")
    ax.set(xlabel="Environment steps", ylabel="Completed episode return",
           title="Phase 5A pilot episode returns")
    ax.legend(ncol=2)
    save(fig, "02_episode_returns")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for method in ("graphsage_dqn", "mlp_dqn"):
        for seed in (11, 22):
            path = next(EXPERIMENTS.glob(f"{method}-pilot-full-s{seed}-cpu-*/steps.jsonl"))
            logs = [r for r in json_lines(path) if "loss" in r]
            ax.plot([r["environment_steps"] for r in logs], [r["loss"] for r in logs],
                    alpha=.55, lw=.8, label=f"{method_label(method)}, seed {seed}")
    ax.set(xlabel="Environment steps", ylabel="Huber loss per learner update",
           title="Phase 5A pilot DQN loss")
    ax.legend(ncol=2)
    save(fig, "03_dqn_loss")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, metric, title in ((axes[0], "cut_ratio", "Cut ratio"), (axes[1], "imbalance", "Load imbalance")):
        for method in ("graphsage_dqn", "mlp_dqn"):
            for seed in (11, 22):
                grouped = {}
                for row in eval_rows:
                    if row["method"] == method and int(row["train_seed"]) == seed:
                        grouped.setdefault(int(row["point"]), []).append(float(row[metric]))
                ax.plot(sorted(grouped), [mean(grouped[k]) for k in sorted(grouped)], marker=".",
                        label=f"{method_label(method)}, seed {seed}")
        ax.set(xlabel="Environment steps", ylabel=f"Validation mean {metric}", title=title)
    axes[0].legend(fontsize=7)
    fig.suptitle("Phase 5A pilot validation metrics (180 graphs)")
    save(fig, "04_cut_and_imbalance")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for method in ("graphsage_dqn", "mlp_dqn"):
        for seed in (11, 22):
            part = sorted((r for r in candidate if r["method"] == method and int(r["seed"]) == seed),
                          key=lambda r: int(r["point"]))
            ax.plot([int(r["point"]) for r in part], [float(r["feasible_rate"]) for r in part],
                    marker="o", label=f"{method_label(method)}, seed {seed}")
    ax.set(xlabel="Environment steps", ylabel="Feasible assignments / 180 validation graphs",
           ylim=(-.03, 1.03), title="Phase 5A pilot validation feasibility")
    ax.legend(ncol=2)
    save(fig, "05_feasibility")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for method in ("graphsage_dqn", "mlp_dqn", "imitation"):
        subset = [r for r in fixed if r["phase"] == "phase5a" and r["method"] == method]
        label = method_label(method)
        denominator = 640 if method == "imitation" else 10000
        fraction = [int(r["point"]) / denominator for r in subset]
        axes[0].plot(fraction, [float(r["absolute_gap_mean"]) for r in subset],
                     marker="o", label=label)
        axes[1].plot(fraction, [float(r["near_tie_rate"]) for r in subset],
                     marker="o", label=label)
    axes[0].set(xlabel="Fraction of method-specific pilot budget", ylabel="Mean absolute action score gap",
                title="Fixed two-valid-action observations")
    axes[1].set(xlabel="Fraction of method-specific pilot budget", ylabel="Fraction with |gap| ≤ 0.001",
                title="Near-tie frequency")
    axes[0].legend(fontsize=7)
    fig.suptitle("Phase 5A fixed-state diagnostics. DQN progress is environment steps, imitation progress is supervised updates.")
    save(fig, "06_q_values_and_action_gaps")

    behavior = []
    for method in ("graphsage_dqn", "mlp_dqn"):
        for seed in (11, 22):
            path = next(EXPERIMENTS.glob(f"{method}-pilot-full-s{seed}-cpu-*/steps.jsonl"))
            logs = json_lines(path)
            entries = [r for r in logs if "action" in r]
            behavior.append({"method": method, "seed": seed,
                             "forced": sum(r["valid_action_count"] == 1 for r in entries),
                             "genuine": sum(r["valid_action_count"] == 2 for r in entries),
                             "genuine_action_0": sum(r["action"] == 0 for r in entries
                                                      if r["valid_action_count"] == 2),
                             "genuine_action_1": sum(r["action"] == 1 for r in entries
                                                      if r["valid_action_count"] == 2)})
    with (RESULTS / "behavior_decisions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(behavior[0]))
        writer.writeheader()
        writer.writerows(behavior)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    x = np.arange(len(behavior))
    labels = [f"{method_label(r['method'])}\nseed {r['seed']}" for r in behavior]
    axes[0].bar(x, [r["genuine"] for r in behavior], label="Two valid actions")
    axes[0].bar(x, [r["forced"] for r in behavior], bottom=[r["genuine"] for r in behavior],
                label="One valid action")
    axes[0].set(ylabel="Recorded training decisions", title="Forced and genuine decisions")
    axes[0].set_xticks(x, labels, rotation=15, ha="right")
    axes[1].bar(x - .18, [r["genuine_action_0"] for r in behavior], width=.36, label="Action 0")
    axes[1].bar(x + .18, [r["genuine_action_1"] for r in behavior], width=.36, label="Action 1")
    axes[1].set(ylabel="Genuine decisions selected", title="Partition action distribution")
    axes[1].set_xticks(x, labels, rotation=15, ha="right")
    axes[1].legend()
    axes[0].legend()
    fig.suptitle("Phase 5A training behavior counts")
    save(fig, "07_forced_and_genuine_decisions")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for seed in (11, 22):
        acc = [r for r in teacher if r["phase"] == "phase5a" and r["decision_type"] == "genuine"
               and int(r["seed"]) == seed and r["split"] == "validation"]
        quality = [r for r in autonomous if r["phase"] == "phase5a" and r["split"] == "validation"
                   and int(r["seed"]) == seed]
        acc_by = {int(r["point"]): float(r["accuracy"]) for r in acc}
        quality_by = {}
        for r in quality:
            quality_by.setdefault(int(r["point"]), []).append(float(r["objective"]))
        points = sorted(acc_by.keys() & quality_by.keys())
        axes[0].plot(points, [acc_by[p] for p in points], marker="o", label=f"Seed {seed}")
        axes[1].plot([acc_by[p] for p in points], [mean(quality_by[p]) for p in points],
                     marker="o", label=f"Seed {seed}")
    axes[0].set(xlabel="Supervised optimizer updates", ylabel="Teacher accuracy on genuine decisions",
                title="Teacher-forced agreement")
    axes[1].set(xlabel="Teacher accuracy", ylabel="Autonomous mean J on validation",
                title="Accuracy and autonomous quality")
    axes[0].legend()
    fig.suptitle("Phase 5A imitation pilot (180 validation graphs)")
    save(fig, "08_imitation_accuracy_and_quality")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for seed in (11, 22):
        path = next(EXPERIMENTS.glob(f"imitation-pilot-full-s{seed}-cpu-*/steps.jsonl"))
        logs = json_lines(path)
        ax.plot([r["learner_updates"] for r in logs], [r["loss"] for r in logs],
                marker=".", label=f"Seed {seed}")
    ax.set(xlabel="Supervised optimizer updates", ylabel="Masked cross-entropy loss",
           title="Phase 5A imitation training loss")
    ax.legend()
    save(fig, "13_imitation_loss")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for method in ("graphsage_dqn", "mlp_dqn", "imitation"):
        subset = [r for r in fixed if r["phase"] == "phase5a" and r["method"] == method]
        denominator = 640 if method == "imitation" else 10000
        fraction = [int(r["point"]) / denominator for r in subset]
        axes[0].plot(fraction, [float(r["q0_mean"]) for r in subset], marker="o", label=f"{method_label(method)} Q/logit 0")
        axes[0].plot(fraction, [float(r["q1_mean"]) for r in subset], marker=".", ls="--",
                     label=f"{method_label(method)} Q/logit 1")
        axes[1].plot(fraction, [float(r["partition_1_rate"]) for r in subset], marker="o",
                     label=method_label(method))
    axes[0].set(xlabel="Fraction of method-specific pilot budget", ylabel="Mean raw Q-value or logit",
                title="Fixed genuine-decision observations")
    axes[1].set(xlabel="Fraction of method-specific pilot budget",
                ylabel="Fraction preferring partition 1", ylim=(-.03, 1.03),
                title="Greedy action distribution")
    axes[0].legend(fontsize=6, ncol=2)
    axes[1].legend(fontsize=7)
    fig.suptitle("Phase 5A fixed-observation action values and preferences")
    save(fig, "14_fixed_action_values")

    classical = [r for r in comparison if r["checkpoint_role"] == "classical" and r["method"] != "metis"]
    learned = [r for r in comparison if r["checkpoint_role"] == "selected"]
    display = classical + learned
    names = [f"{method_label(r['method'])}\n{r.get('seed', '')}".strip() for r in display]
    scores = [float(r["objective"]) for r in display]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    bars = ax.bar(range(len(display)), scores, color=["#78909c"] * len(classical) + ["#4f81bd"] * len(learned))
    ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    ax.set_xticks(range(len(display)), names, rotation=25, ha="right")
    ax.set(ylabel="Mean common objective J", title="Matched full validation comparison")
    ax.text(.99, .98, "n = 180 graphs; two training seeds shown individually", transform=ax.transAxes,
            ha="right", va="top", fontsize=8)
    save(fig, "09_classical_and_learned_comparison")

    selected = [r for r in strata if r["checkpoint_role"] == "selected" and r["group"] in ("family", "n")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7))
    families = sorted({r["value"] for r in selected if r["group"] == "family"})
    sizes = sorted({r["value"] for r in selected if r["group"] == "n"}, key=int)
    methods = ("graphsage_dqn", "mlp_dqn", "imitation", "greedy", "kernighan_lin", "random_feasible")
    for ax, group, values, title in ((axes[0], "family", families, "Graph family"),
                                     (axes[1], "n", sizes, "Graph size")):
        width = .12
        x = np.arange(len(values))
        for ix, method in enumerate(methods):
            entries = [r for r in selected if r["group"] == group and r["value"] in values
                       and r["method"] == method]
            scores = []
            for value in values:
                points = [float(r["objective"]) for r in entries if r["value"] == value]
                scores.append(mean(points) if points else np.nan)
            ax.bar(x + (ix - 2.5) * width, scores, width, label=method_label(method))
        ax.set_xticks(x, values)
        ax.set(ylabel="Mean common J", title=title)
    axes[0].legend(fontsize=6, ncol=2)
    fig.suptitle("Selected checkpoints, validation n = 180")
    save(fig, "10_validation_family_and_size")

    normal = [r for r in benchmark["rows"] if r["profile_mode"] == "normal"]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for x, device in enumerate(("cpu", "cuda")):
        values = [r["training_seconds"] for r in normal if r["device"] == device]
        ax.scatter([x] * len(values), values, s=45, label=f"{device} repetitions")
        ax.hlines(np.median(values), x - .2, x + .2,
                  label=f"Median {device.upper()} ({np.median(values):.3f} s)")
    ax.set_xticks([0, 1], ["CPU", "CUDA"])
    ax.set(ylabel="Wall time, seconds", title="Matched 1,400-step GraphSAGE benchmark")
    ax.legend(loc="lower right")
    ax.text(.98, .98, "Same Python 3.12 / PyTorch 2.5.1+cu121 stack\nNormal profiling, two repetitions per device",
            transform=ax.transAxes, ha="right", va="top", fontsize=8)
    save(fig, "11_cpu_and_gpu_throughput")

    run_summaries = [json.loads(path.read_text(encoding="utf-8"))
                     for path in EXPERIMENTS.glob("*-pilot-*/summary.json")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    labels = [f"{method_label(r['method'])} {r['seed']}" for r in run_summaries]
    axes[0].bar(labels, [r["training_seconds"] for r in run_summaries], color="#4f81bd")
    axes[0].tick_params(axis="x", rotation=35)
    axes[0].set(ylabel="Seconds", title="Pilot training runtime")
    memory = [r["peak_sampled_rss_bytes"] / (1024 ** 2) for r in run_summaries]
    axes[1].bar(labels, memory, color="#70ad47")
    axes[1].tick_params(axis="x", rotation=35)
    axes[1].set(ylabel="Peak sampled process RSS, MiB", title="Pilot peak sampled RAM")
    fig.suptitle("Phase 5A pilot, six runs")
    save(fig, "12_runtime_and_memory")

    manifest = [{"path": path.name, "bytes": path.stat().st_size,
                 "type": "figure" if path.suffix in {".png", ".pdf"} else "data"}
                for path in sorted(OUT.glob("*")) if path.is_file()]
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"figures": sum(item["type"] == "figure" for item in manifest) // 2,
                      "files": len(manifest), "directory": str(OUT)}, indent=2))


if __name__ == "__main__":
    main()
