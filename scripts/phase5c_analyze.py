"""Aggregate Phase 5C validation outcomes, paired contrasts, and measured figures."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _dataset_cli import ROOT
from graph_partitioning.agents.phase5c import read_phase5c_config, verify_phase5c_protocol
from graph_partitioning.data.serialization import json_bytes


RESULTS = ROOT / "results/phase5c"
P5B = ROOT / "results/phase5b"
FIGURES = RESULTS / "figures"
T_CRIT_DF4 = 2.7764451051977987
METRICS = ("objective", "cut_ratio", "imbalance", "feasibility_rate", "normalized_violation",
           "empty_partitions", "total_overload", "fallback_count", "inference_seconds")


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = sorted(set().union(*(row.keys() for row in rows)))
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(json_bytes(value))
    temp.replace(path)


def number(value):
    if value in (None, ""):
        return None
    return float(value)


def as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def selected_candidate_map(registry: dict) -> dict[tuple[str, int], dict]:
    selected = {}
    for row in registry["selected"]:
        key = row["variant"], int(row["seed"])
        if key in selected:
            raise ValueError(f"Duplicate selected checkpoint for {key}")
        selected[key] = row
    return selected


def evaluation_rows_by_checkpoint(rows: list[dict], *, phase5b: bool = False) -> dict:
    result = defaultdict(list)
    for row in rows:
        if row["status"] != "ok":
            continue
        method = row["method"] if phase5b else row["variant"]
        seed = int(row["train_seed"] if phase5b else row["seed"])
        point = int(row["point"])
        result[(method, seed, point)].append(row)
    return result


def graph_means(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("Cannot summarize an empty graph cohort")
    fallback_values = [float(r["fallback_count"]) for r in rows if r.get("fallback_count") is not None]
    return {
        "objective": mean(float(r["objective"]) for r in rows),
        "cut_ratio": mean(float(r["cut_ratio"]) for r in rows),
        "imbalance": mean(float(r["imbalance"]) for r in rows),
        "feasibility_rate": mean(float(as_bool(r["feasible"])) for r in rows),
        "normalized_violation": mean(float(r["normalized_violation"]) for r in rows),
        "empty_partitions": mean(float(r["empty_partitions"]) for r in rows),
        "total_overload": mean(float(r["total_overload"]) for r in rows),
        "fallback_count": mean(fallback_values) if fallback_values else None,
        "inference_seconds": mean(float(r["inference_seconds"]) for r in rows),
        "graphs": len(rows),
    }


def eligible_rows(rows: list[dict], *, method: str, seed: int | None = None,
                  point: int | None = None, family: str | None = None, nodes: int | None = None,
                  phase5b: bool = False) -> list[dict]:
    out = []
    for row in rows:
        key_method = row["method"] if phase5b else row["variant"]
        key_seed = int(row["train_seed"] if phase5b else row["seed"])
        if key_method != method or row["status"] != "ok":
            continue
        if seed is not None and key_seed != seed:
            continue
        if point is not None and int(row["point"]) != point:
            continue
        if family is not None and row["family"] != family:
            continue
        if nodes is not None and int(row.get("nodes", row.get("n"))) != nodes:
            continue
        out.append(row)
    return out


def descriptive_aggregate(row_groups: list[dict], method: str, scope: str, group: str) -> dict:
    seed_values = defaultdict(list)
    for row in row_groups:
        seed_values[int(row.get("seed", row.get("train_seed")))].append(row)
    seed_metrics = {seed: graph_means(rows) for seed, rows in seed_values.items()}
    if seed_metrics:
        summary = {}
        for metric in METRICS:
            values = [item[metric] for item in seed_metrics.values()]
            summary[f"{metric}_mean_across_seeds"] = mean(values)
            summary[f"{metric}_sample_sd_across_seeds"] = stdev(values) if len(values) > 1 else None
        n = len(seed_metrics)
        graph_count = mean(item["graphs"] for item in seed_metrics.values())
    else:
        summary = {}
        metrics = graph_means(row_groups)
        for metric in METRICS:
            summary[f"{metric}_mean_across_seeds"] = metrics[metric]
            summary[f"{metric}_sample_sd_across_seeds"] = None
        n, graph_count = 0, len(row_groups)
    return {"method": method, "scope": scope, "group": group, "training_seeds": n,
            "graphs_per_seed": graph_count, **summary}


def make_aggregate_rows(p5c_rows: list[dict], p5b_rows: list[dict], base_rows: list[dict],
                        p5c_selected: dict, p5b_selected: dict) -> list[dict]:
    rows = []
    p5c_variants = sorted({variant for variant, _seed in p5c_selected})
    methods = [(variant, p5c_rows, False, p5c_selected) for variant in p5c_variants]
    for method, val in (("graphsage_dqn", "Phase5B"), ("mlp_dqn", "Phase5B"),
                        ("imitation", "Phase5B")):
        method_selected = {(method, int(r["seed"])): r for r in p5b_selected
                           if r["method"] == method}
        methods.append((method, p5b_rows, True, method_selected))
    for method, source_rows, is_p5b, selection_map in methods:
        selected_rows = []
        for (name, seed), checkpoint in selection_map.items():
            if name != method:
                continue
            point = int(checkpoint.get("point", checkpoint.get("selected_point")))
            selected_rows.extend(eligible_rows(source_rows, method=method, seed=seed, point=point,
                                               phase5b=is_p5b))
        rows.append(descriptive_aggregate(selected_rows, method, "overall", "all"))
        for family in ("er", "ba", "sbm"):
            group = [row for row in selected_rows if row["family"] == family]
            rows.append(descriptive_aggregate(group, method, "family", family))
        for nodes in (20, 50, 100):
            group = [row for row in selected_rows if int(row.get("nodes", row.get("n"))) == nodes]
            rows.append(descriptive_aggregate(group, method, "size", str(nodes)))
    # Classical baselines have one fixed policy result rather than a training-seed distribution.
    for method in ("random_feasible", "greedy", "kernighan_lin", "metis"):
        group = [row for row in base_rows if row["method"] == method]
        good = [row for row in group if row["status"] == "ok"]
        for scope, values in [("overall", [("all", good)])] + [
                ("family", [(family, [r for r in good if r["family"] == family])])
                for family in ("er", "ba", "sbm")] + [
                ("size", [(str(nodes), [r for r in good if int(r["n"]) == nodes])])
                for nodes in (20, 50, 100)]:
            group_name, cohort = values[0]
            if cohort:
                metrics = graph_means([{"objective":r["objective"], "cut_ratio":r["cut_ratio"],
                    "imbalance":r["imbalance"], "feasible":r["feasible"],
                    "normalized_violation":r["normalized_violation"],
                    "empty_partitions":r["empty_partitions"], "total_overload":r["total_overload"],
                    "fallback_count":r["fallback_count"], "inference_seconds":r["inference_seconds"]}
                    for r in cohort])
            else:
                metrics = {}
            rows.append({"method": method, "scope": scope, "group": group_name, "training_seeds": 0,
                         "graphs_per_seed": len(cohort), **{f"{metric}_mean_across_seeds": metrics.get(metric)
                         for metric in METRICS}, **{f"{metric}_sample_sd_across_seeds": None for metric in METRICS},
                         "attempted": len(group), "successful": len(good),
                         "unavailable": sum(r["status"] == "unavailable" for r in group),
                         "errors": sum(r["status"] == "error" for r in group),
                         "infeasible_completed": sum(r["status"] == "ok" and not r["feasible"] for r in group)})
    return rows


def paired_comparisons(p5c_rows: list[dict], p5b_rows: list[dict], registry: dict,
                       p5b_selected: list[dict], seeds: list[int]) -> list[dict]:
    selected = selected_candidate_map(registry)
    p5b_points = {(r["method"], int(r["seed"])): int(
        r["point"] if r.get("point") is not None else r["selected_point"])
        for r in p5b_selected}
    comparisons = []
    for variant in sorted({name for name, _seed in selected}):
        comparisons.extend([(variant, "phase5b_graphsage_dqn", "graphsage_dqn"),
                            (variant, "phase5b_mlp_dqn", "mlp_dqn"),
                            (variant, "phase5b_imitation", "imitation")])
    comparisons.append(("graphsage_double_dqn", "graphsage_label_swap", "graphsage_label_swap"))
    out = []
    for left_method, right_label, right_method in comparisons:
        seed_differences = []
        for seed in seeds:
            left_point = int(selected[left_method, seed]["selected_point"])
            if (right_method, seed) in selected:
                right_point = int(selected[right_method, seed]["selected_point"])
                left_rows = eligible_rows(p5c_rows, method=left_method, seed=seed, point=left_point)
                right_rows = eligible_rows(p5c_rows, method=right_method, seed=seed, point=right_point)
            else:
                right_point = p5b_points[right_method, seed]
                left_rows = eligible_rows(p5c_rows, method=left_method, seed=seed, point=left_point)
                right_rows = eligible_rows(p5b_rows, method=right_method, seed=seed, point=right_point, phase5b=True)
            left_by_id = {row["graph_id"]: row for row in left_rows}
            right_by_id = {row["graph_id"]: row for row in right_rows}
            ids = sorted(set(left_by_id) & set(right_by_id))
            if len(ids) != 180:
                raise RuntimeError(f"Paired validation cohort incomplete for {left_method} vs {right_label}, seed {seed}")
            deltas = [float(left_by_id[i]["objective"]) - float(right_by_id[i]["objective"]) for i in ids]
            seed_mean = mean(deltas)
            seed_differences.append(seed_mean)
            sd = stdev(deltas)
            out.append({"comparison": f"{left_method} minus {right_label}", "seed": seed,
                        "paired_graphs": len(ids), "mean_objective_difference": seed_mean,
                        "sample_sd_across_graph_differences": sd,
                        "standardized_paired_effect_dz_across_graphs": seed_mean / sd if sd else None,
                        "variation_unit": "graph_instances_within_training_seed"})
        avg = mean(seed_differences)
        seed_sd = stdev(seed_differences)
        half = T_CRIT_DF4 * seed_sd / math.sqrt(len(seeds))
        out.append({"comparison": f"{left_method} minus {right_label}", "seed": "five-seed summary",
                    "paired_graphs": 180, "mean_objective_difference": avg,
                    "sample_sd_across_training_seed_differences": seed_sd,
                    "descriptive_95pct_t_interval_low": avg - half,
                    "descriptive_95pct_t_interval_high": avg + half,
                    "standardized_paired_effect_dz_across_seeds": avg / seed_sd if seed_sd else None,
                    "variation_unit": "training_seed",
                    "qualification": "Descriptive interval over five paired training-seed contrasts; not a claim of statistical significance."})
    return out


def fig_save(name: str, data: list[dict], draw) -> None:
    write_csv(FIGURES / f"{name}.csv", data)
    fig, ax = plt.subplots(figsize=(8.4, 5.0), constrained_layout=True)
    draw(fig, ax)
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(FIGURES / f"{name}.png", dpi=220)
    fig.savefig(FIGURES / f"{name}.pdf")
    plt.close(fig)


def plot_figures(protocol: dict, options: dict, registry: dict, validation: list[dict],
                 p5b_validation: list[dict], p5b_selected: list[dict], aggregates: list[dict],
                 per_seed: list[dict], diagnostics: dict) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    overall = [r for r in aggregates if r["scope"] == "overall"
               and r.get("objective_mean_across_seeds") is not None]
    labels = [row["method"] for row in overall]
    values = [number(row.get("objective_mean_across_seeds")) for row in overall]
    errors = [number(row.get("objective_sample_sd_across_seeds")) or 0.0 for row in overall]
    data = [{"method": method, "objective_mean": value, "sample_sd_across_training_seeds": error,
             "training_seeds": overall[i]["training_seeds"], "error_bar_unit": "sample SD across seed means"}
            for i, (method, value, error) in enumerate(zip(labels, values, errors, strict=True))]
    fig_save("overall_five_seed_comparison", data,
             lambda fig, ax: (ax.bar(labels, values, yerr=errors, capsize=4),
                              ax.set_ylabel("Mean common validation objective J (lower is better)"),
                              ax.set_title("Validation comparison; bars show mean, error bars show sample SD across training seeds (n=5 where available)"),
                              ax.tick_params(axis="x", rotation=25)))

    per = [r for r in per_seed if r["checkpoint_role"] == "selected"]
    seed_data = [{"variant": r["method"], "seed": r["seed"], "objective": r["objective"]} for r in per]
    fig_save("individual_seed_comparison", seed_data,
             lambda fig, ax: [ax.plot([r["seed"] for r in per if r["method"] == method],
                                      [r["objective"] for r in per if r["method"] == method], marker="o", label=method)
                              for method in sorted({r["method"] for r in per})] and
             (ax.set_xticks(options["training_seeds"]), ax.set_xlabel("Training seed"),
              ax.set_ylabel("Selected mean common validation objective J"), ax.legend(fontsize=8),
              ax.set_title("Selected checkpoint by seed; five independent training seeds")))

    points = sorted({int(r["point"]) for r in validation})
    curve_data = []
    for variant in options["variants"]:
        for point in points:
            seed_means = []
            for seed in options["training_seeds"]:
                group = eligible_rows(validation, method=variant, seed=seed, point=point)
                if len(group) == 180:
                    seed_means.append(mean(float(r["objective"]) for r in group))
            if seed_means:
                curve_data.append({"variant": variant, "point": point, "mean_objective": mean(seed_means),
                                   "sample_sd_across_seeds": stdev(seed_means) if len(seed_means) > 1 else None,
                                   "training_seeds": len(seed_means)})
    def draw_curve(fig, ax):
        for variant in options["variants"]:
            rows = [r for r in curve_data if r["variant"] == variant]
            ax.errorbar([r["point"] for r in rows], [r["mean_objective"] for r in rows],
                        yerr=[r["sample_sd_across_seeds"] or 0 for r in rows], marker="o", capsize=3, label=variant)
        ax.set_xlabel("Environment steps")
        ax.set_ylabel("Mean validation objective J")
        ax.set_title("Validation learning curves; error bars are SD across training seeds")
        ax.legend(fontsize=8)
    fig_save("validation_learning_curves", curve_data, draw_curve)

    checkpoint_roles = [r for r in per_seed if r["checkpoint_role"] in {"initial", "selected", "final"}]
    role_order = ["initial", "selected", "final"]
    role_data = [{"method": r["method"], "seed": r["seed"], "checkpoint_role": r["checkpoint_role"],
                  "objective": r["objective"]} for r in checkpoint_roles]
    def draw_roles(fig, ax):
        x = np.arange(len(role_order))
        for j, variant in enumerate(options["variants"]):
            means = [mean(float(r["objective"]) for r in role_data
                          if r["method"] == variant and r["checkpoint_role"] == role) for role in role_order]
            ax.plot(x, means, marker="o", label=variant)
        ax.set_xticks(x, role_order)
        ax.set_ylabel("Mean common validation objective J")
        ax.set_title("Initial, selected, and final checkpoints; same 180 validation graphs")
        ax.legend(fontsize=8)
    fig_save("initial_selected_final", role_data, draw_roles)

    selected_per = [r for r in per_seed if r["checkpoint_role"] == "selected"]
    for metric, title, ylabel in (("cut_ratio", "Cut ratio comparison", "Mean cut ratio"),
                                  ("imbalance", "Load imbalance comparison", "Mean imbalance"),
                                  ("feasibility_rate", "Feasibility comparison", "Feasible assignments (%)")):
        data = [{"method": r["method"], "seed": r["seed"], "value": r[metric]} for r in selected_per]
        def draw_metric(fig, ax, metric=metric, title=title, ylabel=ylabel):
            methods = sorted({r["method"] for r in data})
            vals = [mean(float(r["value"]) for r in data if r["method"] == method) for method in methods]
            sds = [stdev(float(r["value"]) for r in data if r["method"] == method)
                   if len([r for r in data if r["method"] == method]) > 1 else 0 for method in methods]
            if metric == "feasibility_rate":
                vals = [100 * x for x in vals]
                sds = [100 * x for x in sds]
            ax.bar(methods, vals, yerr=sds, capsize=3)
            ax.set_ylabel(ylabel + ("" if metric != "feasibility_rate" else ""))
            ax.set_title(title + "; error bars are sample SD across training seeds")
            ax.tick_params(axis="x", rotation=25)
        fig_save(title.lower().replace(" ", "_"), data, draw_metric)

    calibration = diagnostics["q_calibration_summary"]
    selected_points = {(r["variant"], int(r["seed"])): int(r["selected_point"]) for r in registry["selected"]}
    selected_cal = [r for r in calibration if int(r["point"]) == selected_points.get((r["variant"], int(r["seed"]))) ]
    cal_groups = defaultdict(list)
    for row in selected_cal:
        cal_groups[row["variant"]].append(row)
    cal_data = [{"variant": variant, "predicted_q_mean": mean(float(r["predicted_q_mean"]) for r in rows),
                 "realized_return_mean": mean(float(r["realized_policy_return_mean"]) for r in rows),
                 "mean_absolute_calibration_error": mean(float(r["mean_absolute_calibration_error"]) for r in rows)}
                for variant, rows in cal_groups.items()]
    def draw_cal(fig, ax):
        x = np.arange(len(cal_data))
        w = 0.36
        ax.bar(x - w/2, [r["predicted_q_mean"] for r in cal_data], w, label="Predicted Q")
        ax.bar(x + w/2, [r["realized_return_mean"] for r in cal_data], w, label="Realized policy return")
        ax.set_xticks(x, [r["variant"] for r in cal_data], rotation=20)
        ax.set_ylabel("Mean value")
        ax.set_title("Selected checkpoint Q calibration on fixed training states")
        ax.legend()
    fig_save("q_calibration", cal_data, draw_cal)

    positive_data = []
    for variant in options["variants"]:
        for point in points:
            group = [r for r in diagnostics["q_values"] if r["variant"] == variant and int(r["point"]) == point]
            values = [float(r["score_action_0"]) for r in group] + [float(r["score_action_1"]) for r in group]
            if values:
                positive_data.append({"variant": variant, "point": point,
                                      "positive_valid_q_fraction": mean(float(x > 0) for x in values),
                                      "mean_q": mean(values), "valid_q_count": len(values)})
    def draw_positive(fig, ax):
        for variant in options["variants"]:
            g = [r for r in positive_data if r["variant"] == variant]
            ax.plot([r["point"] for r in g], [r["positive_valid_q_fraction"] for r in g], marker="o", label=variant)
        ax.set_xlabel("Environment steps")
        ax.set_ylabel("Positive valid-action Q fraction")
        ax.set_ylim(0, 1)
        ax.set_title("Positive Q-value fraction on fixed training states")
        ax.legend(fontsize=8)
    fig_save("positive_q_fractions", positive_data, draw_positive)

    sym_rows = diagnostics["symmetry"]
    sym_data = []
    for variant in options["variants"]:
        for seed in options["training_seeds"]:
            point = selected_points[variant, seed]
            group = [r for r in sym_rows if r["variant"] == variant and int(r["seed"]) == seed
                     and int(r["point"]) == point and r["scope"] == "fixed_training_observation"]
            eligible = [r for r in group if str(r["equivariance_eligible"]).lower() == "true"]
            sym_data.append({"variant": variant, "seed": seed, "point": point,
                "eligible_genuine_decisions": len(eligible),
                "action_equivariance_rate": mean(float(str(r["equivariant"]).lower() == "true") for r in eligible)
                if eligible else None,
                "near_tie_rate_original": mean(float(str(r["near_tie_original"]).lower() == "true") for r in group),
                "swapped_q_error_mean": mean(float(r["swapped_q_max_abs_error"]) for r in group)})
    def draw_sym(fig, ax):
        x = np.arange(len(sym_data))
        y = [r["action_equivariance_rate"] for r in sym_data]
        ax.bar(x, y)
        ax.set_xticks(x, [f"{r['variant']}\ns{r['seed']}" for r in sym_data], rotation=20, fontsize=7)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Non-tie action equivariance rate")
        ax.set_title("Selected checkpoint partition-label equivariance; n shown in figure CSV")
    fig_save("partition_symmetry", sym_data, draw_sym)

    health_rows = diagnostics["health"]
    health_metrics = ("embedding_variance", "embedding_mean_l2_norm", "inactive_channels_fraction",
                      "embedding_effective_rank", "mean_pairwise_cosine_nonzero")
    health_data = []
    for variant in options["variants"]:
        for point in points:
            group = [r for r in health_rows if r["variant"] == variant and int(r["point"]) == point]
            for metric in health_metrics:
                values = [float(r[metric]) for r in group if r.get(metric) not in (None, "")]
                health_data.append({"variant": variant, "point": point, "metric": metric,
                                    "mean_across_seeds": mean(values) if values else None,
                                    "sample_sd_across_seeds": stdev(values) if len(values) > 1 else None,
                                    "training_seeds": len(values)})
    def draw_health(fig, ax):
        for variant in options["variants"]:
            group = [r for r in health_data if r["variant"] == variant and r["metric"] == "embedding_variance"]
            ax.plot([r["point"] for r in group], [r["mean_across_seeds"] for r in group], marker="o", label=variant)
        ax.set_xlabel("Environment steps")
        ax.set_ylabel("Mean embedding variance")
        ax.set_title("GraphSAGE representation health; variance is descriptive only")
        ax.legend(fontsize=8)
    fig_save("representation_health", health_data, draw_health)

    runtime_data = []
    for variant in options["variants"]:
        for seed in options["training_seeds"]:
            run = next(r for r in registry["candidates"] if r["variant"] == variant and r["seed"] == seed and r["point"] == 30000)
            summary_path = ROOT / run["run_directory"] / "summary.json"
            summary = json.loads(summary_path.read_bytes())
            runtime_data.append({"variant": variant, "seed": seed,
                "training_seconds": summary["training_seconds"],
                "environment_steps_per_second": summary["env_steps_per_second"],
                "learner_updates_per_second": summary["learner_updates_per_second"],
                "peak_process_rss_bytes": summary["peak_sampled_rss_bytes"],
                "parameters": summary["parameters"]})
    def draw_runtime(fig, ax):
        methods = list(options["variants"])
        means = [mean(r["training_seconds"] for r in runtime_data if r["variant"] == method) for method in methods]
        sds = [stdev(r["training_seconds"] for r in runtime_data if r["variant"] == method) for method in methods]
        ax.bar(methods, means, yerr=sds, capsize=3)
        ax.set_ylabel("Training wall time (seconds)")
        ax.set_title("Training runtime; error bars are sample SD across five seeds")
        ax.tick_params(axis="x", rotation=20)
    fig_save("runtime_memory", runtime_data, draw_runtime)

    for scope in ("family", "size"):
        data = [row for row in aggregates if row["scope"] == scope]
        def draw_breakdown(fig, ax, scope=scope, data=data):
            groups = sorted({r["group"] for r in data}, key=lambda x: (int(x) if x.isdigit() else x))
            width = 0.8 / max(1, len(options["variants"]))
            x = np.arange(len(groups))
            for idx, variant in enumerate(options["variants"]):
                vals = [next(r["objective_mean_across_seeds"] for r in data
                             if r["method"] == variant and r["group"] == group) for group in groups]
                ax.bar(x + idx * width, vals, width, label=variant)
            ax.set_xticks(x + width/2, groups)
            ax.set_xlabel("Graph family" if scope == "family" else "Graph size (nodes)")
            ax.set_ylabel("Mean selected-checkpoint objective J")
            ax.set_title(f"Selected validation objective by graph {scope}; seed means averaged")
            ax.legend(fontsize=8)
        fig_save(f"comparison_by_{scope}", data, draw_breakdown)


def main() -> None:
    options = read_phase5c_config(ROOT)
    protocol = verify_phase5c_protocol(RESULTS / "protocol.json", ROOT,
                                      allow_posttraining_evaluation_patch=True)
    registry = json.loads((RESULTS / "checkpoint-registry.json").read_bytes())
    validation = read_csv(RESULTS / "validation-results.csv")
    p5b_validation = read_csv(P5B / "validation-results.csv")
    p5b_registry = json.loads((P5B / "checkpoint-registry.json").read_bytes())
    p5b_selected = p5b_registry["selected"]
    baseline_rows = [json.loads(line) for line in (P5B / "classical-baselines.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()]
    if p5b_registry["provenance"]["validation_graph_count"] != 180:
        raise RuntimeError("Frozen Phase 5B baseline cohort is not the approved 180 validation graphs")
    selected = selected_candidate_map(registry)
    p5c_key_rows = evaluation_rows_by_checkpoint(validation)
    p5b_key_rows = evaluation_rows_by_checkpoint(p5b_validation, phase5b=True)
    per_seed = []
    for (variant, seed), checkpoint in selected.items():
        selected_point = int(checkpoint["selected_point"])
        initial = min(int(row["point"]) for row in registry["candidates"]
                      if row["variant"] == variant and row["seed"] == seed)
        final = max(int(row["point"]) for row in registry["candidates"]
                    if row["variant"] == variant and row["seed"] == seed)
        for role, point in (("initial", initial), ("selected", selected_point), ("final", final)):
            group = p5c_key_rows[variant, seed, point]
            if len(group) != 180:
                raise RuntimeError(f"{variant} seed {seed} point {point} does not contain 180 results")
            per_seed.append({"method": variant, "seed": seed, "checkpoint_role": role, "point": point,
                             "checkpoint_sha256": next(row["checkpoint_sha256"] for row in registry["candidates"]
                                 if row["variant"] == variant and row["seed"] == seed and row["point"] == point),
                             **graph_means(group)})
    for item in p5b_selected:
        method, seed = item["method"], int(item["seed"])
        point = int(item.get("point", item["selected_point"]))
        group = p5b_key_rows[method, seed, point]
        if len(group) != 180:
            raise RuntimeError(f"Frozen Phase 5B {method} seed {seed} is not on the same 180-graph cohort")
        per_seed.append({"method": method, "seed": seed, "checkpoint_role": "selected",
                         "point": point, "checkpoint_sha256": item["checkpoint_sha256"], **graph_means(group)})
    p5c_selected_rows = [{"method": key[0], "seed": key[1], "point": value["selected_point"]}
                         for key, value in selected.items()]
    aggregates = make_aggregate_rows(validation, p5b_validation, baseline_rows,
                                     selected, p5b_selected)
    paired = paired_comparisons(validation, p5b_validation, registry, p5b_selected,
                                options["training_seeds"])
    write_csv(RESULTS / "aggregate-results.csv", aggregates)
    write_csv(RESULTS / "per-seed-results.csv", per_seed)
    write_csv(RESULTS / "paired-comparisons.csv", paired)
    diag = {"health": read_csv(RESULTS / "diagnostics/representation_health.csv"),
            "q_values": read_csv(RESULTS / "diagnostics/fixed_q_values.csv"),
            "contribution": read_csv(RESULTS / "diagnostics/encoder_contribution.csv"),
            "symmetry": read_csv(RESULTS / "diagnostics/partition_symmetry.csv"),
            "q_calibration_summary": read_csv(RESULTS / "diagnostics/q_calibration_summary.csv")}
    plot_figures(protocol, options, registry, validation, p5b_validation, p5b_selected,
                 aggregates, per_seed, diag)
    overall = {row["method"]: row for row in aggregates if row["scope"] == "overall"}
    variants = {}
    for variant in options["variants"]:
        selected_rows = [r for r in per_seed if r["method"] == variant and r["checkpoint_role"] == "selected"]
        initial_rows = [r for r in per_seed if r["method"] == variant and r["checkpoint_role"] == "initial"]
        variants[variant] = {"selected_objective_mean_across_seeds": mean(r["objective"] for r in selected_rows),
                             "selected_objective_sample_sd_across_seeds": stdev(r["objective"] for r in selected_rows),
                             "selected_feasibility_mean_across_seeds": mean(r["feasibility_rate"] for r in selected_rows),
                             "initial_objective_mean_across_seeds": mean(r["objective"] for r in initial_rows),
                             "improvement_vs_initial": mean(r["objective"] for r in initial_rows)
                             - mean(r["objective"] for r in selected_rows),
                             "per_seed_selected": selected_rows}
    baseline_status = {}
    for method in ("random_feasible", "greedy", "kernighan_lin", "metis"):
        rows = [r for r in baseline_rows if r["method"] == method]
        baseline_status[method] = {"attempted": len(rows),
            "successful": sum(r["status"] == "ok" for r in rows),
            "unavailable": sum(r["status"] == "unavailable" for r in rows),
            "errors": sum(r["status"] == "error" for r in rows),
            "infeasible_completed": sum(r["status"] == "ok" and not r["feasible"] for r in rows)}
    summary = {"schema_version": 1, "phase": "phase5c", "protocol_sha256": protocol["protocol_sha256"],
        "primary_outcome": "selected-checkpoint common validation objective; seed-level cohort means are the independent comparison units",
        "validation_graphs": 180, "training_runs": len(options["variants"]) * len(options["training_seeds"]),
        "reserved_learned_evaluation_splits_used": [], "variants": variants,
        "reference_overall_aggregates": overall,
        "classical_baseline_attempts": baseline_status,
        "paired_comparisons": paired,
        "phase5b_reporting_discrepancies": json.loads((RESULTS / "preflight-audit.json").read_bytes())["registry_counter_semantics"],
        "diagnostic_summary": json.loads((RESULTS / "diagnostics/diagnostic-summary.json").read_bytes()),
        "figures_directory": "results/phase5c/figures",
        "interpretation_qualification": "Five training seeds provide limited descriptive evidence; intervals are not claims of statistical significance. Graph rows are paired observations, not independent training runs."}
    write_json(RESULTS / "phase5c-summary.json", summary)
    handoff = ROOT / "PHASE5C_HANDOFF.md"
    with handoff.open("a", encoding="utf-8") as stream:
        stream.write("\n\n## Analysis completed\n\nAggregates, per-seed paired comparisons, and measured validation/diagnostic figures were saved under `results/phase5c/`.\n")
    print(json.dumps({"summary": str((RESULTS / "phase5c-summary.json").relative_to(ROOT)),
                      "aggregate_rows": len(aggregates), "per_seed_rows": len(per_seed),
                      "paired_rows": len(paired), "figure_files": len(list(FIGURES.iterdir()))}, indent=2))


if __name__ == "__main__":
    main()
