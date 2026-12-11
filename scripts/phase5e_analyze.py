"""Independent aggregation, scientific comparisons, and measured Phase 5E figures."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx

from _dataset_cli import ROOT
from graph_partitioning.data.preprocess import read_manifest
from graph_partitioning.data.serialization import read_graph, topology_hash
from graph_partitioning.evaluation.phase5e import (COMPLETED_STATUSES, seed_level_statistics,
                                                   validate_evaluation_group, verify_protocol)
from graph_partitioning.evaluation.metrics import PartitionGraph, evaluate_partition
from graph_partitioning.evaluation.objective import ObjectiveWeights
from graph_partitioning.evaluation.phase5e_reporting import (
    classical_graph_summary, expand_selection_rows, nondominated_feasible_points,
    paired_graph_differences, seed_aggregate, seed_level_summary,
)


RESULTS = ROOT / "results/phase5e"
FIGURES = RESULTS / "figures"
PRIMARY_KEYS = ("graphsage_dqn", "mlp_dqn", "imitation", "no_overload_mask",
                "no_balance_reward", "sensitivity_02_primary", "sensitivity_05", "sensitivity_08_primary")
LABELS = {
    "graphsage_dqn": "GraphSAGE-DQN (primary)", "mlp_dqn": "MLP-DQN / no GraphSAGE",
    "no_graphsage": "No GraphSAGE alias (MLP-DQN)", "imitation": "GraphSAGE imitation",
    "no_overload_mask": "No overload mask", "no_balance_reward": "No balance reward",
    "sensitivity_02_primary": "Sensitivity 0.2/0.8 (common-J selection)",
    "sensitivity_02_preference_specific": "Sensitivity 0.2/0.8 (preference selection)",
    "sensitivity_05": "Sensitivity 0.5/0.5 (GraphSAGE reference)",
    "sensitivity_08_primary": "Sensitivity 0.8/0.2 (common-J selection)",
    "sensitivity_08_preference_specific": "Sensitivity 0.8/0.2 (preference selection)",
    "graphsage_double_dqn": "Double DQN (exploratory)",
    "graphsage_label_swap": "Label-swap augmentation (exploratory)",
    "random_feasible": "Random Feasible", "greedy": "Greedy (α=0.05)",
    "kernighan_lin": "Kernighan–Lin", "metis": "METIS (unavailable)", "exact": "Exact solver",
}


def _read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def _read_groups(cohort: str, *, include_exact_solver: bool = False) -> list[dict]:
    output = []
    directory = RESULTS / "evaluation-groups" / cohort
    if not directory.exists():
        return output
    for path in sorted(directory.glob("*.json")):
        if cohort == "exact" and path.name == "exact-exact.json" and not include_exact_solver:
            continue
        sidecar = path.with_suffix(path.suffix + ".sha256")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if not sidecar.is_file() or sidecar.read_text(encoding="ascii").strip() != digest:
            raise ValueError(f"Evaluation group hash is missing or incorrect: {path}")
        payload = _read(path)
        output.extend(payload.get("rows", []))
    return output


def _csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_bytes(b"")
        return
    tmp = path.with_name(path.name + ".tmp")
    fields = sorted(set().union(*(row.keys() for row in rows)))
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, sort_keys=True, ensure_ascii=False)
                             if isinstance(value, (dict, list, tuple)) else value
                             for key, value in row.items()})
    tmp.replace(path)


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                   encoding="utf-8", newline="\n")
    tmp.replace(path)


def _selection_rows(registry: dict) -> list[dict]:
    return registry["selections"]


def _expand_cohort(cohort: str, registry: dict) -> list[dict]:
    return expand_selection_rows(_read_groups(cohort), _selection_rows(registry))


def _expected_ids(protocol: dict, cohort: str) -> list[str]:
    return protocol["dataset"]["cohorts"][cohort]["graph_ids"]


def _write_rows_csv(name: str, rows: list[dict]) -> None:
    _csv(RESULTS / name, rows)


def _learned_seed_rows(rows: list[dict], protocol: dict, cohort: str,
                       *, strata: tuple[str, ...] = ()) -> list[dict]:
    output = []
    group_fields = ("method_key", "training_seed", *strata)
    # Build a separate expected cohort for family/size strata.
    for key, group in _group(rows, group_fields).items():
        if strata:
            family = group[0].get("family") if "family" in strata else None
            nodes = group[0].get("nodes") if "nodes" in strata else None
            expected = [row["graph_id"] for row in protocol["dataset"]["cohorts"][cohort]["records"]
                        if (family is None or row["family"] == family)
                        and (nodes is None or int(row["nodes"]) == int(nodes))]
        else:
            expected = _expected_ids(protocol, cohort)
        output.extend(seed_level_summary(group, group_fields=group_fields, expected_graph_ids=expected))
    return output


def _group(rows: list[dict], fields: tuple[str, ...]) -> dict[tuple, list[dict]]:
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row.get(field) for field in fields)].append(row)
    return grouped


def _classical_rows(rows: list[dict]) -> list[dict]:
    return [row for row in rows if row.get("candidate_id") is None]


def _learned_rows(rows: list[dict]) -> list[dict]:
    return [row for row in rows if row.get("candidate_id") is not None]


def _classical_seed_rows(rows: list[dict], protocol: dict, cohort: str) -> list[dict]:
    return seed_level_summary(rows, group_fields=("method_key", "evaluation_seed"),
                              expected_graph_ids=_expected_ids(protocol, cohort))


def _overall_aggregates(test_rows: list[dict], exact_rows: list[dict],
                        size_rows: list[dict], protocol: dict) -> tuple[list[dict], list[dict]]:
    per_seed = []
    aggregates = []
    for cohort, all_rows in (("test", test_rows), ("exact", exact_rows),
                             ("size_generalization", size_rows)):
        learned = _learned_rows(all_rows)
        classical = _classical_rows(all_rows)
        learned_seed = _learned_seed_rows(learned, protocol, cohort)
        for row in learned_seed:
            row["cohort"] = cohort
            row["run_seed_type"] = "training_seed"
        per_seed.extend(learned_seed)
        learned_summary = seed_aggregate(learned_seed, group_fields=("method_key", "cohort"),
                                         metric_fields=("common_objective", "training_objective",
                                                        "raw_cut_ratio", "raw_imbalance",
                                                        "normalized_violation", "total_overload",
                                                        "inference_seconds")) if learned_seed else []
        for row in learned_summary:
            row["method_label"] = LABELS.get(row["method_key"], row["method_key"])
            row["uncertainty_source"] = "sample SD across five training-seed graph means"
            aggregates.append(row)
        classical_summary = classical_graph_summary(
            classical, group_fields=("method_key",), expected_graph_ids=_expected_ids(protocol, cohort)) if classical else []
        for row in classical_summary:
            row["cohort"] = cohort
            row["method_label"] = LABELS.get(row["method_key"], row["method_key"])
            row["uncertainty_source"] = "sample SD across graph-level means; classical replicates averaged within graph"
            aggregates.append(row)
        per_seed.extend({**row, "cohort": cohort, "run_seed_type": "evaluation_seed"}
                        for row in _classical_seed_rows(classical, protocol, cohort))
    return per_seed, aggregates


def _strata_tables(test_rows: list[dict], size_rows: list[dict], protocol: dict) -> tuple[list[dict], list[dict], list[dict]]:
    family_output, size_output, family_size_output = [], [], []
    for cohort, rows in (("test", test_rows), ("size_generalization", size_rows)):
        learned = _learned_rows(rows)
        classical = _classical_rows(rows)
        family_seed = _learned_seed_rows(learned, protocol, cohort, strata=("family",))
        family_output.extend(seed_aggregate(family_seed,
                                             group_fields=("method_key", "family"),
                                             metric_fields=("common_objective", "raw_cut_ratio",
                                                            "raw_imbalance", "normalized_violation",
                                                            "total_overload")))
        size_seed = _learned_seed_rows(learned, protocol, cohort, strata=("nodes",))
        size_output.extend(seed_aggregate(size_seed,
                                          group_fields=("method_key", "nodes"),
                                          metric_fields=("common_objective", "raw_cut_ratio",
                                                         "raw_imbalance", "normalized_violation",
                                                         "total_overload")))
        for row in family_output:
            if row.get("method_label") is None:
                row["cohort"] = cohort
                row["method_label"] = LABELS.get(row["method_key"], row["method_key"])
        for row in size_output:
            if row.get("method_label") is None:
                row["cohort"] = cohort
                row["method_label"] = LABELS.get(row["method_key"], row["method_key"])
        # Classical strata use their own graph IDs as denominators, preserving repeat hierarchy.
        for fields, destination in (("family", family_output), ("nodes", size_output),
                                    (("family", "nodes"), family_size_output)):
            normalized_fields = (fields,) if isinstance(fields, str) else fields
            group_fields = ("method_key", *normalized_fields)
            for key, group in _group(classical, group_fields).items():
                stratum = dict(zip(group_fields, key, strict=True))
                expected = [row["graph_id"] for row in protocol["dataset"]["cohorts"][cohort]["records"]
                            if all((stratum[field] == row[field] if field == "family"
                                    else int(stratum[field]) == int(row[field])) for field in normalized_fields)]
                destination.extend(classical_graph_summary(group, group_fields=group_fields,
                                                            expected_graph_ids=expected))
            for row in destination:
                if row.get("cohort") is None:
                    row["cohort"] = cohort
                    row["method_label"] = LABELS.get(row["method_key"], row["method_key"])
        family_size_seed = _learned_seed_rows(learned, protocol, cohort, strata=("family", "nodes"))
        family_size_output.extend(seed_aggregate(
            family_size_seed, group_fields=("method_key", "family", "nodes"),
            metric_fields=("common_objective", "raw_cut_ratio", "raw_imbalance",
                           "normalized_violation", "total_overload")))
        for row in family_size_output:
            if row.get("method_label") is None:
                row["cohort"] = cohort
                row["method_label"] = LABELS.get(row["method_key"], row["method_key"])
    return family_output, size_output, family_size_output


def _average_classical_by_graph(rows: list[dict]) -> list[dict]:
    grouped = _group(rows, ("graph_id",))
    output = []
    for (graph_id,), group in grouped.items():
        completed = [row for row in group if row.get("status") in COMPLETED_STATUSES]
        if not completed:
            continue
        output.append({"graph_id": graph_id, "status": "completed_feasible"
                       if all(row.get("status") == "completed_feasible" for row in completed)
                       else "completed_infeasible",
                       "common_objective": statistics.mean(float(r["common_objective"]) for r in completed),
                       "raw_cut_ratio": statistics.mean(float(r["raw_cut_ratio"]) for r in completed),
                       "raw_imbalance": statistics.mean(float(r["raw_imbalance"]) for r in completed),
                       "normalized_violation": statistics.mean(float(r["normalized_violation"]) for r in completed),
                       "repeat_count": len(group), "completed_repeats": len(completed)})
    return output


def _performance_metrics(test_rows: list[dict], per_seed: list[dict], aggregates: list[dict]) -> list[dict]:
    random_reference = _average_classical_by_graph([r for r in test_rows if r.get("method_key") == "random_feasible"])
    greedy_reference = _average_classical_by_graph([r for r in test_rows if r.get("method_key") == "greedy"])
    kl_reference = _average_classical_by_graph([r for r in test_rows if r.get("method_key") == "kernighan_lin"])
    references = {"Random Feasible": random_reference, "Greedy": greedy_reference, "Kernighan–Lin": kl_reference}
    output = []
    for summary in (row for row in aggregates if row.get("cohort") == "test"):
        key = summary["method_key"]
        if key in {"random_feasible", "greedy", "kernighan_lin", "metis", "exact"}:
            current = _average_classical_by_graph([r for r in test_rows if r.get("method_key") == key])
            paired_metrics = {}
            for slug, label, ref in (("random", "Random Feasible", random_reference),
                                     ("greedy", "Greedy", greedy_reference),
                                     ("kernighan_lin", "Kernighan–Lin", kl_reference)):
                paired = paired_graph_differences(current, ref, metric="common_objective") if current and ref else {
                    "mean_left_minus_right": None, "sample_sd_graph_differences": None, "paired_graphs": 0}
                paired_metrics[f"mean_paired_objective_difference_vs_{slug}"] = paired["mean_left_minus_right"]
                paired_metrics[f"sample_sd_paired_objective_difference_vs_{slug}"] = paired["sample_sd_graph_differences"]
                paired_metrics[f"paired_graphs_vs_{slug}"] = paired["paired_graphs"]
            random_by_id = {row["graph_id"]: row for row in random_reference}
            current_by_id = {row["graph_id"]: row for row in current if row.get("status") in COMPLETED_STATUSES}
            percentages = []
            zero_denominators = 0
            for graph_id in sorted(set(random_by_id) & set(current_by_id)):
                baseline = float(random_by_id[graph_id]["common_objective"])
                if baseline == 0:
                    zero_denominators += 1
                else:
                    percentages.append(100 * (baseline - float(current_by_id[graph_id]["common_objective"])) / baseline)
            status_rows = [r for r in test_rows if r.get("method_key") == key]
            statuses = {name: sum(r.get("status") == name for r in status_rows)
                        for name in ("completed_feasible", "completed_infeasible", "timeout",
                                     "execution_error", "backend_unavailable", "solver_infeasible")}
            output.append({"method_key": key, "method_label": summary["method_label"],
                           "cohort": "test", "aggregation_level": summary.get("aggregation_level"),
                           "expected_evaluations": 225 * max(1, len({r.get("evaluation_seed") for r in status_rows})),
                           "attempted_evaluations": len(status_rows), "missing_evaluations": max(0, 225 * max(1, len({r.get("evaluation_seed") for r in status_rows})) - len(status_rows)),
                           **statuses,
                           "feasibility_rate": summary.get("feasibility_rate_mean_across_graphs"),
                           "mean_common_objective": summary.get("mean_common_objective_across_graphs"),
                           "mean_cut_ratio": summary.get("mean_raw_cut_ratio_across_graphs"),
                           "mean_imbalance": summary.get("mean_raw_imbalance_across_graphs"),
                           "mean_normalized_violation": summary.get("mean_normalized_violation_across_graphs"),
                           "mean_inference_seconds": summary.get("mean_inference_seconds_across_graphs"),
                           "improvement_over_random_percent": statistics.mean(percentages) if percentages else None,
                           "percentage_comparison_graphs_random": len(percentages),
                           "random_zero_objective_denominators": zero_denominators,
                           "uncertainty_source": summary.get("variation_source", "graph instances"),
                           **paired_metrics})
            continue
        per_method_seed = [row for row in per_seed if row.get("cohort") == "test"
                           and row.get("method_key") == key and row.get("training_seed") is not None]
        diff_random, diff_greedy, diff_kl, improvement = [], [], [], []
        improvement_counts, zero_random_counts = [], []
        pair_counts = {"random": [], "greedy": [], "kl": []}
        for seed_row in per_method_seed:
            seed = seed_row["training_seed"]
            current = [r for r in test_rows if r.get("method_key") == key and r.get("training_seed") == seed]
            for ref, diffs, counts in ((random_reference, diff_random, pair_counts["random"]),
                                       (greedy_reference, diff_greedy, pair_counts["greedy"]),
                                       (kl_reference, diff_kl, pair_counts["kl"])):
                paired = paired_graph_differences(current, ref, metric="common_objective")
                if paired["mean_left_minus_right"] is not None:
                    diffs.append(paired["mean_left_minus_right"])
                    counts.append(paired["paired_graphs"])
            ref_by_id = {r["graph_id"]: r for r in random_reference}
            method_by_id = {r["graph_id"]: r for r in current if r.get("status") in COMPLETED_STATUSES}
            ratios = []
            for graph_id in sorted(set(ref_by_id) & set(method_by_id)):
                denom = float(ref_by_id[graph_id]["common_objective"])
                if denom != 0:
                    ratios.append(100 * (denom - float(method_by_id[graph_id]["common_objective"])) / denom)
            if ratios:
                improvement.append(statistics.mean(ratios))
                improvement_counts.append(len(ratios))
            zero_random_counts.append(sum(float(ref_by_id[graph_id]["common_objective"]) == 0
                                          for graph_id in set(ref_by_id) & set(method_by_id)))
        output.append({"method_key": key, "method_label": summary["method_label"], "cohort": "test",
                       "aggregation_level": "mean per training seed; paired by graph",
                       "feasibility_rate": summary.get("feasibility_rate_mean_across_seeds"),
                       "mean_common_objective": summary.get("common_objective_mean_across_seeds"),
                       "sd_common_objective_across_seeds": summary.get("common_objective_sample_sd_across_seeds"),
                       "mean_cut_ratio": summary.get("raw_cut_ratio_mean_across_seeds"),
                       "mean_imbalance": summary.get("raw_imbalance_mean_across_seeds"),
                       "mean_normalized_violation": summary.get("normalized_violation_mean_across_seeds"),
                       "mean_inference_seconds": summary.get("inference_seconds_mean_across_seeds"),
                       "improvement_over_random_percent": statistics.mean(improvement) if improvement else None,
                       "improvement_over_random_sd_across_seeds": statistics.stdev(improvement) if len(improvement) > 1 else None,
                       "percentage_comparison_graphs_random_per_seed_min": min(improvement_counts) if improvement_counts else 0,
                       "random_zero_objective_denominators_across_seeds": sum(zero_random_counts),
                       "mean_paired_objective_difference_vs_random": statistics.mean(diff_random) if diff_random else None,
                       "sample_sd_paired_objective_difference_vs_random": statistics.stdev(diff_random) if len(diff_random) > 1 else None,
                       "mean_paired_objective_difference_vs_greedy": statistics.mean(diff_greedy) if diff_greedy else None,
                       "sample_sd_paired_objective_difference_vs_greedy": statistics.stdev(diff_greedy) if len(diff_greedy) > 1 else None,
                       "mean_paired_objective_difference_vs_kernighan_lin": statistics.mean(diff_kl) if diff_kl else None,
                       "sample_sd_paired_objective_difference_vs_kernighan_lin": statistics.stdev(diff_kl) if len(diff_kl) > 1 else None,
                       "paired_graphs_vs_random": min(pair_counts["random"]) if pair_counts["random"] else 0,
                       "paired_graphs_vs_greedy": min(pair_counts["greedy"]) if pair_counts["greedy"] else 0,
                       "paired_graphs_vs_kernighan_lin": min(pair_counts["kl"]) if pair_counts["kl"] else 0,
                       "expected_evaluations": 225 * len(per_method_seed),
                       "attempted_evaluations": sum(row.get("attempted", 0) for row in per_method_seed),
                       "completed_feasible": sum(row.get("completed_feasible", 0) for row in per_method_seed),
                       "completed_infeasible": sum(row.get("completed_infeasible", 0) for row in per_method_seed),
                       "timeouts": sum(row.get("timeouts", 0) for row in per_method_seed),
                       "execution_errors": sum(row.get("execution_errors", 0) for row in per_method_seed),
                       "backend_unavailable": sum(row.get("backend_unavailable", 0) for row in per_method_seed),
                       "missing_evaluations": sum(row.get("missing", 0) for row in per_method_seed),
                       "uncertainty_source": "sample SD across five training-seed means; paired graph differences descriptive",
                       "significance_claim": False})
    return output


def _enrich_performance(performance: list[dict], test_rows: list[dict], exact_rows: list[dict]) -> list[dict]:
    for summary in performance:
        key = summary["method_key"]
        relevant = [row for row in test_rows if row.get("method_key") == key]
        runtimes = [float(row["inference_seconds"]) for row in relevant
                    if row.get("status") in COMPLETED_STATUSES and row.get("inference_seconds") is not None]
        wall_runtimes = [float(row["method_wall_seconds_including_worker_and_independent_metric_check"])
                         for row in relevant if row.get("status") in COMPLETED_STATUSES
                         and row.get("method_wall_seconds_including_worker_and_independent_metric_check") is not None]
        summary["median_inference_seconds"] = statistics.median(runtimes) if runtimes else None
        summary["mean_end_to_end_method_wall_seconds"] = statistics.mean(wall_runtimes) if wall_runtimes else None
        summary["median_end_to_end_method_wall_seconds"] = statistics.median(wall_runtimes) if wall_runtimes else None
        summary["feasibility_rate_percent"] = (100 * float(summary["feasibility_rate"])
                                                if summary.get("feasibility_rate") is not None else None)
        summary["mean_cut_ratio_percent"] = (100 * float(summary["mean_cut_ratio"])
                                              if summary.get("mean_cut_ratio") is not None else None)
        summary["mean_imbalance_percent"] = (100 * float(summary["mean_imbalance"])
                                              if summary.get("mean_imbalance") is not None else None)
        exact_group = [row for row in exact_rows if row.get("method_key") == key]
        rates = [float(row["optimal_solution_rate_all_expected"]) for row in exact_group
                 if row.get("optimal_solution_rate_all_expected") is not None]
        abs_gaps = [float(row["mean_absolute_gap"]) for row in exact_group if row.get("mean_absolute_gap") is not None]
        rel_gaps = [float(row["mean_relative_gap_percent"]) for row in exact_group
                    if row.get("mean_relative_gap_percent") is not None]
        summary["optimal_solution_rate_mean"] = statistics.mean(rates) if rates else None
        summary["optimal_solution_rate_percent"] = 100 * statistics.mean(rates) if rates else None
        summary["optimality_rate_denominator"] = sum(int(row.get("expected_method_evaluations", 90)) for row in exact_group)
        summary["mean_absolute_optimality_gap"] = statistics.mean(abs_gaps) if abs_gaps else None
        summary["median_absolute_optimality_gap"] = statistics.median(abs_gaps) if abs_gaps else None
        summary["mean_relative_optimality_gap_percent"] = statistics.mean(rel_gaps) if rel_gaps else None
        summary["median_relative_optimality_gap_percent"] = statistics.median(rel_gaps) if rel_gaps else None
        summary["optimality_uncertainty_scope"] = "across training seeds for learned methods; across baseline evaluation seeds otherwise"
    # Compare matched GraphSAGE-DQN and MLP-DQN results per seed and graph.
    sage, mlp = [], []
    seeds = sorted({row.get("training_seed") for row in test_rows
                    if row.get("method_key") in {"graphsage_dqn", "mlp_dqn"} and row.get("training_seed") is not None})
    for seed in seeds:
        left = [row for row in test_rows if row.get("method_key") == "graphsage_dqn" and row.get("training_seed") == seed]
        right = [row for row in test_rows if row.get("method_key") == "mlp_dqn" and row.get("training_seed") == seed]
        left_by = {row["graph_id"]: row for row in left if row.get("status") in COMPLETED_STATUSES}
        right_by = {row["graph_id"]: row for row in right if row.get("status") in COMPLETED_STATUSES}
        differences = [float(left_by[graph_id]["common_objective"]) - float(right_by[graph_id]["common_objective"])
                       for graph_id in sorted(set(left_by) & set(right_by))]
        if differences:
            sage.append(statistics.mean(differences))
            mlp.append(len(differences))
    for row in performance:
        if row["method_key"] == "graphsage_dqn":
            row["mean_paired_objective_difference_vs_mlp_dqn"] = statistics.mean(sage) if sage else None
            row["paired_graphs_vs_mlp_dqn_per_seed"] = min(mlp) if mlp else 0
    return performance


def _imitation_accuracy() -> list[dict[str, Any]]:
    path = ROOT / "results/phase5b/diagnostics/imitation_teacher_forced.csv"
    if not path.exists():
        return []
    rows = _read_csv(path)
    selected = [row for row in rows if row.get("method") == "imitation" and row.get("split") == "validation"]
    return [{"training_seed": int(row["seed"]), "decision_type": row["decision_type"],
             "teacher_forced_accuracy": float(row["accuracy"]), "decision_count": int(row["count"]),
             "checkpoint_sha256": row["checkpoint_sha256"], "teacher_coefficient": float(row["teacher_coefficient"]),
             "scope": "Phase 5B validation; separate from Phase 5E autonomous held-out partition quality"}
            for row in selected]


def _exact_summary(rows: list[dict], *, by: tuple[str, ...] = ()) -> list[dict]:
    output = []
    group_fields = ("method_key", "training_seed", "evaluation_seed", *by)
    for key, group in _group(rows, group_fields).items():
        completed = [row for row in group if row.get("status") in COMPLETED_STATUSES]
        feasible = [row for row in completed if row.get("status") == "completed_feasible"]
        verified = [row for row in feasible if row.get("exact_status") == "optimal" and row.get("absolute_gap") is not None]
        absolute = [float(row["absolute_gap"]) for row in verified]
        relative = [float(row["relative_gap_percent"]) for row in verified if row.get("relative_gap_percent") is not None]
        matches = sum(bool(row.get("exact_optimum_match")) for row in verified)
        expected = 90 if not by else 10 if "family" in by and "nodes" in by else 30
        out = dict(zip(group_fields, key, strict=True))
        out.update({"method_label": LABELS.get(out["method_key"], out["method_key"]),
                    "expected_method_evaluations": expected, "attempted": len(group),
                    "completed_feasible": len(feasible),
                    "completed_infeasible": sum(row.get("status") == "completed_infeasible" for row in group),
                    "exact_solver_optimal_count": sum(row.get("exact_status") == "optimal" for row in group),
                    "exact_solver_completion_rate": sum(row.get("exact_status") == "optimal" for row in group) / expected,
                    "optimal_feasible_matches": matches,
                    "optimal_solution_rate_all_expected": matches / expected if completed else None,
                    "optimal_solution_rate_conditional": matches / len(verified) if verified else None,
                    "conditional_denominator": len(verified),
                    "mean_absolute_gap": statistics.mean(absolute) if absolute else None,
                    "median_absolute_gap": statistics.median(absolute) if absolute else None,
                    "mean_relative_gap_percent": statistics.mean(relative) if relative else None,
                    "median_relative_gap_percent": statistics.median(relative) if relative else None,
                    "absolute_gap_denominator": len(absolute), "relative_gap_denominator": len(relative),
                    "feasibility_rate_over_expected": len(feasible) / expected if completed else None,
                    "feasibility_rate_over_completed": len(feasible) / len(completed) if completed else None,
                    "gap_interpretation": "J_method minus certified J_opt; zero optimum uses absolute gap only",
                    "accuracy_terminology": "not classification accuracy"})
        output.append(out)
    return output


def _order_summary(rows: list[dict]) -> list[dict]:
    paired = {}
    for row in rows:
        key = (row.get("paired_group_id"), row.get("graph_id"))
        paired.setdefault(key, {})[row.get("order_cohort")] = row
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for (identity, graph_id), items in paired.items():
        if "default" not in items or "shuffled" not in items:
            continue
        a, b = items["default"], items["shuffled"]
        key = (a.get("method_key"), a.get("training_seed"), a.get("evaluation_seed"))
        groups[key].append({"graph_id": graph_id,
                            "delta_common_objective": (float(b["common_objective"]) - float(a["common_objective"]))
                            if a.get("common_objective") is not None and b.get("common_objective") is not None else None,
                            "delta_cut_ratio": (float(b["raw_cut_ratio"]) - float(a["raw_cut_ratio"]))
                            if a.get("raw_cut_ratio") is not None and b.get("raw_cut_ratio") is not None else None,
                            "delta_imbalance": (float(b["raw_imbalance"]) - float(a["raw_imbalance"]))
                            if a.get("raw_imbalance") is not None and b.get("raw_imbalance") is not None else None,
                            "delta_feasibility": ((b.get("status") == "completed_feasible")
                                                  - (a.get("status") == "completed_feasible")),
                            "delta_inference_seconds": (float(b["inference_seconds"]) - float(a["inference_seconds"]))
                            if a.get("inference_seconds") is not None and b.get("inference_seconds") is not None else None})
    output = []
    for key, items in groups.items():
        out = {"method_key": key[0], "training_seed": key[1], "evaluation_seed": key[2],
               "paired_graphs": len(items), "order_comparison": "stored shuffled minus descending-degree default"}
        for metric in ("delta_common_objective", "delta_cut_ratio", "delta_imbalance",
                       "delta_feasibility", "delta_inference_seconds"):
            values = [float(item[metric]) for item in items if item.get(metric) is not None]
            out[f"mean_{metric}"] = statistics.mean(values) if values else None
            out[f"sample_sd_{metric}"] = statistics.stdev(values) if len(values) > 1 else None
        output.append(out)
    return output


def _check_graph_rows(rows: list[dict], protocol: dict, cohort: str) -> dict[str, Any]:
    expected = set(_expected_ids(protocol, cohort))
    frozen_records = {record["graph_id"]: record for record in protocol["dataset"]["cohorts"][cohort]["records"]}
    identities = set()
    checked = 0
    mismatches = []
    manifest = read_manifest(ROOT / protocol["dataset"]["bundle"])
    manifest_by_id = {row["graph_id"]: row for row in manifest}
    graph_cache: dict[str, PartitionGraph] = {}
    assignment_checks = 0
    for row in rows:
        if row.get("graph_id") not in expected:
            raise ValueError(f"Graph row outside frozen {cohort} cohort: {row.get('graph_id')}")
        frozen = frozen_records[row["graph_id"]]
        for field in ("topology_sha256", "family", "nodes", "edges"):
            if row.get(field) != frozen.get(field):
                raise ValueError(f"Graph identity mismatch for {row['graph_id']} field {field}")
        key = (row.get("candidate_id") or row.get("method"), row.get("training_seed"),
               row.get("evaluation_seed"), row.get("graph_id"), row.get("node_order_mode"))
        if key in identities:
            raise ValueError(f"Duplicate graph-level evaluation key: {key}")
        identities.add(key)
        if row.get("status") not in COMPLETED_STATUSES:
            continue
        checked += 1
        cut, imbalance, violation = (float(row["raw_cut_ratio"]), float(row["raw_imbalance"]),
                                     float(row["normalized_violation"]))
        common = 0.5 * cut + 0.5 * imbalance + 10.0 * violation
        if not math.isclose(common, float(row["common_objective"]), rel_tol=1e-10, abs_tol=1e-10):
            mismatches.append({"graph_id": row["graph_id"], "method": row.get("method"),
                               "expected": common, "recorded": row.get("common_objective")})
        weights = (float(row.get("training_lambda_cut", 0.5)),
                   float(row.get("training_lambda_balance", 0.5)),
                   float(row.get("training_lambda_violation", 10.0)))
        training = weights[0] * cut + weights[1] * imbalance + weights[2] * violation
        if not math.isclose(training, float(row["training_objective"]), rel_tol=1e-10, abs_tol=1e-10):
            mismatches.append({"graph_id": row["graph_id"], "method": row.get("method"),
                               "expected_training": training, "recorded_training": row.get("training_objective")})
        if row.get("assignment") is None:
            raise ValueError(f"Completed assignment lacks node labels: {row.get('method')} {row['graph_id']}")
        graph_id = row["graph_id"]
        if graph_id not in graph_cache:
            graph_record = manifest_by_id[graph_id]
            graph_cache[graph_id] = PartitionGraph.from_networkx(
                read_graph(ROOT / protocol["dataset"]["bundle"] / graph_record["path"]))
        measured = evaluate_partition(graph_cache[graph_id], row["assignment"], partitions=2,
                                      tolerance=float(protocol["partitioning"]["capacity_tolerance"]),
                                      weights=ObjectiveWeights(0.5, 0.5, 10.0))
        training_measured = (float(row.get("training_lambda_cut", 0.5)) * float(measured.cut_ratio)
                             + float(row.get("training_lambda_balance", 0.5)) * float(measured.imbalance)
                             + float(row.get("training_lambda_violation", 10.0)) * float(measured.normalized_violation))
        fields = {"raw_cut_ratio": measured.cut_ratio, "raw_imbalance": measured.imbalance,
                  "normalized_violation": measured.normalized_violation,
                  "common_objective": measured.objective,
                  "total_overload": measured.total_overload,
                  "overloaded_partitions": measured.overloaded_partitions,
                  "empty_partitions": measured.empty_partitions,
                  "training_objective": training_measured}
        for field, actual in fields.items():
            if not math.isclose(float(row[field]), float(actual), rel_tol=1e-10, abs_tol=1e-10):
                mismatches.append({"graph_id": graph_id, "method": row.get("method"),
                                   "field": field, "recomputed": actual, "recorded": row.get(field)})
        if bool(measured.feasible) != (row["status"] == "completed_feasible"):
            mismatches.append({"graph_id": graph_id, "method": row.get("method"),
                               "field": "feasibility", "recomputed": measured.feasible, "status": row["status"]})
        if list(measured.partition_loads) != list(row.get("partition_loads", [])):
            mismatches.append({"graph_id": graph_id, "method": row.get("method"),
                               "field": "partition_loads", "recomputed": list(measured.partition_loads),
                               "recorded": row.get("partition_loads")})
        assignment_checks += 1
    if mismatches:
        raise ValueError(f"Objective recomputation failed for {len(mismatches)} records: {mismatches[:3]}")
    return {"cohort": cohort, "rows": len(rows), "unique_evaluation_keys": len(identities),
            "completed_objectives_recomputed": checked, "assignments_recomputed_from_frozen_graphs": assignment_checks,
            "objective_mismatches": 0,
            "expected_graph_count": len(expected)}


def _verify_group_directory(cohort: str, protocol: dict, registry: dict) -> dict[str, Any]:
    expected_cohort = "test" if cohort == "order-shuffled" else cohort
    expected_ids = _expected_ids(protocol, expected_cohort)
    candidate_by_id = {row["evaluation_id"]: row for row in registry["candidates"]}
    directory = RESULTS / "evaluation-groups" / cohort
    if not directory.is_dir():
        raise RuntimeError(f"Missing evaluation group directory: {directory}")
    checked = []
    for path in sorted(directory.glob("*.json")):
        payload = _read(path)
        evaluation_id = payload.get("evaluation_id")
        candidate_id = evaluation_id[:-len("-shuffled")] if cohort == "order-shuffled" and evaluation_id.endswith("-shuffled") else evaluation_id
        candidate = candidate_by_id.get(candidate_id)
        expected_checkpoint = candidate["checkpoint_sha256"] if candidate else None
        validate_evaluation_group(payload, protocol_sha256=protocol["protocol_sha256"],
                                  evaluation_id=evaluation_id, checkpoint_sha256=expected_checkpoint,
                                  expected_graph_ids=expected_ids)
        if payload.get("cohort") != cohort:
            raise ValueError(f"Group cohort mismatch at {path}")
        checked.append({"path": path.relative_to(ROOT).as_posix(),
                        "evaluation_id": evaluation_id, "checkpoint_sha256": expected_checkpoint,
                        "graph_rows": len(payload["rows"])})
    if not checked:
        raise RuntimeError(f"No persisted evaluation groups found for {cohort}")
    return {"cohort": cohort, "group_count": len(checked), "groups": checked}


def _protected_check() -> dict[str, Any]:
    inventory = _read(RESULTS / "protected-artifact-inventory.json")
    missing, changed, authorized_doc_changes = [], [], []
    authorized_docs = {"README.md", "PROGRESS.md", "DECISIONS.md", "EXPERIMENTS.md"}
    for item in inventory["files"]:
        path = ROOT / item["path"]
        if not path.is_file():
            missing.append(item["path"])
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if path.stat().st_size != item["size_bytes"] or digest != item["sha256"]:
            if item["path"] in authorized_docs:
                authorized_doc_changes.append({"path": item["path"],
                                               "pre_phase5e_sha256": item["sha256"],
                                               "current_sha256": digest,
                                               "pre_phase5e_size_bytes": item["size_bytes"],
                                               "current_size_bytes": path.stat().st_size,
                                               "authorization": "Phase 5E explicitly requires updating project documentation"})
            else:
                changed.append(item["path"])
    source_expected = {row["path"]: row["sha256"] for row in inventory["pre_phase5e_source_inventory"]["files"]}
    source_changed = []
    for name, digest in source_expected.items():
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            source_changed.append(name)
    return {"status": "passed" if not missing and not changed and not source_changed else "failed",
            "protected_file_count": len(inventory["files"]), "missing": missing, "changed": changed,
            "authorized_document_changes": authorized_doc_changes,
            "historical_source_file_count": len(source_expected), "historical_source_changed": source_changed,
            "authorized_phase5e_paths": ["configs/phase5e.yaml", "src/graph_partitioning/evaluation/phase5e.py",
                                          "src/graph_partitioning/evaluation/phase5e_reporting.py",
                                          "scripts/phase5e_freeze.py", "scripts/phase5e_smoke.py",
                                          "scripts/phase5e_evaluate.py", "scripts/phase5e_analyze.py",
                                          "tests/test_phase5e_contracts.py"],
            "note": "Documentation updates are tracked separately; historical artifacts and original data are hash-checked."}


def _plot_bar(path: Path, rows: list[dict], *, labels: list[str], values: list[float | None],
              ylabel: str, title: str, errors: list[float | None] | None = None,
              rotation: int = 35) -> None:
    valid = [(label, value, errors[i] if errors else None) for i, (label, value) in enumerate(zip(labels, values, strict=True))
             if value is not None and math.isfinite(float(value))]
    if not valid:
        return
    fig, ax = plt.subplots(figsize=(max(8, len(valid) * 0.75), 5.2))
    xs = list(range(len(valid)))
    y = [float(item[1]) for item in valid]
    yerr = [float(item[2] or 0) for item in valid]
    _csv(path.with_suffix(".csv"), [{"label": label, "value": value, "uncertainty": error,
                                     "uncertainty_source": "provided sample SD" if errors else "not shown"}
                                    for label, value, error in valid])
    ax.bar(xs, y, color="#4c78a8", alpha=0.9)
    if errors is not None:
        ax.errorbar(xs, y, yerr=yerr, fmt="none", ecolor="#222222", capsize=3, linewidth=1)
    ax.set_xticks(xs, [item[0] for item in valid], rotation=rotation, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_lines(path: Path, rows: list[dict], *, x_key: str, y_key: str,
                series_key: str, title: str, xlabel: str, ylabel: str) -> None:
    grouped = _group(rows, (series_key,))
    fig, ax = plt.subplots(figsize=(9, 5.5))
    plotted = False
    for (name,), group in grouped.items():
        usable = sorted((float(r[x_key]), float(r[y_key])) for r in group
                        if r.get(x_key) is not None and r.get(y_key) is not None)
        if usable:
            ax.plot([x for x, _ in usable], [y for _, y in usable], marker="o", label=str(name))
            plotted = True
    if not plotted:
        plt.close(fig)
        return
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _write_figures(protocol: dict, registry: dict, test: list[dict], exact: list[dict],
                   size: list[dict], snap: list[dict], order: list[dict],
                   aggregates: list[dict], family: list[dict], sizes: list[dict],
                   performance: list[dict], exact_summary: list[dict]) -> list[str]:
    FIGURES.mkdir(parents=True, exist_ok=True)
    plotted: list[str] = []
    main = [row for row in aggregates if row.get("cohort") == "test"]
    main.sort(key=lambda r: (r.get("method_key") not in {"graphsage_dqn", "mlp_dqn", "imitation"}, r.get("method_key", "")))
    for filename, field, sdfield, ylabel, title in (
        ("main-objective.png", "common_objective_mean_across_seeds", "common_objective_sample_sd_across_seeds", "Mean common objective J (lower is better)", "Held-out test: objective by method; bars show SD across training seeds"),
        ("feasibility.png", "feasibility_rate_mean_across_seeds", "feasibility_rate_sample_sd_across_seeds", "Feasibility rate over expected graphs", "Held-out test: feasibility rate"),
        ("cut-ratio.png", "raw_cut_ratio_mean_across_seeds", "raw_cut_ratio_sample_sd_across_seeds", "Cut ratio", "Held-out test: cut ratio"),
        ("imbalance.png", "raw_imbalance_mean_across_seeds", "raw_imbalance_sample_sd_across_seeds", "Load imbalance", "Held-out test: imbalance"),
    ):
        classical_field = field.replace("_across_seeds", "_across_graphs")
        errors = []
        values = []
        for row in main:
            use_field = field if row.get("training_seeds") is not None else classical_field
            sd = sdfield if row.get("training_seeds") is not None else sdfield.replace("across_seeds", "across_graphs")
            values.append(row.get(use_field))
            errors.append(row.get(sd))
        labels = [f"{r.get('method_label', r['method_key'])}{' (n=5 seeds)' if r.get('training_seeds') is not None else ' (graph SD)'}" for r in main]
        path = FIGURES / filename
        _plot_bar(path, main, labels=labels, values=values, errors=errors, ylabel=ylabel, title=title)
        if path.exists(): plotted.append(path.relative_to(ROOT).as_posix())

    for name, table, metric, title in (("family-performance.png", family, "common_objective_mean_across_seeds", "Held-out results by graph family"),
                                       ("size-performance.png", sizes, "common_objective_mean_across_seeds", "Results by graph size and cohort")):
        selected = [r for r in table if r.get("cohort") in {None, "test"} and r.get(metric) is not None]
        labels = [f"{r.get('method_label', r['method_key'])}\n{r.get('family', 'n='+str(r.get('nodes')))}" for r in selected]
        path = FIGURES / name
        _plot_bar(path, selected, labels=labels, values=[r.get(metric) for r in selected],
                  errors=[r.get(metric.replace("mean_across_seeds", "sample_sd_across_seeds")) for r in selected],
                  ylabel="Mean common J", title=title, rotation=45)
        if path.exists(): plotted.append(path.relative_to(ROOT).as_posix())

    gaps = [row for row in exact if row.get("candidate_id") and row.get("status") == "completed_feasible"
            and row.get("absolute_gap") is not None]
    if gaps:
        labels = sorted({row.get("method_key", row.get("method")) for row in gaps})
        expanded = gaps
        fig, ax = plt.subplots(figsize=(10, 5.5))
        data = [[float(r["absolute_gap"]) for r in expanded if r.get("method_key") == label] for label in labels]
        _csv(FIGURES / "exact-gap-distributions.csv",
             [{"method_key": label, "absolute_gap": float(row["absolute_gap"]),
               "graph_id": row.get("graph_id"), "training_seed": row.get("training_seed"),
               "exact_status": row.get("exact_status")}
              for label in labels for row in expanded if row.get("method_key") == label])
        ax.boxplot([values for values in data if values], labels=[label for label, values in zip(labels, data, strict=True) if values], showfliers=True)
        ax.set_ylabel("Absolute gap J_method − J_opt")
        ax.set_title("Exact benchmark: feasible learned-policy optimality gaps")
        ax.tick_params(axis="x", labelrotation=35)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        path = FIGURES / "exact-gap-distributions.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        plotted.append(path.relative_to(ROOT).as_posix())
    if exact_summary:
        chosen = [row for row in exact_summary if row.get("training_seed") is not None]
        labels = [f"{row['method_label']} s{row['training_seed']}" for row in chosen]
        path = FIGURES / "exact-optimal-solution-rate.png"
        _plot_bar(path, chosen, labels=labels, values=[row["optimal_solution_rate_all_expected"] for row in chosen],
                  ylabel="Optimal feasible matches / expected evaluations", title="Exact benchmark: optimal solution rate; denominator = 90", rotation=70)
        if path.exists(): plotted.append(path.relative_to(ROOT).as_posix())

    size_aggregates = [row for row in aggregates if row.get("cohort") == "size_generalization"]
    path = FIGURES / "size-generalization.png"
    _plot_bar(path, size_aggregates,
              labels=[f"{r.get('method_label', r['method_key'])}" for r in size_aggregates],
              values=[r.get("common_objective_mean_across_seeds") if r.get("common_objective_mean_across_seeds") is not None
                      else r.get("mean_common_objective_across_graphs") for r in size_aggregates],
              ylabel="Mean common J", title="Larger-size cohort (150 and 200 nodes; n=150 graphs)")
    if path.exists(): plotted.append(path.relative_to(ROOT).as_posix())

    path = FIGURES / "runtime-comparison.png"
    runtime_values = [r.get("mean_inference_seconds") for r in performance]
    _plot_bar(path, performance, labels=[r["method_label"] for r in performance], values=runtime_values,
              ylabel="Mean inference seconds per graph", title="Held-out test inference runtime", rotation=60)
    if path.exists(): plotted.append(path.relative_to(ROOT).as_posix())

    ablation = [r for r in main if r.get("method_key") in {"graphsage_dqn", "mlp_dqn", "no_overload_mask", "no_balance_reward"}]
    path = FIGURES / "ablation-comparison.png"
    _plot_bar(path, ablation, labels=[r.get("method_label", r["method_key"]) for r in ablation],
              values=[r.get("common_objective_mean_across_seeds") for r in ablation],
              errors=[r.get("common_objective_sample_sd_across_seeds") for r in ablation],
              ylabel="Mean common J", title="Prespecified ablation comparison; SD across seeds")
    if path.exists(): plotted.append(path.relative_to(ROOT).as_posix())

    reward_rows = [r for r in test if r.get("method_key") in {"sensitivity_02_primary", "sensitivity_05", "sensitivity_08_primary"}
                   and r.get("status") in COMPLETED_STATUSES]
    if reward_rows:
        fig, ax = plt.subplots(figsize=(8, 5.5))
        scatter_data = []
        for key, group in _group(reward_rows, ("method_key",)).items():
            points = {}
            for row in group:
                if row.get("status") == "completed_feasible":
                    points.setdefault(row.get("training_seed"), []).append(row)
            xs = [statistics.mean(float(x["raw_cut_ratio"]) for x in values) for values in points.values()]
            ys = [statistics.mean(float(x["raw_imbalance"]) for x in values) for values in points.values()]
            scatter_data.extend({"method_key": key[0], "training_seed": seed,
                                 "mean_cut_ratio_feasible": x, "mean_imbalance_feasible": y,
                                 "aggregation_level": "feasible graph mean within training seed"}
                                for seed, x, y in zip(points.keys(), xs, ys, strict=True))
            ax.scatter(xs, ys, label=LABELS.get(key[0], key[0]))
        ax.set_xlabel("Mean cut ratio over feasible graph outcomes")
        ax.set_ylabel("Mean imbalance over feasible graph outcomes")
        ax.set_title("Reward sensitivity trade-offs (feasible method-seed means; n=225 cohort)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        path = FIGURES / "reward-sensitivity-tradeoff.png"
        _csv(path.with_suffix(".csv"), scatter_data)
        fig.savefig(path, dpi=180)
        plt.close(fig)
        plotted.append(path.relative_to(ROOT).as_posix())

    if order:
        path = FIGURES / "node-order-robustness.png"
        vals = [r.get("mean_delta_common_objective") for r in order]
        _plot_bar(path, order, labels=[f"{r.get('method_key')} seed={r.get('training_seed') or r.get('evaluation_seed')}" for r in order],
                  values=vals, ylabel="Shuffled − default common J", title="Paired node-order robustness on 225 test graphs", rotation=70)
        if path.exists(): plotted.append(path.relative_to(ROOT).as_posix())

    if snap:
        # `snap` is already expanded once by analyze(); expanding again duplicates
        # checkpoint aliases and makes graph-level aggregation reject repeated IDs.
        expanded_snap = snap
        keys = ("method_key", "training_seed", "evaluation_seed")
        snap_summary = seed_level_summary(expanded_snap, group_fields=keys,
                                          expected_graph_ids=_expected_ids(protocol, "snap"))
        path = FIGURES / "snap-case-study.png"
        _plot_bar(path, snap_summary,
                  labels=[f"{r.get('method_key')} {r.get('training_seed') or r.get('evaluation_seed') or ''}" for r in snap_summary],
                  values=[r.get("mean_common_objective") for r in snap_summary],
                  ylabel="Common J", title="SNAP Email-Eu-core case study (one external graph)", rotation=70)
        if path.exists(): plotted.append(path.relative_to(ROOT).as_posix())

    # Validation and held-out results have different graph cohorts and remain separate points.
    validation = []
    candidate_by_id = {candidate["evaluation_id"]: candidate for candidate in registry["candidates"]}
    for selection in registry["selections"]:
        candidate = candidate_by_id[selection["evaluation_id"]]
        validation.append({"method_key": selection["method_key"], "training_seed": selection["training_seed"],
                           "selection_rule": selection["selection_rule"],
                           "cohort": "validation (selection cohort, 180 graphs)",
                           "mean_common_objective": candidate.get("validation_mean_common_objective")})
    for row in _learned_seed_rows(_learned_rows(test), protocol, "test"):
        validation.append({"method_key": row["method_key"], "training_seed": row["training_seed"],
                           "cohort": "test (held-out, 225 graphs)", "mean_common_objective": row["mean_common_objective"]})
    if validation:
        _csv(RESULTS / "figures" / "validation-vs-heldout-data.csv", validation)
        fig, ax = plt.subplots(figsize=(8, 5.5))
        for cohort, group in _group(validation, ("cohort",)).items():
            ax.scatter([row["training_seed"] for row in group], [row["mean_common_objective"] for row in group], label=cohort[0])
        ax.set_xlabel("Training seed (points are separate policies)")
        ax.set_ylabel("Mean common objective J")
        ax.set_title("Validation selection metric and held-out test result (different cohorts)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        path = FIGURES / "validation-vs-heldout.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        plotted.append(path.relative_to(ROOT).as_posix())

    # Fixed representative selection: lexicographically first test graph; policy outcome is not used to select it.
    test_records = protocol["dataset"]["cohorts"]["test"]["records"]
    representative = min(test_records, key=lambda row: row["graph_id"])
    representative_rows = [row for row in test if row.get("graph_id") == representative["graph_id"]
                           and row.get("method") == "learned" and row.get("phase") == "phase5b"
                           and row.get("method_spec", {}).get("method") == "graphsage_dqn"]
    if representative_rows:
        selected = sorted(representative_rows, key=lambda row: int(row["training_seed"]))[0]
        manifest = read_manifest(ROOT / protocol["dataset"]["bundle"])
        record = next(row for row in manifest if row["graph_id"] == representative["graph_id"])
        graph = read_graph(ROOT / protocol["dataset"]["bundle"] / record["path"])
        assignment = selected["assignment"]
        node_path = RESULTS / "representative-example" / "node-assignments.csv"
        _csv(node_path, [{"graph_id": representative["graph_id"], "node_id": int(node),
                          "partition": int(assignment[node])} for node in sorted(graph.nodes)])
        cut_edges = []
        all_edges = []
        for u, v in sorted((min(int(u), int(v)), max(int(u), int(v))) for u, v in graph.edges()):
            item = {"graph_id": representative["graph_id"], "u": u, "v": v,
                    "cut": int(assignment[u] != assignment[v])}
            all_edges.append(item)
            if item["cut"]:
                cut_edges.append(item)
        _csv(RESULTS / "representative-example" / "edge-list.csv", all_edges)
        _atomic_json(RESULTS / "representative-example" / "metadata.json", {
            "selection_rule": "lexicographically smallest frozen test graph ID; independent of outcomes",
            "graph_id": representative["graph_id"], "topology_sha256": representative["topology_sha256"],
            "method": "Phase 5B GraphSAGE-DQN", "training_seed": selected["training_seed"],
            "checkpoint_sha256": selected["checkpoint_sha256"], "assignment_source": "frozen selected checkpoint held-out inference",
            "heldout_visualization_only": True, "cut_edge_count": len(cut_edges), "edge_count": len(all_edges)})
        positions = nx.spring_layout(graph, seed=405, weight=None)
        fig, ax = plt.subplots(figsize=(7, 6))
        colors = ["#4c78a8" if assignment[node] == 0 else "#f58518" for node in graph.nodes]
        nx.draw_networkx_nodes(graph, positions, node_color=colors, node_size=100, ax=ax)
        nx.draw_networkx_edges(graph, positions, edgelist=[(u, v) for u, v, d in graph.edges(data=True) if assignment[u] == assignment[v]],
                               edge_color="#b8b8b8", width=0.7, ax=ax)
        nx.draw_networkx_edges(graph, positions, edgelist=[(u, v) for u, v, d in graph.edges(data=True) if assignment[u] != assignment[v]],
                               edge_color="#d62728", width=1.7, ax=ax)
        ax.set_title(f"Prespecified representative held-out partition: {representative['graph_id']}\nred edges are cut")
        ax.axis("off")
        fig.tight_layout()
        path = FIGURES / "representative-partition.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        plotted.append(path.relative_to(ROOT).as_posix())
    return plotted


def analyze() -> dict[str, Any]:
    protocol = _read(RESULTS / "protocol.json")
    verify_protocol(protocol)
    registry = _read(RESULTS / "frozen-checkpoint-registry.json")
    state = _read(RESULTS / "handoff-state.json")
    if state.get("status") != "evaluation_complete":
        raise RuntimeError(f"Cannot finalize Phase 5E analysis before all cohorts complete: {state.get('pending_cohorts')}")
    group_integrity = {cohort: _verify_group_directory(cohort, protocol, registry)
                       for cohort in ("test", "exact", "size_generalization", "snap", "order-shuffled")}
    matrix_rows = _read_csv(RESULTS / "evaluation-matrix.csv")
    matrix_expected = len(registry["candidates"]) * 4 + 33 + 19
    incomplete_matrix = [row for row in matrix_rows if row.get("status") != "complete"]
    if len(matrix_rows) != matrix_expected or incomplete_matrix:
        raise RuntimeError(f"Evaluation matrix incomplete: {len(matrix_rows)} rows, expected {matrix_expected}, "
                           f"unfinished={len(incomplete_matrix)}")
    raw = {cohort: _read_groups(cohort, include_exact_solver=(cohort == "exact"))
           for cohort in ("test", "exact", "size_generalization", "snap")}
    # Evaluation CSVs are independently recreated from hashed graph-level group artifacts.
    expanded = {cohort: expand_selection_rows(rows, registry["selections"]) for cohort, rows in raw.items()}
    checks = {cohort: _check_graph_rows(rows, protocol, cohort) for cohort, rows in raw.items()}
    test, exact, size, snap = (expanded["test"], expanded["exact"], expanded["size_generalization"], expanded["snap"])
    order_rows = _read_groups("order-shuffled")
    test_default = [row for row in raw["test"] if row.get("candidate_id") or row.get("method") in {"greedy", "random_feasible"}]
    for row in test_default:
        row["order_cohort"] = "default"
        row["method_key"] = row.get("method_spec", {}).get("method", row.get("method"))
        row["paired_group_id"] = f"{row.get('candidate_id') or row['method']}-seed-{row.get('training_seed') or row.get('evaluation_seed')}"
    for row in order_rows:
        row["order_cohort"] = "shuffled"
        row["method_key"] = row.get("method_spec", {}).get("method", row.get("method"))
        row["paired_group_id"] = f"{row.get('candidate_id') or row['method']}-seed-{row.get('training_seed') or row.get('evaluation_seed')}"
    order = _order_summary(test_default + order_rows)
    exact_summary = _exact_summary(exact)
    exact_strata = _exact_summary(exact, by=("family", "nodes"))
    per_seed, aggregates = _overall_aggregates(test, exact, size, protocol)
    family, size_breakdown, family_size = _strata_tables(test, size, protocol)
    performance = _enrich_performance(_performance_metrics(test, per_seed, aggregates), test, exact_summary)
    imitation_accuracy = _imitation_accuracy()
    selected_imitation_hashes = {int(row["training_seed"]): row["checkpoint_sha256"]
                                 for row in registry["selections"]
                                 if row["phase"] == "phase5b" and row["method_key"] == "imitation"}
    if any(selected_imitation_hashes.get(row["training_seed"]) != row["checkpoint_sha256"]
           for row in imitation_accuracy):
        raise RuntimeError("Phase 5B imitation teacher-forced accuracy checkpoint does not match the frozen selected checkpoint")
    _csv(RESULTS / "phase5b-imitation-accuracy.csv", imitation_accuracy)
    imitation_rows = {decision: [float(row["teacher_forced_accuracy"]) for row in imitation_accuracy
                                 if row["decision_type"] == decision]
                      for decision in ("overall", "genuine", "forced")}
    for row in performance:
        if row["method_key"] == "imitation":
            for decision, values in imitation_rows.items():
                row[f"phase5b_validation_teacher_forced_{decision}_accuracy_mean"] = statistics.mean(values) if values else None
                row[f"phase5b_validation_teacher_forced_{decision}_accuracy_sample_sd"] = statistics.stdev(values) if len(values) > 1 else None
            row["imitation_accuracy_scope"] = "Phase 5B validation teacher-forced; not autonomous test quality"
    # The test graph-level CSVs are the primary source for this same-seed paired comparison.
    sage_row = next((row for row in performance if row["method_key"] == "graphsage_dqn"), None)
    if sage_row:
        deltas, counts = [], []
        for seed in sorted({row.get("training_seed") for row in test if row.get("training_seed") is not None}):
            left = {row["graph_id"]: row for row in test if row.get("method_key") == "graphsage_dqn"
                    and row.get("training_seed") == seed and row.get("status") in COMPLETED_STATUSES}
            right = {row["graph_id"]: row for row in test if row.get("method_key") == "mlp_dqn"
                     and row.get("training_seed") == seed and row.get("status") in COMPLETED_STATUSES}
            paired_ids = sorted(set(left) & set(right))
            if paired_ids:
                deltas.append(statistics.mean(float(left[g]["common_objective"]) - float(right[g]["common_objective"])
                                              for g in paired_ids))
                counts.append(len(paired_ids))
        sage_row["mean_paired_objective_difference_vs_mlp_dqn"] = statistics.mean(deltas) if deltas else None
        sage_row["paired_graphs_vs_mlp_dqn_per_seed"] = min(counts) if counts else 0
    for row in exact_summary:
        row["method_label"] = LABELS.get(row["method_key"], row["method_key"])
    for row in exact_strata:
        row["method_label"] = LABELS.get(row["method_key"], row["method_key"])
    # Kernighan–Lin has no sequential assignment order; report this as not applicable.
    order.append({"method_key": "kernighan_lin", "training_seed": None, "evaluation_seed": None,
                  "paired_graphs": 0, "order_comparison": "not_applicable",
                  "not_applicable_reason": "Kernighan–Lin is a batch refinement algorithm, not sequential assignment"})

    # Save canonical graph-level tables. No outcome is filtered from primary aggregates.
    for filename, rows in (("test-results.csv", test), ("exact-results.csv", exact),
                            ("size-generalization-results.csv", size), ("snap-results.csv", snap),
                            ("order-robustness-results.csv", test_default + order_rows)):
        _csv(RESULTS / filename, rows)
    ablation_keys = {"graphsage_dqn", "mlp_dqn", "no_graphsage", "no_overload_mask", "no_balance_reward"}
    _csv(RESULTS / "ablation-results.csv", [row for row in test if row.get("method_key") in ablation_keys])
    reward_keys = {"sensitivity_02_primary", "sensitivity_02_preference_specific", "sensitivity_05",
                   "sensitivity_08_primary", "sensitivity_08_preference_specific"}
    _csv(RESULTS / "reward-sensitivity-results.csv", [row for row in test if row.get("method_key") in reward_keys])
    _csv(RESULTS / "per-seed-results.csv", per_seed)
    _csv(RESULTS / "aggregate-results.csv", aggregates)
    _csv(RESULTS / "family-breakdown.csv", family)
    _csv(RESULTS / "size-breakdown.csv", size_breakdown)
    _csv(RESULTS / "family-size-breakdown.csv", family_size)
    _csv(RESULTS / "optimality-summary.csv", exact_summary)
    _csv(RESULTS / "exact-family-size-optimality.csv", exact_strata)
    _csv(RESULTS / "node-order-summary.csv", order)
    _csv(RESULTS / "runtime-summary.csv", [row for row in performance])
    _csv(RESULTS / "performance-metrics-summary.csv", performance)

    # Independent graph-level aggregation proof: recompute means against each frozen denominator.
    recomputation = []
    for key, rows in _group(test, ("method_key", "training_seed")).items():
        expected = len(_expected_ids(protocol, "test"))
        completed = [row for row in rows if row.get("status") in COMPLETED_STATUSES]
        values = [float(row["common_objective"]) for row in completed]
        recomputation.append({"method_key": key[0], "training_seed": key[1], "expected": expected,
                              "attempted": len(rows), "completed": len(completed),
                              "mean_common_objective_all_completed": statistics.mean(values) if values else None,
                              "feasible": sum(row["status"] == "completed_feasible" for row in completed),
                              "infeasible": sum(row["status"] == "completed_infeasible" for row in completed),
                              "missing": expected - len(rows)})
    _csv(RESULTS / "independent-aggregate-recomputation.csv", recomputation)

    plots = _write_figures(protocol, registry, test, exact, size, snap, order,
                           aggregates, family, size_breakdown, performance, exact_summary)
    protected = _protected_check()
    _atomic_json(RESULTS / "protected-artifact-verification.json", protected)
    if protected["status"] != "passed":
        raise RuntimeError(f"Protected artifacts changed: {protected}")

    # Compose conservative, measured conclusions from seed-level comparison rows.
    perf = {row["method_key"]: row for row in performance}
    gnn = perf.get("graphsage_dqn", {})
    method_conclusions = {}
    comparison_fields = (("random_feasible", "mean_paired_objective_difference_vs_random"),
                         ("mlp_dqn", "mean_paired_objective_difference_vs_mlp_dqn"),
                         ("greedy", "mean_paired_objective_difference_vs_greedy"),
                         ("kernighan_lin", "mean_paired_objective_difference_vs_kernighan_lin"))
    for compare_key, field in comparison_fields:
        label = LABELS.get(compare_key, compare_key)
        delta = gnn.get(field) if field else None
        method_conclusions[label] = {"mean_paired_common_objective_difference_graphsage_minus_reference": delta,
                                     "interpretation": "lower is better; negative favors GraphSAGE-DQN"}
    summary = {"schema_version": 1, "phase": "phase5e", "protocol_sha256": protocol["protocol_sha256"],
               "status": "complete_evaluation_only", "heldout_checkpoint_selection": False,
               "training_or_finetuning_performed": False,
               "evaluation_counts": {cohort: {"expected_graphs": protocol["dataset"]["cohorts"][cohort]["graph_count"],
                                               "graph_level_records": len(raw[cohort]),
                                               "candidate_and_baseline_attempted_outcomes": len(raw[cohort])}
                                     for cohort in raw},
               "evaluation_matrix_rows": len(matrix_rows), "evaluation_group_integrity": group_integrity,
               "unique_frozen_checkpoints": registry["unique_evaluation_checkpoint_count"],
               "selection_alias_count": registry["selection_count"] - registry["unique_evaluation_checkpoint_count"],
               "metis_status": protocol["evaluation"]["metis_preflight"],
               "integrity_checks": checks, "independent_aggregate_recomputation": recomputation,
               "protected_artifacts": protected, "method_comparison": perf,
               "graphsage_dqn_paired_comparisons": method_conclusions,
               "exact_optimality": exact_summary, "node_order_robustness": order,
               "optional_variable_load": {"status": "deferred", "reason": "not required for acceptance; bounded to preserve focus on frozen held-out cohorts"},
               "figure_paths": plots, "statistical_claims": "descriptive only; no significance claim from five training seeds",
               "limitations": ["METIS backend unavailable in the locked runtime.",
                               "SNAP is one external graph case study.",
                               "Five learned training seeds support descriptive uncertainty, not a claim of statistical significance."]}
    _atomic_json(RESULTS / "phase5e-summary.json", summary)

    findings = ["# Phase 5E Scientific Findings", "",
                f"Protocol SHA-256: `{protocol['protocol_sha256']}`.",
                "Evaluation was frozen and held-out outcomes were not used for checkpoint/model selection.", "",
                "## Primary held-out findings", "",
                "See `performance-metrics-summary.csv` for expected-denominator feasibility, common objective, raw metrics, matched Random Feasible improvements, paired Greedy/Kernighan–Lin differences, and runtimes.",
                "The mean and sample SD for learned methods are across five seed-level means; graph instances are not counted as training runs.",
                "No statistical significance claim is made.", "",
                "## Required scope and limitations", "",
                f"METIS preflight: `{protocol['evaluation']['metis_preflight']}`. Unavailable backend attempts are retained as unavailable outcomes, not infeasible partitions.",
                "SNAP is one external topology case study. Optional variable-load robustness was deferred.",
                "Exact-gap summaries distinguish all-expected and conditional denominators; zero exact optima have absolute gaps only.",
                "Validation-selected and held-out test cohorts are shown separately.", "",
                "## Figures", ""]
    findings.extend(f"- `{name}`" for name in plots)
    (RESULTS / "scientific_findings.md").write_text("\n".join(findings) + "\n", encoding="utf-8", newline="\n")
    state.update({"status": "analysis_complete", "current_task": "final verification and review archive",
                  "pending_cohorts": [], "analysis_artifacts": ["results/phase5e/phase5e-summary.json",
                  "results/phase5e/scientific_findings.md"], "integrity_checks": checks,
                  "protected_artifact_status": protected["status"]})
    _atomic_json(RESULTS / "handoff-state.json", state)
    handoff = f"""# Phase 5E Handoff

## Frozen evaluation status

- Protocol SHA-256: `{protocol['protocol_sha256']}`
- Held-out evaluation: complete; no training, fine-tuning, or held-out model selection.
- Candidate identities: {registry['unique_evaluation_checkpoint_count']} unique checkpoints; {registry['selection_count']} frozen selection records including aliases.
- Protected inventory: {protected['status']} for {protected['protected_file_count']} pre-Phase-5E files.

## Completed cohorts

- Test: {len(_expected_ids(protocol, 'test'))} graphs.
- Exact benchmark: {len(_expected_ids(protocol, 'exact'))} graphs.
- Size generalization: {len(_expected_ids(protocol, 'size_generalization'))} graphs.
- SNAP: {len(_expected_ids(protocol, 'snap'))} graph.
- Node-order robustness: one stored shuffled order per test graph.

## Current state

- Current task: final regression, archive generation and archive verification.
- Next command: `python -m pytest -q` followed by `python scripts/phase5e_package_review.py`.
- Summary: `results/phase5e/phase5e-summary.json`.
- Graph-level tables: `results/phase5e/*-results.csv`.
- Figures: `results/phase5e/figures/`.
- Known METIS limitation: backend unavailable (`{protocol['evaluation']['metis_preflight'].get('error')}`).

No Phase 6 work has started.
"""
    (ROOT / "PHASE5E_HANDOFF.md").write_text(handoff, encoding="utf-8", newline="\n")
    return summary


def _read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


if __name__ == "__main__":
    result = analyze()
    print(json.dumps({"status": result["status"], "protocol_sha256": result["protocol_sha256"],
                      "figure_count": len(result["figure_paths"]),
                      "protected_artifact_status": result["protected_artifacts"]["status"]}, indent=2))

