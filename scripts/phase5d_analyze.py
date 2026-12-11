"""Aggregate Phase 5D validation outcomes and generate measured figures."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

from _dataset_cli import ROOT
from graph_partitioning.agents.phase5d import (aggregate_seed_rows, paired_seed_differences,
                                               observed_nondominated_seed_points)
from graph_partitioning.agents.phase5d_postrun import verify_phase5d_postrun_protocol
from graph_partitioning.agents.phase5d_reporting import write_phase5d_figures
from graph_partitioning.data.serialization import json_bytes
from graph_partitioning.evaluation.phase5d import (COMPLETED_STATUSES, aggregate_graph_rows,
                                                    summarize_checkpoint)


RESULTS = ROOT / "results/phase5d"


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = sorted(set().union(*(row.keys() for row in rows)))
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def number(row: dict, key: str) -> float:
    return float(row[key])


def variant_summary_row(item: dict, checkpoint_role: str) -> dict:
    """Preserve the ablation name when a registry row also carries method=graphsage_dqn."""
    return {**item, "method": item["variant"], "checkpoint_role": checkpoint_role}


def p5b_reference() -> tuple[list[dict], list[dict]]:
    registry = json.loads((ROOT / "results/phase5b/checkpoint-registry.json").read_bytes())
    validation = read_csv(ROOT / "results/phase5b/validation-results.csv")
    selected = []
    for item in registry["selected"]:
        if item.get("method") == "graphsage_dqn":
            seed = int(item["seed"])
            point = int(item.get("point", item["selected_point"]))
            group = [row for row in validation if row.get("method") == "graphsage_dqn"
                     and int(row.get("seed", row.get("train_seed", -1))) == seed
                     and int(row["point"]) == point
                     and row.get("status") == "ok"]
            if len(group) != 180:
                raise RuntimeError(f"Phase 5B full-model reference is not a complete matched cohort for seed {seed}")
            run_summary = ROOT / next(row["run_directory"] for row in registry["candidates"]
                                      if row["method"] == "graphsage_dqn" and int(row["seed"]) == seed
                                      and int(row["point"]) == point)
            training_summary = json.loads((run_summary / "summary.json").read_bytes())
            selected.append({"method": "full_graphsage_dqn", "seed": seed,
                             "point": point, "checkpoint_sha256": item["checkpoint_sha256"],
                             "expected_graphs": 180, "completed_feasible": sum(
                                 str(row["feasible"]).lower() == "true" for row in group),
                             "feasibility_rate": mean(float(str(row["feasible"]).lower() == "true")
                                                       for row in group),
                             "mean_common_objective": mean(number(row, "objective") for row in group),
                             "mean_cut_ratio": mean(number(row, "cut_ratio") for row in group),
                             "mean_imbalance": mean(number(row, "imbalance") for row in group),
                             "mean_normalized_violation": mean(number(row, "normalized_violation") for row in group),
                             "training_seconds": training_summary["training_seconds"],
                             "parameters": training_summary["parameters"], "validation_graph_ids": 180})
    if len(selected) != 5:
        raise RuntimeError("Expected five Phase 5B full GraphSAGE-DQN references")
    return selected, validation


def classical_baseline_reference(expected_graph_ids: list[str]) -> tuple[list[dict], dict]:
    path = ROOT / "results/phase5b/classical-baselines.jsonl"
    source = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    grouped = defaultdict(list)
    for row in source:
        if row.get("split") != "validation":
            continue
        if row.get("graph_id") not in set(expected_graph_ids):
            raise RuntimeError("Phase 5B classical baseline uses a graph outside Phase 5D validation")
        if (row.get("lambda_cut"), row.get("lambda_balance"), row.get("lambda_violation")) != (0.5, 0.5, 10.0):
            raise RuntimeError("Frozen classical baseline used a different common objective")
        grouped[row["method"]].append(row)
    methods = ("random_feasible", "greedy", "kernighan_lin", "metis")
    output = []
    statuses = {}
    for method in methods:
        rows = grouped.get(method, [])
        if len(rows) != 180 or {row["graph_id"] for row in rows} != set(expected_graph_ids):
            raise RuntimeError(f"Classical baseline {method} does not cover the same 180 validation graphs")
        status_counts = Counter(row["status"] for row in rows)
        completed = [row for row in rows if row["status"] == "ok" and row.get("objective") is not None]
        feasible = [row for row in completed if row.get("feasible") is True]
        output.append({"method": method, "aggregation_level": "single fixed validation-graph cohort",
                       "expected_graphs": 180, "attempted": len(rows),
                       "successful_evaluations": len(completed), "completed_feasible": len(feasible),
                       "completed_infeasible": len(completed) - len(feasible),
                       "infeasible_backend_or_solver_status": status_counts.get("infeasible", 0),
                       "unavailable": status_counts.get("unavailable", 0),
                       "errors": status_counts.get("error", 0), "timeouts": status_counts.get("timeout", 0),
                       "feasibility_rate_over_expected": len(feasible) / 180,
                       "mean_common_objective": mean(float(row["objective"]) for row in completed)
                       if completed else None,
                       "mean_cut_ratio": mean(float(row["cut_ratio"]) for row in completed) if completed else None,
                       "mean_imbalance": mean(float(row["imbalance"]) for row in completed) if completed else None,
                       "mean_normalized_violation": mean(float(row["normalized_violation"])
                                                          for row in completed) if completed else None})
        statuses[method] = dict(status_counts)
    return output, statuses


def run_exposure(registry: dict, protocol: dict) -> list[dict]:
    from graph_partitioning.data.preprocess import load_config, read_manifest

    experiment = load_config(ROOT / "configs/experiments.yaml")
    dataset_bundle = ROOT / experiment["phase1"]["dataset_path"]
    train_records = {row["graph_id"]: row for row in read_manifest(dataset_bundle)
                     if row["split"] == "train"}
    rows = []
    for item in protocol["run_matrix"]:
        variant, seed = item["variant"], int(item["seed"])
        run_root = ROOT / "experiments/phase5d/runs" / variant / f"seed-{seed}"
        summaries = []
        if run_root.exists():
            for summary_path in run_root.rglob("summary.json"):
                summary = json.loads(summary_path.read_bytes())
                if (summary.get("preset") == "phase5d"
                        and summary.get("protocol_sha256") == protocol["protocol_sha256"]
                        and summary.get("phase5d_variant") == variant
                        and int(summary.get("seed", -1)) == seed):
                    summaries.append((summary_path, summary))
        if not summaries:
            rows.append({"variant": variant, "seed": seed, "status": "no_summary",
                         "training_graph_pool_size": 900, "unique_training_graphs_visited": 0})
            continue
        summary_path, summary = max(summaries, key=lambda pair: pair[0].stat().st_mtime_ns)
        run_directory = summary_path.parent
        steps_path, episodes_path = run_directory / "steps.jsonl", run_directory / "episodes.jsonl"
        steps = ([json.loads(line) for line in steps_path.read_text(encoding="utf-8").splitlines() if line.strip()]
                 if steps_path.exists() else [])
        episodes = ([json.loads(line) for line in episodes_path.read_text(encoding="utf-8").splitlines() if line.strip()]
                    if episodes_path.exists() else [])
        episode_ids = [row["graph_id"] for row in episodes]
        incomplete_id = (steps[-1].get("graph_id") if steps and summary.get("incomplete_episode_steps", 0)
                         else None)
        visited = set(episode_ids) | ({incomplete_id} if incomplete_id else set())
        family = Counter(train_records[graph_id]["family"] for graph_id in episode_ids if graph_id in train_records)
        size = Counter(train_records[graph_id]["nodes"] for graph_id in episode_ids if graph_id in train_records)
        rows.append({"variant": variant, "seed": seed, "status": summary["status"],
                     "environment_steps": summary["environment_steps"], "learner_updates": summary["learner_updates"],
                     "completed_episodes": len(episodes), "incomplete_episode_steps": summary.get("incomplete_episode_steps", 0),
                     "unique_training_graphs_visited": len(visited), "training_graph_pool_size": 900,
                     "repeated_episode_visits": max(0, len(episode_ids) + bool(incomplete_id) - len(visited)),
                     "episode_exposure_by_family": dict(family), "episode_exposure_by_size": dict(size),
                     "graph_sampling_sequence_sha256": summary["graph_sampling_sequence_sha256"]})
    return rows


def main() -> None:
    protocol, postrun_attestation = verify_phase5d_postrun_protocol(RESULTS / "protocol.json", ROOT)
    registry = json.loads((RESULTS / "checkpoint-registry.json").read_bytes())
    graph_rows = read_csv(RESULTS / "validation-results.csv")
    if not graph_rows:
        raise RuntimeError("Phase 5D has no validation outcomes to analyze")
    checkpoints = registry["candidates"]
    # Reconcile every checkpoint summary directly with its graph-level rows.
    for checkpoint in checkpoints:
        group = [row for row in graph_rows if row["variant"] == checkpoint["variant"]
                 and int(row["seed"]) == int(checkpoint["seed"])
                 and int(row["point"]) == int(checkpoint["point"])]
        recomputed = summarize_checkpoint(group, checkpoint, protocol["validation"]["graph_ids"])
        for key in ("attempted", "completed_feasible", "completed_infeasible", "timeouts",
                    "execution_errors", "backend_unavailable", "missing", "evaluation_complete"):
            if recomputed[key] != checkpoint[key]:
                raise RuntimeError(f"Checkpoint registry disagrees with graph outcomes at {key}: {checkpoint}")
        for key in ("mean_common_objective", "mean_training_objective", "mean_cut_ratio", "mean_imbalance",
                    "mean_normalized_violation", "mean_total_overload"):
            left, right = recomputed[key], checkpoint.get(key)
            if left is None and right is None:
                continue
            if left is None or right is None or not math.isclose(float(left), float(right), rel_tol=1e-12, abs_tol=1e-12):
                raise RuntimeError(f"Checkpoint registry disagrees with graph outcomes at {key}: {checkpoint}")

    primary = registry["selected_primary"]
    secondary = registry.get("selected_sensitivity_secondary", [])
    per_seed = []
    for candidate in checkpoints:
        role = "initial" if candidate["point"] == 0 else "final" if candidate["point"] == 30000 else None
        if role:
            per_seed.append({**candidate, "checkpoint_role": role})
    for candidate in primary:
        per_seed.append({**candidate, "checkpoint_role": "selected_primary"})
    for candidate in secondary:
        per_seed.append({**candidate, "checkpoint_role": "selected_variant_objective"})
    reference, _reference_rows = p5b_reference()
    classical, classical_statuses = classical_baseline_reference(protocol["validation"]["graph_ids"])
    write_csv(RESULTS / "classical-baselines.csv", classical)
    for row in reference:
        per_seed.append({**row, "variant": "full_graphsage_dqn", "checkpoint_role": "phase5b_selected_reference"})
    write_csv(RESULTS / "per-seed-results.csv", per_seed)

    all_summaries = []
    for candidate in checkpoints:
        all_summaries.append({"method": candidate["variant"], "seed": int(candidate["seed"]),
                              "point": int(candidate["point"]), "checkpoint_role":
                              "initial" if candidate["point"] == 0 else
                              "final" if candidate["point"] == 30000 else "candidate",
                              **{key: candidate.get(key) for key in (
                                  "evaluation_complete", "expected_graphs", "attempted", "completed_feasible",
                                  "completed_infeasible", "timeouts", "execution_errors", "backend_unavailable",
                                  "feasibility_rate", "mean_common_objective", "mean_training_objective",
                                  "mean_cut_ratio", "mean_imbalance", "mean_normalized_violation",
                                  "mean_total_overload", "maximum_total_overload", "mean_inference_seconds",
                                  "genuine_two_action_decisions", "forced_nonempty_preserving_decisions",
                                  "training_seconds", "parameters", "checkpoint_sha256")}})
    for item in primary:
        all_summaries.append({"method": item["variant"], "seed": int(item["seed"]), "point": int(item["point"]),
                              "checkpoint_role": "selected_primary", **item})
    selected_reference = [{**row, "method": "full_graphsage_dqn", "checkpoint_role": "phase5b_selected_reference"}
                          for row in reference]
    selected_summary = [{"method": row["method"], "seed": int(row["seed"]), "point": int(row["point"]),
                         "checkpoint_role": row["checkpoint_role"], "evaluation_complete": True,
                         "expected_graphs": row["expected_graphs"], "attempted": row["expected_graphs"],
                         "completed_feasible": row["completed_feasible"], "completed_infeasible":
                         row["expected_graphs"] - row["completed_feasible"], "timeouts": 0,
                         "execution_errors": 0, "backend_unavailable": 0,
                         "feasibility_rate": row["feasibility_rate"],
                         "mean_common_objective": row["mean_common_objective"],
                         "mean_cut_ratio": row["mean_cut_ratio"], "mean_imbalance": row["mean_imbalance"],
                         "mean_normalized_violation": row["mean_normalized_violation"],
                         "training_seconds": row["training_seconds"], "parameters": row["parameters"]}
                        for row in selected_reference]
    selected_summary += [variant_summary_row(item, "selected_primary") for item in primary]
    secondary_summary = [variant_summary_row(item, "selected_variant_objective") for item in secondary]
    metrics = ("mean_common_objective", "mean_training_objective", "feasibility_rate",
               "mean_cut_ratio", "mean_imbalance",
               "mean_normalized_violation", "mean_total_overload", "training_seconds")
    aggregates = []
    for method in sorted({row["method"] for row in selected_summary}):
        rows = [row for row in selected_summary if row["method"] == method]
        agg = {"method": method, **aggregate_seed_rows(rows, metrics)}
        for key in ("expected_graphs", "attempted", "completed_feasible", "completed_infeasible",
                    "timeouts", "execution_errors", "backend_unavailable"):
            agg[key] = sum(int(row.get(key) or 0) for row in rows)
        agg["parameter_count"] = rows[0].get("parameters")
        aggregates.append(agg)
    write_csv(RESULTS / "aggregate-results.csv", aggregates)
    sensitivity_aggregates = []
    for variant in ("sensitivity_02", "sensitivity_08"):
        rows = [row for row in secondary_summary if row["method"] == variant]
        if rows:
            sensitivity_aggregates.append({"method": variant, "selection_rule": "variant_specific_objective",
                                           **aggregate_seed_rows(rows, metrics),
                                           "raw_cut_ratio_mean_across_seeds": mean(
                                               float(row["mean_cut_ratio"]) for row in rows),
                                           "raw_imbalance_mean_across_seeds": mean(
                                               float(row["mean_imbalance"]) for row in rows),
                                           "common_objective_mean_across_seeds": mean(
                                               float(row["mean_common_objective"]) for row in rows)})
    write_csv(RESULTS / "sensitivity-secondary-aggregates.csv", sensitivity_aggregates)
    write_csv(RESULTS / "checkpoint-summary.csv", all_summaries)
    selected_keys = {(row["variant"], int(row["seed"]), int(row["point"])) for row in primary}
    selected_graphs = [row for row in graph_rows if (row["variant"], int(row["seed"]), int(row["point"]))
                       in selected_keys]
    by_family = aggregate_graph_rows(selected_graphs, group_field="family")
    by_size = aggregate_graph_rows(selected_graphs, group_field="nodes")
    checkpoint_family_learning = aggregate_graph_rows(graph_rows, group_field="family")
    checkpoint_size_learning = aggregate_graph_rows(graph_rows, group_field="nodes")
    write_csv(RESULTS / "family-breakdown.csv", by_family)
    write_csv(RESULTS / "size-breakdown.csv", by_size)
    write_csv(RESULTS / "checkpoint-family-learning.csv", checkpoint_family_learning)
    write_csv(RESULTS / "checkpoint-size-learning.csv", checkpoint_size_learning)
    exposure = run_exposure(registry, protocol)
    write_csv(RESULTS / "training-graph-exposure.csv", exposure)

    full_values = {int(row["seed"]): float(row["mean_common_objective"]) for row in reference}
    paired = []
    for variant in ("no_overload_mask", "no_balance_reward", "sensitivity_02", "sensitivity_08"):
        variant_values = {int(row["seed"]): float(row["mean_common_objective"]) for row in primary
                          if row["variant"] == variant}
        if variant_values:
            paired.append({"comparison": f"{variant}-minus-full_phase5b",
                           **paired_seed_differences(variant_values, full_values)})
    write_csv(RESULTS / "paired-comparisons.csv", [
        {"comparison": row["comparison"], "seed": seed,
         "objective_difference": value, "mean_difference": row["mean_difference"],
         "sample_sd_difference": row["sample_sd_difference"], "paired_training_seeds": row["paired_training_seeds"]}
        for row in paired for seed, value in row["per_seed_difference"].items()])

    pareto = []
    for selection_rule, selected_rows in (("primary_common_objective", primary),
                                          ("secondary_variant_objective", secondary)):
        for variant in ("sensitivity_02", "sensitivity_08"):
            source = [row for row in selected_rows if row["variant"] == variant]
            points = observed_nondominated_seed_points(source)
            pareto.extend({"variant": variant, "selection_rule": selection_rule,
                           "aggregation_level": "seed-level mean over identical 180 validation graphs",
                           "frontier_claim": "observed nondominated points only", **point} for point in points)
    write_csv(RESULTS / "observed-nondominated-seed-points.csv", pareto)

    baseline_plot = list(selected_summary)
    baseline_plot += [{"method": row["method"], "mean_common_objective": row["mean_common_objective"],
                       "aggregation_level": row["aggregation_level"], "seed": None}
                      for row in classical]
    figures = write_phase5d_figures(RESULTS / "figures", graph_rows,
                                    baseline_rows=baseline_plot)
    statuses = {}
    matrix = read_csv(RESULTS / "run-matrix.csv") if (RESULTS / "run-matrix.csv").exists() else []
    for row in matrix:
        statuses[row["status"]] = statuses.get(row["status"], 0) + 1
    selected_complete = len([row for row in primary if row.get("evaluation_complete")])
    summary = {"schema_version": 1, "phase": "phase5d", "protocol_sha256": protocol["protocol_sha256"],
               "postrun_source_attestation_sha256": postrun_attestation["attestation_sha256"],
               "postrun_current_source_inventory_sha256": postrun_attestation[
                   "current_source_inventory_sha256"],
               "status": "complete" if len(matrix) == 20 and statuses.get("completed") == 20
               and selected_complete == 20 else "incomplete",
               "authorized_new_full_runs": 20, "run_status_counts": statuses,
               "validation_graphs_per_candidate": 180,
               "validation_graph_ids_sha256": protocol["validation"]["graph_ids_sha256"],
               "checkpoint_candidates": len(checkpoints), "selected_primary_checkpoints": len(primary),
               "selected_sensitivity_secondary_checkpoints": len(secondary),
               "mean_across_seed_aggregates": aggregates,
                "sensitivity_secondary_aggregates": sensitivity_aggregates,
               "paired_vs_phase5b_full_graphsage": paired,
                "classical_baseline_validation": classical,
                "classical_baseline_statuses": classical_statuses,
                "primary_selected_checkpoint_rows": primary,
                "sensitivity_secondary_selected_checkpoint_rows": secondary,
               "training_graph_exposure": exposure,
               "validation_outcome_denominators": {
                   "expected_candidate_graph_evaluations": len(checkpoints) * 180,
                   "attempted": sum(int(row.get("attempted", 0)) for row in checkpoints),
                   "completed_feasible": sum(int(row.get("completed_feasible", 0)) for row in checkpoints),
                   "completed_infeasible": sum(int(row.get("completed_infeasible", 0)) for row in checkpoints),
                   "timeouts": sum(int(row.get("timeouts", 0)) for row in checkpoints),
                   "execution_errors": sum(int(row.get("execution_errors", 0)) for row in checkpoints),
                   "backend_unavailable": sum(int(row.get("backend_unavailable", 0)) for row in checkpoints),
                   "missing": sum(int(row.get("missing", 0)) for row in checkpoints)},
               "reserved_learned_evaluation_splits_used": [],
               "validation_interpretation": "Pre-held-out validation only; checkpoint selection uses validation data and is not a final unbiased test.",
               "no_overload_selection_caveat": "Feasibility-first selection can favor an early checkpoint; report every checkpoint's overload trajectory as well as initial, selected, and final.",
               "observed_nondominated_scope": "Only feasible seed-level means, cut and imbalance minimized; duplicates collapsed; observed points are not claimed as an exact Pareto frontier.",
               "figures": figures}
    temp = RESULTS / "phase5d-summary.json.tmp"
    temp.write_bytes(json_bytes(summary))
    temp.replace(RESULTS / "phase5d-summary.json")
    print(json.dumps({"summary": "results/phase5d/phase5d-summary.json",
                      "status": summary["status"], "candidate_checkpoints": len(checkpoints),
                      "primary_selected": len(primary), "figure_count": len(figures),
                      "graph_level_reconciliation": "passed",
                      "reserved_splits_used": []}, indent=2))


if __name__ == "__main__":
    main()
