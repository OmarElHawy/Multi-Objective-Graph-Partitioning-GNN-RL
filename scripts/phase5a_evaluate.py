"""Assess every completed pilot candidate on the same full validation cohort."""

import csv
import io
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from _dataset_cli import ROOT, dataset_parser, settings
from phase5a_train import EXPERIMENTS, METHODS, RESULTS, TEACHER
from graph_partitioning.agents.pilot import checkpoint_rank, digest, make_cohorts
from graph_partitioning.agents.training import model_config
from graph_partitioning.data.teacher import frozen_teacher
from graph_partitioning.data.serialization import json_bytes, json_hash
from graph_partitioning.evaluation.learned import learned_method
from graph_partitioning.evaluation.runner import (
    TimedWorker, evaluate_records, existing_bundle, jsonl_bytes, publish_bundle, read_jsonl, select_records,
)
from graph_partitioning.models.checkpoint import read_checkpoint


def csv_bytes(rows):
    if not rows:
        return b""
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, sorted(set().union(*rows)), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def summarize(rows, **identity):
    status = Counter(row["status"] for row in rows)
    completed = [r for r in rows if r["status"] == "ok"]
    feasible = sum(r["feasible"] for r in completed)
    return {**identity, "attempted": len(rows), "successful": len(completed), "feasible": feasible,
            "infeasible": len(completed) - feasible, "unavailable": status["unavailable"],
            "errors": status["error"], "timeouts": status["timeout"],
            "feasible_rate": feasible / len(completed) if completed else None,
            **{key: mean(r[key] for r in completed if r[key] is not None)
               if any(r[key] is not None for r in completed) else None for key in
               ("objective", "cut_ratio", "imbalance", "inference_seconds", "normalized_violation",
                "fallback_count")}}


def structure_distance(left, right):
    if not left or len(left) != len(right):
        raise ValueError("Partition comparison requires two complete assignments of equal size")
    different = sum(a != b for a, b in zip(left, right, strict=True))
    return min(different, len(left) - different) / len(left)


def completed_candidates(protocol):
    seen = set()
    for path in sorted(EXPERIMENTS.rglob("summary.json")):
        summary = json.loads(path.read_bytes())
        if summary.get("preset") != "pilot" or summary["status"] != "completed":
            continue
        config = json.loads((path.parent / "config.json").read_bytes())
        if config["protocol_sha256"] != protocol["protocol_sha256"]:
            continue
        method, seed = summary["method"], summary["seed"]
        identity = (method, seed)
        if identity in seen:
            raise ValueError(f"Duplicate completed pilot {identity}")
        seen.add(identity)
        history = read_jsonl(path.parent / "validation.jsonl")
        if method == "imitation":
            budget = protocol["configurations"]["phase5a"]["imitation"]["optimizer_updates"]
            interval = protocol["configurations"]["phase5a"]["imitation"]["monitor_interval_updates"]
            counters_ok = summary["learner_updates"] == budget and summary["environment_steps"] == 0
        else:
            budget = protocol["configurations"]["experiment"]["budgets"]["pilot"]["environment_steps_per_seed"]
            interval = protocol["configurations"]["phase5a"]["monitor_interval_steps"]
            counters_ok = summary["learner_updates"] == 2250 and summary["environment_steps"] == budget
        if not counters_ok or [r["point"] for r in history] != list(range(0, budget + 1, interval)):
            raise ValueError(f"Unverified pilot counters or candidate schedule for {identity}")
        for entry in history:
            checkpoint, sha = read_checkpoint(ROOT / entry["checkpoint"], entry["sha256"])
            if (checkpoint["manifest_sha256"] != config["manifest_sha256"] or
                    checkpoint["config_hash"] != json_hash(config) or checkpoint["run_id"] != summary["run_id"]):
                raise ValueError(f"Checkpoint provenance mismatch for {entry['checkpoint']}")
            yield {"method": method, "seed": seed, "point": entry["point"], "checkpoint": entry["checkpoint"],
                   "sha256": sha, "model_spec": checkpoint["model_spec"], "run_id": summary["run_id"]}
    if seen != {(method, seed) for method in METHODS for seed in protocol["training_seeds"]}:
        raise ValueError(f"Expected all six completed pilot runs, found {seen}")


def matching_baselines(records, config, experiment, bundle):
    baseline = ROOT / "results/phase3/validation"
    prior = json.loads((baseline / "run.json").read_bytes())
    provenance = prior["provenance"]
    seed = experiment["seeds"]["evaluation"]
    if (not existing_bundle(baseline, provenance) or provenance["split"] != "validation" or
            provenance["dataset_hash"] != json_hash(records) or provenance["partitioning"] != asdict(config) or
            provenance["inference_caps"] != experiment["budgets"]["inference_seconds"] or
            provenance["method_settings"]["greedy"]["coefficient"] != frozen_teacher(TEACHER, bundle)["coefficient"]):
        raise ValueError("Phase 3 baseline provenance diverges from Phase 5A")
    rows = [r for r in read_jsonl(baseline / "results.jsonl") if r["eval_seed"] == seed]
    ids = {r["graph_id"] for r in records}
    if any(len(group) != len(ids) or {r["graph_id"] for r in group} != ids
           for method in provenance["method_settings"]
           for group in [[r for r in rows if r["method"] == method]]):
        raise ValueError("Classical rows do not cover the same validation graphs")
    return rows, prior["input_hash"]


def main():
    parser = dataset_parser(__doc__)
    args = parser.parse_args()
    experiment = settings(args.config)
    config_path = ROOT / args.config
    protocol = json.loads((RESULTS / "protocol.json").read_bytes())
    bundle = ROOT / experiment["phase1"]["dataset_path"]
    cohort, _, _ = make_cohorts(config_path, bundle)
    if cohort != protocol["cohort"]:
        raise ValueError("Validation cohort differs from the frozen protocol")
    records = select_records(bundle, "validation", allowed_splits={"validation"})
    frozen = protocol["configurations"]
    _, config, _ = model_config("graphsage_dqn", "full", experiment, frozen["defaults"], frozen["common_objective"])
    baseline, baseline_hash = matching_baselines(records, config, experiment, bundle)
    candidates = list(completed_candidates(protocol))
    out = RESULTS / "validation"
    provenance = {"protocol_sha256": protocol["protocol_sha256"], "baseline_input_hash": baseline_hash,
                  "full_validation_records_sha256": cohort["validation_records_sha256"], "device": "cpu",
                  "evaluator_sha256": digest(Path(__file__)), "candidates": candidates}
    if existing_bundle(out, provenance):
        return
    assignments = {}
    results = []
    assessments = []
    by_candidate = {}
    with TimedWorker() as worker:
        for candidate in candidates:
            method, seed, point = (candidate[k] for k in ("method", "seed", "point"))
            entry = {"checkpoint_path": str(ROOT / candidate["checkpoint"]),
                     "checkpoint_sha256": candidate["sha256"], "model_spec": candidate["model_spec"],
                     "device": "cpu", "cpu_threads": frozen["phase5a"]["cpu_threads"]}
            rows = []
            maps = {}
            for row, assignment in evaluate_records(bundle, records, config, {method: learned_method}, {method: entry},
                                                     {method: [experiment["seeds"]["evaluation"]]},
                                                     experiment["budgets"]["inference_seconds"], worker):
                row.update(point=point, checkpoint_path=candidate["checkpoint"], run_id=candidate["run_id"])
                rows.append(row)
                if assignment is not None:
                    maps[row["graph_id"]] = assignment
            key = method, seed, point
            assignments[key], by_candidate[key] = maps, rows
            measures = summarize(rows, **candidate)
            if measures["successful"] != len(records):
                print("Incomplete validation candidate", key, flush=True)
            assessments.append(measures)
            results.extend(rows)
            print(method, seed, point, measures["objective"], measures["successful"], flush=True)

    def buckets(rows, **identity):
        return [summarize([r for r in rows if r[group] == value], **identity, group=group, value=value)
                for group in ("family", "n") for value in sorted({r[group] for r in rows})]

    comparison, strata, distances = [], [], []
    for method in METHODS:
        for seed in protocol["training_seeds"]:
            eligible = sorted((row for row in assessments if (row["method"], row["seed"]) == (method, seed)),
                              key=lambda row: row["point"])
            complete = [r for r in eligible if r["successful"] == len(records)]
            selected = min(complete, key=checkpoint_rank) if complete else None
            for role, candidate in (("initial", eligible[0]), ("selected", selected), ("final", eligible[-1])):
                if candidate is None:
                    continue
                point = candidate["point"]
                comparison.append({**candidate, "checkpoint_role": role})
                strata.extend(buckets(by_candidate[method, seed, point], method=method, seed=seed,
                                      point=point, checkpoint_role=role))
            initial = assignments[method, seed, eligible[0]["point"]]
            previous = initial
            for candidate in eligible:
                point = candidate["point"]
                current = assignments[method, seed, point]
                for graph_id in sorted(initial.keys() & previous.keys() & current.keys()):
                    distances.append({"method": method, "seed": seed, "point": point, "graph_id": graph_id,
                                      "initial_distance": structure_distance(initial[graph_id], current[graph_id]),
                                      "previous_distance": structure_distance(previous[graph_id], current[graph_id])})
                previous = current
    for method in sorted({r["method"] for r in baseline}):
        rows = [r for r in baseline if r["method"] == method]
        comparison.append(summarize(rows, method=method, checkpoint_role="classical"))
        strata.extend(buckets(rows, method=method, checkpoint_role="classical"))
    maps = [{"method": method, "seed": seed, "point": point, "graph_id": key, "assignment": assignment}
            for (method, seed, point), mapping in assignments.items() for key, assignment in mapping.items()]
    publish_bundle(out, provenance, {"candidates.csv": csv_bytes(assessments), "candidates.json": json_bytes(assessments),
                   "comparison.csv": csv_bytes(comparison), "comparison.json": json_bytes(comparison),
                   "strata.csv": csv_bytes(strata), "structure_distance.csv": csv_bytes(distances),
                   "learned_results.jsonl": jsonl_bytes(results), "assignments.jsonl": jsonl_bytes(maps),
                   "matched_baselines.jsonl": jsonl_bytes(baseline)})


if __name__ == "__main__":
    main()
