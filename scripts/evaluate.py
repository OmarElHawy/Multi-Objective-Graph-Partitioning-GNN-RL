"""Evaluate trusted Phase 4 checkpoints through the shared Windows evaluator."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from graph_partitioning.baselines import CLASSICAL_METHODS
from graph_partitioning.baselines.common import PartitionConfig
from graph_partitioning.data.preprocess import csv_bytes, load_config
from graph_partitioning.data.serialization import json_bytes, json_hash
from graph_partitioning.data.teacher import per_cell
from graph_partitioning.evaluation.learned import learned_method
from graph_partitioning.evaluation.objective import ObjectiveWeights
from graph_partitioning.evaluation.runner import (
    TimedWorker, evaluate_records, existing_bundle, jsonl_bytes, publish_bundle, select_records,
)
from graph_partitioning.evaluation.statistics import summarize
from graph_partitioning.models.checkpoint import read_checkpoint

from _dataset_cli import ROOT, dataset_parser, settings


def _load_run(run: Path, which: str, manifest_hash: str, validation_ids: list[str]):
    report = json.loads((run / "summary.json").read_bytes())
    if report["status"] != "completed":
        raise ValueError(f"Expected a completed smoke run: {run}")
    config = json.loads((run / "config.json").read_bytes())
    if config["preset"] != "smoke" or config["validation_ids"] != validation_ids:
        raise ValueError(f"Checkpoint validation subset differs from this run: {run}")
    identity = report["best_validation"] if which == "best" else {
        "checkpoint": report["last_checkpoint"], "sha256": report["last_checkpoint_sha256"]}
    path = run / "checkpoints" / Path(identity["checkpoint"]).name
    checkpoint, digest = read_checkpoint(path, identity["sha256"])
    if checkpoint["manifest_sha256"] != manifest_hash or checkpoint["config_hash"] != json_hash(config):
        raise ValueError(f"Checkpoint manifest or configuration mismatch: {path}")
    return checkpoint, path, digest, config


def _partition(parameters: dict) -> PartitionConfig:
    params = dict(parameters)
    params["weights"] = ObjectiveWeights(**params["weights"])
    return PartitionConfig(**params)


def main() -> None:
    parser = dataset_parser(__doc__)
    parser.add_argument("--run", type=Path, nargs="+", required=True, help="Completed Phase 4 smoke run directories")
    parser.add_argument("--which", choices=("best", "last"), default="best")
    parser.add_argument("--split", choices=("validation",), default="validation")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--include-baselines", action="store_true")
    parser.add_argument("--baseline-artifact", type=Path, default=Path("results/phase3/validation"))
    parser.add_argument("--output", type=Path, default=Path("results/phase4/validation"))
    args = parser.parse_args()
    experiment = settings(args.config)
    hyper = load_config((ROOT / args.config).parent / experiment["training_config"])
    bundle = ROOT / (args.dataset or experiment["phase1"]["dataset_path"])
    records = per_cell(select_records(bundle, args.split, allowed_splits={"validation"}),
                       hyper["phase4"]["validation_per_family_size"])
    manifest = hashlib.sha256((bundle / "graphs.jsonl").read_bytes()).hexdigest()
    ids = [row["graph_id"] for row in records]
    jobs = {}
    for run in args.run:
        checkpoint, path, digest, config = _load_run(ROOT / run, args.which, manifest, ids)
        method = checkpoint["model_spec"]["method"]
        if method in jobs:
            parser.error("Evaluate one checkpoint per method in each comparison")
        jobs[method] = learned_method, _partition(config["partition"]), {
            "checkpoint_path": str(path), "checkpoint_sha256": digest, "model_spec": checkpoint["model_spec"],
            "device": args.device, "cpu_threads": hyper["phase4"]["cpu_threads"]}
    if args.include_baselines:
        location = ROOT / args.baseline_artifact
        index = json.loads((location / "run.json").read_bytes())
        canonical_validation = select_records(bundle, "validation", allowed_splits={"validation"})
        if (not existing_bundle(location, index["provenance"]) or index["provenance"]["split"] != "validation"
                or index["provenance"]["dataset_hash"] != json_hash(canonical_validation)):
            raise ValueError("Expected Phase 3 baseline provenance for this validation manifest")
        for name, method in CLASSICAL_METHODS.items():
            jobs[name] = method, _partition(index["provenance"]["partitioning"]), index["provenance"]["method_settings"][name]
    seed = experiment["seeds"]["evaluation"]
    caps = experiment["budgets"]["inference_seconds"]
    provenance = {"scope": "phase4_smoke_validation", "split": args.split, "manifest_sha256": manifest,
                  "graph_ids": ids, "eval_seed": seed, "inference_caps": caps,
                  "jobs": {name: {"settings": opts, "partition": asdict(config)}
                           for name, (_, config, opts) in jobs.items()}}
    output = ROOT / args.output
    if existing_bundle(output, provenance):
        print(f"Verified existing smoke evaluation at {output}")
        return
    rows, assignments = [], []
    with TimedWorker() as worker:
        for name, (method, partition, method_settings) in jobs.items():
            for row, assignment in evaluate_records(bundle, records, partition, {name: method},
                                                     {name: method_settings}, {name: [seed]}, caps, worker):
                rows.append(row)
                if assignment is not None:
                    assignments.append({"method": name, "graph_id": row["graph_id"], "assignment": assignment,
                                        "checkpoint_sha256": row.get("checkpoint_sha256"), "eval_seed": seed,
                                        "split": args.split})
    summary = summarize(rows)
    columns = ["method", "attempted", "successful", "feasible", "infeasible_completed", "unavailable",
               "failed", "timed_out", "mean_objective", "mean_cut_ratio", "mean_imbalance", "mean_inference_seconds"]
    csv = []
    for method, s in summary.items():
        stats = s["successful_metrics"]
        csv.append([method, s["attempted"], s["successful"], s["feasible"], s["successful"] - s["feasible"],
                    s["unavailable"], s["failed"], s["timed_out"],
                    *(stats[metric]["across_graphs"]["mean"] for metric in
                      ("objective", "cut_ratio", "imbalance", "inference_seconds"))])
    publish_bundle(output, provenance, {"results.jsonl": jsonl_bytes(rows),
                                       "assignments.jsonl": jsonl_bytes(assignments),
                                       "summary.json": json_bytes(summary), "summary.csv": csv_bytes(columns, csv)})
    print(f"Saved {len(rows)} matched validation attempts to {output}")
    if any(row["status"] != "ok" for row in rows if "checkpoint_sha256" in row):
        raise SystemExit("At least one learned evaluation did not complete. See results.jsonl.")


if __name__ == "__main__":
    main()
