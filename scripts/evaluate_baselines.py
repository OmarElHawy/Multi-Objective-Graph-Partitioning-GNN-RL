"""Tune Greedy on validation or evaluate frozen Phase 3 classical baselines."""

import json
from dataclasses import asdict
from pathlib import Path

from graph_partitioning.baselines import CLASSICAL_METHODS
from graph_partitioning.baselines.common import PartitionConfig
from graph_partitioning.data.preprocess import csv_bytes, load_config
from graph_partitioning.data.serialization import json_bytes, json_hash
from graph_partitioning.evaluation.objective import ObjectiveWeights
from graph_partitioning.evaluation.runner import (
    PHASE3_SPLITS, TimedWorker, evaluate_records, existing_bundle, jsonl_bytes,
    publish_bundle, select_records,
)
from graph_partitioning.evaluation.statistics import METRICS, rank_greedy_candidates, summarize

from _dataset_cli import ROOT, dataset_parser, settings

PHASE3_ROOT = Path("results/phase3")


def _summary_csv(summary: dict) -> bytes:
    fields = ["method", "scope", "attempted", "successful", "feasible", "feasibility_rate",
              "graph_count", "failed", "timed_out", "unavailable"]
    fields += [f"{metric}_{key}" for metric in METRICS for key in ("mean", "sd", "n")]
    rows = []
    for method, stats in summary.items():
        for scope in ("successful", "feasible_only"):
            metrics = stats[f"{scope}_metrics"]
            count = stats[f"{scope.removesuffix('_only')}_graphs"]
            rows.append([method, scope, stats["attempted"], stats["successful"],
                         stats["feasible"], stats["feasibility_rate"], count,
                         stats["failed"], stats["timed_out"], stats["unavailable"],
                         *[metrics[m]["across_graphs"][k] for m in METRICS for k in ("mean", "sd", "n")]])
    return csv_bytes(fields, rows)


def _common_config(experiment_path: Path, experiment: dict) -> PartitionConfig:
    directory = experiment_path.parent
    defaults = load_config(directory / experiment["defaults"])
    common = load_config(directory / experiment["evaluation"]["common_objective_config"])
    if not defaults["environment"]["enforce_nonempty"]:
        raise ValueError("Baselines require nonempty partitions")
    return PartitionConfig(defaults["problem"]["partitions"], defaults["problem"]["capacity_tolerance"],
                           ObjectiveWeights(**common["objective"]), defaults["environment"]["node_order"],
                           defaults["environment"]["mask_overload"])


def _run_tuning(bundle: Path, records: list, cfg: PartitionConfig, plan: dict,
                provenance: dict, seed: int, caps: dict, output: Path) -> None:
    grid = plan["greedy"]["coefficient_grid"]
    if existing_bundle(output, provenance):
        print(f"Verified existing Greedy tuning bundle at {output}")
        return
    rows = []
    with TimedWorker() as worker:
        for coefficient in grid:
            results = evaluate_records(bundle, records, cfg, {"greedy": CLASSICAL_METHODS["greedy"]},
                                       {"greedy": {"coefficient": coefficient}}, {"greedy": [seed]}, caps, worker)
            rows.extend(row for row, _ in results)
    ranking = rank_greedy_candidates(rows)
    winner = ranking[0]
    selection = {"source_split": "validation", "dataset_hash": provenance["dataset_hash"],
                 "tuning_input_hash": json_hash(provenance), "selection_order": plan["greedy"]["selection_order"],
                 "coefficient": winner["coefficient"], "candidates": ranking}
    publish_bundle(output, provenance, {"results.jsonl": jsonl_bytes(rows),
                                       "selection.json": json_bytes(selection)})
    print(f"Selected Greedy coefficient {winner['coefficient']:g} from {len(rows)} validation attempts")


def _run_evaluation(bundle: Path, records: list, cfg: PartitionConfig, methods: dict,
                    method_settings: dict, seeds: dict, caps: dict, provenance: dict, output: Path) -> None:
    if existing_bundle(output, provenance):
        print(f"Verified existing baseline results at {output}")
        return
    rows, assignments = [], []
    with TimedWorker() as worker:
        for row, assignment in evaluate_records(bundle, records, cfg, methods, method_settings, seeds, caps, worker):
            rows.append(row)
            if assignment is not None:
                assignments.append({**{key: row[key] for key in ("method", "graph_id", "split", "eval_seed",
                                                                "config_hash", "feasible")},
                                    "assignment": assignment})
    summary = summarize(rows)
    publish_bundle(output, provenance, {"results.jsonl": jsonl_bytes(rows),
                                       "assignments.jsonl": jsonl_bytes(assignments),
                                       "summary.json": json_bytes(summary),
                                       "summary.csv": _summary_csv(summary)})
    print(f"Saved {len(rows)} {provenance['split']} attempts and {len(assignments)} assignments to {output}")


def main() -> None:
    parser = dataset_parser(__doc__)
    parser.add_argument("--baseline-config", type=Path, default=Path("configs/baselines.yaml"))
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--split", choices=sorted(PHASE3_SPLITS), default="validation")
    parser.add_argument("--methods", nargs="+", choices=CLASSICAL_METHODS)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--tune-greedy", action="store_true")
    parser.add_argument("--greedy-selection", type=Path, default=PHASE3_ROOT / "tuning" / "selection.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.tune_greedy and (args.split != "validation" or args.methods):
        parser.error("--tune-greedy uses Greedy and the full validation split")

    experiment = settings(args.config)
    plan = load_config(ROOT / args.baseline_config)
    cfg = _common_config(ROOT / args.config, experiment)
    bundle = ROOT / (args.dataset or experiment["phase1"]["dataset_path"])
    records = select_records(bundle, args.split, allowed_splits=PHASE3_SPLITS, representative=args.split == "train")
    caps = experiment["budgets"]["inference_seconds"]
    eval_seeds = args.seeds or plan["evaluation_seeds"]
    if not eval_seeds or len(set(eval_seeds)) != len(eval_seeds) or any(seed < 0 for seed in eval_seeds):
        parser.error("Evaluation seeds must be unique nonnegative integers")
    provenance = {"schema": 1, "scope": "phase3_preliminary", "split": args.split,
                  "dataset_hash": json_hash(records), "partitioning": asdict(cfg), "inference_caps": caps}
    if args.tune_greedy:
        output = ROOT / (args.output or PHASE3_ROOT / "tuning")
        provenance.update(greedy_tuning=plan["greedy"], seed=eval_seeds[0])
        _run_tuning(bundle, records, cfg, plan, provenance, eval_seeds[0], caps, output)
        return

    names = args.methods or plan["methods"]
    if len(set(names)) != len(names):
        parser.error("Each method may be selected once")
    methods = {name: CLASSICAL_METHODS[name] for name in names}
    coefficient = None
    if "greedy" in methods:
        if args.split == "validation":
            selection_path = ROOT / args.greedy_selection
            selection = json.loads(selection_path.read_bytes())
            expected = {**provenance, "greedy_tuning": plan["greedy"], "seed": eval_seeds[0]}
            if (selection["source_split"] != "validation" or selection["dataset_hash"] != provenance["dataset_hash"]
                    or selection["tuning_input_hash"] != json_hash(expected)
                    or not existing_bundle(selection_path.parent, expected)):
                parser.error("Greedy selection does not match these validation inputs")
            coefficient = selection["coefficient"]
        else:
            coefficient = plan["greedy"]["coefficient_grid"][0]
    options = {"random_feasible": {}, "greedy": {"coefficient": coefficient},
               "kernighan_lin": plan["kernighan_lin"], "metis": plan["metis"]}
    method_settings = {name: options[name] for name in names}
    seeds = {name: (eval_seeds[:1] if name == "greedy" else eval_seeds) for name in names}
    provenance.update(method_settings=method_settings, evaluation_seeds=seeds)
    output = ROOT / (args.output or PHASE3_ROOT / args.split)
    _run_evaluation(bundle, records, cfg, methods, method_settings, seeds, caps, provenance, output)


if __name__ == "__main__":
    main()
