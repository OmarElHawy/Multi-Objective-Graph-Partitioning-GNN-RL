"""Prespecify cohorts, benchmark matched stacks, and execute the bounded pilot."""

import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from _dataset_cli import ROOT, dataset_parser, settings
from graph_partitioning.agents.pilot import digest, make_cohorts, protocol_core, source_identity, stack
from graph_partitioning.agents.training import TrainingRun
from graph_partitioning.data.serialization import json_bytes, json_hash

RESULTS = ROOT / "results/phase5a"
EXPERIMENTS = ROOT / "experiments/phase5a"
TEACHER = ROOT / "results/phase3/tuning/selection.json"
METHODS = ("graphsage_dqn", "mlp_dqn", "imitation")


def write_new(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(json_bytes(obj))


def run_summary(**kwargs):
    run = TrainingRun(root=ROOT, variant="full", teacher=TEACHER, **kwargs)
    print(run.run_id, flush=True)
    result = run.train()
    print({key: result[key] for key in ("status", "environment_steps", "learner_updates", "training_seconds")},
          flush=True)
    return result


def main():
    parser = dataset_parser(__doc__)
    parser.add_argument("stage", choices=("benchmark", "freeze", "pilot"))
    parser.add_argument("--device", choices=("cpu", "cuda"), nargs="+", default=["cpu", "cuda"])
    parser.add_argument("--benchmark-name", default="matched")
    args = parser.parse_args()
    experiment = settings(args.config)
    config_path = ROOT / args.config
    bundle = ROOT / experiment["phase1"]["dataset_path"]
    cohort, _, _ = make_cohorts(config_path, bundle)
    cohort_file = RESULTS / "cohort.json"
    if not cohort_file.exists():
        write_new(cohort_file, cohort)
    elif json.loads(cohort_file.read_bytes()) != cohort:
        raise ValueError("Frozen cohorts changed")
    core = protocol_core(config_path, cohort)
    options = core["configurations"]["phase5a"]["benchmark"]
    benchmark_file = RESULTS / f"benchmark-{args.benchmark_name}.json"
    protocol_file = RESULTS / "protocol.json"
    common = {"config_path": config_path, "bundle": bundle}
    if args.stage == "benchmark":
        if benchmark_file.exists():
            raise FileExistsError(benchmark_file)
        rows = []
        for profile_mode, repetitions in (("normal", options["normal_repetitions"]),
                                          ("detailed", options["detailed_repetitions"])):
            for repetition in range(repetitions):
                for device in args.device:
                    result = run_summary(**common, method="graphsage_dqn", preset="benchmark", seed=11,
                                         device=device, profile_mode=profile_mode, repetition=repetition,
                                         output=EXPERIMENTS / "benchmarks" / args.benchmark_name)
                    rows.append({**result, "profile_mode": profile_mode, "repetition": repetition})
        write_new(benchmark_file, {"stack": stack(), "device_available": torch.cuda.is_available(), "rows": rows})
    elif args.stage == "freeze":
        benchmark = json.loads(benchmark_file.read_bytes())
        grouped = {device: [r["training_seconds"] for r in benchmark["rows"] if
                            r["profile_mode"] == "normal" and r["device"] == device
                            and r["status"] == "completed"] for device in args.device}
        scores = {key: median(values) for key, values in grouped.items()
                  if len(values) == options["normal_repetitions"]}
        if not scores or benchmark["stack"] != stack():
            raise ValueError("No comparable, completed benchmarks on the current software stack")
        protocol = {**core, "device": min(scores, key=lambda key: (scores[key], key)), "stack": stack(),
                    "benchmark_sha256": digest(benchmark_file), "normal_benchmark_median_seconds": scores,
                    "teacher_sha256": digest(TEACHER), **source_identity(ROOT)}
        write_new(protocol_file, {**protocol, "protocol_sha256": json_hash(protocol)})
        print(protocol["device"], scores, flush=True)
    else:
        protocol = json.loads(protocol_file.read_bytes())
        cap = experiment["budgets"]["pilot"]["total_seconds"]
        ledger = EXPERIMENTS / "ledger.jsonl"
        ledger.parent.mkdir(parents=True, exist_ok=True)
        attempts = [json.loads(line) for line in ledger.read_bytes().splitlines()] if ledger.exists() else []
        if any(entry["protocol_sha256"] != protocol["protocol_sha256"] for entry in attempts):
            raise ValueError("Pilot ledger belongs to another protocol")
        used = sum(entry["charged_seconds"] for entry in attempts)
        done = {(r["method"], r["seed"]) for r in attempts if r["status"] == "completed"}
        for method in METHODS:
            for seed in protocol["training_seeds"]:
                if (method, seed) in done:
                    continue
                if used >= cap:
                    raise TimeoutError("Cumulative pilot budget exhausted")
                attempt = sum(r["method"] == method and r["seed"] == seed for r in attempts)
                # Preserve each attempt even if a run from the same seed is restarted.
                output = EXPERIMENTS if attempt == 0 else EXPERIMENTS / f"restart-{attempt}"
                start = perf_counter()
                try:
                    result = run_summary(**common, method=method, preset="pilot", seed=seed,
                                         device=protocol["device"], protocol=protocol_file,
                                         output=output, remaining_seconds=cap - used)
                except (Exception, KeyboardInterrupt):
                    result = {"method": method, "seed": seed, "status": "failed"}
                    raise
                finally:
                    charged = perf_counter() - start
                    used += charged
                    with ledger.open("ab") as stream:
                        stream.write(json_bytes({"method": method, "seed": seed, "status": result["status"],
                                                 "run_id": result.get("run_id"), "charged_seconds": charged,
                                                 "protocol_sha256": protocol["protocol_sha256"]}))


if __name__ == "__main__":
    main()
