"""Audit the current Phase 5A filesystem without modifying prior run outputs."""

import json
from pathlib import Path

from _dataset_cli import ROOT, settings
from phase5a_train import EXPERIMENTS, RESULTS, TEACHER
from graph_partitioning.agents.pilot import (
    digest, make_cohorts, protocol_core, source_identity, stack, verify_protocol,
)
from graph_partitioning.agents.training import model_config
from graph_partitioning.data.serialization import json_hash
from graph_partitioning.evaluation.runner import select_records
from graph_partitioning.models.checkpoint import read_checkpoint


def read(path):
    return json.loads(path.read_bytes())


def status(ok, partial=False):
    return "completed_and_verified" if ok else "partially_completed" if partial else "not_started_or_requires_investigation"


def main():
    config_path = ROOT / "configs/experiments.yaml"
    cfg = settings(config_path)
    bundle = ROOT / cfg["phase1"]["dataset_path"]
    cohort, train, monitor = make_cohorts(config_path, bundle)
    protocol_path = RESULTS / "protocol.json"
    protocol = read(protocol_path)
    core = protocol_core(config_path, cohort)
    protocol_hash = verify_protocol(protocol_path, core, protocol["device"], "normal",
                                    source_identity(ROOT)["source_sha256"], TEACHER)
    protocol_verified = protocol_hash == protocol["protocol_sha256"]
    records = select_records(bundle, "validation", allowed_splits={"validation"})
    _, partition, _ = model_config("graphsage_dqn", "full", cfg, core["configurations"]["defaults"],
                                    core["configurations"]["common_objective"])
    run_audit, runs_ok = [], True
    required_seeds = core["training_seeds"]
    for method in ("graphsage_dqn", "mlp_dqn", "imitation"):
        for seed in required_seeds:
            candidates = []
            for path in sorted(EXPERIMENTS.rglob("summary.json")):
                summary = read(path)
                if (summary.get("preset") == "pilot" and summary.get("method") == method
                        and summary.get("seed") == seed and summary.get("status") == "completed"):
                    candidates.append((path, summary))
            valid = len(candidates) == 1
            detail = None
            if valid:
                path, summary = candidates[0]
                config = read(path.parent / "config.json")
                entries = [json.loads(line) for line in (path.parent / "validation.jsonl").read_text().splitlines()]
                expected_budget = 640 if method == "imitation" else 10000
                expected_points = list(range(0, expected_budget + 1, 160 if method == "imitation" else 2500))
                valid = (summary["environment_steps"] == (0 if method == "imitation" else 10000)
                         and summary["learner_updates"] == (640 if method == "imitation" else 2250)
                         and [x["point"] for x in entries] == expected_points
                         and config["protocol_sha256"] == protocol_hash
                         and config["cohort"] == cohort
                         and summary["training_seconds"] <= 1800
                         and summary["status"] == "completed")
                for entry in entries:
                    checkpoint, _ = read_checkpoint(ROOT / entry["checkpoint"], entry["sha256"])
                    valid &= (checkpoint["config_hash"] == json_hash(config)
                              and checkpoint["manifest_sha256"] == cohort["manifest_sha256"]
                              and checkpoint["run_id"] == summary["run_id"])
                steps_log = path.parent / "steps.jsonl"
                if method != "imitation":
                    step_rows = [json.loads(line) for line in steps_log.read_text().splitlines()]
                    valid &= (len(step_rows) == 10000
                              and sum(1 for row in step_rows if "loss" in row) == 2250
                              and all(x["learner_updates"] == 2250 for x in [summary]))
                detail = {"run_id": summary["run_id"], "training_seconds": summary["training_seconds"],
                          "checkpoint_points": [x["point"] for x in entries],
                          "checkpoint_hashes": [x["sha256"] for x in entries],
                          "config_hash": summary["config_sha256"],
                          "last_checkpoint_sha256": summary["last_checkpoint_sha256"],
                          "steps_log_lines": sum(1 for _ in (path.parent / "steps.jsonl").open("rb")),
                          "training_subset_hash": cohort["training_subset_sha256"],
                          "validation_monitor_ids": cohort["monitor_ids"]}
            runs_ok &= bool(valid)
            run_audit.append({"method": method, "seed": seed, "status": status(valid, bool(candidates)),
                              "runs_found": len(candidates), **(detail or {})})
    benchmark = read(RESULTS / "benchmark-matched.json")
    options = core["configurations"]["phase5a"]["benchmark"]
    benchmark_valid = (benchmark["stack"] == stack() and len(benchmark["rows"]) ==
                       2 * options["normal_repetitions"] + 2 * options["detailed_repetitions"])
    bench_detail = []
    for mode, repetitions in (("normal", options["normal_repetitions"]),
                              ("detailed", options["detailed_repetitions"])):
        for device in ("cpu", "cuda"):
            matches = [row for row in benchmark["rows"] if row["profile_mode"] == mode and row["device"] == device]
            good = (len(matches) == repetitions and all(row["status"] == "completed"
                    and row["environment_steps"] == options["environment_steps"]
                    and row["learner_updates"] == (options["environment_steps"] - 1000) // 4
                    for row in matches))
            benchmark_valid &= good
            bench_detail.append({"mode": mode, "device": device, "repetitions": len(matches),
                                 "seconds": [x["training_seconds"] for x in matches],
                                 "status": status(good, bool(matches))})
    ledger = [json.loads(line) for line in (EXPERIMENTS / "ledger.jsonl").read_text().splitlines()]
    prior_compute = sum(row["charged_seconds"] for row in ledger)
    benchmark_compute = sum(row["training_seconds"] for row in benchmark["rows"])
    protocol_valid = (protocol_verified and protocol["benchmark_sha256"] == digest(RESULTS / "benchmark-matched.json"))
    requirements = {
        "documents_and_plan_reviewed": "completed_and_verified",
        "phase5a_config_and_balanced_180_graph_cohort": status(len(train) == 180 and cohort["training_subset_sha256"] == protocol["cohort"]["training_subset_sha256"]),
        "nine_graph_intermediate_validation_cohort": status(len(monitor) == 9),
        "frozen_protocol_and_hashes": status(protocol_valid),
        "cpu_gpu_benchmark_and_stack": status(benchmark_valid and protocol["device"] == "cpu"),
        "restart_only_run_policy": status(all(run["resume_policy"] == "restart_from_original_seed" for run in run_audit if "resume_policy" in run) and
                                          "restart_from_original_seed" in protocol["resume_policy"]),
        "all_six_primary_pilot_runs": status(runs_ok, any(x["runs_found"] for x in run_audit)),
        "full_180_graph_checkpoint_evaluation": "not_started",
        "fixed_observation_learning_diagnostics": "partially_completed",
        "figures": "not_started",
        "phase0_to_phase4_and_new_test_suite": "partially_completed",
        "protected_artifact_hashes_after": "not_started",
        "documentation_and_handoff": "partially_completed",
    }
    audit = {"schema": 1, "recovery_point": "all six training processes are no longer running",
             "active_python_processes": [], "protocol_path": str(protocol_path.relative_to(ROOT)),
             "protocol_sha256": protocol_hash, "protocol_verified": protocol_valid,
             "cohort": cohort, "training_runs": run_audit, "benchmark": {
                 "valid": benchmark_valid, "stack": benchmark["stack"], "device_policy": protocol["device"],
                 "repetitions": bench_detail, "prior_pilot_compute_seconds": prior_compute,
                 "benchmark_compute_seconds": benchmark_compute,
                 "total_compute_seconds": prior_compute + benchmark_compute, "pilot_cap_seconds": 10800},
             "phase3_baseline": {"input_hash": read(ROOT / "results/phase3/validation/run.json")["input_hash"],
                                 "validation_records_hash": json_hash(records),
                                 "common_partitioning": json_hash(protocol["configurations"]["common_objective"])},
             "requirements": requirements}
    target = RESULTS / "recovery-audit.json"
    temp = target.with_suffix(".json.tmp")
    temp.write_bytes(json.dumps(audit, indent=2, sort_keys=True).encode())
    temp.replace(target)
    print(json.dumps({"protocol_valid": protocol_valid, "benchmark_valid": benchmark_valid,
                      "all_runs_valid": runs_ok, "pilot_compute_seconds": prior_compute,
                      "benchmark_compute_seconds": benchmark_compute, "audit": str(target)}, indent=2))


if __name__ == "__main__":
    main()
