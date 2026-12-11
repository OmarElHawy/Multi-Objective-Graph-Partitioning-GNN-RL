"""Execute the frozen Phase 5D 20-run matrix sequentially with restart-only recovery."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from _dataset_cli import ROOT
from graph_partitioning.agents.phase5d import (expected_dqn_updates, phase5d_run_matrix,
                                               read_phase5d_config, verify_phase5d_protocol)
from graph_partitioning.data.serialization import json_bytes


RESULTS = ROOT / "results/phase5d"
EXPERIMENTS = ROOT / "experiments/phase5d"
LEDGER = RESULTS / "compute-ledger.jsonl"
HANDOFF = ROOT / "PHASE5D_HANDOFF.md"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(json_bytes(value))
    temp.replace(path)


def append_ledger(row: dict) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("ab") as stream:
        stream.write(json_bytes(row))


def ledger_rows() -> list[dict]:
    if not LEDGER.exists():
        return []
    return [json.loads(line) for line in LEDGER.read_text(encoding="utf-8").splitlines() if line.strip()]


def training_seconds(rows: list[dict]) -> float:
    return sum(float(row.get("actual_wall_seconds", 0)) for row in rows
               if row.get("task") == "training" and row.get("event") == "finished")


def run_root(variant: str, seed: int) -> Path:
    return EXPERIMENTS / "runs" / variant / f"seed-{seed}"


def run_records(variant: str, seed: int, protocol_hash: str) -> list[tuple[Path, dict]]:
    root = run_root(variant, seed)
    records = []
    if root.exists():
        for path in root.rglob("summary.json"):
            summary = json.loads(path.read_bytes())
            if (summary.get("preset") == "phase5d" and summary.get("protocol_sha256") == protocol_hash
                    and summary.get("phase5d_variant") == variant and int(summary.get("seed", -1)) == seed):
                records.append((path, summary))
    return records


def completed_run(variant: str, seed: int, protocol: dict) -> tuple[Path, dict] | None:
    matches = [(path, row) for path, row in run_records(variant, seed, protocol["protocol_sha256"])
               if row.get("status") == "completed"]
    if len(matches) > 1:
        raise RuntimeError(f"Multiple completed attempts exist for {variant}/seed-{seed}")
    if not matches:
        return None
    path, summary = matches[0]
    if (summary.get("environment_steps") != 30000 or summary.get("learner_updates") != 7250
            or summary.get("expected_learner_updates") != expected_dqn_updates(30000)
            or len(summary.get("target_syncs", [])) != 14
            or summary.get("validation_points") != 7
            or summary.get("training_graph_pool_size") != 900
            or summary.get("initial_parameter_sha256") != protocol["initial_model_hashes"][str(seed)]
            or summary.get("mask_overload") != protocol["variant_configurations"][variant]["mask_overload"]):
        raise RuntimeError(f"Existing completed run has invalid protocol counters or variant metadata: {path}")
    return path, summary


def next_attempt(variant: str, seed: int) -> int:
    root = run_root(variant, seed)
    ids = []
    if root.exists():
        for path in root.glob("attempt-*"):
            try:
                ids.append(int(path.name.removeprefix("attempt-")))
            except ValueError:
                continue
    return max(ids, default=0) + 1


def matrix_rows(protocol: dict) -> list[dict]:
    rows = []
    for item in protocol["run_matrix"]:
        entry = {**item, "status": "pending", "attempt": "", "run_id": "",
                 "environment_steps": 0, "learner_updates": 0, "training_seconds": 0.0}
        found = completed_run(item["variant"], int(item["seed"]), protocol)
        if found:
            path, summary = found
            attempt = path.parents[1].name
            entry.update(status="completed", attempt=attempt, run_id=summary["run_id"],
                         environment_steps=summary["environment_steps"],
                         learner_updates=summary["learner_updates"],
                         training_seconds=summary["training_seconds"])
        else:
            previous = run_records(item["variant"], int(item["seed"]), protocol["protocol_sha256"])
            if previous:
                latest = max(previous, key=lambda pair: pair[0].stat().st_mtime)[1]
                entry.update(status=latest.get("status", "incomplete"),
                             environment_steps=latest.get("environment_steps", 0),
                             learner_updates=latest.get("learner_updates", 0),
                             training_seconds=latest.get("training_seconds", 0.0))
        rows.append(entry)
    return rows


def write_handoff(protocol: dict, current_task: str, next_action: str,
                  *, current_run: str | None = None, callback_error: str | None = None) -> None:
    """Publish progress defensively; UI/reporting errors never abort a valid training subprocess."""
    try:
        matrix = matrix_rows(protocol)
        completed = [f"{row['variant']}-seed-{row['seed']}" for row in matrix if row["status"] == "completed"]
        pending = [f"{row['variant']}-seed-{row['seed']}" for row in matrix if row["status"] != "completed"]
        spent = training_seconds(ledger_rows())
        fields = ["variant", "seed", "status", "attempt", "run_id", "environment_steps",
                  "learner_updates", "training_seconds"]
        path = RESULTS / "run-matrix.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.with_suffix(".csv.tmp").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(matrix)
        path.with_suffix(".csv.tmp").replace(path)
        state = {"protocol_sha256": protocol["protocol_sha256"], "updated_utc": now(),
                 "completed_run_ids": completed, "pending_run_ids": pending,
                 "current_task": current_task, "current_run": current_run,
                 "exact_next_action": next_action, "training_compute_seconds": spent,
                 "training_compute_cap_seconds": protocol["compute_caps"]["aggregate_training_seconds"],
                 "progress_callback_error": callback_error, "known_blockers": []}
        atomic_json(RESULTS / "handoff-state.json", state)
        text = f"""# Phase 5D handoff

## Frozen protocol

- Protocol: `results/phase5d/protocol.json`
- SHA-256: `{protocol['protocol_sha256']}`
- Scope: 20 runs, four GraphSAGE-DQN ablations, five seeds.
- Per run: 30,000 environment steps, 7,250 learner updates, CPU with two threads.
- Resume policy: restart incomplete attempts from the original seed.

## Current task

{current_task}

Exact next action: {next_action}

Current run: {current_run or 'none'}.

Training compute consumed: {spent:.1f} / {protocol['compute_caps']['aggregate_training_seconds']} seconds.

Progress callback error: {callback_error or 'none; callback failures do not abort training'}.

Completed runs: {', '.join(completed) if completed else 'none'}.

Pending or incomplete runs: {', '.join(pending) if pending else 'none'}.

Detailed state: `results/phase5d/handoff-state.json`.
"""
        tmp = HANDOFF.with_suffix(".md.tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(HANDOFF)
    except Exception as error:
        failure = f"{type(error).__name__}: {error}"
        append_ledger({"event": "progress_callback_error", "task": "reporting",
                       "error": failure, "utc": now(),
                       "note": "Progress callback failure is isolated from the active training child."})
        if callback_error is None:
            try:
                atomic_json(RESULTS / "progress-callback-error.json", {"error": failure, "utc": now()})
            except OSError:
                pass


def terminate_process_tree(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False, timeout=15)
    else:
        process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def execute(item: dict, attempt: int, protocol: dict, allowance: float) -> dict:
    variant, seed = item["variant"], int(item["seed"])
    log_dir = EXPERIMENTS / "driver-logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{variant}-seed-{seed}-attempt-{attempt:02d}.log"
    command = [sys.executable, str(ROOT / "scripts/phase5d_train.py"), "--variant", variant,
               "--seed", str(seed), "--attempt", str(attempt), "--max-seconds", f"{allowance:.3f}"]
    started = time.perf_counter()
    append_ledger({"event": "started", "task": "training", "variant": variant, "seed": seed,
                   "attempt": attempt, "started_utc": now(), "protocol_sha256": protocol["protocol_sha256"],
                   "command": [Path(command[0]).name, *command[1:]],
                   "console_log": log_path.relative_to(ROOT).as_posix(), "max_seconds": allowance})
    with log_path.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        last_report = 0.0
        interrupted = False
        try:
            while process.poll() is None:
                elapsed = time.perf_counter() - started
                if elapsed - last_report >= 30:
                    message = None
                    try:
                        write_handoff(protocol, f"Training {variant} seed {seed}",
                                      "Continue the current bounded attempt until completion or its time cap.",
                                      current_run=f"{variant}-seed-{seed}-attempt-{attempt:02d}")
                    except Exception as error:  # defensive against future callback adapters
                        message = f"{type(error).__name__}: {error}"
                    print(json.dumps({"event": "run_progress", "variant": variant, "seed": seed,
                                      "attempt": attempt, "elapsed_seconds": round(elapsed, 1),
                                      "callback_error": message}), flush=True)
                    last_report = elapsed
                time.sleep(1)
        except KeyboardInterrupt:
            interrupted = True
            terminate_process_tree(process)
        except BaseException:
            terminate_process_tree(process)
            raise
        return_code = process.returncode
    elapsed = time.perf_counter() - started
    matching = [(path, summary) for path, summary in run_records(
        variant, seed, protocol["protocol_sha256"]) if f"attempt-{attempt:02d}" in str(path)]
    summary = matching[-1][1] if matching else None
    status = "interrupted" if interrupted else summary.get("status") if summary else "failed" if return_code else "unknown"
    result = {"event": "finished", "task": "training", "variant": variant, "seed": seed,
              "attempt": attempt, "finished_utc": now(), "status": status, "return_code": return_code,
              "actual_wall_seconds": elapsed, "protocol_sha256": protocol["protocol_sha256"],
              "run_id": summary.get("run_id") if summary else None,
              "environment_steps": summary.get("environment_steps") if summary else None,
              "learner_updates": summary.get("learner_updates") if summary else None,
              "console_log": log_path.relative_to(ROOT).as_posix()}
    append_ledger(result)
    write_handoff(protocol, f"Finished {variant} seed {seed} attempt {attempt}: {status}",
                  "Continue with the next pending matrix entry, or restart this run from its original seed if incomplete.")
    return result


def main() -> None:
    protocol = verify_phase5d_protocol(RESULTS / "protocol.json", ROOT)
    config = read_phase5d_config(ROOT)
    matrix = phase5d_run_matrix(config)
    spent = training_seconds(ledger_rows())
    cap = protocol["compute_caps"]["aggregate_training_seconds"]
    write_handoff(protocol, "Preparing sequential Phase 5D run matrix",
                  "Skip completed runs and launch the next pending run with a fresh original-seed attempt.")
    for item in matrix:
        variant, seed = item["variant"], int(item["seed"])
        if completed_run(variant, seed, protocol):
            continue
        remaining = cap - training_seconds(ledger_rows())
        if remaining <= 0:
            write_handoff(protocol, "Aggregate training compute cap reached",
                          "Stop here; do not exceed the approved 24-hour training compute limit.")
            break
        allowance = min(config["dqn"]["max_seconds_per_run"], remaining)
        attempt = next_attempt(variant, seed)
        result = execute(item, attempt, protocol, allowance)
        if result["status"] != "completed":
            print(json.dumps({"event": "run_incomplete", **result}), flush=True)
        spent = training_seconds(ledger_rows())
        if spent >= cap:
            break
    write_handoff(protocol, "Training matrix pass finished", "Evaluate only completed candidate checkpoints on the frozen validation cohort.")
    print(json.dumps({"event": "matrix_status", "training_compute_seconds": spent,
                      "training_compute_cap_seconds": cap,
                      "completed_runs": sum(row["status"] == "completed" for row in matrix_rows(protocol)),
                      "total_runs": len(matrix)}), flush=True)


if __name__ == "__main__":
    main()
