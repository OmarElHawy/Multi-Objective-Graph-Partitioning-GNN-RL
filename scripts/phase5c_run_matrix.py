"""Run the frozen ten-run Phase 5C matrix sequentially and restart only incomplete runs."""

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
from graph_partitioning.agents.phase5c import read_phase5c_config, verify_phase5c_protocol
from graph_partitioning.data.serialization import json_bytes


RESULTS = ROOT / "results/phase5c"
EXPERIMENTS = ROOT / "experiments/phase5c"
LEDGER = RESULTS / "compute-ledger.jsonl"
HANDOFF = ROOT / "PHASE5C_HANDOFF.md"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_ledger(row: dict) -> None:
    with LEDGER.open("ab") as stream:
        stream.write(json_bytes(row))


def ledger_rows() -> list[dict]:
    return [json.loads(line) for line in LEDGER.read_text(encoding="utf-8").splitlines() if line.strip()]


def spent_seconds(rows: list[dict]) -> float:
    return sum(float(row.get("actual_wall_seconds", 0)) for row in rows
               if row.get("event") in {"finished", "recovered_incomplete"}
               and row.get("task", "training") == "training")


def recover_starts(rows: list[dict], protocol_hash: str) -> list[dict]:
    started, finished = {}, set()
    superseded_hashes = {row.get("superseded_protocol_sha256") for row in rows
                         if row.get("event") == "protocol_superseded"}
    for row in rows:
        if row.get("protocol_sha256") != protocol_hash:
            if row.get("event") == "protocol_frozen":
                continue
            if row.get("protocol_sha256") not in superseded_hashes:
                raise ValueError("Compute ledger contains a different Phase 5C protocol")
        key = row.get("variant"), row.get("seed"), row.get("attempt")
        if row.get("event") == "started":
            started[key] = row
        elif row.get("event") in {"finished", "recovered_incomplete"}:
            finished.add(key)
    stamp = datetime.now(timezone.utc)
    for key, row in started.items():
        if key in finished:
            continue
        elapsed = max(0.0, (stamp - datetime.fromisoformat(row["started_utc"])).total_seconds())
        append_ledger({"event": "recovered_incomplete", "task": "training", "variant": key[0],
                       "seed": key[1], "attempt": key[2], "status": "interrupted_or_host_stopped",
                       "actual_wall_seconds": elapsed, "protocol_sha256": protocol_hash,
                       "recovered_utc": stamp.isoformat(),
                       "note": "Run remains incomplete; a retry must restart from its original seed."})
    return ledger_rows()


def run_records(variant: str, seed: int, protocol_hash: str) -> list[tuple[Path, dict]]:
    root = EXPERIMENTS / "runs" / variant / f"seed-{seed}"
    found = []
    if root.exists():
        for path in root.rglob("summary.json"):
            summary = json.loads(path.read_bytes())
            if (summary.get("preset") == "phase5c" and summary.get("protocol_sha256") == protocol_hash
                    and summary.get("phase5c_variant") == variant and int(summary.get("seed", -1)) == seed):
                found.append((path, summary))
    return found


def completed_summary(variant: str, seed: int, protocol: dict) -> tuple[Path, dict] | None:
    rows = [(path, summary) for path, summary in run_records(variant, seed, protocol["protocol_sha256"])
            if summary.get("status") == "completed"]
    if len(rows) > 1:
        raise RuntimeError(f"More than one completed run exists for {variant}/seed-{seed}")
    if rows:
        path, summary = rows[0]
        options = read_phase5c_config(ROOT)
        if (summary["environment_steps"] != options["dqn"]["environment_steps_per_seed"]
                or summary["learner_updates"] != options["dqn"]["expected_learner_updates"]
                or summary["initial_parameter_sha256"] != protocol["initial_model_hashes"][str(seed)]):
            raise RuntimeError(f"Existing completed run counters or initialization hash are invalid: {path}")
        return path, summary
    return None


def write_handoff(protocol: dict, current_task: str, next_action: str, *, current_run: str | None = None) -> None:
    matrix = []
    completed = []
    pending = []
    for item in protocol["run_matrix"]:
        variant, seed = item["variant"], item["seed"]
        entry = {**item, "status": "pending", "run_id": "", "environment_steps": 0,
                 "learner_updates": 0, "training_seconds": 0.0}
        found = completed_summary(variant, seed, protocol)
        if found:
            summary_path, summary = found
            attempt_directory = summary_path.parents[1].name
            if not attempt_directory.startswith("attempt-"):
                raise ValueError(f"Completed run is missing its attempt directory: {summary_path}")
            attempt = attempt_directory.removeprefix("attempt-")
            entry.update(status="completed", run_id=summary["run_id"],
                         attempt=attempt,
                         environment_steps=summary["environment_steps"],
                         learner_updates=summary["learner_updates"], training_seconds=summary["training_seconds"])
            completed.append(f"{variant}-seed-{seed}")
        else:
            pending.append(f"{variant}-seed-{seed}")
        matrix.append(entry)
    matrix_path = RESULTS / "run-matrix.csv"
    with matrix_path.open("w", newline="", encoding="utf-8") as stream:
        fields = ["variant", "seed", "status", "attempt", "run_id", "environment_steps", "learner_updates",
                  "training_seconds"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for entry in matrix:
            writer.writerow({**entry, "attempt": entry.get("attempt", 0)})
    spent = spent_seconds(ledger_rows())
    state = {"protocol_sha256": protocol["protocol_sha256"], "updated_utc": now(),
             "completed_run_ids": completed, "pending_run_ids": pending,
             "current_task": current_task, "current_run": current_run,
             "exact_next_action": next_action, "training_compute_seconds": spent,
             "compute_cap_seconds": protocol["compute_caps"]["aggregate_seconds"],
             "known_blockers": []}
    tmp = RESULTS / "handoff-state.json.tmp"
    tmp.write_bytes(json_bytes(state))
    tmp.replace(RESULTS / "handoff-state.json")
    text = f"""# Phase 5C handoff

## Frozen protocol

- Protocol: `results/phase5c/protocol.json`
- Protocol SHA-256: `{protocol['protocol_sha256']}`
- Phase 5B protocol SHA-256: `{protocol['phase5b_protocol_sha256']}`
- Pool/cohort: 900 train graphs, 180 validation graphs.
- Variants: `graphsage_double_dqn`, `graphsage_label_swap`.
- Budget per run: 30,000 environment steps; 7,250 learner updates.
- Device: CPU, {protocol['device_policy']['cpu_threads']} threads.
- Resume policy: restart incomplete runs from the original seed; no checkpoint resume.

## Current task

{current_task}

Exact next action: {next_action}

Current run: {current_run or 'none'}.

Training compute consumed: {spent:.1f} / {protocol['compute_caps']['aggregate_seconds']} seconds.

## Run matrix

Completed: {', '.join(completed) if completed else 'none'}.

Pending: {', '.join(pending) if pending else 'none'}.

Detailed state: `results/phase5c/handoff-state.json`.

"""
    temp = HANDOFF.with_suffix(".md.tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(HANDOFF)


def terminate_process_tree(process: subprocess.Popen) -> None:
    """Stop the complete training process tree, including the Windows Python launcher child."""
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       check=False, timeout=15)
    else:
        process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def execute(variant: str, seed: int, attempt: int, protocol: dict, allowance: float) -> dict:
    log_dir = EXPERIMENTS / "driver-logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{variant}-seed-{seed}-attempt-{attempt:02d}.log"
    command = [sys.executable, str(ROOT / "scripts/phase5c_train.py"), "--variant", variant,
               "--seed", str(seed), "--attempt", str(attempt), "--max-seconds", f"{allowance:.3f}"]
    started = time.perf_counter()
    append_ledger({"event": "started", "task": "training", "variant": variant, "seed": seed,
                   "attempt": attempt, "started_utc": now(), "protocol_sha256": protocol["protocol_sha256"],
                   "command": [Path(command[0]).name, *command[1:]],
                   "console_log": log_path.relative_to(ROOT).as_posix(), "max_seconds": allowance})
    with log_path.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        last_report = 0
        interrupted = False
        try:
            while process.poll() is None:
                elapsed = time.perf_counter() - started
                if elapsed - last_report >= 30:
                    print(json.dumps({"event": "run_progress", "variant": variant, "seed": seed,
                                      "attempt": attempt, "elapsed_seconds": round(elapsed, 1)}), flush=True)
                    write_handoff(protocol, f"Training {variant} seed {seed}",
                                  f"Continue the current run until it finishes or reaches its cap.",
                                  current_run=f"{variant}-seed-{seed}-attempt-{attempt:02d}")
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
    records = run_records(variant, seed, protocol["protocol_sha256"])
    matching = [(path, summary) for path, summary in records if f"attempt-{attempt:02d}" in str(path)]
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
    print(json.dumps(result, sort_keys=True), flush=True)
    return result


def main() -> None:
    protocol = verify_phase5c_protocol(RESULTS / "protocol.json", ROOT)
    options = read_phase5c_config(ROOT)
    rows = recover_starts(ledger_rows(), protocol["protocol_sha256"])
    spent = spent_seconds(rows)
    matrix = protocol["run_matrix"]
    write_handoff(protocol, "Sequential Phase 5C training matrix",
                  "Start or skip the next variant/seed after verifying its existing artifacts.")
    for item in matrix:
        variant, seed = item["variant"], int(item["seed"])
        if completed_summary(variant, seed, protocol):
            continue
        remaining = options["dqn"]["aggregate_compute_cap_seconds"] - spent_seconds(ledger_rows())
        if remaining <= 31:
            write_handoff(protocol, "Training compute cap reached",
                          f"Preserve outputs; {variant} seed {seed} remains pending.")
            raise TimeoutError("Phase 5C aggregate training compute cap is exhausted")
        attempt = 0
        run_root = EXPERIMENTS / "runs" / variant / f"seed-{seed}"
        attempts = [path for path in run_root.glob("attempt-*") if path.is_dir()] if run_root.exists() else []
        if attempts:
            attempt = max(int(path.name.replace("attempt-", "")) for path in attempts) + 1
        max_run = options["dqn"]["max_seconds_per_run"]
        allowance = min(float(max_run) - 10.0, remaining - 30.0)
        write_handoff(protocol, f"Training {variant} seed {seed}",
                      f"Run fresh attempt {attempt:02d} for {variant} seed {seed}.",
                      current_run=f"{variant}-seed-{seed}-attempt-{attempt:02d}")
        result = execute(variant, seed, attempt, protocol, allowance)
        spent += result["actual_wall_seconds"]
        write_handoff(protocol, f"Finished attempt for {variant} seed {seed}",
                      "Verify this run before starting the next pending run.")
        if result["status"] != "completed":
            raise RuntimeError(f"Stopping after incomplete {variant} seed {seed}; any retry starts from its original seed")
    write_handoff(protocol, "Phase 5C training matrix complete",
                  "Evaluate all 70 candidate checkpoints on the same 180 validation graphs.")


if __name__ == "__main__":
    main()
