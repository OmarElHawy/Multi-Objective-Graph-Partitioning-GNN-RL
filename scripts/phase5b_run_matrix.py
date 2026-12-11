"""Run the prespecified Phase 5B matrix sequentially under its compute cap."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from _dataset_cli import ROOT
from graph_partitioning.agents.phase5b import (
    phase5b_run_matrix,
    read_phase5b_config,
    verify_protocol,
)
from graph_partitioning.data.serialization import json_bytes


RESULTS = ROOT / "results/phase5b"
EXPERIMENTS = ROOT / "experiments/phase5b"
LEDGER = RESULTS / "compute-ledger.jsonl"
HANDOFF = ROOT / "PHASE5B_HANDOFF.md"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_ledger(row: dict) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("ab") as stream:
        stream.write(json_bytes(row))


def ledger_rows() -> list[dict]:
    if not LEDGER.exists():
        return []
    return [json.loads(line) for line in LEDGER.read_text(encoding="utf-8").splitlines() if line.strip()]


def recover_unfinished_ledger(events: list[dict], protocol_hash: str) -> list[dict]:
    started = {}
    finished = set()
    for row in events:
        key = row.get("method"), row.get("seed"), row.get("attempt")
        if row.get("protocol_sha256") != protocol_hash:
            raise ValueError("Compute ledger contains a different Phase 5B protocol")
        if row.get("event") == "started":
            started[key] = row
        elif row.get("event") in {"finished", "recovered_incomplete"}:
            finished.add(key)
    stamp = datetime.now(timezone.utc)
    for key, row in started.items():
        if key in finished:
            continue
        start_time = datetime.fromisoformat(row["started_utc"])
        elapsed = max(0.0, (stamp - start_time).total_seconds())
        append_ledger({"event": "recovered_incomplete", "method": key[0], "seed": key[1],
                       "attempt": key[2], "status": "interrupted_or_host_stopped",
                       "recovered_utc": stamp.isoformat(), "actual_wall_seconds": elapsed,
                       "protocol_sha256": protocol_hash,
                       "note": "No completion event was present; the attempt remains incomplete and will not be resumed."})
    return ledger_rows()


def run_records(method: str, seed: int, protocol_hash: str) -> list[tuple[Path, dict]]:
    root = EXPERIMENTS / "runs" / f"{method}-seed-{seed}"
    found = []
    if root.exists():
        for path in root.rglob("summary.json"):
            summary = json.loads(path.read_bytes())
            if (summary.get("preset") == "phase5b" and summary.get("protocol_sha256") == protocol_hash
                    and summary.get("method") == method and int(summary.get("seed", -1)) == seed):
                found.append((path, summary))
    return found


def status_map(matrix: list[dict], protocol_hash: str) -> dict[str, dict]:
    output = {}
    for item in matrix:
        method, seed = item["method"], item["seed"]
        identity = f"{method}-seed-{seed}"
        records = run_records(method, seed, protocol_hash)
        completed = [summary for _, summary in records if summary.get("status") == "completed"]
        if len(completed) > 1:
            raise RuntimeError(f"Duplicate completed Phase 5B run for {identity}")
        summary = completed[0] if completed else (records[-1][1] if records else None)
        output[identity] = {"method": method, "seed": seed,
                            "status": summary.get("status", "pending") if summary else "pending",
                            "run_id": summary.get("run_id") if summary else None,
                            "directory": records[-1][0].parent.relative_to(ROOT).as_posix() if records else None,
                            "environment_steps": summary.get("environment_steps") if summary else 0,
                            "learner_updates": summary.get("learner_updates") if summary else 0}
    return output


def update_handoff(protocol: dict, matrix: list[dict], current: str | None = None,
                   current_action: str = "") -> None:
    state = status_map(matrix, protocol["protocol_sha256"])
    ledger = ledger_rows()
    spent = sum(float(row.get("actual_wall_seconds", 0)) for row in ledger
                if row.get("event") in {"finished", "recovered_incomplete"})
    done = sorted(key for key, row in state.items() if row["status"] == "completed")
    pending = sorted(key for key, row in state.items() if row["status"] != "completed")
    validation_state_path = RESULTS / "validation-evaluation-state.json"
    validation_state = json.loads(validation_state_path.read_bytes()) if validation_state_path.exists() else None
    hashes = []
    for item in matrix:
        row = state[f"{item['method']}-seed-{item['seed']}"]
        if row["status"] != "completed" or not row["directory"]:
            continue
        entries = row["directory"]
        path = ROOT / entries / "validation.jsonl"
        if path.exists():
            for entry in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()):
                hashes.append({"method": item["method"], "seed": item["seed"],
                               "point": entry["point"], "sha256": entry["sha256"]})
    next_action = current_action or (f"Run {pending[0]} from its original seed." if pending else
                                     "Evaluate all candidate checkpoints on the fixed 180-graph validation cohort.")
    state_payload = {"protocol_sha256": protocol["protocol_sha256"], "updated_utc": now(),
                     "completed_run_ids": done, "pending_run_ids": pending,
                     "current_task": current or "Phase 5B core matrix",
                     "exact_next_action": next_action,
                     "runs": state, "checkpoint_hashes": hashes,
                     "training_compute_seconds": spent,
                     "ledger_path": LEDGER.relative_to(ROOT).as_posix(),
                     "validation_evaluation_state": validation_state,
                     "known_blockers": []}
    state_path = RESULTS / "handoff-state.json"
    scratch = state_path.with_suffix(".json.tmp")
    scratch.write_bytes(json_bytes(state_payload))
    scratch.replace(state_path)
    section = f"""## Current task

{state_payload['current_task']}

Exact next action: {next_action}

Protocol SHA-256: `{protocol['protocol_sha256']}`

Completed run IDs: {', '.join(done) if done else 'none'}.

Pending run IDs: {', '.join(pending) if pending else 'none'}.

Training compute consumed: {spent:.1f} seconds of the {protocol['dqn']['aggregate_compute_cap_seconds']} second limit.

Handoff state: `results/phase5b/handoff-state.json`. Candidate checkpoint hashes are listed there and in `checkpoint-registry.json` after validation.

"""
    text = HANDOFF.read_text(encoding="utf-8")
    before, remainder = text.split("## Current task", 1)
    _, after = remainder.split("## Run matrix", 1)
    updated = before + section + "## Run matrix" + after
    temp = HANDOFF.with_suffix(".md.tmp")
    temp.write_text(updated, encoding="utf-8")
    temp.replace(HANDOFF)


def attempt_count(events: list[dict], method: str, seed: int) -> int:
    return sum(row.get("event") == "started" and row.get("method") == method and row.get("seed") == seed
               for row in events)


def progress_for(directory: Path) -> tuple[int, int, float] | None:
    files = list(directory.rglob("steps.jsonl")) if directory.exists() else []
    if not files:
        return None
    path = max(files, key=lambda p: p.stat().st_mtime)
    try:
        line = path.read_bytes().splitlines()[-1]
        row = json.loads(line)
        return int(row.get("environment_steps", 0)), int(row.get("learner_updates", 0)), float(row.get("elapsed_seconds", 0))
    except (IndexError, ValueError, json.JSONDecodeError):
        return None


def execute(item: dict, attempt: int, protocol: dict, remaining: float) -> dict:
    method, seed = item["method"], item["seed"]
    output_dir = EXPERIMENTS / "driver-logs"
    output_dir.mkdir(parents=True, exist_ok=True)
    console = output_dir / f"{method}-seed-{seed}-attempt-{attempt:02d}.log"
    command = [sys.executable, str(ROOT / "scripts/phase5b_train.py"),
               "--method", method, "--seed", str(seed), "--attempt", str(attempt),
               "--max-seconds", f"{remaining:.3f}"]
    started = time.perf_counter()
    append_ledger({"event": "started", "method": method, "seed": seed,
                   "attempt": attempt, "started_utc": now(), "protocol_sha256": protocol["protocol_sha256"],
                   "command": [Path(command[0]).name, *command[1:]], "console_log": console.relative_to(ROOT).as_posix(),
                   "max_seconds": remaining})
    with console.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        next_report = 30.0
        interrupted = False
        try:
            while process.poll() is None:
                elapsed = time.perf_counter() - started
                if elapsed >= next_report:
                    path = EXPERIMENTS / "runs" / f"{method}-seed-{seed}" / f"attempt-{attempt:02d}"
                    progress = progress_for(path)
                    print(json.dumps({"event": "run_progress", "method": method, "seed": seed,
                                      "elapsed_seconds": round(elapsed, 1),
                                      "progress": progress}), flush=True)
                    next_report += 30.0
                time.sleep(1.0)
        except KeyboardInterrupt:
            interrupted = True
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        return_code = process.returncode
    elapsed = time.perf_counter() - started
    records = run_records(method, seed, protocol["protocol_sha256"])
    attempt_records = [(path, summary) for path, summary in records
                       if f"attempt-{attempt:02d}" in str(path)]
    summary = attempt_records[-1][1] if attempt_records else None
    status = ("interrupted" if interrupted else summary.get("status") if summary else
              "failed" if return_code else "unknown")
    finish = {"event": "finished", "method": method, "seed": seed, "attempt": attempt,
              "finished_utc": now(), "status": status, "return_code": return_code,
              "actual_wall_seconds": elapsed, "protocol_sha256": protocol["protocol_sha256"],
              "run_id": summary.get("run_id") if summary else None,
              "environment_steps": summary.get("environment_steps") if summary else None,
              "learner_updates": summary.get("learner_updates") if summary else None,
              "console_log": console.relative_to(ROOT).as_posix()}
    append_ledger(finish)
    print(json.dumps(finish), flush=True)
    return finish


def main() -> None:
    options = read_phase5b_config(ROOT)
    torch.set_num_threads(options["cpu_threads"])
    protocol = verify_protocol(RESULTS / "protocol.json", ROOT)
    matrix = phase5b_run_matrix(protocol["methods"], protocol["training_seeds"])
    if protocol["dqn"]["aggregate_compute_cap_seconds"] != options["dqn"]["aggregate_compute_cap_seconds"]:
        raise ValueError("Aggregate compute cap differs from the frozen protocol")
    events = recover_unfinished_ledger(ledger_rows(), protocol["protocol_sha256"])
    spent = sum(float(row.get("actual_wall_seconds", 0)) for row in events
                if row.get("event") in {"finished", "recovered_incomplete"})
    update_handoff(protocol, matrix, "Sequential Phase 5B core training matrix",
                   "Start or continue the next fresh run after checking its prior attempts.")
    for item in matrix:
        identity = f"{item['method']}-seed-{item['seed']}"
        records = run_records(item["method"], item["seed"], protocol["protocol_sha256"])
        completed = [summary for _, summary in records if summary.get("status") == "completed"]
        if len(completed) > 1:
            raise RuntimeError(f"Duplicate completed run for {identity}")
        if completed:
            summary = completed[0]
            expected_steps = 0 if item["method"] == "imitation" else 30000
            expected_updates = (protocol["imitation"]["optimizer_updates_per_seed"] if item["method"] == "imitation"
                                else protocol["dqn"]["expected_learner_updates"])
            if summary["environment_steps"] != expected_steps or summary["learner_updates"] != expected_updates:
                raise RuntimeError(f"Completed run counters are invalid for {identity}")
            continue
        remaining = protocol["dqn"]["aggregate_compute_cap_seconds"] - spent
        if remaining <= 31:
            update_handoff(protocol, matrix, "Training compute cap reached", f"No compute remains; {identity} is pending.")
            raise TimeoutError("The Phase 5B aggregate training compute cap is exhausted")
        attempt = max(attempt_count(events, item["method"], item["seed"]),
                      len({path.parent.parent for path, _ in records}))
        max_run = (protocol["imitation"]["max_seconds_per_run"] if item["method"] == "imitation"
                   else protocol["dqn"]["max_seconds_per_run"])
        # Reserve ten seconds per run for orderly checkpoint/log publication within the cap.
        allowance = min(float(max_run) - 10.0, remaining - 30.0)
        update_handoff(protocol, matrix, f"Training {identity}",
                       f"Run fresh attempt {attempt:02d} for {identity}, then record its outcome.")
        finish = execute(item, attempt, protocol, allowance)
        spent += finish["actual_wall_seconds"]
        events = ledger_rows()
        update_handoff(protocol, matrix, f"Completed attempt for {identity}",
                       f"Inspect the outcome for {identity}, then continue with the next pending run.")
        if finish["status"] != "completed":
            print(f"Run {identity} remains incomplete; no training state was resumed.", flush=True)
            update_handoff(protocol, matrix, f"Stopped after incomplete run {identity}",
                           f"Inspect and preserve attempt {attempt:02d}; any retry must restart from seed {item['seed']}.")
            raise RuntimeError(f"Stopping matrix after incomplete {identity}; no later run was started")
    update_handoff(protocol, matrix, "Core training matrix complete",
                   "Evaluate every candidate checkpoint on all 180 validation graphs.")


if __name__ == "__main__":
    main()
