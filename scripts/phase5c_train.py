"""Execute one fresh, protocol-bound Phase 5C GraphSAGE-DQN run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from _dataset_cli import ROOT
from graph_partitioning.agents.phase5c import VARIANTS, read_phase5c_config, verify_phase5c_protocol
from graph_partitioning.agents.training import TrainingRun
from graph_partitioning.data.preprocess import load_config
from graph_partitioning.data.serialization import json_bytes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--attempt", type=int, default=0)
    parser.add_argument("--max-seconds", type=float)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    options = read_phase5c_config(ROOT)
    if args.seed not in options["training_seeds"]:
        raise ValueError("Seed is outside the frozen Phase 5C matrix")
    if args.attempt < 0 or args.max_seconds is not None and args.max_seconds <= 0:
        raise ValueError("Attempt must be nonnegative and maximum runtime must be positive")
    protocol_path = ROOT / "results/phase5c/protocol.json"
    protocol = verify_phase5c_protocol(protocol_path, ROOT)
    torch.set_num_threads(options["cpu_threads"])
    experiment_path = ROOT / "configs/experiments.yaml"
    experiment = load_config(experiment_path)
    bundle = ROOT / experiment["phase1"]["dataset_path"]
    output = (ROOT / "experiments/phase5c/runs" / args.variant / f"seed-{args.seed}"
              / f"attempt-{args.attempt:02d}")
    run = TrainingRun(root=ROOT, config_path=experiment_path, bundle=bundle, output=output,
                      method="graphsage_dqn", preset="phase5c", variant="full", seed=args.seed,
                      device=options["device"], teacher=ROOT / "results/phase3/tuning/selection.json",
                      protocol=protocol_path, profile_mode=options["profile_mode"],
                      remaining_seconds=args.max_seconds, phase5c_variant=args.variant)
    expected_init = protocol["initial_model_hashes"][str(args.seed)]
    if run.phase5c_protocol["protocol_sha256"] != protocol["protocol_sha256"]:
        raise RuntimeError("TrainingRun did not bind to the frozen Phase 5C protocol")
    print(json.dumps({"event": "run_start", "variant": args.variant, "seed": args.seed,
                      "attempt": args.attempt, "run_id": run.run_id,
                      "path": run.path.relative_to(ROOT).as_posix(),
                      "protocol_sha256": protocol["protocol_sha256"]}), flush=True)
    summary = run.train()
    if summary["status"] == "completed":
        valid = (summary["environment_steps"] == options["dqn"]["environment_steps_per_seed"]
                 and summary["learner_updates"] == options["dqn"]["expected_learner_updates"]
                 and summary["validation_points"] == len(options["dqn"]["checkpoint_steps"])
                 and summary["target_syncs"] == options["dqn"]["target_sync_updates"]
                 and summary["initial_parameter_sha256"] == expected_init)
        if not valid:
            summary["status"] = "failed"
            summary["error"] = "Completed run counters, checkpoint schedule, target syncs, or initialization hash differ from protocol"
            (run.path / "summary.json").write_bytes(json_bytes(summary))
    print(json.dumps({"event": "run_finish", **summary}, sort_keys=True), flush=True)
    if summary["status"] != "completed":
        raise RuntimeError(f"Phase 5C run did not complete: {summary['status']}: {summary['error']}")


if __name__ == "__main__":
    main()
