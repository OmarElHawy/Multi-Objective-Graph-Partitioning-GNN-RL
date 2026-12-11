"""Run one fresh, protocol-bound Phase 5D GraphSAGE-DQN ablation."""

import argparse
import json
from pathlib import Path

import torch

from _dataset_cli import ROOT
from graph_partitioning.agents.phase5d import VARIANTS, read_phase5d_config, verify_phase5d_protocol
from graph_partitioning.agents.training import TrainingRun
from graph_partitioning.data.preprocess import load_config
from graph_partitioning.data.serialization import json_bytes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--seed", type=int, choices=(11, 22, 33, 44, 55), required=True)
    parser.add_argument("--attempt", type=int, required=True)
    parser.add_argument("--max-seconds", type=float)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    options = read_phase5d_config(ROOT)
    if args.seed not in options["training_seeds"] or args.attempt < 1:
        raise ValueError("Seed or attempt is outside the frozen Phase 5D run matrix")
    if args.max_seconds is not None and args.max_seconds <= 0:
        raise ValueError("Run allowance must be positive")
    protocol_path = ROOT / "results/phase5d/protocol.json"
    protocol = verify_phase5d_protocol(protocol_path, ROOT)
    torch.set_num_threads(options["cpu_threads"])
    experiment_path = ROOT / "configs/experiments.yaml"
    experiment = load_config(experiment_path)
    bundle = ROOT / experiment["phase1"]["dataset_path"]
    output = (ROOT / "experiments/phase5d/runs" / args.variant / f"seed-{args.seed}"
              / f"attempt-{args.attempt:02d}")
    run = TrainingRun(root=ROOT, config_path=experiment_path, bundle=bundle, output=output,
                      method="graphsage_dqn", preset="phase5d", variant=args.variant,
                      phase5d_variant=args.variant, seed=args.seed, device=options["device"],
                      teacher=ROOT / "results/phase3/tuning/selection.json", protocol=protocol_path,
                      profile_mode=options["profile_mode"], remaining_seconds=args.max_seconds)
    if run.phase5d_protocol["protocol_sha256"] != protocol["protocol_sha256"]:
        raise RuntimeError("TrainingRun did not bind to the frozen Phase 5D protocol")
    print(json.dumps({"event": "run_start", "variant": args.variant, "seed": args.seed,
                      "attempt": args.attempt, "run_id": run.run_id,
                      "path": run.path.relative_to(ROOT).as_posix(),
                      "protocol_sha256": protocol["protocol_sha256"]}), flush=True)
    summary = run.train()
    if summary["status"] == "completed":
        expected_syncs = list(range(500, 7251, 500))
        expected_init = protocol["initial_model_hashes"][str(args.seed)]
        valid = (summary["environment_steps"] == 30000 and summary["learner_updates"] == 7250
                 and summary["validation_points"] == 7 and summary["target_syncs"] == expected_syncs
                 and summary["checkpoint_schedule"] == list(options["dqn"]["checkpoint_steps"])
                 and summary["initial_parameter_sha256"] == expected_init
                 and summary["phase5d_variant"] == args.variant)
        if not valid:
            summary["status"] = "failed"
            summary["error"] = "Completed run counters, schedule, or variant identity differ from protocol"
            (run.path / "summary.json").write_bytes(json_bytes(summary))
    print(json.dumps({"event": "run_finish", **summary}, sort_keys=True), flush=True)
    if summary["status"] != "completed":
        raise RuntimeError(f"Phase 5D run did not complete: {summary['status']}: {summary['error']}")


if __name__ == "__main__":
    main()
