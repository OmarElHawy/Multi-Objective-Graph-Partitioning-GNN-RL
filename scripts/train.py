"""Run debug, smoke, or prespecified Phase 5A pilot training."""

import json
from pathlib import Path

from graph_partitioning.agents.training import TrainingRun, VARIANTS

from _dataset_cli import ROOT, dataset_parser, settings


def main() -> None:
    parser = dataset_parser(__doc__)
    parser.add_argument("--method", choices=("graphsage_dqn", "mlp_dqn", "imitation"), required=True)
    parser.add_argument("--preset", choices=("debug", "smoke", "pilot"), required=True)
    parser.add_argument("--variant", choices=VARIANTS, default="full")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--protocol", type=Path, default=Path("results/phase5a/protocol.json"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--teacher", type=Path, default=Path("results/phase3/tuning/selection.json"))
    args = parser.parse_args()
    config = settings(args.config)
    pilot = args.preset == "pilot"
    protocol = ROOT / args.protocol if pilot else None
    device = args.device or (json.loads(protocol.read_bytes())["device"] if pilot else "cpu")
    output = ROOT / (args.output or Path("experiments/phase5a" if pilot else "experiments/phase4"))
    run = TrainingRun(root=ROOT, config_path=ROOT / args.config,
                      bundle=ROOT / (args.dataset or config["phase1"]["dataset_path"]),
                      output=output, method=args.method, preset=args.preset, variant=args.variant,
                      seed=config["seeds"]["training"][0] if args.seed is None else args.seed, device=device,
                      teacher=ROOT / args.teacher, resume=ROOT / args.resume if args.resume else None,
                      protocol=protocol)
    print(f"Training run {run.run_id}", flush=True)
    summary = run.train()
    print(json.dumps({key: summary[key] for key in
                      ("status", "environment_steps", "learner_updates", "completed_episodes",
                       "training_seconds", "last_checkpoint")}, indent=2))
    if summary["status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
