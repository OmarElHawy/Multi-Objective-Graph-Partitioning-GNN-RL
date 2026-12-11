"""Validate all stored Phase 1 graphs, manifests, and SNAP preprocessing."""

import json
from pathlib import Path
from time import perf_counter

from graph_partitioning.data.preprocess import validate_dataset

from _dataset_cli import ROOT, dataset_parser, settings


def main() -> None:
    parser = dataset_parser(__doc__)
    parser.add_argument("--dataset", type=Path, help="Override the dataset bundle path")
    args = parser.parse_args()
    config = settings(args.config)
    bundle = ROOT / (args.dataset or config["phase1"]["dataset_path"])
    started = perf_counter()
    report = validate_dataset(ROOT, config, bundle)
    report["validation_seconds"] = round(perf_counter() - started, 3)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
