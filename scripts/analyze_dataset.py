"""Render report-ready descriptive figures for the training data and SNAP."""

from pathlib import Path

from graph_partitioning.data.analysis import render_analysis
from graph_partitioning.data.preprocess import validate_dataset

from _dataset_cli import ROOT, dataset_parser, settings


def main() -> None:
    parser = dataset_parser(__doc__)
    parser.add_argument("--dataset", type=Path, help="Override the dataset bundle path")
    parser.add_argument("--output", type=Path, help="Override the figure output directory")
    args = parser.parse_args()
    config = settings(args.config)
    phase = config["phase1"]
    bundle = ROOT / (args.dataset or phase["dataset_path"])
    output = ROOT / (args.output or phase["figures_path"])
    validate_dataset(ROOT, config, bundle)
    created = render_analysis(bundle, output, phase["visualization_seed"])
    print(f"{'Published' if created else 'Verified existing'} figures at {output}")


if __name__ == "__main__":
    main()
