"""Generate the five synthetic sets and preprocess the verified SNAP archive."""

from pathlib import Path
from time import perf_counter

from graph_partitioning.data.preprocess import build_dataset

from _dataset_cli import ROOT, dataset_parser, settings


def main() -> None:
    parser = dataset_parser(__doc__)
    parser.add_argument("--output", type=Path, help="Override the dataset bundle path")
    args = parser.parse_args()
    config = settings(args.config)
    bundle = ROOT / (args.output or config["phase1"]["dataset_path"])
    started = perf_counter()
    created = build_dataset(ROOT, config, bundle)
    duration = perf_counter() - started
    files = [path for path in bundle.rglob("*") if path.is_file()]
    size = sum(path.stat().st_size for path in files)
    status = "Published" if created else "Verified existing"
    print(f"{status} dataset bundle at {bundle}")
    print(f"{len(files)} files, {size:,} bytes, {duration:.3f} seconds")


if __name__ == "__main__":
    main()
