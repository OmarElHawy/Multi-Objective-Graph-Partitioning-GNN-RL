"""Check the original SNAP gzip and download only when necessary."""

from graph_partitioning.data.preprocess import snap_inputs
from graph_partitioning.data.snap_loader import ensure_archive

from _dataset_cli import ROOT, dataset_parser, settings


def main() -> None:
    args = dataset_parser(__doc__).parse_args()
    archive, provenance = snap_inputs(ROOT, settings(args.config))
    print(f"{ensure_archive(archive, provenance)}: {archive.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
