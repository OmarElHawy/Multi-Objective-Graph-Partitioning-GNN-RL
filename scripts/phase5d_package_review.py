"""Build and verify the Phase 5D independent technical review archive."""

import argparse
import json
from pathlib import Path

from _dataset_cli import ROOT
from graph_partitioning.agents.phase5d_reporting import build_review_archive


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replace-existing", action="store_true")
    args = parser.parse_args()
    target = ROOT / "PHASE5D_CODE_REVIEW.zip"
    if args.replace_existing and target.exists():
        # Only an explicit packaging rerun may replace the Phase 5D archive.
        target.unlink()
    result = build_review_archive(ROOT, target, include_experiments=True, require_project_files=True)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
