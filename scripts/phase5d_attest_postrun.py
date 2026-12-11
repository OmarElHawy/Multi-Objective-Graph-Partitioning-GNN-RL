"""Create the narrow reporting-only postrun source attestation."""

from __future__ import annotations

import json

from _dataset_cli import ROOT
from graph_partitioning.agents.phase5d_postrun import create_postrun_attestation


def main() -> None:
    attestation = create_postrun_attestation(ROOT, ROOT / "results/phase5d/protocol.json")
    print(json.dumps({"attestation_sha256": attestation["attestation_sha256"],
                      "changed_files": [row["path"] for row in attestation["changed_source_files"]],
                      "completion_evidence": attestation["completion_evidence"]}, indent=2))


if __name__ == "__main__":
    main()
