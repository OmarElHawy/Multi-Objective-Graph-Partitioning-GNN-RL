"""Freeze the Phase 5D protocol after the synthetic reporting smoke passes."""

import json

from _dataset_cli import ROOT
from graph_partitioning.agents.phase5d import freeze_protocol


def main() -> None:
    protocol = freeze_protocol(ROOT)
    print(json.dumps({"protocol": "results/phase5d/protocol.json",
                      "protocol_sha256": protocol["protocol_sha256"],
                      "source_inventory_sha256": protocol["source_inventory"]["sha256"],
                      "run_count": len(protocol["run_matrix"])}, indent=2))


if __name__ == "__main__":
    main()
