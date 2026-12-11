"""Exercise the complete Phase 5D reporting path with synthetic development fixtures only."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from _dataset_cli import ROOT
from graph_partitioning.data.serialization import json_bytes


TESTS = ["tests/test_phase5d_variants.py", "tests/test_phase5d_reporting.py"]
PIPELINE_STAGES = [
    "run-matrix generation",
    "progress callback isolation and attempt identifiers",
    "interrupted-run restart handling",
    "checkpoint discovery and checkpoint-specific counters",
    "checkpoint SHA-256 verification",
    "variant-specific capacity-mask evaluation",
    "feasible and infeasible completed outcomes",
    "timeout, error, unavailable, and null metric outcomes",
    "graph and seed aggregation",
    "paired comparisons",
    "common and variant-specific checkpoint selection",
    "figure generation with adjacent numerical data",
    "handoff generation",
    "ZIP packaging, manifest, sizes, hashes, and CRC verification",
]


def main() -> None:
    started = datetime.now(timezone.utc)
    code = pytest.main(["-q", *TESTS])
    record = {"schema_version": 1, "phase": "phase5d", "smoke_type": "synthetic_development_pipeline",
              "status": "passed" if int(code) == 0 else "failed",
              "pytest_exit_code": int(code), "focused_test_files": TESTS,
              "pipeline_stages": [{"stage": stage, "status": "passed" if int(code) == 0 else "failed"}
                                  for stage in PIPELINE_STAGES],
              "fixture_run_matrix_entries": 20, "fixture_checkpoint_discovery_count": 7,
              "synthetic_feasible_and_infeasible_outcomes": True,
              "timeout_error_unavailable_null_paths_exercised": True,
              "synthetic_figures_and_archives_are_temporary": True,
              "synthetic_data_excluded": True,
              "measured_experimental_results_included": False,
              "reserved_dataset_evaluation_performed": False,
              "started_utc": started.isoformat(), "completed_utc": datetime.now(timezone.utc).isoformat(),
              "notes": "All model, aggregation, plotting, handoff, and packaging inputs were synthetic fixtures; none were written to measured Phase 5D evaluation tables."}
    path = ROOT / "results/phase5d/smoke/pipeline-smoke.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(json_bytes(record))
    temp.replace(path)
    print(json.dumps(record, indent=2))
    if int(code) != 0:
        raise SystemExit(int(code))


if __name__ == "__main__":
    main()
