"""Build a lightweight, hash-verified Phase 5C independent review archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import zipfile
from pathlib import Path

from _dataset_cli import ROOT


ARCHIVE = ROOT / "PHASE5C_CODE_REVIEW.zip"
TEMP = ARCHIVE.with_suffix(".zip.tmp")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replace-existing", action="store_true",
                        help="replace an existing review archive after successful validation")
    args = parser.parse_args()
    if TEMP.exists() or (ARCHIVE.exists() and not args.replace_existing):
        raise FileExistsError(f"Refusing to overwrite an existing Phase 5C review archive: {ARCHIVE}")
    explicit = [
        "configs/phase5c.yaml", "README.md", "PROGRESS.md", "DECISIONS.md", "EXPERIMENTS.md",
        "PROJECT_PLAN_V1.2.md",
        "PHASE5A_HANDOFF.md", "PHASE5B_HANDOFF.md",
        "pyproject.toml", "requirements-lock.txt", "requirements-cuda-verification-lock.txt",
        "results/phase5b/protocol.json", "results/phase5b/phase5b-summary.json",
        "results/phase5b/aggregate-results.csv", "results/phase5b/per-seed-results.csv",
        "results/phase5b/validation-results.csv", "results/phase5b/checkpoint-registry.json",
        "PHASE5C_HANDOFF.md", "results/phase5c/protocol.json", "results/phase5c/preflight-audit.json",
        "results/phase5c/protected-artifact-inventory.json",
        "results/phase5c/protected-artifact-verification.json",
        "results/phase5c/source-inventory.json", "results/phase5c/run-matrix.csv",
        "results/phase5c/protocol-pre-runner-fix.json", "results/phase5c/source-inventory-pre-runner-fix.json",
        "results/phase5c/run-matrix-pre-runner-fix.csv", "PHASE5C_HANDOFF_PRE_RUNNER_FIX.md",
        "results/phase5c/evaluation-code-attestation.json",
        "results/phase5c/evaluation-code-attestation-before-diagnostics-fix.json",
        "results/phase5c/evaluation-code-attestation-before-analysis-fix.json",
        "results/phase5c/evaluation-code-attestation-before-phase5b-n-fix.json",
        "results/phase5c/evaluation-code-attestation-before-null-fallback-fix.json",
        "results/phase5c/evaluation-code-attestation-before-runtime-plot-fix.json",
        "results/phase5c/evaluation-code-attestation-before-imitation-pairing.json",
        "results/phase5c/evaluation-code-attestation-before-handoff-fix.json",
        "results/phase5c/evaluation-code-attestation-before-review-package-expansion.json",
        "results/phase5c/paired-comparisons-pre-imitation.csv",
        "results/phase5c/phase5c-summary-pre-imitation.json",
        "results/phase5c/compute-ledger.jsonl", "results/phase5c/checkpoint-registry.json",
        "results/phase5c/validation-results.csv", "results/phase5c/validation-provenance.json",
        "results/phase5c/aggregate-results.csv", "results/phase5c/per-seed-results.csv",
        "results/phase5c/paired-comparisons.csv", "results/phase5c/phase5c-summary.json",
        "results/phase5c/validation-evaluation-state.json", "src/graph_partitioning/agents/phase5c.py",
        "src/graph_partitioning/agents/dqn.py", "src/graph_partitioning/agents/training.py",
        "scripts/phase5c_freeze.py", "scripts/phase5c_train.py", "scripts/phase5c_run_matrix.py",
        "scripts/phase5c_smoke.py", "scripts/phase5c_evaluate.py", "scripts/phase5c_diagnostics.py",
        "scripts/phase5c_analyze.py", "scripts/phase5c_package_review.py",
        "tests/test_phase5c_algorithms.py", "tests/test_phase5c_reporting.py",
    ]
    paths = {ROOT / item for item in explicit}
    for directory in (ROOT / "src", ROOT / "configs", ROOT / "scripts", ROOT / "tests",
                      ROOT / "results/phase5c",
                      ROOT / "experiments/phase5c/driver-logs", ROOT / "experiments/phase5c/runs"):
        if directory.exists():
            paths.update(path for path in directory.rglob("*")
                         if path.is_file())
    excluded_parts = {".git", ".venv", ".venv-cuda312", "__pycache__", "node_modules", "data", "checkpoints"}
    excluded_suffixes = {".pt", ".pth", ".whl", ".pyc", ".pyo", ".bin", ".pkl", ".pickle",
                         ".npy", ".npz", ".sqlite", ".db", ".pem", ".key", ".p12"}
    secret_names = {".env", ".env.local", "credentials.json", "secrets.json"}
    paths = {path for path in paths
             if not ({part.lower() for part in path.relative_to(ROOT).parts} & excluded_parts)
             and path.suffix.lower() not in excluded_suffixes
             and path.name.lower() not in secret_names
             and not any("secret" in part.lower() or "credential" in part.lower()
                         for part in path.relative_to(ROOT).parts)}
    missing = sorted(path.relative_to(ROOT).as_posix() for path in paths if not path.is_file())
    if missing:
        raise FileNotFoundError(f"Phase 5C review files are missing: {missing}")
    files = sorted(paths, key=lambda path: path.relative_to(ROOT).as_posix().lower())
    for path in files:
        rel = path.relative_to(ROOT)
        if {part.lower() for part in rel.parts} & excluded_parts or path.suffix.lower() in excluded_suffixes:
            raise RuntimeError(f"Prohibited path selected for review archive: {rel}")
    entries = [{"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path), "size_bytes": path.stat().st_size}
               for path in files]
    manifest = {"schema_version": 1, "archive": ARCHIVE.name,
                "phase": "phase5c", "file_count": len(entries), "files": entries,
                "model_checkpoints_included": False, "datasets_included": False,
                "virtual_environments_included": False, "git_directory_included": False,
                "relative_paths_preserved": True}
    manifest_bytes = (json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    with zipfile.ZipFile(TEMP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())
        archive.writestr("PHASE5C_REVIEW_MANIFEST.json", manifest_bytes)
    os.replace(TEMP, ARCHIVE)
    with zipfile.ZipFile(ARCHIVE, "r") as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"ZIP CRC failure in {bad}")
        names = set(archive.namelist())
        expected = {row["path"] for row in entries} | {"PHASE5C_REVIEW_MANIFEST.json"}
        if names != expected:
            raise RuntimeError("Review archive entries do not match the recorded manifest")
        internal = json.loads(archive.read("PHASE5C_REVIEW_MANIFEST.json"))
        for row in internal["files"]:
            actual = hashlib.sha256(archive.read(row["path"])).hexdigest()
            if actual != row["sha256"]:
                raise RuntimeError(f"Archive content hash mismatch: {row['path']}")
        if any(Path(name).suffix.lower() in excluded_suffixes or
               {part.lower() for part in Path(name).parts} & excluded_parts for name in names):
            raise RuntimeError("Review archive contains an excluded artifact type")
    print(json.dumps({"archive": str(ARCHIVE.resolve()), "size_bytes": ARCHIVE.stat().st_size,
                      "file_count": len(entries), "zip_entries": len(names),
                      "crc_verified": True, "all_sha256_verified": True,
                      "checkpoints_included": False, "datasets_included": False}, indent=2))


if __name__ == "__main__":
    main()
