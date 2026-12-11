"""Build a deterministic, checksummed Phase 5E technical review archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import zipfile
from pathlib import Path
from typing import Iterable

from _dataset_cli import ROOT


RESULTS = ROOT / "results/phase5e"
TARGET = ROOT / "PHASE5E_CODE_REVIEW.zip"
MANIFEST_NAME = "PHASE5E_REVIEW_ARCHIVE_MANIFEST.json"
ALLOWED_PHASE5E_SUFFIXES = {".json", ".jsonl", ".csv", ".txt", ".md", ".png", ".pdf", ".svg", ".sha256", ".zip"}
FORBIDDEN_PARTS = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
                   "node_modules", ".venv", ".venv-cpu", ".venv-cuda312", ".python-runtime"}
FORBIDDEN_SUFFIXES = {".pt", ".pth", ".ckpt", ".bin", ".whl", ".pyc", ".pyo", ".key", ".pem", ".p12", ".pfx"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe(rel: str, path: Path) -> bool:
    lowered = rel.lower()
    if any(part.lower() in FORBIDDEN_PARTS for part in Path(rel).parts):
        return False
    if path.suffix.lower() in FORBIDDEN_SUFFIXES:
        return False
    if path.name.lower() in {".env", ".env.local", "secrets.json", "credentials.json"}:
        return False
    if any(term in lowered for term in ("/secrets/", "/credentials/", "token.txt", "private_key")):
        return False
    return True


def _collect(root: Path) -> list[Path]:
    selected: set[Path] = set()

    def add_tree(directory: str, *, suffixes: set[str] | None = None) -> None:
        base = root / directory
        if not base.exists():
            return
        for path in base.rglob("*"):
            if not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            if not _safe(rel, path):
                continue
            if rel == "results/phase5e/review-archive-verification.json" or path.name.endswith(".tmp"):
                continue
            if suffixes is not None and path.suffix.lower() not in suffixes:
                continue
            selected.add(path)

    for directory in ("src", "configs", "scripts", "tests"):
        add_tree(directory)
    add_tree("results/phase5e", suffixes=ALLOWED_PHASE5E_SUFFIXES)
    add_tree("experiments/phase5e", suffixes=ALLOWED_PHASE5E_SUFFIXES)

    fixed = [
        "README.md", "PROGRESS.md", "DECISIONS.md", "EXPERIMENTS.md", "PROJECT_PLAN_V1.2.md",
        "pyproject.toml", "requirements-lock.txt",
        "requirements-cuda-verification-lock.txt", "PHASE5A_HANDOFF.md", "PHASE5B_HANDOFF.md",
        "PHASE5C_HANDOFF.md", "PHASE5D_HANDOFF.md", "PHASE5E_HANDOFF.md",
    ]
    for item in fixed:
        path = root / item
        if path.is_file() and _safe(item, path):
            selected.add(path)

    # Historical protocol and attestation evidence is included without datasets or old checkpoints.
    historical = [
        "results/phase5b/protocol.json", "results/phase5b/checkpoint-registry.json",
        "results/phase5b/validation-selection-audit.json", "results/phase5b/source-attestation.json",
        "results/phase5c/protocol.json", "results/phase5c/checkpoint-registry.json",
        "results/phase5c/source-attestation.json", "results/phase5d/protocol.json",
        "results/phase5d/checkpoint-registry.json", "results/phase5d/postrun-source-attestation.json",
    ]
    for item in historical:
        path = root / item
        if path.is_file() and _safe(item, path):
            selected.add(path)
    return sorted(selected, key=lambda p: p.relative_to(root).as_posix())


def build(root: Path = ROOT, target: Path = TARGET) -> dict:
    if not (RESULTS / "phase5e-summary.json").is_file():
        raise RuntimeError("Phase 5E analysis summary is missing; archive only after analysis completes")
    summary = json.loads((RESULTS / "phase5e-summary.json").read_bytes())
    if summary.get("status") != "complete_evaluation_only":
        raise RuntimeError("Refusing to archive an incomplete Phase 5E result")
    if summary.get("protected_artifacts", {}).get("status") != "passed":
        raise RuntimeError("Protected artifact verification has not passed")
    paths = _collect(root)
    entries = []
    for path in paths:
        rel = path.relative_to(root).as_posix()
        entries.append({"path": rel, "size_bytes": path.stat().st_size, "sha256": _sha256(path)})
    manifest = {
        "schema_version": 1,
        "archive": target.name,
        "phase": "phase5e",
        "protocol_sha256": summary["protocol_sha256"],
        "scope": "all listed source, configuration, tests, documentation, provenance, graph-level results, and figures; no datasets or checkpoints",
        "file_count_excluding_manifest": len(entries),
        "total_uncompressed_bytes_excluding_manifest": sum(row["size_bytes"] for row in entries),
        "self_reference": "manifest is stored in the archive but excluded from its own content list",
        "files": entries,
    }
    manifest_bytes = (json.dumps(manifest, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".zip.tmp")
    temporary.unlink(missing_ok=True)
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9, strict_timestamps=True) as archive:
        for path in paths:
            rel = path.relative_to(root).as_posix()
            info = zipfile.ZipInfo(rel, date_time=(2026, 12, 4, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (0o100644 & 0xFFFF) << 16
            archive.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        info = zipfile.ZipInfo(MANIFEST_NAME, date_time=(2026, 12, 4, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = (0o100644 & 0xFFFF) << 16
        archive.writestr(info, manifest_bytes, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    temporary.replace(target)

    verification = verify(target)
    result = {**verification, "manifest_path_in_archive": MANIFEST_NAME,
              "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
              "archive_absolute_path": str(target.resolve()),
              "archive_size_bytes": target.stat().st_size,
              "archive_sha256": _sha256(target),
              "protocol_sha256": summary["protocol_sha256"]}
    out = RESULTS / "review-archive-verification.json"
    temp = out.with_suffix(".json.tmp")
    temp.write_text(json.dumps(result, sort_keys=True, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(out)
    return result


def verify(target: Path = TARGET) -> dict:
    with zipfile.ZipFile(target, "r") as archive:
        bad = archive.testzip()
        if bad is not None:
            raise RuntimeError(f"ZIP CRC failure in {bad}")
        names = set(archive.namelist())
        if MANIFEST_NAME not in names:
            raise RuntimeError("Review archive manifest is missing")
        manifest = json.loads(archive.read(MANIFEST_NAME))
        listed = {row["path"]: row for row in manifest["files"]}
        if names != set(listed) | {MANIFEST_NAME}:
            raise RuntimeError("ZIP members differ from the manifest")
        for name, row in listed.items():
            info = archive.getinfo(name)
            body = archive.read(name)
            if info.file_size != row["size_bytes"] or hashlib.sha256(body).hexdigest() != row["sha256"]:
                raise RuntimeError(f"Manifest mismatch for {name}")
            if not _safe(name, Path(name)):
                raise RuntimeError(f"Forbidden file entered the archive: {name}")
        forbidden = [name for name in names if any(part.lower() in FORBIDDEN_PARTS for part in Path(name).parts)
                     or Path(name).suffix.lower() in FORBIDDEN_SUFFIXES]
        if forbidden:
            raise RuntimeError(f"Forbidden archive members: {forbidden[:5]}")
        return {"status": "passed", "crc": "passed", "manifest_file_count": len(listed),
                "checked_file_count": len(listed), "zip_member_count": len(names),
                "uncompressed_bytes": sum(row["size_bytes"] for row in listed.values()),
                "archive_size_bytes": target.stat().st_size}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify() if args.verify_only else build(), indent=2))
