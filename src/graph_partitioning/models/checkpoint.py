"""Trusted local tensor-and-primitive checkpoints with atomic publication."""

import hashlib
import io
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


def checkpoint_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_checkpoint(path: Path, payload: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as buffer:
        scratch = Path(buffer.name)
    try:
        torch.save({"format": "graph-partitioning-phase4-v1", **payload}, scratch)
        os.replace(scratch, path)
    finally:
        scratch.unlink(missing_ok=True)
    return checkpoint_digest(path)


def decode_checkpoint(source) -> dict:
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("format") != "graph-partitioning-phase4-v1":
        raise ValueError("Unsupported project checkpoint format")
    return checkpoint


def read_checkpoint(path: Path, expected_sha256: str | None = None) -> tuple[dict, str]:
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"Checkpoint content hash changed for {path}")
    return decode_checkpoint(io.BytesIO(data)), digest
