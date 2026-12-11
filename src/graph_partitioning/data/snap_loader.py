"""Verify, acquire, and preprocess the SNAP Email-Eu-core archive."""

import gzip
import hashlib
import os
import shutil
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.request import urlopen

import networkx as nx
import yaml

from .serialization import graph_statistics, unit_graph


@dataclass(frozen=True)
class SnapGraph:
    graph: nx.Graph
    node_mapping: dict[int, int]
    provenance: dict[str, Any]


def load_provenance(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_bytes())


def verified_archive(path: Path, provenance: dict[str, Any]) -> bytes:
    """Read the original gzip and match its size and digest to provenance."""
    archive = path.read_bytes()
    if (len(archive) != provenance["compressed_bytes"]
            or hashlib.sha256(archive).hexdigest() != provenance["compressed_sha256"]):
        raise ValueError(f"Archive integrity check failed for {path}")
    return archive


def ensure_archive(path: Path, provenance: dict[str, Any]) -> str:
    """Keep verified bytes in place or fetch a verified replacement safely."""
    try:
        verified_archive(path, provenance)
    except (FileNotFoundError, ValueError):
        pass
    else:
        return "verified existing archive"

    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".snap-download-", dir=path.parent) as staging:
        download = Path(staging) / path.name
        with urlopen(provenance["download_url"], timeout=30) as response:
            with download.open("wb") as target:
                shutil.copyfileobj(response, target)
        verified_archive(download, provenance)
        if path.exists():
            old = path.read_bytes()
            digest = hashlib.sha256(old).hexdigest()
            if digest == provenance["compressed_sha256"]:
                return "verified existing archive"
            backup = path.with_name(f"{path.name}.invalid-{digest}")
            try:
                os.link(path, backup)
            except FileExistsError:
                if backup.read_bytes() != old:
                    raise ValueError(f"Unexpected contents in archive backup {backup}")
            download.replace(path)
            return f"downloaded verified archive; preserved failed input as {backup.name}"
        download.rename(path)
    return "downloaded verified archive"


def preprocess_snap(path: Path, provenance: dict[str, Any]) -> SnapGraph:
    """Preserve all endpoint IDs and collapse directed rows to unit edges."""
    compressed = verified_archive(path, provenance)
    directed_edges: set[tuple[int, int]] = set()
    endpoints: set[int] = set()
    rows = 0
    self_loop_rows = 0
    uncompressed_bytes = 0
    with gzip.GzipFile(fileobj=BytesIO(compressed)) as stream:
        for rows, line in enumerate(stream, start=1):
            uncompressed_bytes += len(line)
            columns = line.split()
            if len(columns) != 2 or not all(column.isdigit() for column in columns):
                raise ValueError(f"{path}: invalid endpoint pair on line {rows}")
            source, target = map(int, columns)
            endpoints.update((source, target))
            directed_edges.add((source, target))
            self_loop_rows += source == target
    if (len(endpoints) != provenance["upstream_reported_nodes"]
            or rows != provenance["observed_edge_rows"]
            or uncompressed_bytes != provenance["observed_uncompressed_bytes"]):
        raise ValueError(f"{path}: endpoint, row, or payload counts differ from provenance")

    mapping = {original: new for new, original in enumerate(sorted(endpoints))}
    simple_edges = {(min(u, v), max(u, v)) for u, v in directed_edges if u != v}
    reciprocal_pairs = sum((v, u) in directed_edges and (u, v) in directed_edges
                           for u, v in simple_edges)
    graph = nx.Graph()
    graph.add_nodes_from(range(len(mapping)))
    graph.add_edges_from((mapping[u], mapping[v]) for u, v in sorted(simple_edges))
    unit_graph(graph)
    processed_statistics = graph_statistics(graph)
    return SnapGraph(graph, mapping, {
        "dataset": provenance["dataset"],
        "dataset_url": provenance["dataset_url"],
        "download_url": provenance["download_url"],
        "raw_path": provenance["raw_path"],
        "archive_sha256": provenance["compressed_sha256"],
        "original_retrieval_date": provenance["original_retrieval_date"],
        "upstream_byte_match_verified_on": provenance["upstream_byte_match_verified_on"],
        "usage": "external_evaluation_only",
        "raw": {
            "nodes": len(endpoints),
            "directed_edge_rows": rows,
            "distinct_directed_edges_including_loops": len(directed_edges),
            "self_loop_rows": self_loop_rows,
            "repeated_directed_rows": rows - len(directed_edges),
            "reciprocal_pairs": reciprocal_pairs,
            "compressed_bytes": len(compressed),
            "uncompressed_bytes": uncompressed_bytes,
        },
        "preprocessing": {
            "directed": False,
            "remove_self_loops": True,
            "collapse_reciprocal_and_repeated_edges": True,
            "preserve_all_endpoint_ids": True,
            "node_reindexing": "ascending_original_id",
            "node_load": 1,
            "edge_weight": 1,
        },
        "node_mapping_path": "snap-node-mapping.csv",
        "processed": processed_statistics,
    })
