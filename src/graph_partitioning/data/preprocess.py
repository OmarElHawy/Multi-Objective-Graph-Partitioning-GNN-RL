"""Publish, load, and verify self-contained Phase 1 dataset bundles."""

import csv
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from io import StringIO
from itertools import chain
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from typing import Any

import networkx as nx
import yaml

from .generators import SPLIT_ORDER, split_specs, synthetic_graphs
from .serialization import (
    graph_payload, graph_statistics, json_bytes, json_hash, read_graph,
    topology_hash, write_graph,
)
from .snap_loader import SnapGraph, load_provenance, preprocess_snap

SCHEMA_VERSION = 1
MANIFEST = "graphs.jsonl"
SUMMARY = "summary.csv"
SNAP_FILE = "snap.json"
MAPPING = "snap-node-mapping.csv"
METADATA = "dataset.json"
EXTERNAL_SPLIT = "external"
STATISTICS = ("edges", "density", "average_degree", "maximum_degree",
              "connected_components", "isolated_nodes")


def load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_bytes())


def snap_inputs(root: Path, config: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    settings = config["snap"]
    provenance = load_provenance(root / settings["provenance_path"])
    if (settings["raw_path"] != provenance["raw_path"]
            or settings["usage"] != "external_evaluation_only"
            or provenance["usage"] != "external_evaluation_only"):
        raise ValueError("SNAP settings must match the raw external-evaluation provenance")
    return root / settings["raw_path"], provenance


def read_manifest(bundle: Path) -> list[dict[str, Any]]:
    """Read graph index rows in allocation order."""
    return [json.loads(line) for line in (bundle / MANIFEST).read_text(encoding="utf-8").splitlines()]


def snap_record(snap: SnapGraph) -> dict[str, Any]:
    return {
        "graph_id": "external-snap-email-eu-core",
        "split": EXTERNAL_SPLIT,
        "family": "snap_email_eu_core",
        "nominal_seed": None,
        "seed": None,
        "replacements": [],
        "parameters": snap.provenance["preprocessing"],
        "metadata": {"usage": "external_evaluation_only", "provenance_path": SNAP_FILE},
        "topology_sha256": topology_hash(snap.graph),
        "path": "graphs/external/external-snap-email-eu-core.json",
        **graph_statistics(snap.graph),
    }


def csv_bytes(header: list[str], rows: Iterable[Iterable[Any]]) -> bytes:
    output = StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return output.getvalue().encode("utf-8")


def mapping_bytes(snap: SnapGraph) -> bytes:
    return csv_bytes(["original_node_id", "processed_node_id"], snap.node_mapping.items())


def summary_bytes(records: list[dict[str, Any]]) -> bytes:
    groups = defaultdict(list)
    for row in records:
        groups[(row["split"], row["family"], row["nodes"])].append(row)
    header = ["split", "family", "nodes", "graphs", "disconnected_graphs",
              "graphs_with_isolates", *[f"mean_{key}" for key in STATISTICS]]
    summary = []
    for (split, family, nodes), group in groups.items():
        summary.append([split, family, nodes, len(group),
                        sum(row["connected_components"] > 1 for row in group),
                        sum(row["isolated_nodes"] > 0 for row in group),
                        *[f"{mean(row[key] for row in group):.10g}" for key in STATISTICS]])
    return csv_bytes(header, summary)


def bundle_metadata(config: dict[str, Any], provenance: dict[str, Any]) -> dict[str, Any]:
    generation_config = {key: config[key] for key in
                         ("synthetic", "exact_benchmark", "size_generalization", "snap")}
    # YAML stores the exact ER sizes as numeric keys. JSON represents these as strings.
    return {
        "schema_version": SCHEMA_VERSION,
        "networkx_version": nx.__version__,
        "generation_config_sha256": json_hash(json.loads(json.dumps(generation_config))),
        "raw_snap_sha256": provenance["compressed_sha256"],
    }


def build_dataset(root: Path, config: dict[str, Any], bundle: Path) -> bool:
    """Stage and publish a bundle, or verify an existing compatible bundle."""
    if bundle.exists():
        validate_dataset(root, config, bundle)
        return False

    archive, provenance = snap_inputs(root, config)
    snap = preprocess_snap(archive, provenance)
    bundle.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".phase1-", dir=bundle.parent) as staging:
        output = Path(staging) / "bundle"
        output.mkdir()
        records = []
        for record, graph in synthetic_graphs(config):
            write_graph(output / record["path"], graph)
            records.append(record)
        external = snap_record(snap)
        write_graph(output / external["path"], snap.graph)
        records.append(external)
        (output / MANIFEST).write_bytes(b"".join(map(json_bytes, records)))
        (output / SUMMARY).write_bytes(summary_bytes(records))
        (output / SNAP_FILE).write_bytes(json_bytes(snap.provenance))
        (output / MAPPING).write_bytes(mapping_bytes(snap))
        (output / METADATA).write_bytes(json_bytes(bundle_metadata(config, provenance)))
        output.rename(bundle)
    return True


def validate_dataset(root: Path, config: dict[str, Any], bundle: Path) -> dict[str, Any]:
    """Check allocation, data integrity, leakage, and provenance for every graph."""
    archive, provenance = snap_inputs(root, config)
    metadata = json.loads((bundle / METADATA).read_bytes())
    if metadata != bundle_metadata(config, provenance):
        raise ValueError(f"{bundle}: incompatible dataset configuration; use a different output path")
    rows = read_manifest(bundle)
    ids = {row["graph_id"] for row in rows}
    hashes = {row["topology_sha256"] for row in rows}
    if len(ids) != len(rows) or len(hashes) != len(rows):
        raise ValueError("Duplicate graph ID or labeled-topology hash in the dataset")

    snap = preprocess_snap(archive, provenance)
    counts = Counter(row["split"] for row in rows)
    expected_external = snap_record(snap)
    family_count = len(config["synthetic"]["family_order"])
    expected_count = sum(family_count * len(spec.sizes) * spec.graphs_per_cell
                         for spec in split_specs(config)) + 1
    if len(rows) != expected_count:
        raise ValueError("Manifest row count differs from the configured allocation")
    expected_graphs = chain(synthetic_graphs(config), [(expected_external, snap.graph)])
    for actual, (expected, graph) in zip(rows, expected_graphs, strict=True):
        if actual != expected:
            raise ValueError(f"Manifest differs from deterministic allocation at {expected['graph_id']}")
        saved = read_graph(bundle / actual["path"])
        if graph_payload(saved) != graph_payload(graph):
            raise ValueError(f"Invalid graph content at {actual['path']}")
    expected_files = {row["path"] for row in rows}
    found_files = {path.relative_to(bundle).as_posix() for path in (bundle / "graphs").rglob("*.json")}
    if found_files != expected_files:
        raise ValueError("On-disk graph files do not match the manifest")
    for name, expected_bytes in ((MAPPING, mapping_bytes(snap)),
                                 (SUMMARY, summary_bytes(rows)),
                                 (SNAP_FILE, json_bytes(snap.provenance))):
        if (bundle / name).read_bytes() != expected_bytes:
            raise ValueError(f"Dataset artifact does not match its inputs: {name}")
    return {
        "counts": {split: counts[split] for split in (*SPLIT_ORDER, EXTERNAL_SPLIT)},
        "unique_graph_ids": len(ids),
        "unique_labeled_topologies": len(hashes),
        "duplicate_candidates_replaced": sum(len(row["replacements"]) for row in rows),
    }
