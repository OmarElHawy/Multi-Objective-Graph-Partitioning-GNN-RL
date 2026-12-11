"""Exercise Phase 1 with small graphs and an in-memory SNAP download fixture."""

import copy
import csv
import gzip
import hashlib
from io import BytesIO
from pathlib import Path

import networkx as nx
import pytest
import yaml

from graph_partitioning.data import generators, snap_loader
from graph_partitioning.data.generators import generate_graph, split_specs, synthetic_graphs
from graph_partitioning.data.preprocess import build_dataset, load_config, read_manifest
from graph_partitioning.data.preprocess import validate_dataset
from graph_partitioning.data.serialization import graph_payload, json_bytes, read_graph
from graph_partitioning.data.serialization import topology_hash, write_graph

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "experiments.yaml"


@pytest.fixture
def small_config() -> dict:
    config = load_config(CONFIG)
    config["synthetic"]["node_sizes"] = [8]
    # The main ER grid includes 8, which requires at least 9 nodes.
    config["synthetic"]["families"]["er"]["target_mean_degrees"] = [4, 6]
    for split in config["synthetic"]["splits"].values():
        split["graphs_per_family_size"] = 1
    config["exact_benchmark"]["node_sizes"] = [8]
    config["exact_benchmark"]["graphs_per_family_size"] = 1
    config["size_generalization"]["node_sizes"] = [12]
    config["size_generalization"]["graphs_per_family_size"] = 1
    config["snap"]["raw_path"] = "raw/example.gz"
    config["snap"]["provenance_path"] = "manifests/example.yaml"
    return config


@pytest.fixture
def snap_fixture(tmp_path: Path, small_config: dict) -> tuple[Path, dict]:
    payload = b"40 10\n10 40\n40 10\n40 50\n20 20\n50 50\n"
    raw = gzip.compress(payload, mtime=0)
    path = tmp_path / small_config["snap"]["raw_path"]
    manifest = tmp_path / small_config["snap"]["provenance_path"]
    path.parent.mkdir()
    manifest.parent.mkdir()
    path.write_bytes(raw)
    provenance = {
        "dataset": "Fixture",
        "dataset_url": "https://example.invalid/fixture",
        "download_url": "https://example.invalid/fixture.gz",
        "raw_path": small_config["snap"]["raw_path"],
        "compressed_bytes": len(raw),
        "compressed_sha256": hashlib.sha256(raw).hexdigest(),
        "observed_edge_rows": 6,
        "observed_uncompressed_bytes": len(payload),
        "upstream_reported_nodes": 4,
        "original_retrieval_date": None,
        "upstream_byte_match_verified_on": "2026-12-03",
        "usage": "external_evaluation_only",
    }
    manifest.write_text(yaml.safe_dump(provenance), encoding="utf-8")
    return path, provenance


@pytest.mark.parametrize("family", ["er", "ba", "sbm"])
def test_generator_is_reproducible_and_matches_its_parameters(family: str) -> None:
    nodes = 21
    options = load_config(CONFIG)["synthetic"]["families"][family]
    graph, params, metadata = generate_graph(family, nodes, 120, options)
    repeated, repeated_params, repeated_metadata = generate_graph(family, nodes, 120, options)
    assert graph_payload(graph) == graph_payload(repeated)
    assert params == repeated_params and metadata == repeated_metadata
    assert set(graph) == set(range(nodes))
    assert not graph.is_directed() and not graph.is_multigraph()
    assert nx.number_of_selfloops(graph) == 0
    assert len({frozenset(edge) for edge in graph.edges}) == graph.number_of_edges()
    assert set(nx.get_node_attributes(graph, "load").values()) == {1}
    assert set(nx.get_edge_attributes(graph, "weight").values()) == {1}
    seed = params["topology_seed"]

    if family == "er":
        assert params["target_mean_degree"] in options["target_mean_degrees"]
        assert params["p"] == params["target_mean_degree"] / (nodes - 1)
        expected = nx.fast_gnp_random_graph(nodes, params["p"], seed=seed)
    elif family == "ba":
        assert params["m"] in options["attachment_counts"]
        assert graph.number_of_edges() == params["m"] * (nodes - params["m"])
        expected = nx.barabasi_albert_graph(nodes, params["m"], seed=seed)
    else:
        assert params["block_sizes"] == [6, 5, 5, 5]
        assert params["p_in"] in options["within_block_probabilities"]
        assert params["p_out"] == options["between_block_probability"]
        p = [[params["p_in"] if i == j else params["p_out"] for j in range(4)] for i in range(4)]
        expected = nx.stochastic_block_model(params["block_sizes"], p, seed=seed)
        assert metadata["community_ids"] == [expected.nodes[node]["block"] for node in range(nodes)]
        assert set(graph.nodes[0]) == {"load"}
        assert not graph.graph
    assert topology_hash(graph) == topology_hash(expected)


def test_er_preserves_isolates_and_zero_edges(tmp_path: Path) -> None:
    graph, _, _ = generate_graph("er", 6, 22, {"target_mean_degrees": [0]})
    write_graph(tmp_path / "graph.json", graph)
    loaded = read_graph(tmp_path / "graph.json")
    assert list(loaded) == list(range(6))
    assert loaded.number_of_edges() == 0
    assert nx.number_of_isolates(loaded) == 6


def test_round_trip_and_order_independent_topology_hash(tmp_path: Path) -> None:
    graph = nx.Graph()
    graph.add_nodes_from([(2, {"load": 3}), (1, {"load": 4}), (0, {"load": 2})])
    graph.add_edge(2, 0, weight=3.5)
    graph.add_edge(2, 1, weight=7)
    graph.add_node(3, load=5)
    path = tmp_path / "graph.json"
    write_graph(path, graph)
    loaded = read_graph(path)
    assert graph_payload(loaded) == {"node_loads": [2, 4, 3, 5], "edges": [[0, 2, 3.5], [1, 2, 7]]}
    assert list(nx.isolates(loaded)) == [3]
    assert topology_hash(graph) == topology_hash(loaded)
    loaded.remove_node(3)
    assert topology_hash(graph) != topology_hash(loaded)


@pytest.mark.parametrize("edges", [[[0, 0, 1]], [[0, 1, 1], [0, 1, 1]], [[1, 0, 1]], [[0, 2, 1]]])
def test_loader_rejects_invalid_and_duplicate_edge_rows(tmp_path: Path, edges: list) -> None:
    path = tmp_path / "invalid.json"
    path.write_bytes(json_bytes({"node_loads": [1, 1], "edges": edges}))
    with pytest.raises(ValueError, match="invalid, duplicate, or unsorted edge"):
        read_graph(path)


def test_approved_allocations_are_preserved() -> None:
    specs = split_specs(load_config(CONFIG))
    assert [(spec.name, spec.first_seed, spec.sizes) for spec in specs] == [
        ("train", 10000, (20, 50, 100)), ("validation", 20000, (20, 50, 100)),
        ("test", 30000, (20, 50, 100)), ("exact", 40000, (8, 12, 16)),
        ("size_generalization", 50000, (150, 200)),
    ]
    assert [len(spec.sizes) * spec.graphs_per_cell * 3 for spec in specs] == [900, 180, 225, 90, 150]


def test_duplicate_candidate_is_replaced_across_splits(small_config: dict, monkeypatch) -> None:
    def with_duplicate(family, nodes, seed, options):
        if family == "er" and seed == 20000:
            seed = 10000
        return generate_graph(family, nodes, seed, options)

    monkeypatch.setattr(generators, "generate_graph", with_duplicate)
    rows = [row for row, _ in synthetic_graphs(small_config)]
    train = next(row for row in rows if row["graph_id"] == "train-er-n8-000")
    validation = next(row for row in rows if row["graph_id"] == "validation-er-n8-000")
    assert validation["nominal_seed"] == 20000
    assert validation["seed"] == 20003
    assert validation["replacements"] == [{
        "rejected_seed": 20000, "reason": "duplicate_labeled_topology",
        "topology_sha256": train["topology_sha256"], "matching_graph_id": train["graph_id"],
    }]
    assert len({row["topology_sha256"] for row in rows}) == len(rows)


def test_bundle_is_deterministic_and_validates_integrity(
    tmp_path: Path, small_config: dict, snap_fixture: tuple[Path, dict]
) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    assert build_dataset(tmp_path, small_config, first)
    assert not build_dataset(tmp_path, small_config, first)
    assert build_dataset(tmp_path, small_config, second)
    for saved in first.rglob("*"):
        if saved.is_file():
            assert saved.read_bytes() == (second / saved.relative_to(first)).read_bytes()
    report = validate_dataset(tmp_path, small_config, first)
    assert report["counts"] == {"train": 3, "validation": 3, "test": 3, "exact": 3,
                                "size_generalization": 3, "external": 1}
    assert report["unique_graph_ids"] == report["unique_labeled_topologies"] == 16
    rows = read_manifest(first)
    assert rows[-1]["split"] == "external"
    assert rows[-1]["metadata"]["usage"] == "external_evaluation_only"
    assert rows[-1]["edges"] == 2
    with (first / "summary.csv").open(newline="", encoding="utf-8") as stream:
        summaries = list(csv.DictReader(stream))
    assert len(summaries) == 16
    assert summaries[-1]["mean_edges"] == "2"
    assert (first / "snap-node-mapping.csv").read_bytes() == (
        b"original_node_id,processed_node_id\n10,0\n20,1\n40,2\n50,3\n"
    )

    changed = copy.deepcopy(small_config)
    changed["synthetic"]["splits"]["train"]["graphs_per_family_size"] = 2
    with pytest.raises(ValueError, match="incompatible dataset configuration"):
        build_dataset(tmp_path, changed, first)
    assert read_manifest(first) == rows

    graph = read_graph(first / rows[0]["path"])
    graph.nodes[0]["load"] = 2
    write_graph(first / rows[0]["path"], graph)
    with pytest.raises(ValueError, match="Invalid graph content"):
        validate_dataset(tmp_path, small_config, first)

    rows[3]["topology_sha256"] = rows[0]["topology_sha256"]
    (first / "graphs.jsonl").write_bytes(b"".join(map(json_bytes, rows)))
    with pytest.raises(ValueError, match="Duplicate graph ID or labeled-topology hash"):
        validate_dataset(tmp_path, small_config, first)


def test_snap_conversion_preserves_endpoints_and_handles_reciprocals(snap_fixture: tuple[Path, dict]) -> None:
    path, provenance = snap_fixture
    processed = snap_loader.preprocess_snap(path, provenance)
    again = snap_loader.preprocess_snap(path, provenance)
    assert processed.node_mapping == again.node_mapping == {10: 0, 20: 1, 40: 2, 50: 3}
    assert processed.provenance == again.provenance
    assert graph_payload(processed.graph) == graph_payload(again.graph)
    assert graph_payload(processed.graph) == {"node_loads": [1, 1, 1, 1], "edges": [[0, 2, 1], [2, 3, 1]]}
    assert list(nx.isolates(processed.graph)) == [1]
    raw = processed.provenance["raw"]
    assert raw["directed_edge_rows"] == 6
    assert raw["distinct_directed_edges_including_loops"] == 5
    assert raw["self_loop_rows"] == 2
    assert raw["repeated_directed_rows"] == raw["reciprocal_pairs"] == 1


def test_archive_verification_and_verified_recovery(snap_fixture: tuple[Path, dict], monkeypatch) -> None:
    path, provenance = snap_fixture
    original = path.read_bytes()
    fetch_calls = []

    def mock_download(url, timeout):
        fetch_calls.append(url)
        return BytesIO(original)

    monkeypatch.setattr(snap_loader, "urlopen", mock_download)
    assert snap_loader.ensure_archive(path, provenance) == "verified existing archive"
    assert not fetch_calls
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="integrity check failed"):
        snap_loader.preprocess_snap(path, provenance)
    assert snap_loader.ensure_archive(path, provenance).startswith("downloaded verified archive")
    assert path.read_bytes() == original
    assert [backup.read_bytes() for backup in path.parent.glob("*.invalid-*")] == [b"corrupt"]
    assert fetch_calls == [provenance["download_url"]]


def test_snap_rejects_malformed_payload_even_with_matching_checksum(snap_fixture: tuple[Path, dict]) -> None:
    path, provenance = snap_fixture
    compressed = gzip.compress(b"40 x\n", mtime=0)
    path.write_bytes(compressed)
    provenance.update(compressed_bytes=len(compressed), compressed_sha256=hashlib.sha256(compressed).hexdigest())
    with pytest.raises(ValueError, match="invalid endpoint pair on line 1"):
        snap_loader.preprocess_snap(path, provenance)
