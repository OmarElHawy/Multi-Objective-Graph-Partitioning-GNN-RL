"""Portable graph serialization and statistics for the dataset pipeline."""

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import networkx as nx


def json_bytes(value: Any) -> bytes:
    """Encode JSON consistently, including across Windows and POSIX."""
    return (json.dumps(value, sort_keys=True, separators=(",", ":"),
                       allow_nan=False) + "\n").encode("utf-8")


def json_hash(value: Any) -> str:
    return hashlib.sha256(json_bytes(value)).hexdigest()


def unit_graph(graph: nx.Graph) -> nx.Graph:
    """Add the core benchmark's unit node loads and edge weights."""
    nx.set_node_attributes(graph, 1, "load")
    nx.set_edge_attributes(graph, 1, "weight")
    return graph


def edge_pairs(graph: nx.Graph) -> list[tuple[int, int]]:
    return sorted((min(u, v), max(u, v)) for u, v in graph.edges)


def topology_hash(graph: nx.Graph) -> str:
    """Hash labeled undirected topology including the full node count."""
    return json_hash([len(graph), edge_pairs(graph)])


def graph_statistics(graph: nx.Graph) -> dict[str, int | float]:
    """Calculate descriptive statistics for the realized graph."""
    nodes = len(graph)
    edges = graph.number_of_edges()
    degrees = list(dict(graph.degree()).values())
    return {
        "nodes": nodes,
        "edges": edges,
        "density": nx.density(graph),
        "average_degree": 2 * edges / nodes if nodes else 0.0,
        "maximum_degree": max(degrees, default=0),
        "connected_components": nx.number_connected_components(graph),
        "isolated_nodes": degrees.count(0),
    }


def graph_payload(graph: nx.Graph) -> dict[str, list]:
    """Serialize a simple undirected graph with positional node IDs."""
    if (graph.is_directed() or graph.is_multigraph()
            or set(graph) != set(range(len(graph))) or nx.number_of_selfloops(graph)):
        raise ValueError("Graph must be simple and undirected with contiguous node IDs")
    return {
        "node_loads": [graph.nodes[node]["load"] for node in range(len(graph))],
        "edges": [[u, v, graph[u][v]["weight"]] for u, v in edge_pairs(graph)],
    }


def write_graph(path: Path, graph: nx.Graph) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json_bytes(graph_payload(graph)))


def read_graph(path: Path) -> nx.Graph:
    """Load and validate a stored graph before NetworkX can merge edges."""
    payload = json.loads(path.read_bytes())
    if not isinstance(payload, dict) or set(payload) != {"node_loads", "edges"}:
        raise ValueError(f"{path}: invalid graph fields")
    loads, edges = payload["node_loads"], payload["edges"]
    if not isinstance(loads, list) or not isinstance(edges, list):
        raise ValueError(f"{path}: node_loads and edges must be lists")
    graph = nx.Graph()
    for node, load in enumerate(loads):
        if type(load) is not int or load <= 0:
            raise ValueError(f"{path}: invalid load at node {node}")
        graph.add_node(node, load=load)
    previous = (-1, -1)
    for row in edges:
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError(f"{path}: expected edge row [u, v, weight]")
        u, v, weight = row
        if (type(u) is not int or type(v) is not int or not 0 <= u < v < len(loads)
                or (u, v) <= previous):
            raise ValueError(f"{path}: invalid, duplicate, or unsorted edge {row}")
        if (type(weight) not in (int, float) or weight < 0
                or (isinstance(weight, float) and not math.isfinite(weight))):
            raise ValueError(f"{path}: invalid weight on edge {(u, v)}")
        graph.add_edge(u, v, weight=weight)
        previous = (u, v)
    return graph
