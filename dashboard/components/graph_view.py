"""Deterministic, interactive graph views built from saved topology and assignments."""

from __future__ import annotations

import random
from typing import Any

import altair as alt
import networkx as nx
import pandas as pd


PARTITION_COLORS = {0: "#3478B8", 1: "#E48B36", -1: "#A0A8B0"}


def visualization_frame(
    graph: nx.Graph,
    assignment_a: list[int] | tuple[int, ...],
    assignment_b: list[int] | tuple[int, ...] | None = None,
    *,
    seed: int = 2025,
    max_nodes: int = 240,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Create node/edge plotting tables with the same seeded layout for both results."""
    if len(assignment_a) != len(graph) or (assignment_b is not None and len(assignment_b) != len(graph)):
        raise ValueError("Assignment length must match the complete graph node count")
    full_nodes = len(graph)
    sampled = full_nodes > max_nodes
    if sampled:
        rng = random.Random(seed)
        visible = sorted(rng.sample(list(graph.nodes), max_nodes))
        view = graph.subgraph(visible).copy()
    else:
        visible = list(graph.nodes)
        view = graph
    positions = nx.spring_layout(view, seed=seed, weight=None, iterations=50)
    nodes = []
    for node in visible:
        nodes.append({
            "node": int(node), "x": float(positions[node][0]), "y": float(positions[node][1]),
            "partition_a": int(assignment_a[node]),
            "partition_b": int(assignment_b[node]) if assignment_b is not None else None,
            "degree": int(graph.degree[node]), "load": int(graph.nodes[node].get("load", 1)),
            "color": PARTITION_COLORS.get(int(assignment_a[node]), PARTITION_COLORS[-1]),
        })
    node_frame = pd.DataFrame(nodes)
    edges = []
    for edge_index, (u, v, data) in enumerate(sorted(view.edges(data=True))):
        cut_a = assignment_a[u] != assignment_a[v]
        cut_b = assignment_b[u] != assignment_b[v] if assignment_b is not None else None
        edges.extend([
            {"edge_id": edge_index, "point": 0, "x": float(positions[u][0]), "y": float(positions[u][1]),
             "cut_a": bool(cut_a), "cut_b": cut_b, "weight": float(data.get("weight", 1))},
            {"edge_id": edge_index, "point": 1, "x": float(positions[v][0]), "y": float(positions[v][1]),
             "cut_a": bool(cut_a), "cut_b": cut_b, "weight": float(data.get("weight", 1))},
        ])
    edge_frame = pd.DataFrame(edges, columns=["edge_id", "point", "x", "y", "cut_a", "cut_b", "weight"])
    metadata = {
        "full_nodes": full_nodes,
        "full_edges": graph.number_of_edges(),
        "visible_nodes": len(visible),
        "visible_edges": view.number_of_edges(),
        "sampled": sampled,
        "layout_seed": seed,
    }
    return node_frame, edge_frame, metadata


def graph_chart(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    *,
    comparison: bool = False,
    height: int = 580,
) -> alt.Chart:
    """Layer graph edges and nodes; hover reveals saved partition attributes."""
    edge_layer = alt.Chart(edges).mark_line(strokeWidth=1.15, opacity=0.42).encode(
        x=alt.X("x:Q", axis=None), y=alt.Y("y:Q", axis=None),
        detail="edge_id:N", order="point:O",
        color=alt.condition(alt.datum.cut_a, alt.value("#DC4A4A"), alt.value("#A6B0BA")),
        tooltip=[alt.Tooltip("edge_id:N", title="Edge"), alt.Tooltip("cut_a:N", title="Cut edge"),
                 alt.Tooltip("weight:Q", title="Weight")],
    )
    tooltips = [
        alt.Tooltip("node:Q", title="Node ID"), alt.Tooltip("partition_a:Q", title="Partition A"),
        alt.Tooltip("degree:Q", title="Degree"), alt.Tooltip("load:Q", title="Node load"),
    ]
    if comparison and "partition_b" in nodes:
        tooltips.insert(2, alt.Tooltip("partition_b:Q", title="Partition B"))
    node_layer = alt.Chart(nodes).mark_circle(size=130, stroke="#FFFFFF", strokeWidth=0.8).encode(
        x=alt.X("x:Q", axis=None), y=alt.Y("y:Q", axis=None),
        color=alt.Color("color:N", scale=None, legend=None),
        tooltip=tooltips,
    )
    return (edge_layer + node_layer).properties(height=height).configure_view(stroke=None).interactive()
