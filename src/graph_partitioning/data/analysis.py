"""Render reproducible descriptive figures for training graphs and SNAP."""

import hashlib
import json
from collections import Counter, deque
from pathlib import Path
from random import Random
from statistics import mean, stdev
from tempfile import TemporaryDirectory
from typing import Any, Callable

import matplotlib
import networkx as nx
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

from .preprocess import EXTERNAL_SPLIT, read_manifest
from .serialization import json_bytes, json_hash, read_graph

FAMILY_LABELS = {"er": "Erdős–Rényi", "ba": "Barabási–Albert", "sbm": "Stochastic block"}
COLORS = {"er": "#245CA6", "ba": "#B24C18", "sbm": "#08786F"}
COMMUNITY_COLORS = ("#245CA6", "#B24C18", "#08786F", "#8647A1")
SNAP_COLOR = "#714A9A"
INK = "#14263C"
FIGURES = (
    "example_er.png", "example_ba.png", "example_sbm.png", "degree_distribution.png",
    "density_distribution.png", "average_degree_by_family.png", "connected_components.png",
    "snap_topology.png", "snap_degree_distribution.png",
)
INDEX = "figures.json"
RENDER_VERSION = 3


def new_figure(title: str, detail: str, width: float = 7.6) -> tuple[Figure, Any]:
    fig, axis = plt.subplots(figsize=(width, 4.7))
    fig.subplots_adjust(top=0.80, bottom=0.16, left=0.13, right=0.96)
    fig.text(0.07, 0.94, title, color=INK, fontsize=17, fontweight="bold", va="top")
    fig.text(0.07, 0.875, detail, color="#46576D", fontsize=9.5, va="top")
    return fig, axis


def save_figure(fig: Figure, path: Path) -> None:
    fig.savefig(path, dpi=220, facecolor="white")
    plt.close(fig)


def plot_network(graph: nx.Graph, row: dict[str, Any], seed: int, output: Path,
                 full_counts: tuple[int, int] | None = None) -> None:
    family = row["family"]
    external = full_counts is not None
    if external:
        title = "Email-Eu-core topology sample"
        detail = (f"Induced sample · {len(graph):,} of {full_counts[0]:,} nodes"
                  f" · {graph.number_of_edges():,} of {full_counts[1]:,} edges")
        color = SNAP_COLOR
    else:
        title = f"{FAMILY_LABELS[family]} training graph"
        components = nx.number_connected_components(graph)
        component_label = "component" if components == 1 else "components"
        detail = (f"{len(graph)} nodes · {graph.number_of_edges()} edges"
                  f" · {components} {component_label} · seed {row['seed']}")
        color = COLORS[family]
    fig, axis = new_figure(title, detail)
    fig.subplots_adjust(left=0.07, right=0.93, bottom=0.13)
    isolates = sorted(nx.isolates(graph))
    linked_nodes = sorted(set(graph) - set(isolates))
    positions = nx.spring_layout(graph.subgraph(linked_nodes), seed=seed, iterations=100)
    if isolates:
        x_positions = np.linspace(-0.8, 0.8, len(isolates)) if len(isolates) > 1 else [0.0]
        positions.update((node, (x, -1.25)) for node, x in zip(isolates, x_positions))
    nx.draw_networkx_edges(graph, positions, ax=axis, width=0.6, edge_color="#8395AC",
                           alpha=0.23 if external else 0.43)
    communities = row["metadata"].get("community_ids")
    node_color = color
    if communities:
        node_color = [COMMUNITY_COLORS[communities[node] % len(COMMUNITY_COLORS)]
                      for node in graph.nodes]
    nx.draw_networkx_nodes(graph, positions, ax=axis, node_color=node_color,
                           node_size=18 if external else 48, edgecolors="white", linewidths=0.5)
    axis.set_axis_off()
    if external:
        fig.text(0.07, 0.055, "Breadth-first sample rooted at the highest-degree node.",
                 color="#46576D", fontsize=9)
    elif communities:
        groups = sorted(set(communities))
        handles = [Line2D([], [], marker="o", linestyle="none",
                          color=COMMUNITY_COLORS[group % len(COMMUNITY_COLORS)],
                          label=f"Block {group + 1}") for group in groups]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.02),
                   ncol=min(4, len(groups)), frameon=False)
    if isolates:
        axis.text(0.99, 0.02, f"Isolated nodes below graph · {len(isolates)}",
                  transform=axis.transAxes, ha="right", color="#46576D", fontsize=8)
    save_figure(fig, output)


def style_axis(axis: Any, xlabel: str, ylabel: str) -> None:
    axis.set_xlabel(xlabel, labelpad=8)
    axis.set_ylabel(ylabel, labelpad=8)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#DCE4EE", linewidth=0.75)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#B1BFCE")
    axis.tick_params(length=3, color="#B1BFCE", labelcolor=INK)


def plot_training_degrees(degrees: dict[str, Counter], output: Path) -> None:
    fig, axis = new_figure("Degree distributions in synthetic training graphs",
                           "Node observations pooled across training sizes within each family")
    for family, counts in degrees.items():
        x = range(max(counts) + 1)
        total = sum(counts.values())
        axis.step(x, [counts[degree] / total for degree in x], where="mid",
                  color=COLORS[family], linewidth=2.1, label=FAMILY_LABELS[family])
    style_axis(axis, "Node degree", "Share of node observations")
    axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.legend(frameon=False)
    axis.set_ylim(bottom=0)
    save_figure(fig, output)


def plot_density(groups: dict, sizes: list[int], output: Path) -> None:
    fig, axis = new_figure("Density across synthetic training graphs",
                           "Boxes show the middle 50% of graphs in each family and size")
    positions = np.arange(len(sizes))
    for index, (family, label) in enumerate(FAMILY_LABELS.items()):
        values = [[row["density"] for row in groups[family, size]] for size in sizes]
        box = axis.boxplot(values, positions=positions + (index - 1) * 0.22,
                           widths=0.17, patch_artist=True, manage_ticks=False,
                           medianprops={"color": INK, "linewidth": 1.3},
                           flierprops={"markersize": 2, "markeredgecolor": COLORS[family]})
        for patch in box["boxes"]:
            patch.set_facecolor(COLORS[family])
            patch.set_alpha(0.62)
        axis.plot([], [], color=COLORS[family], linewidth=6, alpha=0.62, label=label)
    axis.set_xticks(positions, [str(size) for size in sizes])
    axis.set_xlim(-0.5, len(sizes) - 0.5)
    axis.set_ylim(bottom=0)
    axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    style_axis(axis, "Nodes per graph", "Share of possible edges")
    axis.legend(frameon=False)
    save_figure(fig, output)


def grouped_bars(axis: Any, groups: dict, sizes: list[int], ylabel: str,
                 metric: Callable[[dict[str, Any]], float], *, spread: bool = False) -> None:
    positions = np.arange(len(sizes))
    for index, (family, label) in enumerate(FAMILY_LABELS.items()):
        cells = [[metric(row) for row in groups[family, size]] for size in sizes]
        values = [mean(cell) for cell in cells]
        errors = [stdev(cell) if len(cell) > 1 else 0 for cell in cells] if spread else None
        axis.bar(positions + (index - 1) * 0.23, values, width=0.20, color=COLORS[family],
                 label=label, yerr=errors, capsize=3, error_kw={"linewidth": 1})
    axis.set_xticks(positions, [str(size) for size in sizes])
    style_axis(axis, "Nodes per graph", ylabel)


def plot_average_degree(groups: dict, sizes: list[int], output: Path) -> None:
    fig, axis = new_figure("Average degree by synthetic graph family",
                           "Means across training graphs · error bars show one standard deviation")
    grouped_bars(axis, groups, sizes, "Average degree", lambda row: row["average_degree"],
                 spread=True)
    axis.legend(frameon=False, loc="upper left", ncols=3, fontsize=8.2)
    axis.set_ylim(0, axis.get_ylim()[1] * 1.17)
    save_figure(fig, output)


def plot_components(groups: dict, sizes: list[int], output: Path) -> None:
    fig, placeholder = new_figure("Connected components in training graphs",
                                   "Disconnected graphs have more than one connected component")
    fig.delaxes(placeholder)
    left, right = fig.subplots(1, 2)
    fig.subplots_adjust(top=0.73, wspace=0.32, left=0.13)
    grouped_bars(left, groups, sizes, "Disconnected graphs",
                 lambda row: float(row["connected_components"] > 1))
    left.set_yticks(np.arange(0, 1.01, 0.2))
    left.set_ylim(0, 1)
    left.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    grouped_bars(right, groups, sizes, "Mean components per graph",
                 lambda row: row["connected_components"])
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center",
               bbox_to_anchor=(0.5, 0.83), ncols=3, fontsize=8.2)
    save_figure(fig, output)


def snap_sample(graph: nx.Graph, size: int, seed: int) -> tuple[nx.Graph, int]:
    root = min(graph, key=lambda node: (-graph.degree[node], node))
    queue = deque([root])
    selected = {root}
    rng = Random(seed)
    while queue and len(selected) < size:
        node = queue.popleft()
        neighbors = sorted(set(graph[node]) - selected)
        rng.shuffle(neighbors)
        for neighbor in neighbors[:size - len(selected)]:
            selected.add(neighbor)
            queue.append(neighbor)
    return graph.subgraph(selected).copy(), root


def plot_snap_degree(graph: nx.Graph, output: Path) -> None:
    fig, axis = new_figure("Email-Eu-core degree distribution",
                           f"Full preprocessed graph · {len(graph):,} nodes · {graph.number_of_edges():,} undirected edges")
    degrees = [degree for _, degree in graph.degree()]
    bins = np.arange(-0.5, max(degrees) + 10, 10)
    axis.hist(degrees, bins=bins, color=SNAP_COLOR, edgecolor="white", linewidth=0.6)
    axis.axvline(mean(degrees), color=INK, linestyle="--", linewidth=1.3,
                 label=f"Mean degree {mean(degrees):.1f}")
    axis.yaxis.set_major_locator(MaxNLocator(integer=True))
    style_axis(axis, "Node degree", "Nodes per bin")
    axis.legend(frameon=False)
    save_figure(fig, output)


def render_analysis(bundle: Path, output: Path, seed: int) -> bool:
    """Render nine PNGs and an index for their provenance and integrity."""
    rows = read_manifest(bundle)
    training = [row for row in rows if row["split"] == "train"]
    external, = (row for row in rows if row["split"] == EXTERNAL_SPLIT)
    fingerprint = json_hash({"schema": RENDER_VERSION, "seed": seed,
                             "graphs": [*training, external]})
    if output.exists():
        saved = json.loads((output / INDEX).read_bytes())
        if saved["input_sha256"] != fingerprint or set(saved["figures"]) != set(FIGURES):
            raise ValueError(f"{output}: incompatible figures; use a different output path")
        for name in FIGURES:
            if hashlib.sha256((output / name).read_bytes()).hexdigest() != saved["figures"][name]:
                raise ValueError(f"{output / name}: figure checksum mismatch")
        return False

    groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in training:
        groups.setdefault((row["family"], row["nodes"]), []).append(row)
    sizes = sorted({row["nodes"] for row in training})
    example_size = 50 if 50 in sizes else sizes[len(sizes) // 2]
    graphs_by_family = {family: Counter() for family in FAMILY_LABELS}
    for row in training:
        graph = read_graph(bundle / row["path"])
        graphs_by_family[row["family"]].update(degree for _, degree in graph.degree())
    full_snap = read_graph(bundle / external["path"])
    sample, root = snap_sample(full_snap, 120, seed)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".phase1-figures-", dir=output.parent) as staging:
        target = Path(staging) / "figures"
        target.mkdir()
        example_ids = {}
        with matplotlib.rc_context({"font.family": "DejaVu Sans", "text.color": INK,
                                    "axes.labelcolor": INK, "axes.titlesize": 12}):
            for family in FAMILY_LABELS:
                row = groups[family, example_size][0]
                plot_network(read_graph(bundle / row["path"]), row, seed,
                             target / f"example_{family}.png")
                example_ids[family] = row["graph_id"]
            plot_training_degrees(graphs_by_family, target / "degree_distribution.png")
            plot_density(groups, sizes, target / "density_distribution.png")
            plot_average_degree(groups, sizes, target / "average_degree_by_family.png")
            plot_components(groups, sizes, target / "connected_components.png")
            plot_network(sample, external, seed, target / "snap_topology.png",
                         (len(full_snap), full_snap.number_of_edges()))
            plot_snap_degree(full_snap, target / "snap_degree_distribution.png")
        index = {"input_sha256": fingerprint, "seed": seed, "synthetic_source_split": "train",
                 "synthetic_example_ids": example_ids, "snap_sample_root": root,
                 "snap_sample_nodes": sorted(sample), "snap_sample_edges": sample.number_of_edges(),
                 "figures": {name: hashlib.sha256((target / name).read_bytes()).hexdigest()
                             for name in FIGURES}}
        (target / INDEX).write_bytes(json_bytes(index))
        target.rename(output)
    return True
