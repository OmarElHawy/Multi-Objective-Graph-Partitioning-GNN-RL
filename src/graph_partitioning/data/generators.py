"""Deterministic NetworkX graph generation for the synthetic benchmarks."""

from dataclasses import dataclass
from random import Random
from typing import Any, Iterator

import networkx as nx

from .serialization import graph_statistics, topology_hash, unit_graph

SPLIT_ORDER = ("train", "validation", "test", "exact", "size_generalization")


@dataclass(frozen=True)
class SplitSpec:
    name: str
    sizes: tuple[int, ...]
    graphs_per_cell: int
    first_seed: int


def split_specs(config: dict[str, Any]) -> list[SplitSpec]:
    """Read the nominal allocations in fixed split and ascending size order."""
    synthetic = config["synthetic"]
    specs = []
    families = synthetic["family_order"]
    if sorted(families) != ["ba", "er", "sbm"]:
        raise ValueError("family_order must contain er, ba, and sbm once each")
    seed_limits = set()
    for name in SPLIT_ORDER:
        if name in SPLIT_ORDER[:3]:
            section = synthetic["splits"][name]
            sizes = synthetic["node_sizes"]
        else:
            section = config["exact_benchmark" if name == "exact" else name]
            sizes = section["node_sizes"]
        size_order = tuple(sorted(sizes))
        count = section["graphs_per_family_size"]
        first_seed = section["first_graph_seed"]
        if (not sizes or len(set(sizes)) != len(sizes)
                or any(type(size) is not int or size < 2 for size in sizes)
                or type(count) is not int or count < 1
                or type(first_seed) is not int or first_seed < 0):
            raise ValueError(f"Invalid allocation for {name}")
        if name == "exact" and max(sizes) > section["maximum_nodes"]:
            raise ValueError("Exact benchmark exceeds its configured node limit")
        nominal_count = len(families) * len(sizes) * count
        reserved = range(first_seed, first_seed + 1000)
        if nominal_count > len(reserved) or not seed_limits.isdisjoint(reserved):
            raise ValueError(f"Invalid or overlapping 1,000-seed block for {name}")
        seed_limits.update(reserved)
        specs.append(SplitSpec(name, size_order, count, first_seed))
    return specs


def generate_graph(
    family: str, nodes: int, seed: int, options: dict[str, Any]
) -> tuple[nx.Graph, dict[str, Any], dict[str, Any]]:
    """Generate a graph, its sampled parameters, and metadata kept off-graph."""
    rng = Random(seed)
    metadata = {}
    if family == "er":
        choices = options["target_mean_degrees"]
        if nodes < 2 or not choices or any(not 0 <= d <= nodes - 1 for d in choices):
            raise ValueError(f"Invalid ER mean-degree choices for n={nodes}")
        target = rng.choice(choices)
        probability = target / (nodes - 1)
        topology_seed = rng.getrandbits(64)
        graph = nx.fast_gnp_random_graph(nodes, probability, seed=topology_seed)
        parameters = {"target_mean_degree": target, "p": probability}
    elif family == "ba":
        choices = options["attachment_counts"]
        if not choices or any(type(m) is not int or not 1 <= m < nodes for m in choices):
            raise ValueError(f"Invalid BA attachment choices for n={nodes}")
        attachments = rng.choice(choices)
        topology_seed = rng.getrandbits(64)
        graph = nx.barabasi_albert_graph(nodes, attachments, seed=topology_seed)
        parameters = {"m": attachments}
    elif family == "sbm":
        blocks = options["blocks"]
        choices = options["within_block_probabilities"]
        between = options["between_block_probability"]
        if (type(blocks) is not int or not 1 <= blocks <= nodes or not choices
                or not 0 <= between <= 1 or any(not 0 <= p <= 1 for p in choices)):
            raise ValueError(f"Invalid SBM blocks or probabilities for n={nodes}")
        width, remainder = divmod(nodes, blocks)
        sizes = [width + (block < remainder) for block in range(blocks)]
        within = rng.choice(choices)
        probabilities = [[within if i == j else between for j in range(blocks)]
                         for i in range(blocks)]
        topology_seed = rng.getrandbits(64)
        generated = nx.stochastic_block_model(sizes, probabilities, seed=topology_seed)
        graph = nx.Graph()
        graph.add_nodes_from(range(nodes))
        graph.add_edges_from(generated.edges())
        parameters = {"block_sizes": sizes, "p_in": within, "p_out": between}
        metadata = {"community_ids": [block for block, size in enumerate(sizes)
                                     for _ in range(size)]}
    else:
        raise ValueError(f"Unsupported graph family {family!r}")
    parameters["topology_seed"] = topology_seed
    return unit_graph(graph), parameters, metadata


def synthetic_graphs(
    config: dict[str, Any],
) -> Iterator[tuple[dict[str, Any], nx.Graph]]:
    """Yield allocated graphs and deterministically replace duplicate candidates."""
    synthetic = config["synthetic"]
    families = synthetic["family_order"]
    seen: dict[str, str] = {}
    for split in split_specs(config):
        nominal_seed = split.first_seed
        replacement_seed = nominal_seed + len(families) * len(split.sizes) * split.graphs_per_cell
        for family in families:
            for nodes in split.sizes:
                options = synthetic["families"][family]
                if split.name == "exact" and family == "er":
                    choices = config["exact_benchmark"]["er_target_mean_degrees_by_size"][nodes]
                    options = {**options, "target_mean_degrees": choices}
                for index in range(split.graphs_per_cell):
                    graph_id = f"{split.name}-{family}-n{nodes}-{index:03d}"
                    seed = nominal_seed
                    replacements = []
                    while True:
                        graph, parameters, metadata = generate_graph(family, nodes, seed, options)
                        digest = topology_hash(graph)
                        if digest not in seen:
                            break
                        replacements.append({"rejected_seed": seed,
                                             "reason": "duplicate_labeled_topology",
                                             "matching_graph_id": seen[digest],
                                             "topology_sha256": digest})
                        if replacement_seed >= split.first_seed + 1000:
                            raise ValueError(f"Exhausted replacement seeds for {split.name}")
                        seed = replacement_seed
                        replacement_seed += 1
                    seen[digest] = graph_id
                    yield {
                        "graph_id": graph_id,
                        "split": split.name,
                        "family": family,
                        "nominal_seed": nominal_seed,
                        "seed": seed,
                        "replacements": replacements,
                        "parameters": parameters,
                        "metadata": metadata,
                        "topology_sha256": digest,
                        "path": f"graphs/{split.name}/{graph_id}.json",
                        **graph_statistics(graph),
                    }, graph
                    nominal_seed += 1
