"""Optional PyMETIS baseline with exact integer CSR edge-weight conversion."""

from collections.abc import Mapping
from importlib import import_module
from importlib.metadata import version
from math import gcd
from typing import Any

import numpy as np

from graph_partitioning.evaluation.metrics import PartitionGraph, partition_capacity

from .common import MethodOutcome, PartitionConfig, canonical_assignment, integer_edge_units


def metis_adjacency(graph: PartitionGraph, dtype: np.dtype) -> tuple[np.ndarray, ...]:
    """Encode reciprocal adjacency entries, isolated rows, and integer weights."""
    units, _ = integer_edge_units(graph)
    divisor = gcd(*units) or 1
    scaled = [unit // divisor for unit in units]
    limit = np.iinfo(dtype).max
    if max(graph.total_node_load, 2 * sum(scaled), 2 * len(scaled)) > limit:
        raise OverflowError("Graph loads or exact edge weights exceed METIS index width")

    rows: list[list[tuple[int, int]]] = [[] for _ in graph.node_loads]
    for (u, v, _), weight in zip(graph.edges, scaled, strict=True):
        if weight:
            rows[u].append((v, weight))
            rows[v].append((u, weight))
    starts = [0]
    neighbors = []
    weights = []
    for row in rows:
        for neighbor, weight in sorted(row):
            neighbors.append(neighbor)
            weights.append(weight)
        starts.append(len(neighbors))
    return tuple(np.asarray(values, dtype=dtype)
                 for values in (starts, neighbors, weights, graph.node_loads))


def metis(graph: PartitionGraph, config: PartitionConfig, seed: int,
          settings: Mapping[str, Any]) -> MethodOutcome:
    try:
        backend = import_module("pymetis")
    except (ImportError, OSError) as error:
        return MethodOutcome(status="unavailable", error=f"{type(error).__name__}: {error}")

    backend_version = version("pymetis")
    ncuts, niter = settings["ncuts"], settings["niter"]
    if type(ncuts) is not int or type(niter) is not int or min(ncuts, niter) < 1:
        raise ValueError("METIS ncuts and niter must be positive integers")
    if len(graph.node_loads) < 2:
        return MethodOutcome(status="infeasible", error="Two nonempty partitions require two nodes",
                             metadata={"version": backend_version})
    _, capacity = partition_capacity(graph.total_node_load, config.partitions, config.tolerance)
    ufactor = max(1, (2 * capacity - graph.total_node_load) * 1000 // graph.total_node_load)
    options = {"seed": seed, "ufactor": ufactor, "ncuts": ncuts, "niter": niter}
    metadata = {"version": backend_version, "options": options, "recursive": False,
                "target_partition_weights": [0.5, 0.5], "contiguous": False}
    try:
        starts, neighbors, weights, loads = metis_adjacency(graph, backend.zero_copy_dtype())
        solver = backend.part_graph(
            2, adjacency=backend.CSRAdjacency(starts, neighbors), eweights=weights,
            vweights=loads, recursive=False, contiguous=False, tpwgts=[0.5, 0.5],
            options=backend.Options(**options),
        )
        parts = canonical_assignment(tuple(solver.vertex_part), len(graph.node_loads))
    except (AttributeError, ImportError, OSError, OverflowError, RuntimeError, TypeError, ValueError) as error:
        return MethodOutcome(status="unavailable", metadata=metadata,
                             error=f"{type(error).__name__}: {error}")
    return MethodOutcome(parts, metadata=metadata)
