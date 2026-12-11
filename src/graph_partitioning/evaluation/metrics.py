"""Standalone metrics for undirected, possibly weighted partition instances."""

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import fsum, isfinite
from numbers import Integral, Real

import networkx as nx
import numpy as np

from .objective import DEFAULT_WEIGHTS, ObjectiveWeights

UNASSIGNED = -1
DEFAULT_CAPACITY_TOLERANCE = 0.05


@dataclass(frozen=True, slots=True)
class PartitionGraph:
    """A validated, immutable topology shared by metrics and the environment."""

    node_loads: tuple[int, ...]
    edges: tuple[tuple[int, int, float], ...]
    adjacency: tuple[tuple[tuple[int, float], ...], ...]
    total_node_load: int
    total_edge_weight: float

    @classmethod
    def from_networkx(cls, graph: nx.Graph) -> "PartitionGraph":
        """Use Phase 1 node/edge attributes, with unit defaults when absent."""
        if (not isinstance(graph, nx.Graph) or graph.is_directed()
                or graph.is_multigraph() or nx.number_of_selfloops(graph)):
            raise ValueError("Expected a simple undirected NetworkX graph without self-loops")
        size = len(graph)
        if not size or set(graph) != set(range(size)) or any(
            not isinstance(node, Integral) or isinstance(node, bool) for node in graph
        ):
            raise ValueError("Expected nonempty graph with integer node IDs from 0 to n-1")

        loads = []
        for node in range(size):
            load = graph.nodes[node].get("load", 1)
            if not isinstance(load, Integral) or isinstance(load, bool) or load <= 0:
                raise ValueError(f"Node {node} requires a positive integer load")
            loads.append(int(load))

        edges = []
        for left, right, data in graph.edges(data=True):
            weight = data.get("weight", 1)
            if not isinstance(weight, Real) or isinstance(weight, bool):
                raise ValueError(f"Edge {(left, right)} requires a finite nonnegative weight")
            try:
                value = float(weight)
            except OverflowError as error:
                raise ValueError(f"Edge {(left, right)} weight is outside float64 range") from error
            if not isfinite(value) or value < 0:
                raise ValueError(f"Edge {(left, right)} requires a finite nonnegative weight")
            if value == 0 and weight != 0:
                raise ValueError(f"Edge {(left, right)} weight is below float64 range")
            u, v = sorted((int(left), int(right)))
            edges.append((u, v, value))
        edges.sort()
        neighbors: list[list[tuple[int, float]]] = [[] for _ in range(size)]
        for u, v, weight in edges:
            neighbors[u].append((v, weight))
            neighbors[v].append((u, weight))
        try:
            edge_total = fsum(weight for _, _, weight in edges)
        except OverflowError as error:
            raise ValueError("Total edge weight exceeds the floating-point range") from error
        return cls(tuple(loads), tuple(edges), tuple(map(tuple, neighbors)), sum(loads), edge_total)


@dataclass(frozen=True, slots=True)
class PartitionMetrics:
    """Metrics of a full or explicitly partial assignment.

    For partial assignments, cut uses assigned endpoints, interim loads and
    violations use the full graph's capacity, and imbalance/objective are None.
    """

    total_node_load: int
    total_edge_weight: float
    edge_cut: float
    cut_ratio: float
    partition_loads: tuple[int, ...]
    target_load: float
    capacity: int
    imbalance: float | None
    empty_partitions: int
    overloaded_partitions: int
    total_overload: int
    normalized_violation: float
    assigned_nodes: int
    complete: bool
    feasible: bool
    objective: float | None


def _positive_partition_inputs(total_node_load: int, partitions: int) -> None:
    for name, value in (("total_node_load", total_node_load), ("partitions", partitions)):
        if not isinstance(value, Integral) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")


def partition_capacity(
    total_node_load: int, partitions: int, tolerance: float = DEFAULT_CAPACITY_TOLERANCE
) -> tuple[float, int]:
    """Return B and max(ceil(B), floor(B * (1 + tolerance)))."""
    _positive_partition_inputs(total_node_load, partitions)
    if (not isinstance(tolerance, Real) or isinstance(tolerance, bool)
            or not isfinite(tolerance) or tolerance < 0):
        raise ValueError("Capacity tolerance must be a finite nonnegative number")
    target = Fraction(int(total_node_load), int(partitions))
    # Use the decimal tolerance from the experiment configuration at floor boundaries.
    tolerant_target = target * (1 + Fraction(str(tolerance)))
    capacity = max(-(-target.numerator // target.denominator),
                   tolerant_target.numerator // tolerant_target.denominator)
    try:
        float_target = float(target)
    except OverflowError as error:
        raise ValueError("Target load exceeds the floating-point range") from error
    if float_target == 0:
        raise ValueError("Target load is below the floating-point range")
    return float_target, capacity


def normalize_cut(edge_cut: float, total_edge_weight: float) -> float:
    """Normalize a full or incremental cut, including edgeless graphs."""
    return edge_cut / total_edge_weight if total_edge_weight else 0.0


def load_imbalance(max_load: int, total_node_load: int, partitions: int) -> float:
    """Calculate max(L_j) / B - 1 with integers until the final division."""
    return (int(max_load) * int(partitions) - total_node_load) / total_node_load


def evaluate_partition(
    graph: nx.Graph | PartitionGraph,
    assignment: Sequence[int] | np.ndarray,
    *,
    partitions: int = 2,
    tolerance: float = DEFAULT_CAPACITY_TOLERANCE,
    weights: ObjectiveWeights = DEFAULT_WEIGHTS,
) -> PartitionMetrics:
    """Count each undirected crossing edge once and score a complete partition."""
    data = graph if isinstance(graph, PartitionGraph) else PartitionGraph.from_networkx(graph)
    target, capacity = partition_capacity(data.total_node_load, partitions, tolerance)
    if (not isinstance(assignment, (Sequence, np.ndarray))
            or isinstance(assignment, (str, bytes))):
        raise ValueError("Assignment must be a sequence of partition IDs in node order")
    try:
        labels = tuple(assignment)
    except TypeError as error:
        raise ValueError("Assignment must be a sequence of partition IDs in node order") from error
    if len(labels) != len(data.node_loads):
        raise ValueError(f"Assignment requires exactly {len(data.node_loads)} entries")

    loads = [0] * partitions
    assigned = 0
    for node, (label, load) in enumerate(zip(labels, data.node_loads)):
        if (not isinstance(label, Integral) or isinstance(label, bool)
                or not UNASSIGNED <= label < partitions):
            raise ValueError(f"Invalid partition ID {label!r} at node {node}")
        if label != UNASSIGNED:
            loads[label] += load
            assigned += 1

    cut = fsum(weight for u, v, weight in data.edges
               if labels[u] != UNASSIGNED and labels[v] != UNASSIGNED and labels[u] != labels[v])
    ratio = normalize_cut(cut, data.total_edge_weight)
    empty = loads.count(0)
    overloaded = sum(load > capacity for load in loads)
    overload = sum(max(0, load - capacity) for load in loads)
    violation = (overload + empty) / data.total_node_load
    complete = assigned == len(labels)
    imbalance = load_imbalance(max(loads), data.total_node_load, partitions) if complete else None
    objective = weights.score(ratio, imbalance, violation) if imbalance is not None else None
    return PartitionMetrics(
        total_node_load=data.total_node_load, total_edge_weight=data.total_edge_weight,
        edge_cut=cut, cut_ratio=ratio, partition_loads=tuple(loads), target_load=target,
        capacity=capacity, imbalance=imbalance, empty_partitions=empty,
        overloaded_partitions=overloaded, total_overload=overload,
        normalized_violation=violation, assigned_nodes=assigned, complete=complete,
        feasible=complete and not empty and not overloaded, objective=objective,
    )
