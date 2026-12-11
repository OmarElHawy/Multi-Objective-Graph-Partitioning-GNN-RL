"""Shared contracts and independent scoring for partitioning methods."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from math import isclose
from time import perf_counter
from typing import Any, Literal

import networkx as nx

from graph_partitioning.env.constraints import InfeasibleGraphError
from graph_partitioning.env.partition_env import DEFAULT_ORDER, GraphPartitionEnv
from graph_partitioning.evaluation.metrics import (
    DEFAULT_CAPACITY_TOLERANCE, PartitionGraph, PartitionMetrics, evaluate_partition,
)
from graph_partitioning.evaluation.objective import DEFAULT_WEIGHTS, ObjectiveWeights

Status = Literal["ok", "infeasible", "unavailable", "error", "timeout"]


@dataclass(frozen=True)
class PartitionConfig:
    partitions: int = 2
    tolerance: float = DEFAULT_CAPACITY_TOLERANCE
    weights: ObjectiveWeights = DEFAULT_WEIGHTS
    node_order: str | tuple[int, ...] = DEFAULT_ORDER
    mask_overload: bool = True

    def __post_init__(self) -> None:
        if self.partitions != 2:
            raise ValueError("Phase 3 baselines use exactly two partitions")

    def score(self, graph: PartitionGraph, assignment: tuple[int, ...]) -> PartitionMetrics:
        return evaluate_partition(graph, assignment, partitions=self.partitions,
                                  tolerance=self.tolerance, weights=self.weights)


@dataclass(frozen=True)
class MethodOutcome:
    """Result from a method before independent feasibility and objective checks."""

    assignment: tuple[int, ...] | None = None
    status: Status = "ok"
    metadata: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    fallback_count: int | None = None
    training_seconds: float | None = None
    checkpoint_path: str | None = None
    train_seed: int | None = None
    device: str | None = "cpu"
    inference_seconds: float | None = None


@dataclass(frozen=True)
class BaselineResult:
    method: str
    status: Status
    inference_seconds: float | None
    assignment: tuple[int, ...] | None = None
    metrics: PartitionMetrics | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    fallback_count: int | None = None
    training_seconds: float | None = None
    checkpoint_path: str | None = None
    train_seed: int | None = None
    device: str | None = "cpu"

    @property
    def feasible(self) -> bool | None:
        return None if self.metrics is None else self.metrics.feasible


PartitionMethod = Callable[[PartitionGraph, PartitionConfig, int, Mapping[str, Any]], MethodOutcome]


def run_method(
    name: str, method: PartitionMethod, graph: PartitionGraph, config: PartitionConfig,
    seed: int, settings: Mapping[str, Any],
) -> BaselineResult:
    """Time the method through assignment and verify the outcome independently."""
    started = perf_counter()
    elapsed = None
    try:
        outcome = method(graph, config, seed, settings)
        elapsed = perf_counter() - started
        metrics = None
        if outcome.status == "ok":
            if outcome.assignment is None:
                raise ValueError("Successful solver returned no assignment")
            metrics = config.score(graph, outcome.assignment)
            if not metrics.complete:
                raise ValueError("Successful solver returned an incomplete assignment")
            if name == "exact" and (not metrics.feasible or not isclose(
                metrics.objective, outcome.metadata["optimal_objective"], rel_tol=1e-12, abs_tol=1e-12
            )):
                raise ValueError("Exact solver objective disagrees with independent metrics")
        elif outcome.assignment is not None:
            raise ValueError("Unsuccessful solver returned an assignment as a completed result")
        return BaselineResult(
            name, outcome.status, elapsed if outcome.inference_seconds is None else outcome.inference_seconds,
            outcome.assignment, metrics, outcome.metadata,
            outcome.error, outcome.fallback_count, outcome.training_seconds,
            outcome.checkpoint_path, outcome.train_seed, outcome.device,
        )
    except Exception as error:
        status = "infeasible" if isinstance(error, InfeasibleGraphError) else "error"
        return BaselineResult(name, status, elapsed if elapsed is not None else perf_counter() - started,
                              error=f"{type(error).__name__}: {error}",
                              device=None if "checkpoint_sha256" in settings else "cpu")


def rollout(
    graph: PartitionGraph, config: PartitionConfig, seed: int,
    select_action: Callable[[dict[str, Any]], int],
) -> MethodOutcome:
    """Run a sequential baseline through the shared environment and action mask."""
    env = GraphPartitionEnv(graph, partitions=config.partitions, tolerance=config.tolerance,
                            reward_weights=config.weights, evaluation_weights=config.weights,
                            mask_overload=config.mask_overload)
    obs, reset = env.reset(seed=seed, options={"node_order": config.node_order})
    for _ in reset["node_order"]:
        obs, _, terminated, truncated, info = env.step(select_action(obs))
    if not terminated or truncated:
        raise RuntimeError("Sequential baseline failed to complete the episode")
    if config.mask_overload and graph.total_node_load == len(graph.node_loads):
        if not info["metrics"].feasible or info["fallback_count"]:
            raise RuntimeError("Unit-load masked rollout violated its feasibility invariant")
    return MethodOutcome(
        tuple(map(int, obs["assignment"])), fallback_count=info["fallback_count"],
        metadata={"node_order": list(reset["node_order"]),
                  "fallback_events": [{"step": e.step, "node": e.node, "node_load": e.node_load,
                                       "partition": e.partition, "added_overload": e.added_overload}
                                      for e in info["fallback_events"]]},
    )


def networkx_graph(graph: PartitionGraph) -> nx.Graph:
    """Build the native solver input without dropping isolated vertices."""
    native = nx.Graph()
    native.add_nodes_from(range(len(graph.node_loads)))
    native.add_weighted_edges_from(graph.edges)
    return native


def canonical_assignment(labels: tuple[int, ...], size: int) -> tuple[int, ...]:
    """Validate solver labels and give node zero the name partition zero."""
    if len(labels) != size or any(label not in (0, 1) for label in labels):
        raise ValueError("Solver must return one binary membership label per node")
    return tuple(1 - label for label in labels) if labels[0] else labels


def integer_edge_units(graph: PartitionGraph) -> tuple[list[int], int]:
    """Represent all float64 edge weights using one exact binary denominator."""
    ratios = [weight.as_integer_ratio() for _, _, weight in graph.edges]
    denominator = max((d for _, d in ratios), default=1)
    return [numerator * (denominator // d) for numerator, d in ratios], denominator
