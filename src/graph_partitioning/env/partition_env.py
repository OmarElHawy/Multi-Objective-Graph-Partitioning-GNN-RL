"""Gymnasium environment for sequential, capacitated graph bipartitioning."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import fsum, isclose
from numbers import Integral
from typing import Any, Literal

import gymnasium as gym
import networkx as nx
import numpy as np
from gymnasium import spaces

from graph_partitioning.evaluation.metrics import (
    DEFAULT_CAPACITY_TOLERANCE, UNASSIGNED, PartitionGraph, evaluate_partition,
    normalize_cut, partition_capacity,
)
from graph_partitioning.evaluation.objective import DEFAULT_WEIGHTS, ObjectiveWeights

from .constraints import (
    ActionChoices, InfeasibleGraphError, action_choices, added_overload, has_feasible_bipartition,
)
from .observations import GraphObservation, observation_space

Observation = dict[str, Any]
NodeOrder = Literal["descending_degree_then_node_id", "shuffled"]
DEFAULT_ORDER = "descending_degree_then_node_id"
TERMINAL_CHOICES = ActionChoices((False, False))


@dataclass(frozen=True, slots=True)
class FallbackEvent:
    step: int
    node: int
    node_load: int
    partition: int
    added_overload: int


@dataclass(frozen=True, slots=True)
class _PreparedGraph:
    data: PartitionGraph
    observation: GraphObservation
    target_load: float
    capacity: int
    degree_order: tuple[int, ...]
    variable_loads: bool


class GraphPartitionEnv(gym.Env[Observation, int]):
    """Assign one node per action and return the incremental reward for that assignment.

    A reset can select a new NetworkX graph and override the order for the
    episode. The selected graph is retained until a later reset replaces it.
    """

    metadata = {"render_modes": []}
    render_mode = None
    discount = 1.0

    def __init__(
        self,
        graph: nx.Graph | PartitionGraph | None = None,
        *,
        partitions: int = 2,
        tolerance: float = DEFAULT_CAPACITY_TOLERANCE,
        reward_weights: ObjectiveWeights = DEFAULT_WEIGHTS,
        evaluation_weights: ObjectiveWeights = DEFAULT_WEIGHTS,
        mask_overload: bool = True,
        node_order: NodeOrder = DEFAULT_ORDER,
    ) -> None:
        super().__init__()
        if not isinstance(partitions, Integral) or partitions != 2:
            raise ValueError("GraphPartitionEnv supports exactly two partitions")
        partition_capacity(2, partitions, tolerance)
        if node_order not in (DEFAULT_ORDER, "shuffled"):
            raise ValueError(f"Unknown node order {node_order!r}")
        if not isinstance(mask_overload, bool):
            raise ValueError("mask_overload must be a boolean")
        self.partitions = int(partitions)
        self.tolerance = tolerance
        self.reward_weights = reward_weights
        self.evaluation_weights = evaluation_weights
        self.mask_overload = mask_overload
        self.node_order = node_order
        self.action_space = spaces.Discrete(self.partitions)
        self.observation_space = observation_space(self.partitions)
        self._initial_graph = graph
        self._prepared: _PreparedGraph | None = None
        self._active = False

    def _prepare(self, graph: nx.Graph | PartitionGraph) -> _PreparedGraph:
        data = graph if isinstance(graph, PartitionGraph) else PartitionGraph.from_networkx(graph)
        target, capacity = partition_capacity(data.total_node_load, self.partitions, self.tolerance)
        if not has_feasible_bipartition(data.node_loads, capacity):
            raise InfeasibleGraphError(
                f"Graph has no globally feasible nonempty bipartition at capacity {capacity}"
                f" (nodes={len(data.node_loads)}, total load={data.total_node_load})"
            )
        order = tuple(sorted(range(len(data.node_loads)),
                             key=lambda node: (-len(data.adjacency[node]), node)))
        return _PreparedGraph(data, GraphObservation.from_partition_graph(data), target, capacity,
                              order, data.total_node_load != len(data.node_loads))

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        options = options or {}
        unknown = options.keys() - {"graph", "node_order"}
        if unknown:
            raise ValueError(f"Unsupported reset options: {sorted(unknown)}")
        prepared = self._prepared
        if "graph" in options:
            prepared = self._prepare(options["graph"])
        elif prepared is None and self._initial_graph is not None:
            prepared = self._prepare(self._initial_graph)
        if prepared is None:
            raise ValueError("Supply a graph to the constructor or reset options")

        order_setting = options.get("node_order", self.node_order)
        nodes = len(prepared.data.node_loads)
        if isinstance(order_setting, str):
            if order_setting not in (DEFAULT_ORDER, "shuffled"):
                raise ValueError(f"Unknown node order {order_setting!r}")
            order = prepared.degree_order
        else:
            order = self._validate_permutation(order_setting, nodes)
        super().reset(seed=seed)
        if isinstance(order_setting, str) and order_setting == "shuffled":
            order = tuple(map(int, self.np_random.permutation(nodes)))

        self._prepared = prepared
        self._initial_graph = None
        self._order = order
        self._cursor = 0
        self._assignment = np.full(nodes, UNASSIGNED, dtype=np.int8)
        self._loads = [0, 0]
        self._cut_weight = 0.0
        self._cut_increments: list[float] = []
        self._rewards: list[float] = []
        self._episode_return = 0.0
        self._fallback_events: list[FallbackEvent] = []
        self._active = True
        self._choices = self._next_choices()
        return self._observe(), {**self._info(), "node_order": self._order}

    @staticmethod
    def _validate_permutation(order: Sequence[int] | np.ndarray, nodes: int) -> tuple[int, ...]:
        if (not isinstance(order, (Sequence, np.ndarray)) or isinstance(order, bytes)
                or (isinstance(order, np.ndarray) and order.ndim != 1)):
            raise ValueError("Node order must be a valid mode or a permutation of node IDs")
        order_ids = tuple(order)
        if (len(order_ids) != nodes or any(not isinstance(node, Integral) or isinstance(node, bool)
                                           for node in order_ids)
                or set(order_ids) != set(range(nodes))):
            raise ValueError("Explicit node order must contain each node ID exactly once")
        return tuple(map(int, order_ids))

    def _next_choices(self) -> ActionChoices:
        if self._cursor == len(self._order):
            return TERMINAL_CHOICES
        node = self._order[self._cursor]
        return action_choices(
            (self._loads[0], self._loads[1]), self._prepared.data.node_loads[node],
            self._prepared.capacity, len(self._order) - self._cursor - 1,
            mask_overload=self.mask_overload, allow_fallback=self._prepared.variable_loads,
        )

    def _current_node(self) -> int:
        return self._order[self._cursor] if self._active else UNASSIGNED

    def _observe(self) -> Observation:
        graph_observation = self._prepared.observation
        node = self._current_node()
        counts = [0] * self.partitions
        if node != UNASSIGNED:
            for neighbor, _ in self._prepared.data.adjacency[node]:
                label = self._assignment[neighbor]
                if label != UNASSIGNED:
                    counts[label] += 1
        loads = np.array(self._loads, dtype=np.int64)
        return {
            "graph": graph_observation.graph,
            "node_loads": graph_observation.node_loads,
            "assignment": self._assignment.copy(),
            "current_node": np.asarray(node, dtype=np.int64),
            "partition_loads": loads,
            "normalized_partition_loads": loads / self._prepared.target_load,
            "remaining_fraction": np.asarray((len(self._order) - self._cursor) / len(self._order),
                                             dtype=np.float64),
            "assigned_neighbor_counts": np.array(counts, dtype=np.int64),
            "action_mask": np.array(self._choices.mask, dtype=np.int8),
        }

    def _info(self) -> dict[str, Any]:
        return {
            "current_node": self._current_node(),
            "assignments_made": self._cursor,
            "target_load": self._prepared.target_load,
            "capacity": self._prepared.capacity,
            "partition_loads": tuple(self._loads),
            "accumulated_cut_weight": self._cut_weight,
            "episode_return": self._episode_return,
            "fallback_active": self._choices.fallback,
            "fallback_count": len(self._fallback_events),
        }

    def step(self, action: int) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        if not self._active:
            raise gym.error.ResetNeeded("Call reset() before assigning more nodes")
        if isinstance(action, (bool, np.bool_)) or not self.action_space.contains(action):
            raise ValueError(f"Invalid partition action {action!r}")
        partition = int(action)
        if not self._choices.mask[partition]:
            raise ValueError(f"Partition action {partition} is masked at step {self._cursor + 1}")

        node = self._current_node()
        data = self._prepared.data
        node_load = data.node_loads[node]
        event = None
        if self._choices.fallback:
            event = FallbackEvent(self._cursor + 1, node, node_load, partition,
                                  added_overload(self._loads[partition], self._prepared.capacity,
                                                 node_load))
            self._fallback_events.append(event)
        newly_cut = fsum(weight for neighbor, weight in data.adjacency[node]
                         if self._assignment[neighbor] not in (UNASSIGNED, partition))
        cut_reward = -self.reward_weights.cut_penalty(normalize_cut(newly_cut, data.total_edge_weight))

        self._assignment[node] = partition
        self._loads[partition] += node_load
        self._cut_increments.append(newly_cut)
        self._cut_weight += newly_cut
        self._cursor += 1
        terminated = self._cursor == len(self._order)
        self._active = not terminated
        self._choices = self._next_choices()

        terminal_reward = 0.0
        terminal_info = {}
        if terminated:
            metrics = evaluate_partition(data, self._assignment, partitions=self.partitions,
                                         tolerance=self.tolerance, weights=self.evaluation_weights)
            self._cut_weight = fsum(self._cut_increments)
            if (tuple(self._loads) != metrics.partition_loads
                    or not isclose(self._cut_weight, metrics.edge_cut, rel_tol=1e-12)):
                raise RuntimeError("Incremental loads or cut disagree with standalone metrics")
            assert metrics.imbalance is not None
            terminal_reward = -self.reward_weights.terminal_penalty(metrics.imbalance,
                                                                     metrics.normalized_violation)
            terminal_info = {
                "metrics": metrics,
                "reward_objective": self.reward_weights.score(metrics.cut_ratio, metrics.imbalance,
                                                              metrics.normalized_violation),
                "evaluation_objective": metrics.objective,
                "fallback_events": tuple(self._fallback_events),
            }
        reward = cut_reward + terminal_reward
        self._rewards.append(reward)
        self._episode_return = fsum(self._rewards) if terminated else self._episode_return + reward
        info = {**self._info(), "assigned_node": node, "newly_cut_weight": newly_cut,
                "cut_reward": cut_reward, "terminal_reward": terminal_reward,
                "fallback_event": event, **terminal_info}
        return self._observe(), reward, terminated, False, info
