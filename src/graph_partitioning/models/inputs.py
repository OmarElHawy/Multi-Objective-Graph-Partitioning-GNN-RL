"""Convert graph observations and immutable CPU snapshots into learned inputs."""

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from torch_geometric.data import Batch, Data

from graph_partitioning.utils.profile import Profile

NODE_WIDTH = 6
DECISION_WIDTH = 8
PARTITIONS = 2
ONE_HOT = np.eye(3, dtype=np.float32)


@dataclass(frozen=True, slots=True)
class StaticGraph:
    observation: object
    node_loads: np.ndarray
    edge_index: torch.Tensor
    degrees: np.ndarray
    target_load: float


@dataclass(frozen=True, slots=True)
class DecisionState:
    graph_id: str
    assignment: bytes
    current_node: int
    partition_loads: tuple[int, int]
    remaining_fraction: float
    assigned_neighbor_counts: tuple[int, int]
    action_mask: bytes
    node_order: tuple[int, ...] | None = None

    @property
    def terminal(self) -> bool:
        return self.current_node == -1


class GraphStore:
    """Cache static topology and structural features once per graph ID."""

    def __init__(self) -> None:
        self.graphs: dict[str, StaticGraph] = {}

    def snapshot(self, graph_id: str, obs: dict, order: tuple[int, ...] | None = None) -> DecisionState:
        topology = obs["graph"]
        static = self.graphs.get(graph_id)
        if static is None:
            links = topology.edge_links
            directed = np.concatenate((links, links[:, ::-1]), axis=0)
            degrees = np.bincount(directed[:, 0], minlength=len(obs["node_loads"]))
            static = StaticGraph(topology, obs["node_loads"],
                                 torch.tensor(directed.T, dtype=torch.long).contiguous(),
                                 degrees, int(obs["node_loads"].sum()) / PARTITIONS)
            self.graphs[graph_id] = static
        elif static.observation is not topology and not all(
            np.array_equal(left, right) for left, right in
            zip((*static.observation, static.node_loads), (*topology, obs["node_loads"]), strict=True)
        ):
            raise ValueError(f"Graph ID {graph_id} was reused with different static inputs")
        assignment = np.asarray(obs["assignment"], dtype=np.int8).tobytes()
        mask = np.asarray(obs["action_mask"], dtype=np.int8).tobytes()
        state = DecisionState(graph_id, assignment, int(obs["current_node"]),
                              tuple(map(int, obs["partition_loads"])),
                              float(obs["remaining_fraction"]),
                              tuple(map(int, obs["assigned_neighbor_counts"])), mask, order)
        if len(assignment) != len(static.node_loads) or len(mask) != PARTITIONS or any(bit not in (0, 1) for bit in mask):
            raise ValueError("Snapshot does not match graph or action dimensions")
        if state.terminal != (not any(mask)) or not -1 <= state.current_node < len(assignment):
            raise ValueError("Invalid current node or action mask")
        return state

    def observation(self, state: DecisionState) -> dict:
        """Reconstruct every Gymnasium observation field with independent dynamic arrays."""
        static = self.graphs[state.graph_id]
        loads = np.array(state.partition_loads, dtype=np.int64)
        return {
            "graph": static.observation, "node_loads": static.node_loads,
            "assignment": np.frombuffer(state.assignment, dtype=np.int8).copy(),
            "current_node": np.array(state.current_node, dtype=np.int64),
            "partition_loads": loads, "normalized_partition_loads": loads / static.target_load,
            "remaining_fraction": np.array(state.remaining_fraction, dtype=np.float64),
            "assigned_neighbor_counts": np.array(state.assigned_neighbor_counts, dtype=np.int64),
            "action_mask": np.frombuffer(state.action_mask, dtype=np.int8).copy(),
        }

    def static_bytes(self) -> int:
        return sum(sum(a.nbytes for a in (*g.observation, g.node_loads, g.degrees))
                   + g.edge_index.numel() * g.edge_index.element_size() for g in self.graphs.values())


@dataclass(frozen=True)
class ModelBatch:
    graph: Data | None
    current_indices: torch.Tensor | None
    decision: torch.Tensor
    mask: torch.Tensor


def model_batch(states: Sequence[DecisionState], store: GraphStore, *, graph: bool,
                device: torch.device | str, profile: Profile | None = None) -> ModelBatch:
    if not states:
        raise ValueError("Cannot construct an empty model batch")
    decisions, masks, graphs, local_indices = [], [], [], []
    with profile.measure("feature_construction") if profile else nullcontext():
        for state in states:
            if state.terminal:
                raise ValueError("Terminal observations cannot enter a learned action model")
            static = store.graphs[state.graph_id]
            row = static.observation.nodes[state.current_node]
            degree = max(1, int(static.degrees[state.current_node]))
            decisions.append((*row, *(load / static.target_load for load in state.partition_loads),
                              state.remaining_fraction, *(count / degree for count in state.assigned_neighbor_counts)))
            masks.append(np.frombuffer(state.action_mask, dtype=np.int8))
            if graph:
                labels = np.frombuffer(state.assignment, dtype=np.int8)
                features = np.concatenate((static.observation.nodes, ONE_HOT[labels + 1]), axis=1)
                graphs.append(Data(x=torch.from_numpy(features), edge_index=static.edge_index))
                local_indices.append(state.current_node)
        decision = torch.from_numpy(np.asarray(decisions, dtype=np.float32))
        mask = torch.from_numpy(np.asarray(masks, dtype=np.bool_))
    batch, current = None, None
    if graph:
        with profile.measure("pyg_batching") if profile else nullcontext():
            if len(graphs) == 1:
                # A single graph already has zero offset and needs no collation.
                batch = graphs[0]
                current = torch.tensor(local_indices)
            else:
                batch = Batch.from_data_list(graphs)
                current = batch.ptr[:-1] + torch.tensor(local_indices)
    with profile.measure("device_transfer", synchronize=True) if profile else nullcontext():
        return ModelBatch(batch.to(device) if batch is not None else None,
                          current.to(device) if current is not None else None,
                          decision.to(device), mask.to(device))
