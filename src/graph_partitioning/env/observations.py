"""Gymnasium spaces and immutable, size-independent graph features."""

import math
from dataclasses import dataclass

import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from graph_partitioning.evaluation.metrics import PartitionGraph

# Exact integer range for the observation-space sampler and float64 normalization.
MAX_EXACT_INTEGER = 2**53 - 1
NODE_FEATURES = ("normalized_load", "normalized_degree", "normalized_weighted_degree")


def observation_space(partitions: int) -> spaces.Dict:
    """Describe a graph observation with arbitrary node and edge counts."""
    return spaces.Dict({
        "graph": spaces.Graph(
            node_space=spaces.Box(0, 1, (len(NODE_FEATURES),), dtype=np.float32),
            edge_space=spaces.Box(0, np.inf, (1,), dtype=np.float64),
        ),
        "node_loads": spaces.Sequence(spaces.Discrete(MAX_EXACT_INTEGER, start=1), stack=True),
        "assignment": spaces.Sequence(spaces.Discrete(partitions + 1, start=-1), stack=True),
        "current_node": spaces.Box(-1, MAX_EXACT_INTEGER, (), dtype=np.int64),
        "partition_loads": spaces.Box(0, MAX_EXACT_INTEGER, (partitions,), dtype=np.int64),
        "normalized_partition_loads": spaces.Box(0, partitions, (partitions,), dtype=np.float64),
        "remaining_fraction": spaces.Box(0, 1, (), dtype=np.float64),
        "assigned_neighbor_counts": spaces.Box(0, MAX_EXACT_INTEGER, (partitions,), dtype=np.int64),
        "action_mask": spaces.MultiBinary(partitions),
    })


def _immutable(array: NDArray) -> NDArray:
    # A bytes-backed array cannot be made writable by a caller using setflags.
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True, slots=True)
class GraphObservation:
    graph: spaces.GraphInstance
    node_loads: NDArray[np.int64]

    @classmethod
    def from_partition_graph(cls, data: PartitionGraph) -> "GraphObservation":
        """Create static data once, with per-graph normalization and no metadata."""
        if data.total_node_load > MAX_EXACT_INTEGER:
            raise ValueError("Total load exceeds the exact integer range of the environment")
        loads = np.array(data.node_loads, dtype=np.int64)
        degrees = np.array([len(neighbors) for neighbors in data.adjacency], dtype=np.int64)
        strengths = np.array([math.fsum(weight for _, weight in neighbors)
                              for neighbors in data.adjacency], dtype=np.float64)
        nodes = np.column_stack((loads / max(1, int(loads.max())),
                                 degrees / max(1, int(degrees.max())),
                                 strengths / max(1.0, float(strengths.max())))).astype(np.float32)
        links = np.array([(u, v) for u, v, _ in data.edges], dtype=np.int64).reshape(-1, 2)
        weights = np.array([weight for _, _, weight in data.edges], dtype=np.float64).reshape(-1, 1)
        return cls(spaces.GraphInstance(_immutable(nodes), _immutable(weights), _immutable(links)),
                   _immutable(loads))
