"""Bounded CPU replay containing independent, compact partition-state snapshots."""

import random
import sys
from dataclasses import dataclass, fields, is_dataclass

from graph_partitioning.models.inputs import DecisionState


@dataclass(frozen=True, slots=True)
class Transition:
    state: DecisionState
    action: int
    reward: float
    next_state: DecisionState
    terminated: bool
    truncated: bool = False

    def __post_init__(self):
        if self.state.graph_id != self.next_state.graph_id or self.state.node_order != self.next_state.node_order:
            raise ValueError("Replay transitions must remain in the same episode graph and order")
        if self.state.terminal or not 0 <= self.action < len(self.state.action_mask) or not self.state.action_mask[self.action]:
            raise ValueError("Replay action is invalid in the recorded state")
        if self.terminated != self.next_state.terminal or self.terminated != (not any(self.next_state.action_mask)):
            raise ValueError("Only terminated transitions may have an all-zero next mask")


class ReplayBuffer:
    def __init__(self, capacity: int, seed: int) -> None:
        if capacity < 1:
            raise ValueError("Replay capacity must be positive")
        self.capacity = capacity
        self.rng = random.Random(seed)
        self.items: list[Transition] = []
        self.cursor = 0

    def __len__(self) -> int:
        return len(self.items)

    def append(self, transition: Transition) -> None:
        if len(self.items) < self.capacity:
            self.items.append(transition)
        else:
            self.items[self.cursor] = transition
        self.cursor = (self.cursor + 1) % self.capacity

    def sample(self, count: int) -> list[Transition]:
        return self.rng.sample(self.items, count)

    def measured_bytes(self) -> int:
        """Count distinct Python objects referenced by replay. Static tensors are separate."""
        seen = set()

        def count(obj):
            if id(obj) in seen:
                return 0
            seen.add(id(obj))
            size = sys.getsizeof(obj)
            if isinstance(obj, (tuple, list)):
                size += sum(map(count, obj))
            elif is_dataclass(obj):
                size += sum(count(getattr(obj, field.name)) for field in fields(obj))
            return size

        return count(self.items)
