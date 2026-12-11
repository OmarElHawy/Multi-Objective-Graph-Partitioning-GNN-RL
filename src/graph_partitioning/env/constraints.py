"""Feasibility checks and action masks for sequential two-way partitioning."""

from dataclasses import dataclass


class InfeasibleGraphError(ValueError):
    """The graph has no capacity-feasible nonempty bipartition."""


def has_feasible_bipartition(node_loads: tuple[int, ...], capacity: int) -> bool:
    """Check whether a proper subset fits alongside its complement.

    Loads are validated positive integers. Partition symmetry lets us seek
    the smaller side, whose load is at most half of the total.
    """
    total = sum(node_loads)
    lower = max(1, total - capacity)
    upper = min(total // 2, capacity)
    if len(node_loads) < 2 or lower > upper or max(node_loads) > capacity:
        return False
    if total == len(node_loads):
        return True

    reachable = {0}
    for load in node_loads:
        additions = {subtotal + load for subtotal in reachable if subtotal + load <= upper}
        if any(value >= lower for value in additions):
            return True
        reachable.update(additions)
    return False


def added_overload(load: int, capacity: int, node_load: int) -> int:
    """Return the increase in overload of the selected partition."""
    return max(0, load + node_load - capacity) - max(0, load - capacity)


@dataclass(frozen=True, slots=True)
class ActionChoices:
    mask: tuple[bool, bool]
    fallback: bool = False


def action_choices(
    loads: tuple[int, int],
    node_load: int,
    capacity: int,
    remaining_after: int,
    *,
    mask_overload: bool,
    allow_fallback: bool,
) -> ActionChoices:
    """Compute choices for a valid sequential state on a feasible instance."""
    empty = loads.count(0)
    nonempty_safe = tuple(remaining_after >= empty - (load == 0) for load in loads)
    if not any(nonempty_safe):
        raise RuntimeError("No action can maintain two nonempty partitions")
    if not mask_overload:
        return ActionChoices(nonempty_safe)

    feasible = tuple(safe and load + node_load <= capacity
                     for safe, load in zip(nonempty_safe, loads))
    if any(feasible):
        return ActionChoices(feasible)
    if not allow_fallback:
        raise RuntimeError("Capacity masking reached a dead end on a unit-load graph")

    increases = tuple(added_overload(load, capacity, node_load) for load in loads)
    best = min(increase for safe, increase in zip(nonempty_safe, increases) if safe)
    return ActionChoices(tuple(safe and increase == best
                               for safe, increase in zip(nonempty_safe, increases)), True)
