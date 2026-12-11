"""Check nonempty safeguards, subset-sum eligibility, and weighted fallback."""

from itertools import combinations, product

import networkx as nx
import pytest

from graph_partitioning.env.constraints import InfeasibleGraphError, action_choices, added_overload
from graph_partitioning.env.constraints import has_feasible_bipartition
from graph_partitioning.env.partition_env import FallbackEvent, GraphPartitionEnv


def test_subset_sum_matches_enumeration_on_small_load_vectors() -> None:
    for loads in product(range(1, 5), repeat=4):
        total = sum(loads)
        for capacity in range(1, 10):
            direct = any(total - capacity <= sum(group) <= capacity
                         for size in (1, 2, 3) for group in combinations(loads, size))
            assert has_feasible_bipartition(loads, capacity) == direct


def test_masks_all_unit_load_dead_end_and_empty_partition_actions() -> None:
    def check_all(loads: tuple[int, int], remaining: int, capacity: int) -> None:
        if not remaining:
            assert all(0 < load <= capacity for load in loads)
            return
        choices = action_choices(loads, 1, capacity, remaining - 1,
                                 mask_overload=True, allow_fallback=False)
        assert any(choices.mask) and not choices.fallback
        for action, allowed in enumerate(choices.mask):
            if allowed:
                updated = tuple(load + (index == action) for index, load in enumerate(loads))
                assert max(updated) <= capacity
                assert remaining - 1 >= updated.count(0)
                check_all(updated, remaining - 1, capacity)

    for nodes in range(2, 10):
        check_all((0, 0), nodes, (nodes + 1) // 2)
    assert action_choices((3, 0), 1, 2, 0, mask_overload=False,
                          allow_fallback=False).mask == (False, True)


def test_fallback_preserves_nonempty_choices_and_ties_on_added_overload() -> None:
    choices = action_choices((6, 6), 2, 7, 0, mask_overload=True, allow_fallback=True)
    assert choices.fallback and choices.mask == (True, True)
    assert added_overload(7, 7, 3) == added_overload(8, 7, 3) == 3
    forced = action_choices((3, 0), 1, 3, 0, mask_overload=True, allow_fallback=True)
    assert not forced.fallback and forced.mask == (False, True)


def test_feasible_weighted_graph_can_reach_a_sequential_dead_end() -> None:
    graph = nx.empty_graph(4)
    nx.set_node_attributes(graph, dict(enumerate([2, 2, 3, 3])), "load")
    env = GraphPartitionEnv(graph)
    env.reset()
    for action in (0, 0, 1):
        obs, _, terminated, truncated, info = env.step(action)
        assert not terminated and not truncated and info["fallback_count"] == 0
    assert info["fallback_active"] and obs["action_mask"].tolist() == [0, 1]
    with pytest.raises(ValueError, match="masked"):
        env.step(0)
    obs, reward, terminated, truncated, info = env.step(1)
    assert terminated and not truncated
    assert obs["assignment"].tolist() == [0, 0, 1, 1]
    assert info["fallback_count"] == 1 and not info["fallback_active"]
    assert info["fallback_events"] == (FallbackEvent(4, 3, 3, 1, 1),)
    assert info["fallback_event"] == info["fallback_events"][0]
    assert info["metrics"].partition_loads == (4, 6)
    assert info["metrics"].total_overload == 1 and not info["metrics"].feasible
    assert reward == pytest.approx(-1.1)
    _, info = env.reset()
    assert info["fallback_count"] == 0


def test_globally_infeasible_graph_is_explicitly_rejected_before_replacing_episode() -> None:
    env = GraphPartitionEnv(nx.path_graph(4))
    env.reset()
    env.step(0)
    impossible = nx.empty_graph(3)
    nx.set_node_attributes(impossible, {0: 4, 1: 4, 2: 2}, "load")
    with pytest.raises(InfeasibleGraphError, match="globally feasible.*capacity 5"):
        env.reset(options={"graph": impossible})
    obs, _, _, _, info = env.step(1)
    assert info["assignments_made"] == 2
    assert obs["assignment"].tolist() == [-1, 0, 1, -1]
