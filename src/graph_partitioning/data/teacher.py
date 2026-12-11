"""Collect frozen Greedy labels using an explicitly authorized graph split."""

import json
from dataclasses import dataclass
from pathlib import Path

from graph_partitioning.baselines.common import PartitionConfig
from graph_partitioning.baselines.greedy import select_greedy_action
from graph_partitioning.data.serialization import json_hash
from graph_partitioning.env.partition_env import GraphPartitionEnv
from graph_partitioning.evaluation.runner import existing_bundle, prepare_instance, select_records
from graph_partitioning.models.inputs import DecisionState, GraphStore


@dataclass(frozen=True, slots=True)
class TeacherExample:
    state: DecisionState
    action: int


def frozen_teacher(selection: Path, bundle: Path) -> dict:
    run = json.loads((selection.parent / "run.json").read_bytes())
    if selection.name != "selection.json" or not existing_bundle(selection.parent, run["provenance"]):
        raise ValueError("Expected the verified Phase 3 Greedy selection artifact")
    saved = json.loads(selection.read_bytes())
    validation = select_records(bundle, "validation", allowed_splits={"validation"})
    if (saved["source_split"] != "validation" or saved["dataset_hash"] != json_hash(validation)
            or saved["tuning_input_hash"] != run["input_hash"]):
        raise ValueError("The frozen Greedy artifact does not match this dataset")
    return saved


def per_cell(records: list[dict], count: int) -> list[dict]:
    counts = {}
    chosen = []
    for row in records:
        key = row["family"], row["nodes"]
        if counts.get(key, 0) < count:
            chosen.append(row)
            counts[key] = counts.get(key, 0) + 1
    if not chosen or any(value != count for value in counts.values()):
        raise ValueError("Insufficient graphs for the prescribed per-cell subset")
    return chosen


def collect_teacher(bundle: Path, records: list[dict], coefficient: float, config: PartitionConfig,
                    store: GraphStore, *, split: str = "train", seed: int = 0) -> list[TeacherExample]:
    if split not in {"train", "validation"} or any(row["split"] != split for row in records):
        raise ValueError("Teacher collection is restricted to the requested training or validation split")
    trusted = {row["graph_id"]: row for row in select_records(bundle, split, allowed_splits={split})}
    if any(trusted.get(row["graph_id"]) != row for row in records):
        raise ValueError("Teacher graphs must be authentic entries from the selected manifest split")
    examples = []
    for row in records:
        graph = prepare_instance(bundle, row)
        env = GraphPartitionEnv(graph, tolerance=config.tolerance, mask_overload=config.mask_overload)
        obs, info = env.reset(seed=seed, options={"node_order": config.node_order})
        order = info["node_order"]
        finished = False
        while not finished:
            teacher = select_greedy_action(graph, obs, coefficient, graph.total_node_load / config.partitions)
            state = store.snapshot(row["graph_id"], obs, order)
            examples.append(TeacherExample(state, teacher))
            obs, _, finished, truncated, _ = env.step(teacher)
            if truncated:
                raise RuntimeError("Truncated teacher trajectory")
    return examples
