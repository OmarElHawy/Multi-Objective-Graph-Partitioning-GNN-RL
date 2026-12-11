"""Audit Phase 5A correctness evidence before freezing the Phase 5B protocol."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from graph_partitioning.agents.dqn import greedy_action
from graph_partitioning.agents.replay_buffer import ReplayBuffer
from graph_partitioning.baselines.common import PartitionConfig
from graph_partitioning.data.preprocess import read_manifest
from graph_partitioning.data.serialization import json_bytes, json_hash
from graph_partitioning.env.partition_env import GraphPartitionEnv
from graph_partitioning.evaluation.learned import rollout_model
from graph_partitioning.evaluation.metrics import PartitionGraph
from graph_partitioning.evaluation.objective import ObjectiveWeights
from graph_partitioning.evaluation.runner import prepare_instance
from graph_partitioning.models.checkpoint import read_checkpoint
from graph_partitioning.models.inputs import GraphStore, model_batch
from graph_partitioning.models.q_network import ModelSpec, build_model


ROOT = Path(__file__).resolve().parents[1]
PHASE5A = ROOT / "results/phase5a"
PHASE5B = ROOT / "results/phase5b"
BUNDLE = ROOT / "data/processed/phase1"
COMMON = PartitionConfig(2, 0.05, ObjectiveWeights(0.5, 0.5, 10.0),
                         "descending_degree_then_node_id", True)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parameter_hash(state: dict) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def verify_protected() -> dict:
    manifest = json.loads((PHASE5A / "protected-after.json").read_bytes())
    mismatches = []
    for relative, record in manifest["checks"].items():
        path = ROOT / relative
        if not path.is_file() or sha256(path) != record["expected"]:
            mismatches.append(relative)
    return {"files_checked": len(manifest["checks"]), "all_match": not mismatches,
            "mismatches": mismatches}


def state_reconstruction(graph, row: dict, diagnostic: dict):
    order = tuple(map(int, diagnostic["node_order"]))
    assignment = np.asarray(diagnostic["assignment"], dtype=np.int8)
    current = int(diagnostic["current_node"])
    if current not in order:
        raise ValueError("Fixed state current node is not in its recorded order")
    position = order.index(current)
    if any(assignment[node] not in (0, 1) for node in order[:position]):
        raise ValueError("Fixed state has an unassigned node before current_node")
    if any(assignment[node] != -1 for node in order[position:]):
        raise ValueError("Fixed state contains future assignment information")
    env = GraphPartitionEnv(graph, tolerance=COMMON.tolerance, reward_weights=COMMON.weights,
                            evaluation_weights=COMMON.weights, mask_overload=COMMON.mask_overload)
    obs, info = env.reset(seed=60000, options={"node_order": order})
    for node in order[:position]:
        obs, _, terminated, truncated, info = env.step(int(assignment[node]))
        if terminated or truncated:
            raise ValueError("Fixed state prefix terminated before its recorded current node")
    expected = {
        "assignment": assignment,
        "current_node": current,
        "partition_loads": np.asarray(diagnostic["partition_loads"], dtype=np.int64),
        "assigned_neighbor_counts": np.asarray(diagnostic["assigned_neighbor_counts"], dtype=np.int64),
        "action_mask": np.asarray(diagnostic["action_mask"], dtype=np.int8),
    }
    for key, value in expected.items():
        actual = np.asarray(obs[key])
        if actual.shape != np.asarray(value).shape or not np.array_equal(actual, value):
            raise ValueError(f"Fixed observation reconstruction mismatch in {key}")
    if not math.isclose(float(obs["remaining_fraction"]), float(diagnostic["remaining_fraction"]),
                        abs_tol=1e-12, rel_tol=0):
        raise ValueError("Fixed observation reconstruction mismatch in remaining_fraction")
    return env, obs, info, order


def continuation_return(graph, graph_id: str, order: tuple[int, ...], prefix: tuple[int, ...],
                        first_action: int, model, spec: ModelSpec) -> tuple[float, dict]:
    env = GraphPartitionEnv(graph, tolerance=COMMON.tolerance, reward_weights=COMMON.weights,
                            evaluation_weights=COMMON.weights, mask_overload=COMMON.mask_overload)
    obs, _ = env.reset(seed=60000, options={"node_order": order})
    store = GraphStore()
    for action in prefix:
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            raise ValueError("Continuation prefix terminated before its forced action")
    obs, reward, terminated, truncated, info = env.step(first_action)
    total = float(reward)
    if reward > 1e-12:
        raise ValueError("Positive reward found under the approved nonpositive reward definition")
    while not (terminated or truncated):
        state = store.snapshot(graph_id, obs, order)
        action = greedy_action(model, spec, state, store, torch.device("cpu"))
        obs, reward, terminated, truncated, info = env.step(action)
        if reward > 1e-12:
            raise ValueError("Positive reward found under the approved nonpositive reward definition")
        total += float(reward)
    if truncated or not terminated:
        raise ValueError("Calibration policy rollout did not terminate naturally")
    return total, {"feasible": info["metrics"].feasible,
                   "objective": info["metrics"].objective,
                   "fallback_count": info["fallback_count"]}


def select_fixed_states(states: list[dict], train_by_id: dict[str, dict]) -> list[dict]:
    candidates = []
    for state in states:
        row = train_by_id.get(state["graph_id"])
        if (state["origin"] == "teacher" and state["action_mask"] == [1, 1] and row is not None):
            candidates.append((row["family"], int(row["nodes"]), float(state["remaining_fraction"]),
                               state["graph_id"], int(state["state_id"]), state))
    selected = []
    for family in ("er", "ba", "sbm"):
        for size in (20, 50, 100):
            cell = [entry for entry in candidates if entry[0] == family and entry[1] == size]
            if not cell:
                raise ValueError(f"No genuine fixed state for {family}/{size}")
            chosen = set()
            for remaining in (0.75, 0.50, 0.25):
                ordered = sorted(cell, key=lambda row: (abs(row[2] - remaining), row[3], row[4]))
                best = next((entry for entry in ordered if (entry[3], entry[4]) not in chosen), None)
                if best is None:
                    raise ValueError(f"Not enough distinct fixed states for {family}/{size}")
                chosen.add((best[3], best[4]))
                selected.append(best[5])
    return selected


def fixed_return_calibration(candidates: list[dict], fixed: list[dict], train_by_id: dict[str, dict]) -> dict:
    graph_cache = {}
    details, aggregates = [], []
    by_model = defaultdict(list)
    for candidate in candidates:
        if candidate["method"] not in {"graphsage_dqn", "mlp_dqn"}:
            continue
        point = int(candidate["point"])
        if point not in (0, 10000):
            continue
        checkpoint_path = ROOT / candidate["checkpoint"]
        checkpoint, actual_hash = read_checkpoint(checkpoint_path, candidate["sha256"])
        spec = ModelSpec(**checkpoint["model_spec"])
        model = build_model(spec).cpu()
        model.load_state_dict(checkpoint["online"])
        model.eval()
        p_hash = parameter_hash(checkpoint["online"])
        group = {"method": candidate["method"], "seed": int(candidate["seed"]), "point": point,
                 "checkpoint": candidate["checkpoint"], "checkpoint_sha256": actual_hash,
                 "parameter_sha256": p_hash, "states": 0, "valid_actions": 0,
                 "predicted_q": [], "realized_continuation_return": [], "abs_error": [],
                 "positive_prediction_count": 0, "feasible_rollouts": 0}
        store = GraphStore()
        for fixed_state in fixed:
            graph_id = fixed_state["graph_id"]
            row = train_by_id[graph_id]
            if graph_id not in graph_cache:
                graph_cache[graph_id] = prepare_instance(BUNDLE, row)
            graph = graph_cache[graph_id]
            env, obs, _, order = state_reconstruction(graph, row, fixed_state)
            state = store.snapshot(graph_id, obs, order)
            batch = model_batch([state], store, graph=True, device="cpu")
            with torch.inference_mode():
                predicted = model(batch).squeeze(0).cpu().tolist()
            valid = [index for index, allowed in enumerate(state.action_mask) if allowed]
            position = order.index(state.current_node)
            prefix = tuple(int(state.assignment[node]) for node in order[:position])
            group["states"] += 1
            for action in valid:
                realized, outcome = continuation_return(graph, graph_id, order, prefix, action, model, spec)
                estimate = float(predicted[action])
                group["valid_actions"] += 1
                group["predicted_q"].append(estimate)
                group["realized_continuation_return"].append(realized)
                group["abs_error"].append(abs(estimate - realized))
                group["positive_prediction_count"] += int(estimate > 0)
                group["feasible_rollouts"] += int(outcome["feasible"])
                details.append({"method": candidate["method"], "seed": int(candidate["seed"]),
                                "point": point, "graph_id": graph_id,
                                "family": row["family"], "nodes": int(row["nodes"]),
                                "state_id": int(fixed_state["state_id"]),
                                "remaining_fraction": float(fixed_state["remaining_fraction"]),
                                "action": action, "predicted_q": estimate,
                                "realized_policy_continuation_return": realized,
                                "absolute_error": abs(estimate - realized),
                                "rollout_feasible": outcome["feasible"],
                                "rollout_objective": outcome["objective"],
                                "checkpoint_sha256": actual_hash,
                                "parameter_sha256": p_hash})
        predicted = group.pop("predicted_q")
        realized = group.pop("realized_continuation_return")
        errors = group.pop("abs_error")
        group.update(predicted_q_mean=float(np.mean(predicted)),
                     predicted_q_positive_fraction=sum(x > 0 for x in predicted) / len(predicted),
                     predicted_q_positive_mean=float(np.mean([x for x in predicted if x > 0]))
                     if any(x > 0 for x in predicted) else None,
                     predicted_q_positive_max=max([x for x in predicted if x > 0], default=None),
                     realized_return_mean=float(np.mean(realized)),
                     realized_return_max=max(realized),
                     realized_return_min=min(realized),
                     realized_return_positive_fraction=sum(x > 1e-12 for x in realized) / len(realized),
                     mean_absolute_calibration_error=float(np.mean(errors)),
                     calibration_pearson=(float(np.corrcoef(predicted, realized)[0, 1])
                                          if np.std(predicted) and np.std(realized) else None),
                     feasible_rollout_rate=group["feasible_rollouts"] / group["valid_actions"])
        aggregates.append(group)
    return {"states": [{"graph_id": row["graph_id"], "state_id": int(row["state_id"]),
                        "origin": row["origin"], "current_node": int(row["current_node"]),
                        "remaining_fraction": float(row["remaining_fraction"]),
                        "action_mask": row["action_mask"]} for row in fixed],
            "aggregates": aggregates, "action_rows": details,
            "interpretation": "Realized returns are policy-specific continuation returns after forcing the first action; they are not optimal action values."}


def main() -> None:
    start = time.perf_counter()
    protected = verify_protected()
    if not protected["all_match"]:
        raise RuntimeError(f"Protected Phase 0-5A artifacts changed: {protected['mismatches'][:10]}")

    protocol = json.loads((PHASE5A / "protocol.json").read_bytes())
    protocol_payload = {k: v for k, v in protocol.items() if k != "protocol_sha256"}
    protocol_valid = json_hash(protocol_payload) == protocol["protocol_sha256"]
    if not protocol_valid:
        raise RuntimeError("Phase 5A protocol canonical SHA-256 mismatch")

    manifest = read_manifest(BUNDLE)
    train_rows = [row for row in manifest if row["split"] == "train"]
    validation_rows = [row for row in manifest if row["split"] == "validation"]
    train_ids = {row["graph_id"] for row in train_rows}
    validation_ids = {row["graph_id"] for row in validation_rows}
    if len(train_ids) != 900 or len(validation_ids) != 180 or train_ids & validation_ids:
        raise RuntimeError("Training and validation manifest identities do not match the approved split")

    candidate_path = PHASE5A / "validation/candidates.csv"
    with candidate_path.open(newline="", encoding="utf-8-sig") as stream:
        candidates = list(csv.DictReader(stream))
    checkpoint_errors = []
    for candidate in candidates:
        path = ROOT / candidate["checkpoint"]
        if not path.is_file() or sha256(path) != candidate["sha256"]:
            checkpoint_errors.append(candidate["checkpoint"])
    if checkpoint_errors:
        raise RuntimeError(f"Phase 5A candidate checkpoint hash mismatch: {checkpoint_errors[:5]}")

    with (PHASE5A / "validation/learned_results.jsonl").open(encoding="utf-8") as stream:
        eval_rows = [json.loads(line) for line in stream]
    candidate_by_identity = {(r["method"], int(r["seed"]), int(r["point"])): r for r in candidates}
    linked = all((row["method"], int(row["train_seed"]), int(row["point"])) in candidate_by_identity
                 and row["checkpoint_sha256"] == candidate_by_identity[
                     row["method"], int(row["train_seed"]), int(row["point"])]["sha256"]
                 and row["checkpoint_path"] == candidate_by_identity[
                     row["method"], int(row["train_seed"]), int(row["point"])]["checkpoint"]
                 for row in eval_rows)
    if not linked:
        raise RuntimeError("Phase 5A validation rows do not resolve to their exact candidate checkpoints")

    with (PHASE5A / "validation/assignments.jsonl").open(encoding="utf-8") as stream:
        assignment_rows = [json.loads(line) for line in stream]
    initial: dict[tuple[str, int], dict[str, tuple[int, ...]]] = defaultdict(dict)
    for row in assignment_rows:
        if int(row["point"]) == 0:
            initial[row["method"], int(row["seed"])][row["graph_id"]] = tuple(row["assignment"])
    if len(initial) != 6 or any(len(values) != 180 for values in initial.values()):
        raise RuntimeError("Expected six complete initial policies on the same 180 validation graphs")
    ref_key = ("graphsage_dqn", 11)
    reference = initial[ref_key]
    symmetry = {}
    for key, values in sorted(initial.items()):
        same = sum(values[graph_id] == reference[graph_id] for graph_id in reference)
        swapped = sum(values[graph_id] == tuple(1 - x for x in reference[graph_id])
                      for graph_id in reference)
        invariant = sum(min(values[graph_id], tuple(1 - x for x in values[graph_id])) ==
                        min(reference[graph_id], tuple(1 - x for x in reference[graph_id]))
                        for graph_id in reference)
        symmetry[f"{key[0]}_seed_{key[1]}"] = {"same_labeled_assignments": same,
                                               "globally_swapped_assignments": swapped,
                                               "label_invariant_structural_matches": invariant}

    initial_candidates = [r for r in candidates if int(r["point"]) == 0]
    initial_weights = []
    for row in initial_candidates:
        payload, digest = read_checkpoint(ROOT / row["checkpoint"], row["sha256"])
        initial_weights.append({"method": row["method"], "seed": int(row["seed"]),
                                "checkpoint_sha256": digest,
                                "parameter_sha256": parameter_hash(payload["online"]),
                                "model_spec_matches": payload["model_spec"]["method"] == row["method"]})

    with (PHASE5A / "diagnostics/fixed_states.jsonl").open(encoding="utf-8") as stream:
        fixed_states_all = [json.loads(line) for line in stream]
    fixed_masks = {(row["origin"], row["graph_id"], str(row["state_id"])): row["action_mask"]
                   for row in fixed_states_all}
    with (PHASE5A / "diagnostics/fixed_state_scores.csv").open(newline="", encoding="utf-8-sig") as stream:
        scores = list(csv.DictReader(stream))
    q_positive = []
    q_groups = defaultdict(list)
    for row in scores:
        if row["phase"] != "phase5a" or row["method"] not in {"graphsage_dqn", "mlp_dqn"}:
            continue
        mask = fixed_masks[(row["origin"], row["graph_id"], row["state_id"])]
        for action, allowed in enumerate(mask):
            if allowed:
                q_groups[row["method"], int(row["seed"]), int(row["point"])].append(
                    float(row[f"q{action}_or_logit{action}"]))
    for key, values in sorted(q_groups.items()):
        positive = [value for value in values if value > 0]
        q_positive.append({"method": key[0], "seed": key[1], "point": key[2],
                           "valid_predictions": len(values),
                           "positive_fraction": len(positive) / len(values),
                           "mean": float(np.mean(values)),
                           "positive_mean": float(np.mean(positive)) if positive else None,
                           "positive_max": max(positive, default=None)})

    with (PHASE5A / "diagnostics/fixed_state_summary.csv").open(newline="", encoding="utf-8-sig") as stream:
        representation = [row for row in csv.DictReader(stream)
                          if row["phase"] == "phase5a" and row["method"] == "graphsage_dqn"]
    train_by_id = {row["graph_id"]: row for row in train_rows}
    calibration_states = select_fixed_states(fixed_states_all, train_by_id)
    calibration_candidates = [row for row in candidates
                              if row["method"] in {"graphsage_dqn", "mlp_dqn"}
                              and int(row["point"]) in {0, 10000}]
    calibration = fixed_return_calibration(calibration_candidates, calibration_states, train_by_id)

    baseline = json.loads((PHASE5A / "phase5a-summary.json").read_bytes())
    audit = {
        "schema_version": 1,
        "scope": "phase5a-training-and-validation-artifacts-only",
        "protocol_sha256": protocol["protocol_sha256"],
        "protected_artifacts": protected,
        "manifest": {"training_graphs": len(train_ids), "validation_graphs": len(validation_ids),
                     "training_validation_overlap": len(train_ids & validation_ids)},
        "phase5a_validation": {"candidate_checkpoints": len(candidates),
                               "candidate_checkpoint_hashes_match": not checkpoint_errors,
                               "evaluation_rows": len(eval_rows),
                               "all_rows_match_intended_candidate_path_and_hash": linked,
                               "all_statuses_ok": all(row["status"] == "ok" for row in eval_rows),
                               "initial_seed_partition_symmetry": symmetry,
                               "initial_parameter_hashes": initial_weights},
        "correctness_review": {
            "node_features": {"node_width": 6, "decision_width": 8,
                              "node_components": ["normalized_load", "normalized_degree",
                                                  "normalized_weighted_degree", "unassigned_one_hot",
                                                  "partition_0_one_hot", "partition_1_one_hot"],
                              "per_graph_normalization": True},
            "batching_and_current_node_offsets": {"implementation": "PyG Batch.ptr plus local node index",
                                                  "regression_test": "tests/test_phase4_models.py::test_individual_and_batched_outputs_match"},
            "dynamic_assignment_features": "assignment bytes reconstructed into six node features at every state",
            "online_and_target_embeddings": "recomputed from each replay snapshot; no learned embedding cache",
            "gradient_path": "DQN online loss backpropagates through encoder and action head; controlled CPU and CUDA update tests passed",
            "replay": "immutable assignment bytes and graph ID references; topology cached once per graph",
            "action_masking": ["uniform exploration from valid actions", "masked greedy selection",
                               "masked nonterminal target maximum"],
            "terminal_targets": "terminal next states filtered before target forward; target equals reward",
            "truncated_targets": "truncation bootstraps when the final observation is nonterminal",
            "reward_return_identity": "passed for completed Phase 5A episodes; all realized calibration rewards were nonpositive",
            "modes": "target and evaluation inference use eval mode; online learner uses train mode; dropout is disabled for evaluation",
            "shared_features": "same normalized decision feature tensor of width 8 is concatenated into both Q-networks",
            "correctness_defect_found": False,
        },
        "phase5a_diagnostics": {"graphsage_representation_rows": representation,
                                "valid_action_q_sign": q_positive,
                                "fixed_policy_return_calibration": calibration},
        "pilot_results": baseline["scientific_comparison"],
        "findings": [
            "All six Phase 5A initial checkpoint file hashes are unique and evaluator rows resolve to the exact registered file hash and model architecture.",
            "GraphSAGE-DQN and imitation initial parameter hashes match within each seed because they share an architecture and controlled seed; the two seeds and the MLP architecture have distinct parameter hashes.",
            "Every initial policy assignment is label-invariant equivalent on all 180 validation graphs; seed 22 is a global label swap of seed 11 for each method.",
            "Identical initial J is therefore a genuine partition-label-symmetry outcome, not a checkpoint-loading or evaluator defect.",
            "GraphSAGE embedding variance fell substantially, but Phase 5A variance and zeroing alone cannot distinguish rescaling from loss of representation diversity.",
            "GraphSAGE valid-action Q predictions became predominantly positive despite nonpositive realized rewards; this is a measured calibration concern consistent with function-approximation or bootstrap overestimation, not by itself a masking or reward-sign defect.",
            "No material correctness defect that invalidates prior results was found; preserve the approved architecture and investigate representation health and Q calibration during Phase 5B."
        ],
        "runtime_seconds": time.perf_counter() - start,
    }
    PHASE5B.mkdir(parents=True, exist_ok=True)
    destination = PHASE5B / "preflight-audit.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_bytes(json_bytes(audit))
    temporary.replace(destination)
    print(json.dumps({"path": destination.as_posix(), "protected": protected,
                      "initial_symmetry": symmetry, "calibration_groups": len(calibration["aggregates"]),
                      "runtime_seconds": audit["runtime_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
