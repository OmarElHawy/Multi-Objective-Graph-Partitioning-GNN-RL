"""Measure Phase 5B representation, calibration, symmetry, and imitation diagnostics."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import psutil
import torch
from torch.nn import functional as F

from _dataset_cli import ROOT
from phase5a_diagnostics import imitation_rollouts, policy_outputs, structure_distance, teacher_accuracy
from phase5b_preflight import continuation_return, select_fixed_states, state_reconstruction
from phase5b_run_matrix import update_handoff
from graph_partitioning.agents.phase5b import (
    checked_cohorts,
    load_teacher_examples,
    parameter_sha256,
    read_phase5b_config,
    require_validation_only,
    verify_protocol,
)
from graph_partitioning.agents.training import model_config
from graph_partitioning.baselines.common import PartitionConfig
from graph_partitioning.data.preprocess import load_config
from graph_partitioning.data.serialization import json_bytes
from graph_partitioning.data.teacher import collect_teacher, frozen_teacher
from graph_partitioning.evaluation.metrics import evaluate_partition
from graph_partitioning.evaluation.objective import ObjectiveWeights
from graph_partitioning.evaluation.runner import prepare_instance, read_jsonl
from graph_partitioning.models.checkpoint import read_checkpoint
from graph_partitioning.models.inputs import GraphStore, model_batch
from graph_partitioning.models.q_network import ModelSpec, build_model


PHASE5B = ROOT / "results/phase5b"
DIAGNOSTICS = PHASE5B / "diagnostics"
CPU = torch.device("cpu")
METHODS = ("graphsage_dqn", "mlp_dqn", "imitation")
NEAR_TIE = 0.001


def csv_bytes(rows: list[dict]) -> bytes:
    if not rows:
        return b""
    stream = io.StringIO(newline="")
    fields = sorted(set().union(*(row.keys() for row in rows)))
    writer = csv.DictWriter(stream, fields, lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def safe_write(path: Path, body: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(body)
    temp.replace(path)


def norm(parameters) -> float:
    values = [value.detach().reshape(-1).cpu() for value in parameters]
    return float(torch.linalg.vector_norm(torch.cat(values))) if values else 0.0


def module_parameters(module) -> list[torch.Tensor]:
    return [parameter.detach().clone().cpu() for parameter in module.parameters()]


def delta_norm(current: list[torch.Tensor], reference: list[torch.Tensor]) -> float:
    if len(current) != len(reference):
        raise ValueError("Cannot compare parameter vectors with different structures")
    return math.sqrt(sum(float((left - right).square().sum()) for left, right in zip(current, reference, strict=True)))


def embedding_stats(embeddings: np.ndarray, states: list[dict], current_indices: np.ndarray) -> dict:
    centered = embeddings - embeddings.mean(axis=0, keepdims=True)
    singular = np.linalg.svd(centered, full_matrices=False, compute_uv=False)
    spectrum = singular ** 2
    probabilities = spectrum / spectrum.sum() if spectrum.sum() else np.zeros_like(spectrum)
    effective_rank = float(np.exp(-sum(p * np.log(p) for p in probabilities if p > 0)))
    channel_variance = embeddings.var(axis=0)
    chosen = np.linspace(0, len(embeddings) - 1, min(len(embeddings), 512), dtype=int)
    sample = embeddings[chosen]
    unit = sample / np.maximum(np.linalg.norm(sample, axis=1, keepdims=True), 1e-12)
    norms = np.linalg.norm(sample, axis=1)
    cosine = unit @ unit.T
    valid = norms > 1e-12
    valid_pair = np.outer(valid, valid)
    valid_pair[np.diag_indices_from(valid_pair)] = False
    graph_groups: dict[str, list[np.ndarray]] = defaultdict(list)
    state_variances = []
    offsets = np.concatenate(([0], np.cumsum([int(x["nodes"]) for x in states])))
    for index, state in enumerate(states):
        row = embeddings[offsets[index]:offsets[index + 1]]
        graph_groups[state["graph_id"]].append(row)
        state_variances.append(float(row.var(axis=0).mean()))
    graph_means = [np.concatenate(chunks, axis=0).mean(axis=0) for chunks in graph_groups.values()]
    return {
        "embedding_node_count": len(embeddings),
        "embedding_variance": float(channel_variance.mean()),
        "per_channel_activation_variance": json.dumps(channel_variance.tolist()),
        "embedding_mean_l2_norm": float(np.linalg.norm(embeddings, axis=1).mean()),
        "embedding_p95_l2_norm": float(np.quantile(np.linalg.norm(embeddings, axis=1), 0.95)),
        "inactive_channels_fraction": float((channel_variance < 1e-10).mean()),
        "embedding_effective_rank": effective_rank,
        "embedding_top1_singular_fraction": float(probabilities[0]) if len(probabilities) and spectrum.sum() else 0.0,
        "mean_pairwise_cosine_nonzero": float(cosine[valid_pair].mean()) if valid_pair.any() else None,
        "zero_norm_node_fraction": float((np.linalg.norm(embeddings, axis=1) <= 1e-12).mean()),
        "mean_within_state_variance": mean(state_variances),
        "across_state_mean_variance": float(np.var(np.stack([
            embeddings[offsets[i]:offsets[i + 1]].mean(axis=0) for i in range(len(states))
        ]), axis=0).mean()),
        "across_graph_mean_variance": float(np.var(np.stack(graph_means), axis=0).mean()),
    }


def build_fixed_states(bundle: Path, train_rows: list[dict], protocol: dict,
                       defaults: dict, experiment: dict) -> tuple[list[dict], list, GraphStore, PartitionConfig]:
    fixed_path = ROOT / "results/phase5a/diagnostics/fixed_states.jsonl"
    rows = read_jsonl(fixed_path)
    train_by_id = {row["graph_id"]: row for row in train_rows}
    selected = select_fixed_states(rows, train_by_id)
    if len(selected) != 27 or any(row["graph_id"] not in train_by_id for row in selected):
        raise RuntimeError("Expected 27 training-only fixed observations, stratified by graph size and progress")
    selected = [{**row, "family": train_by_id[row["graph_id"]]["family"],
                 "nodes": int(train_by_id[row["graph_id"]]["nodes"])} for row in selected]
    _, config, _ = model_config("graphsage_dqn", "full", experiment, defaults, defaults)
    cache, store, states = {}, GraphStore(), []
    for diagnostic in selected:
        graph_id = diagnostic["graph_id"]
        if graph_id not in cache:
            cache[graph_id] = prepare_instance(bundle, train_by_id[graph_id])
        _, observation, _, order = state_reconstruction(cache[graph_id], train_by_id[graph_id], diagnostic)
        state = store.snapshot(graph_id, observation, order)
        if list(state.action_mask) != [1, 1]:
            raise RuntimeError("Fixed representation cohort must contain genuine two-action decisions")
        states.append(state)
    return selected, states, store, config


def load_candidate_model(candidate: dict):
    checkpoint, digest = read_checkpoint(ROOT / candidate["checkpoint"], candidate["checkpoint_sha256"])
    if parameter_sha256(checkpoint["online"]) != candidate["parameter_sha256"]:
        raise RuntimeError(f"Checkpoint parameter hash mismatch: {candidate['checkpoint']}")
    spec = ModelSpec(**checkpoint["model_spec"])
    model = build_model(spec).cpu()
    model.load_state_dict(checkpoint["online"])
    model.eval()
    if checkpoint["training_seed"] != candidate["seed"] or spec.method != candidate["method"]:
        raise RuntimeError(f"Checkpoint identity mismatch: {candidate['checkpoint']}")
    return checkpoint, model, spec, digest


def update_rows(candidate: dict, checkpoint: dict, model, spec, states: list,
                store: GraphStore, fixed_rows: list[dict], reference_parameters: dict,
                previous_actions: dict) -> tuple[dict, list[dict], list[dict], list[dict]]:
    graph = spec.uses_graph
    batch = model_batch(states, store, graph=graph, device=CPU)
    with torch.inference_mode():
        scores, zero_scores, current_embeddings = policy_outputs(model, batch, graph)
        if graph:
            full_embeddings = model.encoder(batch.graph.x, batch.graph.edge_index).cpu().numpy()
        else:
            full_embeddings = model.encoder(batch.decision).cpu().numpy()
        swapped_states = []
        for state in states:
            labels = np.frombuffer(state.assignment, dtype=np.int8)
            from dataclasses import replace
            swapped_states.append(replace(
                state, assignment=np.where(labels < 0, labels, 1 - labels).astype(np.int8).tobytes(),
                partition_loads=state.partition_loads[::-1],
                assigned_neighbor_counts=state.assigned_neighbor_counts[::-1],
                action_mask=state.action_mask[::-1]))
        swapped_batch = model_batch(swapped_states, store, graph=graph, device=CPU)
        swapped_scores = model(swapped_batch).cpu().numpy()

    parameters = [parameter.detach().cpu().clone() for parameter in model.parameters()]
    initial = reference_parameters[candidate["method"], candidate["seed"]]
    embedding_delta = delta_norm(module_parameters(model.encoder), initial["encoder"])
    head_delta = delta_norm(module_parameters(model.head), initial["head"])
    all_delta = delta_norm(parameters, initial["all"])
    gaps = scores[:, 1] - scores[:, 0]
    swapped_gaps = swapped_scores[:, 1] - swapped_scores[:, 0]
    eligible = (np.abs(gaps) > NEAR_TIE) & (np.abs(swapped_gaps) > NEAR_TIE)
    predicted = scores.argmax(axis=1)
    zero_action = zero_scores.argmax(axis=1)
    equivariant = (swapped_scores.argmax(axis=1) == 1 - predicted)
    state_idx = np.arange(len(states))
    layer_sensitivity = []
    model.zero_grad(set_to_none=True)
    if graph:
        emb = model.encoder(batch.graph.x, batch.graph.edge_index).index_select(0, batch.current_indices).detach()
    else:
        emb = model.encoder(batch.decision).detach()
    emb.requires_grad_(True)
    decision = batch.decision.detach().clone().requires_grad_(True)
    gap_output = model.head(torch.cat((emb, decision), dim=1))[:, 1] - model.head(torch.cat((emb, decision), dim=1))[:, 0]
    emb_grad, decision_grad = torch.autograd.grad(gap_output.sum(), (emb, decision))
    sensitivity = {"q_gap_embedding_gradient_norm": float(emb_grad.norm().item()),
                   "q_gap_decision_gradient_norm": float(decision_grad.norm().item()),
                   "q_gap_embedding_gradient_per_state": float(emb_grad.norm(dim=1).mean().item()),
                   "q_gap_decision_gradient_per_state": float(decision_grad.norm(dim=1).mean().item())}
    health = embedding_stats(full_embeddings, fixed_rows, batch.current_indices.cpu().numpy()) if graph else {}
    scores_rows, contribution_rows, symmetry_rows = [], [], []
    for index, state in enumerate(states):
        row = fixed_rows[index]
        scores_rows.append({"method": candidate["method"], "seed": candidate["seed"], "point": candidate["point"],
                            "split": "train_diagnostic", "graph_id": state.graph_id,
                            "state_id": int(row["state_id"]), "family": row["family"], "nodes": int(row["nodes"]),
                            "remaining_fraction": float(row["remaining_fraction"]), "valid_action_count": 2,
                            "score_kind": "q_value" if candidate["method"] != "imitation" else "classification_logit",
                            "score_action_0": float(scores[index, 0]), "score_action_1": float(scores[index, 1]),
                            "signed_gap_1_minus_0": float(gaps[index]), "absolute_gap": float(abs(gaps[index])),
                            "near_tie": bool(abs(gaps[index]) <= NEAR_TIE),
                            "preferred_action": int(predicted[index]),
                            "checkpoint_sha256": candidate["checkpoint_sha256"]})
        contribution_rows.append({"method": candidate["method"], "seed": candidate["seed"],
                                  "point": candidate["point"], "graph_id": state.graph_id,
                                  "state_id": int(row["state_id"]), "preferred_action": int(predicted[index]),
                                  "zero_embedding_action": int(zero_action[index]),
                                  "action_changed_after_zeroing_embedding": bool(predicted[index] != zero_action[index]),
                                  "full_signed_gap": float(gaps[index]),
                                  "zero_embedding_signed_gap": float(zero_scores[index, 1] - zero_scores[index, 0]),
                                  "embedding_width": int(current_embeddings.shape[1]) if graph else None})
        symmetry_rows.append({"method": candidate["method"], "seed": candidate["seed"],
                              "point": candidate["point"], "scope": "fixed_training_observation",
                              "graph_id": state.graph_id, "state_id": int(row["state_id"]),
                              "genuine_decisions": 1, "forced_decisions": 0,
                              "preferred_action": int(predicted[index]),
                              "swapped_preferred_action": int(swapped_scores[index].argmax()),
                              "near_tie_original": bool(abs(gaps[index]) <= NEAR_TIE),
                              "near_tie_swapped": bool(abs(swapped_gaps[index]) <= NEAR_TIE),
                              "equivariant": bool(equivariant[index]),
                              "equivariance_eligible": bool(eligible[index]),
                              "swapped_q_max_abs_error": float(np.max(np.abs(scores[index] - swapped_scores[index, ::-1]))),
                              "partition_label_invariant_distance": None,
                              "objective_invariance_error": None})

    actions = [int(value) for value in predicted]
    old = previous_actions.get((candidate["method"], candidate["seed"]))
    action_changes = None if old is None else sum(a != b for a, b in zip(actions, old, strict=True)) / len(actions)
    previous_actions[candidate["method"], candidate["seed"]] = actions
    if candidate["point"] == 0:
        reference_parameters[candidate["method"], candidate["seed"]]["fixed_actions"] = actions
    fixed_initial = reference_parameters[candidate["method"], candidate["seed"]].get("fixed_actions", actions)
    encoder_row = {"method": candidate["method"], "seed": candidate["seed"], "point": candidate["point"],
                   "checkpoint_sha256": candidate["checkpoint_sha256"],
                   "q_score_mean": float(scores.mean()), "q_score_positive_fraction": float((scores > 0).mean()),
                   "q_score_positive_mean": float(scores[scores > 0].mean()) if np.any(scores > 0) else None,
                   "q_score_positive_max": float(scores[scores > 0].max()) if np.any(scores > 0) else None,
                   "signed_gap_mean": float(gaps.mean()), "absolute_gap_mean": float(np.abs(gaps).mean()),
                   "near_tie_frequency": float((np.abs(gaps) <= NEAR_TIE).mean()),
                   "partition_1_action_fraction": float(predicted.mean()),
                   "action_change_from_initial": sum(a != b for a, b in zip(actions, fixed_initial, strict=True)) / len(actions),
                   "action_change_from_previous": action_changes,
                   "zero_embedding_action_change_rate": float(np.mean(predicted != zero_action)),
                   "all_parameter_delta_l2_from_initial": all_delta,
                   "action_head_parameter_delta_l2_from_initial": head_delta,
                   "encoder_parameter_delta_l2_from_initial": embedding_delta,
                   "action_head_input_width": int(model.head[0].in_features),
                   **health, **sensitivity}
    return encoder_row, scores_rows, contribution_rows, symmetry_rows


def load_training_runs(protocol: dict) -> list[tuple[dict, Path, dict]]:
    output = []
    for method in METHODS:
        for seed in protocol["training_seeds"]:
            base = ROOT / "experiments/phase5b/runs" / f"{method}-seed-{seed}"
            complete = []
            for summary_path in base.rglob("summary.json"):
                summary = json.loads(summary_path.read_bytes())
                if (summary.get("protocol_sha256") == protocol["protocol_sha256"]
                        and summary.get("status") == "completed"):
                    complete.append((summary_path, summary))
            if len(complete) != 1:
                raise RuntimeError(f"Expected one completed Phase 5B run for {method}/seed{seed}")
            path, summary = complete[0]
            output.append(({"method": method, "seed": seed}, path.parent, summary))
    return output


def training_diagnostics(runs: list[tuple[dict, Path, dict]], train_by_id: dict[str, dict],
                         protocol: dict) -> tuple[list[dict], list[dict]]:
    metrics, td_rows, graph_sequence_hashes = [], [], {}
    for identity, directory, summary in runs:
        method, seed = identity["method"], identity["seed"]
        steps = read_jsonl(directory / "steps.jsonl")
        episodes = read_jsonl(directory / "episodes.jsonl") if (directory / "episodes.jsonl").exists() else []
        actions = Counter(row.get("action") for row in steps if row.get("action") in (0, 1))
        valid_counts = Counter(row.get("valid_action_count") for row in steps
                               if row.get("valid_action_count") in (1, 2))
        by_graph = Counter(row.get("graph_id") for row in steps if row.get("graph_id"))
        sequence_hash = hashlib.sha256("\n".join(row["graph_id"] for row in steps
                                                   if row.get("graph_id")).encode("utf-8")).hexdigest()
        graph_sequence_hashes[method, seed] = sequence_hash
        completed_episode_graphs = Counter(row["graph_id"] for row in episodes)
        episode_graphs = completed_episode_graphs.copy()
        if summary["incomplete_episode_steps"] and steps:
            episode_graphs[steps[-1]["graph_id"]] += 1
        completed_rewards = [float(row["reward"]) for row in episodes]
        reward_error = max((abs(float(row["reward"]) + float(row["objective"])) for row in episodes), default=0.0)
        if reward_error > 1e-9:
            raise RuntimeError(f"Reward-return identity failed for {method}/seed{seed}")
        if any(float(row.get("reward", 0.0)) > 1e-12 for row in steps):
            raise RuntimeError(f"Positive training reward found for {method}/seed{seed}")
        if method != "imitation":
            target_expected = protocol["dqn"]["expected_target_sync_updates"]
            if summary["learner_updates"] != 7250 or summary["target_syncs"] != target_expected:
                raise RuntimeError(f"DQN update or target synchronization schedule mismatch for {method}/seed{seed}")
        for row in steps:
            if method == "imitation":
                continue
            point = min(max(5000, ((int(row["environment_steps"]) + 4999) // 5000) * 5000), 30000)
            terminal_errors = row.get("td_terminal") or []
            nonterminal_errors = row.get("td_nonterminal") or []
            for terminal, values in ((True, terminal_errors), (False, nonterminal_errors)):
                if values:
                    td_rows.extend({"method": method, "seed": seed, "environment_steps": row["environment_steps"],
                                    "learner_updates": row["learner_updates"], "checkpoint_interval_end": point,
                                    "transition_terminal": terminal, "td_error": float(value),
                                    "absolute_td_error": abs(float(value))} for value in values)
        exposures = Counter()
        for key, count in episode_graphs.items():
            if key in train_by_id:
                exposures[train_by_id[key]["family"], int(train_by_id[key]["nodes"])] += count
        completed_exposures = Counter()
        for key, count in completed_episode_graphs.items():
            if key in train_by_id:
                completed_exposures[train_by_id[key]["family"], int(train_by_id[key]["nodes"])] += count
        family_step_exposure = Counter(train_by_id[row["graph_id"]]["family"]
                                       for row in steps if row.get("graph_id") in train_by_id)
        size_step_exposure = Counter(int(train_by_id[row["graph_id"]]["nodes"])
                                     for row in steps if row.get("graph_id") in train_by_id)
        update_rows = [row for row in steps if "loss" in row]
        gradient_encoder = [row["encoder_gradient_norm"] for row in update_rows if row.get("encoder_gradient_norm") is not None]
        gradient_head = [row["head_gradient_norm"] for row in update_rows if row.get("head_gradient_norm") is not None]
        epsilon_values = [row["epsilon"] for row in steps if "epsilon" in row]
        td_all = [float(value) for row in update_rows for key in ("td_terminal", "td_nonterminal")
                  for value in (row.get(key) or [])]
        metrics.append({"method": method, "seed": seed, "environment_steps": summary["environment_steps"],
                        "learner_updates": summary["learner_updates"], "completed_episodes": summary["completed_episodes"],
                        "incomplete_final_episode_steps": summary["incomplete_episode_steps"],
                        "incomplete_final_episodes": int(summary["incomplete_episode_steps"] > 0),
                        "unique_training_graphs_visited": len(by_graph),
                         "unique_graphs_with_completed_episodes": len(completed_episode_graphs),
                         "unique_graphs_with_any_episode_start": len(episode_graphs),
                        "graph_sampling_sequence_sha256": sequence_hash,
                        "episode_graph_repeats": sum(max(0, count - 1) for count in episode_graphs.values()),
                        "episodes_by_family_size": json.dumps({f"{family}:{size}": count
                                                                for (family, size), count in sorted(exposures.items())}),
                        "completed_episodes_by_family_size": json.dumps({f"{family}:{size}": count
                                                                          for (family, size), count in
                                                                          sorted(completed_exposures.items())}),
                        "step_exposure_by_family": json.dumps(dict(sorted(family_step_exposure.items()))),
                        "step_exposure_by_size": json.dumps(dict(sorted(size_step_exposure.items()))),
                        "action_0_frequency": actions[0] if method != "imitation" else None,
                        "action_1_frequency": actions[1] if method != "imitation" else None,
                        "genuine_decision_transitions": valid_counts[2] if method != "imitation" else None,
                        "forced_decision_transitions": valid_counts[1] if method != "imitation" else None,
                        "episode_return_mean": mean(completed_rewards) if completed_rewards else None,
                        "episode_return_min": min(completed_rewards) if completed_rewards else None,
                        "episode_return_max": max(completed_rewards) if completed_rewards else None,
                        "episode_length_mean": mean(float(row["length"]) for row in episodes) if episodes else None,
                        "training_episode_objective_mean": mean(float(row["objective"]) for row in episodes) if episodes else None,
                        "training_episode_cut_ratio_mean": mean(float(row["cut_ratio"]) for row in episodes) if episodes else None,
                        "training_episode_imbalance_mean": mean(float(row["imbalance"]) for row in episodes) if episodes else None,
                        "training_episode_feasibility_rate": mean(float(row["feasible"]) for row in episodes) if episodes else None,
                        "training_episode_normalized_violation_mean": mean(
                            float(row["normalized_violation"]) for row in episodes) if episodes else None,
                        "training_episode_fallback_count": sum(int(row["fallback_count"]) for row in episodes),
                        "reward_return_identity_max_abs_error": reward_error,
                        "mean_training_loss": mean(row["loss"] for row in update_rows) if update_rows else None,
                        "last_training_loss": update_rows[-1]["loss"] if update_rows else None,
                        "mean_abs_td_error": mean(map(abs, td_all)) if td_all else None,
                        "training_q_action_0_mean": mean(row["q_mean"][0] for row in update_rows if row.get("q_mean"))
                        if any(row.get("q_mean") for row in update_rows) else None,
                        "training_q_action_1_mean": mean(row["q_mean"][1] for row in update_rows if row.get("q_mean"))
                        if any(row.get("q_mean") for row in update_rows) else None,
                        "training_q_gap_abs_mean": mean(row["q_gap_abs_mean"] for row in update_rows
                                                         if row.get("q_gap_abs_mean") is not None)
                        if any(row.get("q_gap_abs_mean") is not None for row in update_rows) else None,
                        "terminal_td_count": sum(len(row.get("td_terminal") or []) for row in update_rows),
                        "nonterminal_td_count": sum(len(row.get("td_nonterminal") or []) for row in update_rows),
                        "encoder_gradient_norm_mean": mean(gradient_encoder) if gradient_encoder else None,
                        "encoder_gradient_norm_max": max(gradient_encoder) if gradient_encoder else None,
                        "action_head_gradient_norm_mean": mean(gradient_head) if gradient_head else None,
                        "action_head_gradient_norm_max": max(gradient_head) if gradient_head else None,
                        "epsilon_start": epsilon_values[0] if epsilon_values else None,
                        "epsilon_end": epsilon_values[-1] if epsilon_values else None,
                        "target_sync_count": len(summary.get("target_syncs", [])),
                        "target_sync_updates": json.dumps(summary.get("target_syncs", [])),
                        "training_seconds": summary["training_seconds"],
                        "environment_steps_per_second": summary["env_steps_per_second"],
                        "learner_updates_per_second": summary["learner_updates_per_second"],
                        "peak_process_rss_bytes": summary["peak_sampled_rss_bytes"],
                        "replay_measurements": json.dumps(summary.get("replay_measurements", {})),
                        "parameters": summary["parameters"], "run_id": summary["run_id"]})
    for seed in protocol["training_seeds"]:
        sage = graph_sequence_hashes["graphsage_dqn", seed]
        mlp = graph_sequence_hashes["mlp_dqn", seed]
        if sage != mlp:
            raise RuntimeError(f"Matched DQN graph streams differ for seed {seed}")
    return metrics, td_rows


def checkpoint_gradient_windows(runs: list[tuple[dict, Path, dict]], protocol: dict) -> dict:
    windows = {}
    for identity, directory, _ in runs:
        method, seed = identity["method"], identity["seed"]
        rows = read_jsonl(directory / "steps.jsonl")
        is_imitation = method == "imitation"
        points = (protocol["imitation"]["checkpoint_updates"] if is_imitation
                  else protocol["dqn"]["checkpoint_steps"])
        previous = 0
        for point in points:
            if is_imitation:
                batch = [row for row in rows if previous < row["learner_updates"] <= point
                         and "loss" in row]
            else:
                batch = [row for row in rows if previous < row["environment_steps"] <= point
                         and "loss" in row]
            record = {"encoder_gradient_norm_mean": mean(row["encoder_gradient_norm"] for row in batch
                                                         if row.get("encoder_gradient_norm") is not None)
                      if any(row.get("encoder_gradient_norm") is not None for row in batch) else None,
                      "encoder_gradient_norm_max": max((row["encoder_gradient_norm"] for row in batch
                                                         if row.get("encoder_gradient_norm") is not None), default=None),
                      "action_head_gradient_norm_mean": mean(row["head_gradient_norm"] for row in batch
                                                              if row.get("head_gradient_norm") is not None)
                      if any(row.get("head_gradient_norm") is not None for row in batch) else None,
                      "action_head_gradient_norm_max": max((row["head_gradient_norm"] for row in batch
                                                            if row.get("head_gradient_norm") is not None), default=None),
                      "learner_updates_in_interval": len(batch)}
            windows[method, seed, point] = record
            previous = point
    return windows


def imitation_diagnostics(protocol: dict, runs: list[tuple[dict, Path, dict]], candidates: list[dict],
                          selected: list[dict], bundle: Path, train_rows: list[dict], validation_rows: list[dict],
                          config: PartitionConfig, experiment: dict, defaults: dict) -> tuple[list[dict], list[dict]]:
    teacher_path = ROOT / protocol["imitation"]["training_file"]
    index_path = ROOT / protocol["imitation"]["graph_index_file"]
    coefficient = float(protocol["imitation"]["teacher_coefficient"])
    teacher_bundle = GraphStore()
    training_examples = load_teacher_examples(teacher_path, index_path, train_rows, bundle, config, teacher_bundle)
    validation_store = GraphStore()
    validation_examples = collect_teacher(bundle, validation_rows, coefficient, config, validation_store,
                                           split="validation", seed=protocol["validation"]["evaluation_seed"])
    outputs, autonomous = [], []
    val_graphs = [(row["graph_id"], prepare_instance(bundle, row)) for row in validation_rows]
    greedy_validation = {row["graph_id"]: row for row in read_jsonl(PHASE5B / "classical-baselines.jsonl")
                         if row["method"] == "greedy"}
    if set(greedy_validation) != {row["graph_id"] for row in validation_rows}:
        raise RuntimeError("Frozen Greedy teacher baseline does not cover the exact validation cohort")
    selected_by_seed = {row["seed"]: row for row in selected if row["method"] == "imitation"}
    for seed, candidate in selected_by_seed.items():
        checkpoint, model, spec, _ = load_candidate_model(candidate)
        for split, examples, store in (("train", training_examples, teacher_bundle),
                                       ("validation", validation_examples, validation_store)):
            for row in teacher_accuracy(model, examples, store, split):
                kind = row["decision_type"]
                genuine = kind == "genuine"
                total = row["count"]
                outputs.append({"method": "imitation", "seed": seed, "checkpoint": candidate["checkpoint"],
                                "checkpoint_sha256": candidate["checkpoint_sha256"], "split": split,
                                "decision_type": kind, "count": total, "accuracy": row["accuracy"],
                                "genuine_decisions": total if genuine else 0,
                                "forced_decisions": total if kind == "forced" else 0,
                                "teacher_action_0": row["teacher_0"], "teacher_action_1": row["teacher_1"],
                                "model_action_0": row["model_0"], "model_action_1": row["model_1"],
                                "teacher_coefficient": coefficient})
        rollouts = imitation_rollouts(model, spec, val_graphs, config, coefficient,
                                      protocol["validation"]["evaluation_seed"], "validation")
        for row in rollouts:
            teacher_row = greedy_validation[row["graph_id"]]
            autonomous.append({"method": "imitation", "seed": seed, "point": candidate["point"],
                               "checkpoint": candidate["checkpoint"],
                               "checkpoint_sha256": candidate["checkpoint_sha256"],
                               "teacher_objective": teacher_row["objective"],
                               "teacher_cut_ratio": teacher_row["cut_ratio"],
                               "teacher_imbalance": teacher_row["imbalance"],
                               "teacher_feasible": teacher_row["feasible"],
                               "objective_gap_vs_teacher": row["objective"] - teacher_row["objective"], **row})
        print(f"imitation diagnostics seed {seed}: {len(training_examples)} train, "
              f"{len(validation_examples)} validation teacher decisions", flush=True)
    return outputs, autonomous


def main() -> None:
    diagnostics_started = perf_counter()
    torch.set_num_threads(2)
    options = read_phase5b_config(ROOT)
    protocol = verify_protocol(PHASE5B / "protocol.json", ROOT)
    bundle, train_rows, validation_rows, _ = checked_cohorts(ROOT, options)
    require_validation_only(validation_rows)
    experiment = load_config(ROOT / "configs/experiments.yaml")
    defaults = load_config(ROOT / "configs/default.yaml")
    weights = ObjectiveWeights(**defaults["objective"])
    _, config, _ = model_config("graphsage_dqn", "full", experiment, defaults, defaults)
    fixed_rows, states, store, config = build_fixed_states(bundle, train_rows, protocol, defaults, experiment)
    registry = json.loads((PHASE5B / "checkpoint-registry.json").read_bytes())
    candidates = registry["candidates"]
    selected = [row for row in candidates if "selected" in row.get("roles", [])]
    if len(candidates) != 105 or len(selected) != 15:
        raise RuntimeError("Diagnostics require the complete candidate and selected-checkpoint registry")
    train_by_id = {row["graph_id"]: row for row in train_rows}
    graph_cache = {graph_id: prepare_instance(bundle, train_by_id[graph_id])
                   for graph_id in sorted({row["graph_id"] for row in fixed_rows})}
    reference_parameters = {}
    first_rows = [row for row in candidates if row["point"] == 0]
    for row in first_rows:
        _, model, _, _ = load_candidate_model(row)
        reference_parameters[row["method"], row["seed"]] = {
            "all": [parameter.detach().cpu().clone() for parameter in model.parameters()],
            "encoder": module_parameters(model.encoder), "head": module_parameters(model.head),
        }
    previous_actions = {}
    health_rows, q_rows, contribution_rows, symmetry_rows = [], [], [], []
    q_action_rows = []
    for candidate in candidates:
        checkpoint, model, spec, digest = load_candidate_model(candidate)
        health, q_fixed, contribution, symmetry = update_rows(
            candidate, checkpoint, model, spec, states, store, fixed_rows,
            reference_parameters, previous_actions)
        health["checkpoint_identity_verified"] = digest == candidate["checkpoint_sha256"]
        health["fixed_observation_split"] = "training_only"
        health["fixed_observation_count"] = len(states)
        health_rows.append(health)
        q_rows.extend(q_fixed)
        contribution_rows.extend(contribution)
        symmetry_rows.extend(symmetry)
        del checkpoint, model
        print(f"fixed diagnostics {candidate['method']} seed {candidate['seed']} point {candidate['point']}", flush=True)

    runs = load_training_runs(protocol)
    train_metrics, td_rows = training_diagnostics(runs, train_by_id, protocol)
    gradient_windows = checkpoint_gradient_windows(runs, protocol)
    imitation_accuracy, imitation_autonomous = imitation_diagnostics(
        protocol, runs, candidates, selected, bundle, train_rows, validation_rows, config, experiment, defaults)
    # Autonomous label-swap tests run only on the nine fixed training graphs and selected checkpoints.
    from phase5a_diagnostics import path_states
    rollout_symmetry = []
    teacher = frozen_teacher(ROOT / "results/phase3/tuning/selection.json", bundle)
    coefficient = float(teacher["coefficient"])
    training_graphs = [(key, graph_cache[key]) for key in sorted(graph_cache)]
    for candidate in selected:
        _, model, spec, _ = load_candidate_model(candidate)
        distances = []
        for graph_id, graph in training_graphs:
            original = path_states(graph, graph_id, GraphStore(), config,
                                   protocol["validation"]["evaluation_seed"], coefficient=teacher["coefficient"],
                                   mode="policy", model=model, spec=spec, prefix=0)
            alternate = path_states(graph, graph_id, GraphStore(), config,
                                    protocol["validation"]["evaluation_seed"], coefficient=teacher["coefficient"],
                                    mode="policy", model=model, spec=spec, prefix=1)
            first, second = original[3], alternate[3]
            distance = structure_distance(first, second)
            metrics_a = evaluate_partition(graph, first, partitions=2, tolerance=config.tolerance, weights=weights)
            swapped = [1 - value for value in first]
            metrics_swap = evaluate_partition(graph, swapped, partitions=2, tolerance=config.tolerance, weights=weights)
            if metrics_a.objective != metrics_swap.objective or metrics_a.feasible != metrics_swap.feasible:
                raise RuntimeError("Partition-label swap changed the mathematical objective or feasibility")
            distances.append(distance)
            rollout_symmetry.append({"method": candidate["method"], "seed": candidate["seed"],
                                     "point": candidate["point"], "scope": "autonomous_training_rollout",
                                     "graph_id": graph_id, "genuine_decisions": sum(
                                         sum(state.action_mask) == 2 for state in original[0]),
                                     "forced_decisions": sum(sum(state.action_mask) == 1 for state in original[0]),
                                     "preferred_action_0_count": original[1].count(0),
                                     "preferred_action_1_count": original[1].count(1),
                                     "partition_label_invariant_distance": distance,
                                     "objective_invariance_error": abs(metrics_a.objective - metrics_swap.objective),
                                     "feasibility_invariant": metrics_a.feasible == metrics_swap.feasible})
        print(f"autonomous symmetry {candidate['method']} seed {candidate['seed']}", flush=True)
    symmetry_rows.extend(rollout_symmetry)

    # The fixed-return Q calibration uses two valid first actions then the same frozen policy continuation.
    calibration_rows = []
    calibration_groups = defaultdict(list)
    state_by_key = {(row["graph_id"], int(row["state_id"])): (row, state)
                    for row, state in zip(fixed_rows, states, strict=True)}
    for candidate in candidates:
        if candidate["method"] not in {"graphsage_dqn", "mlp_dqn"}:
            continue
        checkpoint, model, spec, _ = load_candidate_model(candidate)
        for diagnostic in fixed_rows:
            row, state = state_by_key[diagnostic["graph_id"], int(diagnostic["state_id"])]
            graph = graph_cache[state.graph_id]
            position = state.node_order.index(state.current_node)
            prefix = tuple(int(value) for value in np.frombuffer(state.assignment, dtype=np.int8)
                           [list(state.node_order[:position])])
            with torch.inference_mode():
                batch = model_batch([state], store, graph=spec.uses_graph, device=CPU)
                predicted = model(batch).squeeze(0).tolist()
            for action in range(2):
                realized, outcome = continuation_return(graph, state.graph_id, state.node_order, prefix,
                                                        action, model, spec)
                entry = {"method": candidate["method"], "seed": candidate["seed"],
                         "point": candidate["point"], "graph_id": state.graph_id,
                         "state_id": int(diagnostic["state_id"]), "family": diagnostic["family"],
                         "nodes": int(diagnostic["nodes"]),
                         "remaining_fraction": float(diagnostic["remaining_fraction"]),
                         "remaining_bin": round(float(diagnostic["remaining_fraction"]) * 4) / 4,
                         "action": action, "predicted_q": float(predicted[action]),
                         "realized_policy_continuation_return": realized,
                         "absolute_calibration_error": abs(float(predicted[action]) - realized),
                         "positive_q_prediction": float(predicted[action]) > 0,
                         "positive_realized_return": realized > 1e-12,
                         "continuation_objective": outcome["objective"],
                         "continuation_feasible": outcome["feasible"],
                         "checkpoint_sha256": candidate["checkpoint_sha256"]}
                if realized > 1e-12:
                    raise RuntimeError("Realized continuation return is positive under the approved reward")
                calibration_rows.append(entry)
                calibration_groups[candidate["method"], candidate["seed"], candidate["point"],
                                   diagnostic["family"], int(diagnostic["nodes"]), entry["remaining_bin"]].append(entry)
        print(f"Q calibration {candidate['method']} seed {candidate['seed']} point {candidate['point']}", flush=True)

    calibration_summary = []
    for key, rows in calibration_groups.items():
        q = [row["predicted_q"] for row in rows]
        target = [row["realized_policy_continuation_return"] for row in rows]
        calibration_summary.append({"method": key[0], "seed": key[1], "point": key[2],
                                    "family": key[3], "nodes": key[4], "remaining_bin": key[5],
                                    "valid_action_rows": len(rows),
                                    "predicted_q_mean": mean(q), "predicted_q_min": min(q), "predicted_q_max": max(q),
                                    "positive_q_fraction": mean(float(value > 0) for value in q),
                                    "positive_q_mean": mean([value for value in q if value > 0])
                                    if any(value > 0 for value in q) else None,
                                    "realized_return_mean": mean(target), "realized_return_max": max(target),
                                    "realized_positive_return_fraction": mean(float(value > 1e-12) for value in target),
                                    "mean_absolute_calibration_error": mean(row["absolute_calibration_error"] for row in rows),
                                    "continuation_return_is_policy_specific": True})
    DIAGNOSTICS.mkdir(parents=True, exist_ok=True)
    safe_write(DIAGNOSTICS / "representation_health.csv", csv_bytes(health_rows))
    safe_write(DIAGNOSTICS / "fixed_q_values.csv", csv_bytes(q_rows))
    safe_write(DIAGNOSTICS / "encoder_contribution.csv", csv_bytes(contribution_rows))
    safe_write(DIAGNOSTICS / "partition_symmetry.csv", csv_bytes(symmetry_rows))
    safe_write(DIAGNOSTICS / "q_calibration.csv", csv_bytes(calibration_rows))
    safe_write(DIAGNOSTICS / "q_calibration_summary.csv", csv_bytes(calibration_summary))
    safe_write(DIAGNOSTICS / "training_diagnostics.csv", csv_bytes(train_metrics))
    safe_write(DIAGNOSTICS / "td_errors.csv", csv_bytes(td_rows))
    safe_write(DIAGNOSTICS / "imitation_teacher_forced.csv", csv_bytes(imitation_accuracy))
    safe_write(DIAGNOSTICS / "imitation_autonomous.csv", csv_bytes(imitation_autonomous))
    summary = {
        "schema_version": 1, "scope": "phase5b training and validation only",
        "protocol_sha256": protocol["protocol_sha256"], "fixed_observations": len(fixed_rows),
        "fixed_observation_graphs": len(graph_cache), "fixed_observation_split": "training only",
        "checkpoint_count": len(candidates), "selected_checkpoint_count": len(selected),
        "near_tie_threshold": NEAR_TIE,
        "q_calibration_interpretation": "Forced-first-action realized returns are policy-specific continuation returns, not optimal Q values.",
        "zero_embedding_interpretation": "The zero-embedding diagnostic bypasses the learned current-node vector at the action head; it is not a causal intervention on message passing or training.",
        "representation_interpretation": "Variance, rank, cosine similarity, and inactive-channel metrics are jointly descriptive and do not by themselves diagnose oversmoothing or collapse.",
        "partition_label_invariance_verified": True,
        "diagnostics_wall_seconds": perf_counter() - diagnostics_started,
        "diagnostics_peak_process_rss_bytes": psutil.Process().memory_info().rss,
        "reserved_policy_evaluation_splits_used": [],
        "phase5a_vs_phase5b_causal_attribution": "No isolated causal attribution to training duration or pool size because both changed.",
        "files": ["representation_health.csv", "fixed_q_values.csv", "encoder_contribution.csv",
                  "partition_symmetry.csv", "q_calibration.csv", "q_calibration_summary.csv",
                  "training_diagnostics.csv", "td_errors.csv", "imitation_teacher_forced.csv",
                  "imitation_autonomous.csv"]}
    safe_write(DIAGNOSTICS / "diagnostic-summary.json", json_bytes(summary))
    scientific = """# Phase 5B scientific findings

This file is generated only from frozen Phase 5B checkpoints, training logs, training-only fixed diagnostic states, and the approved 180-graph validation cohort.

- Representation health combines embedding variance, norms, inactive channels, effective rank, pairwise cosine similarity, within-state and across-state diversity, parameter drift, gradient norms, and action-head input sensitivity. No single statistic is treated as proof of collapse or oversmoothing.
- The embedding-zeroing measurement bypasses the current-node embedding at the action head. It does not establish that message passing is causally unhelpful.
- Q calibration compares predictions with realized continuation returns after forcing each valid first action and then following the same frozen checkpoint policy. These are policy-specific returns, not optimal action values.
- Partition-label equivariance is a diagnostic. Exact equivariance is not an approved architecture requirement. The common objective and feasibility must remain invariant under global label swaps.
- Imitation teacher-forced accuracy is reported separately on all, genuine two-action, and forced decisions. Autonomous agreement and quality are measured on policy-visited states; divergence can compound through exposure bias.
- Fixed observations are restricted to training graphs. Validation outcomes are reported separately. Reserved test, exact, larger-size, and SNAP learned-policy evaluations were not performed.
- Phase 5A and Phase 5B both change training pool size and training budget; descriptive differences do not identify either change as the sole cause.

See the sibling CSV files for raw measured values and checkpoint hashes.
"""
    safe_write(DIAGNOSTICS / "scientific_findings.md", scientific.encode("utf-8"))
    from graph_partitioning.agents.phase5b import phase5b_run_matrix
    update_handoff(protocol, phase5b_run_matrix(protocol["methods"], protocol["training_seeds"]),
                   "Phase 5B checkpoint and policy diagnostics complete",
                   "Aggregate five-seed validation results and generate the measured Phase 5B figures.")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
