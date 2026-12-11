"""Measure fixed-state learning, partition symmetry and imitation exposure."""

import json
import random
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean

import networkx as nx
import numpy as np
import torch

from _dataset_cli import ROOT, dataset_parser, settings
from phase5a_evaluate import completed_candidates, csv_bytes, structure_distance
from phase5a_train import RESULTS, TEACHER
from graph_partitioning.agents.dqn import bellman_targets, greedy_action, huber_loss
from graph_partitioning.agents.pilot import digest, make_cohorts
from graph_partitioning.agents.training import model_config
from graph_partitioning.baselines.greedy import select_greedy_action
from graph_partitioning.data.serialization import json_bytes
from graph_partitioning.data.teacher import collect_teacher, frozen_teacher, per_cell
from graph_partitioning.env.partition_env import GraphPartitionEnv
from graph_partitioning.evaluation.metrics import PartitionGraph, evaluate_partition
from graph_partitioning.evaluation.runner import jsonl_bytes, prepare_instance, publish_bundle, read_jsonl, select_records
from graph_partitioning.models.checkpoint import read_checkpoint
from graph_partitioning.models.inputs import GraphStore, model_batch
from graph_partitioning.models.q_network import ModelSpec, build_model

CPU = torch.device("cpu")


def swap(state):
    labels = np.frombuffer(state.assignment, dtype=np.int8)
    return replace(state, assignment=np.where(labels < 0, labels, 1 - labels).astype(np.int8).tobytes(),
                   partition_loads=state.partition_loads[::-1],
                   assigned_neighbor_counts=state.assigned_neighbor_counts[::-1], action_mask=state.action_mask[::-1])


def as_record(state):
    return {**asdict(state), "assignment": np.frombuffer(state.assignment, dtype=np.int8).tolist(),
            "action_mask": list(state.action_mask)}


def path_states(graph, key, store, cfg, seed, coefficient, *, mode, model=None, spec=None, prefix=None):
    env = GraphPartitionEnv(graph, tolerance=cfg.tolerance, mask_overload=cfg.mask_overload,
                            evaluation_weights=cfg.weights)
    obs, info = env.reset(seed=seed, options={"node_order": cfg.node_order})
    order = info["node_order"]
    rng = random.Random(seed)
    states, actions, teachers, transitions = [], [], [], []
    for step in range(len(order)):
        state = store.snapshot(key, obs, order)
        teacher = select_greedy_action(graph, obs, coefficient, graph.total_node_load / cfg.partitions)
        if mode == "teacher":
            action = teacher
        elif mode == "uniform":
            action = rng.choice([i for i, valid in enumerate(state.action_mask) if valid])
        else:
            action = prefix if step == 0 and prefix is not None else greedy_action(model, spec, state, store, CPU)
        states.append(state)
        actions.append(action)
        teachers.append(teacher)
        obs, reward, terminal, truncated, info = env.step(action)
        assert not truncated
        transitions.append((state, action, reward, store.snapshot(key, obs, order), terminal))
    assignment = obs["assignment"].tolist()
    return states, actions, teachers, assignment, info["metrics"], transitions


def controlled_symmetry(cfg, coefficient):
    graph = PartitionGraph.from_networkx(nx.path_graph(6))
    store = GraphStore()
    states, _, _, assignment, metrics, _ = path_states(graph, "path6", store, cfg, 3, coefficient, mode="teacher")
    alternate = evaluate_partition(graph, [1 - x for x in assignment], tolerance=cfg.tolerance, weights=cfg.weights)
    assert (metrics.objective, metrics.feasible, metrics.cut_ratio, metrics.imbalance) == (
        alternate.objective, alternate.feasible, alternate.cut_ratio, alternate.imbalance)
    assert structure_distance(assignment, [1 - x for x in assignment]) == 0
    a = model_batch(states, store, graph=True, device=CPU)
    b = model_batch([swap(s) for s in states], store, graph=True, device=CPU)
    assert torch.equal(a.current_indices, b.current_indices)
    assert torch.equal(a.graph.x[:, [0, 1, 2, 3, 5, 4]], b.graph.x)
    assert torch.equal(a.decision[:, [0, 1, 2, 4, 3, 5, 7, 6]], b.decision)
    assert torch.equal(a.mask.flip(1), b.mask)
    assert bool((a.mask.sum(1) == 1).any())
    return {"graph": "six-node path", "objective": metrics.objective, "feasible": metrics.feasible,
            "original_assignment": assignment, "swapped_assignment": [1 - x for x in assignment],
            "feature_transform_verified": True}


def fixed_states(bundle, train, cfg, seed, coefficient, repetitions):
    store = GraphStore()
    genuine, graphs, transitions, counts = [], [], [], []
    for row in per_cell(train, 1):
        key = row["graph_id"]
        graph = prepare_instance(bundle, row)
        graphs.append((key, graph))
        for repetition in range(repetitions):
            mode = "teacher" if repetition == 0 else "uniform"
            states, _, _, _, _, observed = path_states(graph, key, store, cfg, seed + repetition,
                                                      coefficient, mode=mode)
            genuine.extend((mode, s) for s in states if sum(s.action_mask) == 2)
            counts.append({"graph_id": key, "origin": mode, "decisions": len(states),
                           "genuine_decisions": sum(sum(s.action_mask) == 2 for s in states),
                           "forced_decisions": sum(sum(s.action_mask) == 1 for s in states),
                           "action_0_available": sum(bool(s.action_mask[0]) for s in states),
                           "action_1_available": sum(bool(s.action_mask[1]) for s in states)})
            transitions.extend(t for i, t in enumerate(observed) if t[-1] or i % 7 == 0)
    return genuine, store, graphs, transitions, counts


def norm(parameters):
    return float(torch.linalg.vector_norm(torch.cat([p.detach().reshape(-1) for p in parameters])))


def model_from(checkpoint, key):
    model = build_model(ModelSpec(**checkpoint["model_spec"]))
    model.load_state_dict(checkpoint[key])
    return model.eval()


def retrospective_td(model, target, spec, store, transitions):
    batch = model_batch([t[0] for t in transitions], store, graph=spec.uses_graph, device=CPU)
    other = model_batch([t[3] for t in transitions if not t[4]], store, graph=spec.uses_graph, device=CPU)
    active = torch.tensor([not t[4] for t in transitions])
    predicted = model(batch)[torch.arange(len(transitions)), torch.tensor([t[1] for t in transitions])]
    expected = bellman_targets(torch.tensor([t[2] for t in transitions]), active, target(other), other.mask, 1.0)
    td = (expected - predicted).detach()
    huber_loss(predicted, expected).backward()
    return {"fixed_fixture_td_nonterminal": td[active].tolist(), "fixed_fixture_td_terminal": td[~active].tolist(),
            "fixed_fixture_encoder_gradient_norm": norm([p.grad for p in model.encoder.parameters()]),
            "fixed_fixture_head_gradient_norm": norm([p.grad for p in model.head.parameters()])}


@torch.inference_mode()
def policy_outputs(model, batch, is_graph):
    if is_graph:
        embedded = model.encoder(batch.graph.x, batch.graph.edge_index).index_select(0, batch.current_indices)
    else:
        embedded = model.encoder(batch.decision)
    full = model.head(torch.cat((embedded, batch.decision), dim=1))
    zero = model.head(torch.cat((torch.zeros_like(embedded), batch.decision), dim=1))
    # Assertion covers the current-node extraction used in the actual network forward.
    torch.testing.assert_close(full, model(batch))
    return full.numpy(), zero.numpy(), embedded.numpy()


@torch.inference_mode()
def teacher_accuracy(model, examples, store, split):
    totals = Counter()
    for offset in range(0, len(examples), 64):
        ex = examples[offset:offset + 64]
        batch = model_batch([x.state for x in ex], store, graph=True, device=CPU)
        actions = model(batch).masked_fill(~batch.mask, -torch.inf).argmax(1).tolist()
        for predicted, example in zip(actions, ex, strict=True):
            kind = "genuine" if sum(example.state.action_mask) == 2 else "forced"
            for scope in ("overall", kind):
                totals[scope, "count"] += 1
                totals[scope, "correct"] += predicted == example.action
                totals[scope, f"teacher_{example.action}"] += 1
                totals[scope, f"model_{predicted}"] += 1
    return [{"split": split, "decision_type": scope, "count": totals[scope, "count"],
             "accuracy": totals[scope, "correct"] / totals[scope, "count"] if totals[scope, "count"] else None,
             **{key: totals[scope, key] for key in ("teacher_0", "teacher_1", "model_0", "model_1")}}
            for scope in ("overall", "genuine", "forced")]


def imitation_gradient(model, examples, store):
    model.zero_grad(set_to_none=True)
    sample = examples[:512]
    batch = model_batch([row.state for row in sample], store, graph=True, device=CPU)
    labels = torch.tensor([row.action for row in sample], dtype=torch.long)
    loss = torch.nn.functional.cross_entropy(model(batch).masked_fill(~batch.mask, -torch.inf), labels)
    loss.backward()
    return {"fixed_teacher_loss": float(loss.detach()),
            "fixed_encoder_gradient_norm": norm([p.grad for p in model.encoder.parameters()]),
            "fixed_action_head_gradient_norm": norm([p.grad for p in model.head.parameters()])}


def smoke_candidates():
    for path in sorted((ROOT / "experiments/phase4").glob("*-smoke-*/validation.jsonl")):
        for row in read_jsonl(path):
            checkpoint, sha = read_checkpoint(ROOT / row["checkpoint"], row["sha256"])
            yield {"method": checkpoint["model_spec"]["method"], "seed": checkpoint["training_seed"],
                   "point": row["point"], "checkpoint": row["checkpoint"], "sha256": sha}


def imitation_rollouts(model, spec, graphs, cfg, coefficient, seed, label):
    output = []
    for key, graph in graphs:
        store = GraphStore()
        states, actions, teachers, assignment, metrics, _ = path_states(
            graph, key, store, cfg, seed, coefficient, mode="policy", model=model, spec=spec)
        _, _, _, teacher_assignment, _, _ = path_states(graph, key, store, cfg, seed, coefficient, mode="teacher")
        genuine = [i for i, s in enumerate(states) if sum(s.action_mask) == 2]
        disagreements = [i for i in genuine if actions[i] != teachers[i]]
        output.append({"split": label, "graph_id": key, "objective": metrics.objective,
                       "cut_ratio": metrics.cut_ratio, "imbalance": metrics.imbalance, "feasible": metrics.feasible,
                       "genuine_count": len(genuine), "forced_count": len(actions) - len(genuine),
                       "genuine_agreement_count": len(genuine) - len(disagreements),
                       "first_genuine_divergence_step": 1 + disagreements[0] if disagreements else None,
                       "predicted_partition_0": actions.count(0), "predicted_partition_1": actions.count(1),
                       "teacher_structure_distance": structure_distance(teacher_assignment, assignment)})
    return output


def main():
    parser = dataset_parser(__doc__)
    args = parser.parse_args()
    experiment = settings(args.config)
    bundle = ROOT / experiment["phase1"]["dataset_path"]
    protocol = json.loads((RESULTS / "protocol.json").read_bytes())
    config = protocol["configurations"]
    torch.set_num_threads(config["phase5a"]["cpu_threads"])
    _, cfg, _ = model_config("graphsage_dqn", "full", experiment, config["defaults"], config["common_objective"])
    cohort, train, monitor = make_cohorts(ROOT / args.config, bundle)
    if cohort != protocol["cohort"]:
        raise ValueError("Diagnostic manifests differ from the frozen protocol")
    val = select_records(bundle, "validation", allowed_splits={"validation"})
    coefficient = frozen_teacher(TEACHER, bundle)["coefficient"]
    seed = experiment["seeds"]["evaluation"]
    diagnostic = config["phase5a"]["diagnostic"]
    threshold = diagnostic["near_tie_threshold"]
    fixture = controlled_symmetry(cfg, coefficient)
    fixed, store, graphs, transitions, decision_counts = fixed_states(
        bundle, train, cfg, seed, coefficient, diagnostic["trajectories_per_family_size"])
    states = [s for _, s in fixed]
    accuracy_data = {}
    for label, records in (("train", train), ("validation", val), ("monitor", monitor)):
        holder = GraphStore()
        split = "train" if label == "train" else "validation"
        examples = collect_teacher(bundle, records, coefficient, cfg, holder, split=split, seed=seed)
        accuracy_data[label] = examples, holder
    val_graphs = [(row["graph_id"], prepare_instance(bundle, row)) for row in val]
    summaries, raw, tf, own, assignments, retrospective = [], [], [], [], [], []
    identities = {}
    candidates = [("phase4", row) for row in smoke_candidates()]
    candidates.extend(("phase5a", row) for row in completed_candidates(protocol))
    for phase, entry in candidates:
        method, training_seed, point = (entry[key] for key in ("method", "seed", "point"))
        meta = {"phase": phase, "method": method, "seed": training_seed, "point": point, "sha256": entry["sha256"]}
        saved, _ = read_checkpoint(ROOT / entry["checkpoint"], entry["sha256"])
        spec = ModelSpec(**saved["model_spec"])
        model = model_from(saved, "online")
        batch = model_batch(states, store, graph=spec.uses_graph, device=CPU)
        swapped_batch = model_batch([swap(s) for s in states], store, graph=spec.uses_graph, device=CPU)
        logits, zero, embedded = policy_outputs(model, batch, spec.uses_graph)
        altered, _, _ = policy_outputs(model, swapped_batch, spec.uses_graph)
        preference = logits.argmax(1)
        gap, alternate_gap = logits[:, 1] - logits[:, 0], altered[:, 1] - altered[:, 0]
        clear = (abs(gap) > threshold) & (abs(alternate_gap) > threshold)
        weights = [p.detach().clone() for p in model.encoder.parameters()]
        group = phase, method, training_seed
        initial, previous, initial_weights = identities.get(group, (preference, preference, weights))
        identities[group] = initial, preference, initial_weights
        for ix, (origin, state) in enumerate(fixed):
            raw.append({**meta, "state_id": ix, "graph_id": state.graph_id, "origin": origin,
                        "q0_or_logit0": float(logits[ix, 0]), "q1_or_logit1": float(logits[ix, 1]),
                        "signed_gap_1_minus_0": float(gap[ix]), "absolute_gap": float(abs(gap[ix])),
                        "preferred_action": int(preference[ix]), "swapped_preferred_action": int(altered[ix].argmax()),
                        "swapped_score0": float(altered[ix, 0]), "swapped_score1": float(altered[ix, 1]),
                        "near_tie": bool(abs(gap[ix]) <= threshold), "exact_tie": bool(gap[ix] == 0)})
        differences = []
        for key, graph in graphs:
            original = path_states(graph, key, store, cfg, seed, coefficient, mode="policy",
                                   model=model, spec=spec, prefix=0)[3]
            alternate = path_states(graph, key, store, cfg, seed, coefficient, mode="policy",
                                    model=model, spec=spec, prefix=1)[3]
            distance = structure_distance(original, alternate)
            differences.append(distance)
            assignments.append({**meta, "graph_id": key, "starts_0": original, "starts_1": alternate,
                                "label_invariant_distance": distance})
        summaries.append({**meta, "states": len(states), "q0_mean": float(logits[:, 0].mean()),
                          "q1_mean": float(logits[:, 1].mean()), "signed_gap_mean": float(gap.mean()),
                          "absolute_gap_mean": float(abs(gap).mean()), "near_tie_rate": float((abs(gap) <= threshold).mean()),
                          "exact_ties": int((gap == 0).sum()), "partition_1_rate": float(preference.mean()),
                          "change_from_initial": float((preference != initial).mean()),
                          "change_from_previous": float((preference != previous).mean()),
                          "embedding_variance": float(embedded.var(axis=0).mean()),
                          "encoder_delta_l2": norm([a - b for a, b in zip(weights, initial_weights, strict=True)]),
                          "zero_embedding_action_change_rate": float((preference != zero.argmax(1)).mean()),
                          "swap_eligible": int(clear.sum()), "swap_near_ties": int((~clear).sum()),
                          "swap_equivariant_rate": float((altered[clear].argmax(1) == 1 - preference[clear]).mean())
                          if clear.any() else None,
                          "swapped_scores_mae": float(abs(logits - altered[:, ::-1]).mean()),
                          "paired_rollout_structure_distance": mean(differences)})
        if phase == "phase4" and saved.get("target") is not None:
            retrospective.append({**meta, **retrospective_td(model, model_from(saved, "target"), spec, store, transitions)})
        if method == "imitation":
            train_label = "train"
            evaluation_label = "validation" if phase == "phase5a" else "monitor"
            for label in (train_label, evaluation_label):
                ex, holder = accuracy_data[label]
                tf.extend({**meta, **row} for row in teacher_accuracy(model, ex, holder, label))
            ex, holder = accuracy_data[train_label]
            summaries[-1].update(imitation_gradient(model, ex, holder))
            own.extend({**meta, **row} for row in imitation_rollouts(model, spec, graphs, cfg, coefficient, seed, "train"))
            compared = val_graphs if phase == "phase5a" else [pair for pair in val_graphs if pair[0] in cohort["monitor_ids"]]
            own.extend({**meta, **row} for row in imitation_rollouts(model, spec, compared, cfg, coefficient,
                                                                    seed, evaluation_label))
        print(phase, method, training_seed, point, flush=True)
    files = {"fixed_states.jsonl": jsonl_bytes([{"state_id": ix, "origin": mode, **as_record(state)}
                                               for ix, (mode, state) in enumerate(fixed)]),
             "fixed_state_scores.csv": csv_bytes(raw), "fixed_state_summary.csv": csv_bytes(summaries),
             "forced_genuine_decisions.csv": csv_bytes(decision_counts),
             "imitation_teacher_forced.csv": csv_bytes(tf), "imitation_autonomous.csv": csv_bytes(own),
             "paired_rollouts.jsonl": jsonl_bytes(assignments), "controlled_symmetry.json": json_bytes(fixture),
             "retrospective_phase4_td.jsonl": jsonl_bytes(retrospective)}
    publish_bundle(RESULTS / "diagnostics", {"protocol_sha256": protocol["protocol_sha256"], "scope": "train/validation",
                                            "near_tie_threshold": threshold, "teacher_coefficient": coefficient,
                                            "source_sha256": digest(Path(__file__)),
                                            "checkpoints": [row["sha256"] for _, row in candidates]}, files)


if __name__ == "__main__":
    main()
