"""Repeat matched Phase 5B fixed-state diagnostics on Phase 5C candidates."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch

from _dataset_cli import ROOT
import phase5a_diagnostics as p5a_diag
import phase5b_diagnostics as p5b_diag
from phase5b_preflight import continuation_return, state_reconstruction
from graph_partitioning.agents.phase5c import read_phase5c_config, verify_phase5c_protocol
from graph_partitioning.data.preprocess import load_config
from graph_partitioning.data.serialization import json_bytes
from graph_partitioning.evaluation.runner import prepare_instance, select_records
from graph_partitioning.models.checkpoint import read_checkpoint
from graph_partitioning.models.inputs import GraphStore, model_batch


RESULTS = ROOT / "results/phase5c"
OUT = RESULTS / "diagnostics"
CPU = torch.device("cpu")
NEAR_TIE = 0.001


def csv_bytes(rows: list[dict]) -> bytes:
    if not rows:
        return b""
    from io import StringIO
    fields = sorted(set().union(*(row.keys() for row in rows)))
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fields, lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def atomic(path: Path, body: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(body)
    temp.replace(path)


def add_identity(row: dict, variant: str) -> dict:
    return {**row, "variant": variant, "method": variant}


def summarize_q_calibration(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        key = (row["variant"], row["seed"], row["point"], row["family"], row["nodes"], row["remaining_bin"])
        groups[key].append(row)
    output = []
    for key, group in sorted(groups.items()):
        q = [float(row["predicted_q"]) for row in group]
        returns = [float(row["realized_policy_continuation_return"]) for row in group]
        signed = [float(row["signed_calibration_error"]) for row in group]
        output.append({"variant": key[0], "seed": key[1], "point": key[2], "family": key[3], "nodes": key[4],
                       "remaining_bin": key[5], "valid_action_count": len(group),
                       "predicted_q_mean": mean(q), "predicted_q_min": min(q), "predicted_q_max": max(q),
                       "positive_q_fraction": mean(float(value > 0) for value in q),
                       "positive_q_mean": mean([value for value in q if value > 0])
                       if any(value > 0 for value in q) else None,
                       "realized_policy_return_mean": mean(returns),
                       "positive_realized_return_fraction": mean(float(value > 1e-12) for value in returns),
                       "signed_calibration_error_mean": mean(signed),
                       "mean_absolute_calibration_error": mean(abs(value) for value in signed),
                       "continuation_return_is_policy_specific": True})
    return output


def td_error_rows(protocol: dict, registry: dict) -> list[dict]:
    out = []
    candidate_lookup = {(row["variant"], row["seed"]): row for row in registry["candidates"]
                        if row["point"] == 30000}
    for variant in protocol["variants"]:
        for seed in protocol["training_seeds"]:
            candidate = candidate_lookup[(variant, seed)]["run_directory"]
            path = ROOT / candidate / "steps.jsonl"
            groups = defaultdict(list)
            for line in path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                if "loss" not in row:
                    continue
                interval = min(30000, ((int(row["environment_steps"]) + 4999) // 5000) * 5000)
                for terminal, field in ((True, "td_terminal"), (False, "td_nonterminal")):
                    groups[interval, terminal].extend(float(value) for value in row.get(field, []))
            for interval in protocol["model"]["checkpoint_steps"][1:]:
                for terminal in (True, False):
                    values = groups[interval, terminal]
                    out.append({"variant": variant, "seed": seed, "interval_end_step": interval,
                                "transition_terminal": terminal, "count": len(values),
                                "mean": mean(values) if values else None,
                                "sample_sd": stdev(values) if len(values) > 1 else None,
                                "median": float(np.median(values)) if values else None,
                                "p90_abs": float(np.quantile(np.abs(values), 0.9)) if values else None,
                                "p99_abs": float(np.quantile(np.abs(values), 0.99)) if values else None,
                                "maximum_abs": max(map(abs, values), default=None)})
    return out


def main() -> None:
    started = time.perf_counter()
    protocol = verify_phase5c_protocol(RESULTS / "protocol.json", ROOT,
                                      allow_posttraining_evaluation_patch=True)
    options = read_phase5c_config(ROOT)
    torch.set_num_threads(options["cpu_threads"])
    experiment = load_config(ROOT / "configs/experiments.yaml")
    defaults = load_config(ROOT / "configs/default.yaml")
    common = load_config(ROOT / "configs" / experiment["evaluation"]["common_objective_config"])
    bundle = ROOT / experiment["phase1"]["dataset_path"]
    training = select_records(bundle, "train", allowed_splits={"train"})
    if [row["graph_id"] for row in training] != protocol["data"]["training_ids"]:
        raise RuntimeError("Fixed diagnostics must use exactly the frozen training split")
    fixed_rows, states, store, partition = p5b_diag.build_fixed_states(
        bundle, training, protocol, defaults, experiment)
    train_by_id = {row["graph_id"]: row for row in training}
    graph_cache = {graph_id: prepare_instance(bundle, train_by_id[graph_id])
                   for graph_id in {state["graph_id"] for state in fixed_rows}}
    state_keys = {(row["graph_id"], int(row["state_id"])): (row, state)
                  for row, state in zip(fixed_rows, states, strict=True)}
    registry = json.loads((RESULTS / "checkpoint-registry.json").read_bytes())
    candidates = registry["candidates"]
    health_rows, q_rows, contribution_rows, symmetry_rows = [], [], [], []
    q_calibration_rows = []
    for variant in options["variants"]:
        reference_parameters, previous_actions = {}, {}
        selected = [row for row in candidates if row["variant"] == variant]
        selected.sort(key=lambda row: (row["seed"], row["point"]))
        for candidate in selected:
            payload, digest = read_checkpoint(ROOT / candidate["checkpoint"], candidate["checkpoint_sha256"])
            checkpoint, model, spec, _ = p5b_diag.load_candidate_model(
                {**candidate, "method": "graphsage_dqn"})
            if digest != candidate["checkpoint_sha256"] or spec.method != "graphsage_dqn":
                raise RuntimeError(f"Diagnostic loaded the wrong Phase 5C checkpoint: {candidate['checkpoint']}")
            key = ("graphsage_dqn", candidate["seed"])
            if candidate["point"] == 0:
                reference_parameters[key] = {
                    "all": p5b_diag.module_parameters(model),
                    "encoder": p5b_diag.module_parameters(model.encoder),
                    "head": p5b_diag.module_parameters(model.head),
                }
            health, scores, contribution, symmetry = p5b_diag.update_rows(
                {**candidate, "method": "graphsage_dqn"}, checkpoint, model, spec,
                states, store, fixed_rows, reference_parameters, previous_actions)
            health_rows.append(add_identity(health, variant))
            q_rows.extend(add_identity(row, variant) for row in scores)
            contribution_rows.extend(add_identity(row, variant) for row in contribution)
            symmetry_rows.extend(add_identity(row, variant) for row in symmetry)

            for diagnostic in fixed_rows:
                row, state = state_keys[diagnostic["graph_id"], int(diagnostic["state_id"])]
                graph = graph_cache[state.graph_id]
                position = state.node_order.index(state.current_node)
                labels = np.frombuffer(state.assignment, dtype=np.int8)
                prefix = tuple(int(labels[node]) for node in state.node_order[:position])
                with torch.inference_mode():
                    batch = model_batch([state], store, graph=True, device=CPU)
                    predicted = model(batch).squeeze(0).tolist()
                if list(state.action_mask) != [1, 1]:
                    raise RuntimeError("Q calibration cohort must contain two valid actions")
                for action in (0, 1):
                    realized, outcome = continuation_return(graph, state.graph_id, state.node_order,
                                                            prefix, action, model, spec)
                    if realized > 1e-12:
                        raise RuntimeError("Approved reward produced a positive continuation return")
                    estimate = float(predicted[action])
                    q_calibration_rows.append({"variant": variant, "method": variant,
                        "seed": candidate["seed"], "point": candidate["point"],
                        "graph_id": state.graph_id, "state_id": int(row["state_id"]),
                        "family": row["family"], "nodes": int(row["nodes"]),
                        "remaining_fraction": float(row["remaining_fraction"]),
                        "remaining_bin": round(float(row["remaining_fraction"]) * 4) / 4,
                        "action": action, "predicted_q": estimate,
                        "realized_policy_continuation_return": realized,
                        "signed_calibration_error": estimate - realized,
                        "absolute_calibration_error": abs(estimate - realized),
                        "positive_q_prediction": estimate > 0,
                        "positive_realized_return": realized > 1e-12,
                        "continuation_objective": outcome["objective"],
                        "continuation_feasible": outcome["feasible"],
                        "checkpoint_sha256": candidate["checkpoint_sha256"],
                        "continuation_return_is_policy_specific": True})
            print(json.dumps({"task": "fixed_state_diagnostic", "variant": variant,
                              "seed": candidate["seed"], "point": candidate["point"],
                              "states": len(fixed_rows)}, sort_keys=True), flush=True)

    # Selected checkpoint autonomous label-symmetry diagnostics use only graphs in the fixed training cohort.
    selected_candidates = [row for row in candidates if "selected" in row.get("roles", [])]
    autonomous_rows = []
    teacher = json.loads((ROOT / "results/phase3/tuning/selection.json").read_bytes())
    coefficient = float(teacher["coefficient"])
    graph_rows = [row for row in training if row["graph_id"] in graph_cache]
    weights = partition.weights
    for candidate in selected_candidates:
        payload, model, spec, _ = p5b_diag.load_candidate_model({**candidate, "method": "graphsage_dqn"})
        for record in graph_rows:
            graph = graph_cache[record["graph_id"]]
            original = p5a_diag.path_states(graph, record["graph_id"], GraphStore(), partition,
                protocol["validation"]["evaluation_seed"], coefficient=coefficient,
                mode="policy", model=model, spec=spec, prefix=0)
            alternate = p5a_diag.path_states(graph, record["graph_id"], GraphStore(), partition,
                protocol["validation"]["evaluation_seed"], coefficient=coefficient,
                mode="policy", model=model, spec=spec, prefix=1)
            assignment = original[3]
            swapped_assignment = [1 - value for value in assignment]
            from graph_partitioning.evaluation.metrics import evaluate_partition
            metrics = evaluate_partition(graph, assignment, partitions=2, tolerance=partition.tolerance,
                                         weights=weights)
            swapped_metrics = evaluate_partition(graph, swapped_assignment, partitions=2,
                tolerance=partition.tolerance, weights=weights)
            if metrics.objective != swapped_metrics.objective or metrics.feasible != swapped_metrics.feasible:
                raise RuntimeError("Objective or feasibility changed under a global partition-label swap")
            autonomous_rows.append({"variant": candidate["variant"], "method": candidate["variant"],
                "seed": candidate["seed"], "point": candidate["point"],
                "scope": "autonomous_training_rollout", "graph_id": record["graph_id"],
                "family": record["family"], "nodes": record["nodes"],
                "genuine_decisions": sum(sum(state.action_mask) == 2 for state in original[0]),
                "forced_decisions": sum(sum(state.action_mask) == 1 for state in original[0]),
                "partition_label_invariant_distance": p5a_diag.structure_distance(original[3], alternate[3]),
                "objective_invariance_error": abs(metrics.objective - swapped_metrics.objective),
                "feasibility_invariant": metrics.feasible == swapped_metrics.feasible,
                "preferred_action_0_count": original[1].count(0),
                "preferred_action_1_count": original[1].count(1),
                "checkpoint_sha256": candidate["checkpoint_sha256"]})
    symmetry_rows.extend(autonomous_rows)
    calibration_summary = summarize_q_calibration(q_calibration_rows)
    td_rows = td_error_rows(protocol, registry)
    atomic(OUT / "representation_health.csv", csv_bytes(health_rows))
    atomic(OUT / "fixed_q_values.csv", csv_bytes(q_rows))
    atomic(OUT / "encoder_contribution.csv", csv_bytes(contribution_rows))
    atomic(OUT / "partition_symmetry.csv", csv_bytes(symmetry_rows))
    atomic(OUT / "q_calibration.csv", csv_bytes(q_calibration_rows))
    atomic(OUT / "q_calibration_summary.csv", csv_bytes(calibration_summary))
    atomic(OUT / "td_errors.csv", csv_bytes(td_rows))
    summary = {"schema_version": 1, "protocol_sha256": protocol["protocol_sha256"],
               "scope": "Phase 5C training-only fixed states and validation-only selected checkpoint assessment",
               "fixed_observations": len(fixed_rows), "fixed_observation_graphs": len(graph_cache),
               "fixed_observation_split": "training only", "candidate_checkpoints": len(candidates),
               "selected_checkpoint_autonomous_symmetry_runs": len(autonomous_rows),
               "near_tie_threshold": NEAR_TIE,
               "q_calibration_semantics": "Predictions are compared with realized returns from a forced valid first action followed by the same frozen checkpoint policy; these are policy-specific continuation returns, not optimal Q-values.",
               "representation_semantics": "Variance, norms, channel activity, rank, cosine similarity, sensitivity, and zero-embedding measurements are descriptive; none alone proves oversmoothing, collapse, or causal message-passing value.",
               "partition_symmetry_verified": True,
               "reserved_learned_evaluation_splits_used": [],
               "diagnostics_wall_seconds": time.perf_counter() - started,
               "files": ["representation_health.csv", "fixed_q_values.csv", "encoder_contribution.csv",
                         "partition_symmetry.csv", "q_calibration.csv", "q_calibration_summary.csv",
                         "td_errors.csv"]}
    atomic(OUT / "diagnostic-summary.json", json_bytes(summary))
    findings = f"""# Phase 5C diagnostic findings

Protocol: `{protocol['protocol_sha256']}`. The fixed-state cohort contains {len(fixed_rows)} genuine two-action states from training graphs only. Candidate checkpoints: {len(candidates)} across the two prespecified variants and five seeds.

- Q calibration compares each valid action score with the realized return after forcing that action and following the same frozen checkpoint policy. This continuation return is policy-specific, not the optimal action value.
- The Double DQN diagnostic checks calibration and TD-error behavior separately from its validation objective. A better calibration result does not by itself establish better partition quality.
- The label-swap variant is assessed for action equivariance, Q-value swap error, near ties, and autonomous label-invariant structural distance. Exact equivariance is not guaranteed by this architecture.
- Representation variance, norms, inactive channels, effective rank, cosine similarity, parameter drift, gradient norms, input sensitivity, and embedding-zeroing are descriptive measurements. They do not alone prove representation collapse, oversmoothing, or causal message-passing benefit.
- All fixed diagnostic observations and autonomous diagnostic rollouts use training graphs. The 180 validation graphs are used only for checkpoint selection and the prespecified final validation assessment. Reserved test, exact, larger-size, and SNAP learned-policy evaluations were not performed.
"""
    atomic(OUT / "scientific_findings.md", findings.encode("utf-8"))
    handoff = ROOT / "PHASE5C_HANDOFF.md"
    with handoff.open("a", encoding="utf-8") as stream:
        stream.write(f"\n\nDiagnostics completed: fixed observations={len(fixed_rows)}, candidates={len(candidates)}, wall time={summary['diagnostics_wall_seconds']:.1f}s. Artifacts are under `results/phase5c/diagnostics/`.\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
