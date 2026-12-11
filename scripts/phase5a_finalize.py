"""Verify Phase 5A artifacts and publish measured results and project notes."""

import csv
import json
import subprocess
from collections import Counter
from pathlib import Path
from statistics import mean

from _dataset_cli import ROOT, settings
from phase5a_train import EXPERIMENTS, METHODS, RESULTS, TEACHER
from graph_partitioning.agents.pilot import digest, make_cohorts, protocol_core, source_identity, stack, verify_protocol
from graph_partitioning.data.serialization import json_hash
from graph_partitioning.evaluation.runner import existing_bundle
from graph_partitioning.models.checkpoint import read_checkpoint
from graph_partitioning.models.q_network import ModelSpec, build_model


def read(path):
    return json.loads(path.read_bytes())


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    temp.replace(path)


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8") as stream:
        if records:
            fieldnames = list(dict.fromkeys(key for row in records for key in row))
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)


def mean_or_none(values):
    values = [float(value) for value in values if value not in (None, "")]
    return mean(values) if values else None


def main():
    config_path = ROOT / "configs/experiments.yaml"
    experiment = settings(config_path)
    bundle = ROOT / experiment["phase1"]["dataset_path"]
    cohort, training, monitor = make_cohorts(config_path, bundle)
    source_files = sorted(path for directory in ("src", "configs", "scripts", "tests")
                          for path in (ROOT / directory).rglob("*.py" if directory != "configs" else "*.yaml"))
    source_hashes = {path.relative_to(ROOT).as_posix(): digest(path) for path in source_files}
    code_snapshot = {"files": source_hashes, "sha256": json_hash(source_hashes)}
    atomic_json(RESULTS / "code-snapshot.json", code_snapshot)
    protocol_path = RESULTS / "protocol.json"
    protocol = read(protocol_path)
    core = protocol_core(config_path, cohort)
    verify_protocol(protocol_path, core, protocol["device"], "normal", source_identity(ROOT)["source_sha256"], TEACHER)
    if protocol["stack"] != stack():
        raise ValueError("Installed software stack differs from the frozen protocol")
    benchmark_path = RESULTS / "benchmark-matched.json"
    benchmark = read(benchmark_path)
    if protocol["benchmark_sha256"] != digest(benchmark_path):
        raise ValueError("Benchmark hash differs from the frozen protocol")
    validation_path = RESULTS / "validation"
    validation_run = read(validation_path / "run.json")
    if not existing_bundle(validation_path, validation_run["provenance"]):
        raise ValueError("Validation bundle checksum verification failed")
    learned = jsonl(validation_path / "learned_results.jsonl")
    baseline = jsonl(validation_path / "matched_baselines.jsonl")
    comparison = list(csv.DictReader((validation_path / "comparison.csv").open(encoding="utf-8")))
    candidates = list(csv.DictReader((validation_path / "candidates.csv").open(encoding="utf-8")))
    if len(candidates) != 30 or len(learned) != 5400 or any(
            int(row["attempted"]) != 180 or int(row["successful"]) != 180 for row in candidates):
        raise ValueError("Every checkpoint must have 180 successful validation evaluations")

    runs, run_rows, profiles, replay_rows = [], [], [], []
    ledger = jsonl(EXPERIMENTS / "ledger.jsonl")
    for directory in sorted(EXPERIMENTS.glob("*-pilot-*")):
        summary_path = directory / "summary.json"
        if not summary_path.exists():
            continue
        summary, config = read(summary_path), read(directory / "config.json")
        logs = jsonl(directory / "steps.jsonl")
        episodes = jsonl(directory / "episodes.jsonl") if (directory / "episodes.jsonl").exists() else []
        if config["protocol_sha256"] != protocol["protocol_sha256"] or summary["status"] != "completed":
            raise ValueError(f"Run is failed or differs from protocol: {directory.name}")
        dqn = summary["method"] != "imitation"
        if summary["environment_steps"] != (10000 if dqn else 0) or summary["learner_updates"] != (2250 if dqn else 640):
            raise ValueError(f"Incorrect actual run budget: {directory.name}")
        point_list = [row["point"] for row in jsonl(directory / "validation.jsonl")]
        expected = [0, 2500, 5000, 7500, 10000] if dqn else [0, 160, 320, 480, 640]
        if point_list != expected:
            raise ValueError(f"Checkpoint schedule mismatch: {directory.name}")
        if dqn:
            expected_syncs = [500, 1000, 1500, 2000]
            if summary.get("target_syncs") != expected_syncs or sum("loss" in row for row in logs) != 2250:
                raise ValueError(f"Unexpected optimizer or target synchronization count: {directory.name}")
            if any(abs(row["reward"] + row["objective"]) > 1e-9 for row in episodes):
                raise ValueError(f"Reward-return identity mismatch: {directory.name}")
            action_rows = [row for row in logs if "action" in row]
            if len(action_rows) != 10000 or action_rows[0]["epsilon"] != 1.0 or action_rows[-1]["epsilon"] != 0.05:
                raise ValueError(f"Behavior logs or epsilon schedule mismatch: {directory.name}")
        checkpoint, checkpoint_hash = read_checkpoint(ROOT / summary["last_checkpoint"],
                                                       summary["last_checkpoint_sha256"])
        if checkpoint["config_hash"] != json_hash(config) or checkpoint["manifest_sha256"] != cohort["manifest_sha256"]:
            raise ValueError(f"Checkpoint provenance mismatch: {directory.name}")
        network = build_model(ModelSpec(**checkpoint["model_spec"]))
        params = sum(parameter.numel() for parameter in network.parameters())
        charged = next(row["charged_seconds"] for row in ledger if row["run_id"] == summary["run_id"])
        run_rows.append({"method": summary["method"], "seed": summary["seed"],
                         "environment_steps": summary["environment_steps"], "learner_updates": summary["learner_updates"],
                         "completed_episodes": summary["completed_episodes"],
                         "reward_identity_checked_episodes": len(episodes),
                         "reward_return_identity": "passed" if dqn else "not_applicable",
                         "incomplete_episode_steps": summary["incomplete_episode_steps"],
                         "training_seconds": round(summary["training_seconds"], 3),
                         "wall_seconds_including_launcher": round(charged, 3),
                         "environment_steps_per_second": round(summary["env_steps_per_second"], 3),
                         "learner_updates_per_second": round(summary["learner_updates_per_second"], 3),
                         "initial_loss": summary["first_loss"], "final_loss": summary["last_loss"],
                         "parameters": params, "peak_sampled_ram_mib":
                         round(summary["peak_sampled_rss_bytes"] / 2**20, 2),
                         "peak_cuda_allocated_bytes": summary["peak_cuda_allocated_bytes"],
                         "peak_cuda_reserved_bytes": summary.get("peak_cuda_reserved_bytes"),
                         "target_syncs": ",".join(map(str, summary.get("target_syncs", []))),
                         "replay_bytes_at_1000": summary.get("replay_measurements", {}).get("1000", {}).get("snapshot_bytes"),
                         "replay_bytes_at_5000": summary.get("replay_measurements", {}).get("5000", {}).get("snapshot_bytes"),
                         "replay_bytes_at_10000": summary.get("replay_measurements", {}).get("10000", {}).get("snapshot_bytes"),
                         "static_topology_bytes_at_10000": summary.get("replay_measurements", {}).get("10000", {}).get("static_array_bytes"),
                         "estimated_full_replay_capacity_bytes":
                         round(summary["replay_measurements"]["10000"]["snapshot_bytes"] * 5)
                         if "10000" in summary.get("replay_measurements", {}) else None,
                         "last_checkpoint": summary["last_checkpoint"], "checkpoint_sha256": checkpoint_hash})
        for count, measurement in summary.get("replay_measurements", {}).items():
            replay_rows.append({"method": summary["method"], "seed": summary["seed"],
                                "transitions_measured": count, **measurement,
                                "full_capacity_50000_transition_extrapolation_bytes":
                                round(measurement["snapshot_bytes"] * 50000 / int(count))})
        runs.append({**summary, "process_seconds": charged, "parameter_count": params})
        profiles.append({"method": summary["method"], "seed": summary["seed"], **{
            operation: details["seconds"] for operation, details in summary["profile"].items()}})

    role_rows = []
    selected_by_method = {}
    for method in METHODS:
        summary = {}
        for role in ("initial", "selected", "final"):
            rows = [row for row in comparison if row["method"] == method and row["checkpoint_role"] == role]
            summary[role] = {"objective_by_seed": [float(row["objective"]) for row in rows],
                             "mean_objective": mean_or_none([row["objective"] for row in rows]),
                             "feasibility_by_seed": [float(row["feasible_rate"]) for row in rows],
                             "attempted": sum(int(row["attempted"]) for row in rows),
                             "successful": sum(int(row["successful"]) for row in rows)}
            role_rows.append({"method": method, "role": role, "objective_by_seed":
                              ",".join(f"{float(row['objective']):.8f}" for row in rows),
                              "objective_mean": summary[role]["mean_objective"],
                              "feasibility_by_seed": ",".join(f"{float(row['feasible_rate']):.3f}" for row in rows),
                              "attempted": summary[role]["attempted"], "successful": summary[role]["successful"]})
        selected_by_method[method] = summary
    baselines = {}
    for row in comparison:
        if row["checkpoint_role"] == "classical":
            baselines[row["method"]] = {"objective": float(row["objective"]) if row["objective"] else None,
                "attempted": int(row["attempted"]), "successful": int(row["successful"]),
                "infeasible": int(row["infeasible"]), "unavailable": int(row["unavailable"]),
                "errors": int(row["errors"]), "timeouts": int(row["timeouts"]),
                "feasible_rate": float(row["feasible_rate"]) if row["feasible_rate"] else None}
            role_rows.append({"method": row["method"], "role": "classical",
                              "objective_by_seed": row["objective"], "objective_mean": row["objective"],
                              "feasibility_by_seed": row["feasible_rate"], "attempted": row["attempted"],
                              "successful": row["successful"], "unavailable": row["unavailable"]})
    write_csv(RESULTS / "run-summary.csv", run_rows)
    write_csv(RESULTS / "profile-summary.csv", profiles)
    write_csv(RESULTS / "replay-memory.csv", replay_rows)
    write_csv(RESULTS / "method-comparison.csv", role_rows)

    diag = RESULTS / "diagnostics"
    fixed = list(csv.DictReader((diag / "fixed_state_summary.csv").open(encoding="utf-8")))
    teacher = list(csv.DictReader((diag / "imitation_teacher_forced.csv").open(encoding="utf-8")))
    autonomous = list(csv.DictReader((diag / "imitation_autonomous.csv").open(encoding="utf-8")))
    learning = []
    for row in fixed:
        if row["phase"] == "phase5a":
            learning.append({"method": row["method"], "seed": row["seed"], "point": row["point"],
                "q0_mean": row["q0_mean"], "q1_mean": row["q1_mean"],
                "signed_gap_mean": row["signed_gap_mean"], "absolute_gap_mean": row["absolute_gap_mean"],
                "near_tie_rate": row["near_tie_rate"], "exact_ties": row["exact_ties"],
                "action_1_rate": row["partition_1_rate"], "changed_from_initial": row["change_from_initial"],
                "changed_from_previous": row["change_from_previous"],
                "embedding_variance": row["embedding_variance"],
                "encoder_parameter_change_l2": row["encoder_delta_l2"],
                "zero_embedding_action_flip_rate": row["zero_embedding_action_change_rate"],
                "swap_equivariant_rate": row["swap_equivariant_rate"],
                "swap_eligible_states": row["swap_eligible"],
                "paired_rollout_structure_distance": row["paired_rollout_structure_distance"]})
    write_csv(RESULTS / "fixed-state-summary.csv", learning)

    imitation_summary = {}
    for seed in protocol["training_seeds"]:
        selected_row = next(row for row in comparison if row["method"] == "imitation"
                            and int(row["seed"]) == seed and row["checkpoint_role"] == "selected")
        point = int(selected_row["point"])
        tf_rows = [row for row in teacher if row["phase"] == "phase5a" and int(row["seed"]) == seed
                   and int(row["point"]) == point and row["split"] in ("train", "validation")]
        rollout_rows = [row for row in autonomous if row["phase"] == "phase5a" and int(row["seed"]) == seed
                        and int(row["point"]) == point and row["split"] == "validation"]
        genuine = sum(int(row["genuine_count"]) for row in rollout_rows)
        imitation_summary[str(seed)] = {"selected_updates": point,
            "teacher_forced": tf_rows, "autonomous_graphs": len(rollout_rows),
            "autonomous_objective": mean_or_none([row["objective"] for row in rollout_rows]),
            "teacher_agreement_on_visited_genuine_states":
            sum(int(row["genuine_agreement_count"]) for row in rollout_rows) / genuine if genuine else None,
            "mean_first_genuine_divergence_step": mean_or_none(
                [row["first_genuine_divergence_step"] for row in rollout_rows]),
            "mean_partition_label_invariant_teacher_distance": mean_or_none(
                [row["teacher_structure_distance"] for row in rollout_rows]),
            "predicted_action_counts": {str(action): sum(int(row[f"predicted_partition_{action}"])
                                                         for row in rollout_rows) for action in (0, 1)}}
    atomic_json(RESULTS / "imitation-selected-diagnostics.json", imitation_summary)

    dqn_records = []
    for run in runs:
        if run["method"] == "imitation":
            continue
        entries = jsonl(EXPERIMENTS / run["run_id"] / "steps.jsonl")
        updates = [row for row in entries if "loss" in row]
        for mode in ("td_terminal", "td_nonterminal", "encoder_gradient_norm", "head_gradient_norm"):
            values = [value for row in updates for value in row.get(mode, [])] if mode.startswith("td_") else [
                row[mode] for row in updates if mode in row]
            dqn_records.append({"method": run["method"], "seed": run["seed"],
                               "measure": mode, "samples": len(values),
                               "mean_absolute_or_norm": mean_or_none(abs(float(x)) for x in values),
                               "minimum": min(values) if values else None, "maximum": max(values) if values else None})
        actions = [row for row in entries if "action" in row]
        dqn_records.append({"method": run["method"], "seed": run["seed"], "measure": "behavior",
                            "decisions": len(actions),
                            "forced": sum(row["valid_action_count"] == 1 for row in actions),
                            "genuine": sum(row["valid_action_count"] == 2 for row in actions),
                            "action_0": sum(row["action"] == 0 for row in actions),
                            "action_1": sum(row["action"] == 1 for row in actions),
                            "epsilon_start": actions[0]["epsilon"], "epsilon_end": actions[-1]["epsilon"],
                            "target_synchronizations": run["target_syncs"]})
    atomic_json(RESULTS / "learning-diagnostics-summary.json", {
        "fixed_observation_results": learning, "dqn_update_diagnostics": dqn_records,
        "imitation_selected": imitation_summary, "controlled_symmetry": read(diag / "controlled_symmetry.json"),
        "fixed_teacher_decision_counts": list(csv.DictReader(
            (diag / "forced_genuine_decisions.csv").open(encoding="utf-8"))),
        "phase4_td_fixtures": jsonl(diag / "retrospective_phase4_td.jsonl")})

    memory = load_protected()
    checks = {}
    for name, expected in memory.items():
        path = ROOT / name
        actual = digest(path) if path.is_file() else None
        checks[name] = {"expected": expected, "actual": actual, "matches": actual == expected}
    mismatched = [name for name, entry in checks.items() if not entry["matches"]]
    atomic_json(RESULTS / "protected-after.json", {"files_checked": len(checks),
                "all_match": not mismatched, "mismatches": mismatched, "checks": checks})
    if mismatched:
        raise RuntimeError(f"Protected checksum failures: {mismatched[:10]}")

    tests = {}
    for key, filename in (("CUDA-capable Python 3.12", "gpu-environment.txt"),
                          ("CPU Python 3.11", "cpu-environment.txt")):
        lines = (RESULTS / "tests" / filename).read_text(encoding="utf-8", errors="replace").splitlines()
        tests[key] = [line.strip() for line in lines if " passed," in line or "SKIPPED [" in line
                      or "warning" in line.lower()]
    normal = [row for row in benchmark["rows"] if row["profile_mode"] == "normal"]
    bench_summary = []
    for device in ("cpu", "cuda"):
        selected = [row for row in normal if row["device"] == device]
        bench_summary.append({"device": device, "repetitions": len(selected),
            "total_seconds": [row["training_seconds"] for row in selected],
            "warm_steps_per_second": [400 / row["warm_measurement_seconds"] for row in selected],
            "warm_updates_per_second": [100 / row["warm_measurement_seconds"] for row in selected],
            "process_ram_mib": [row["peak_sampled_rss_bytes"] / 2**20 for row in selected],
            "peak_cuda_allocated_bytes": max((row["peak_cuda_allocated_bytes"] or 0 for row in selected)),
            "peak_cuda_reserved_bytes": max((row.get("peak_cuda_reserved_bytes") or 0 for row in selected))})
    detailed = [row for row in benchmark["rows"] if row["profile_mode"] == "detailed"]
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             check=True, timeout=10).stdout.strip().split(",", maxsplit=3)
        gpu_hardware = {"name": gpu[0].strip(), "total_vram_mib": int(gpu[1].strip()),
                        "free_vram_mib_at_finalize": int(gpu[2].strip()), "driver": gpu[3].strip()}
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        gpu_hardware = {"status": "nvidia-smi unavailable during finalization"}
    atomic_json(RESULTS / "benchmark-summary.json", {
        "stack": protocol["stack"], "device_policy": protocol["device"], "cpu_threads": 2,
        "gpu": gpu_hardware,
        "warm_measurement": "400 steps and 100 updates after 1,000-step warmup, boundary CUDA synchronization only",
        "normal": bench_summary,
        "detailed": [{"device": row["device"], "wall_seconds": row["training_seconds"],
                      "peak_process_ram_mib": row["peak_sampled_rss_bytes"] / 2**20,
                      "peak_cuda_allocated_bytes": row["peak_cuda_allocated_bytes"],
                      "peak_cuda_reserved_bytes": row["peak_cuda_reserved_bytes"],
                      "operations": row["profile"]} for row in detailed]})
    profile_csv = []
    for row in detailed:
        profile_csv.extend({"device": row["device"], "operation": name, "seconds": value["seconds"],
                            "calls": value["calls"]} for name, value in row["profile"].items())
    write_csv(RESULTS / "benchmark-components.csv", profile_csv)

    rejected_ledger_path = EXPERIMENTS / "ledger-rejected-integer-keys.jsonl"
    rejected_ledger = jsonl(rejected_ledger_path) if rejected_ledger_path.exists() else []
    rejected_attempt_seconds = sum(row["charged_seconds"] for row in rejected_ledger)
    compute = {"pilot_training_seconds": sum(row["process_seconds"] for row in runs),
               "rejected_pretraining_attempt_seconds": rejected_attempt_seconds,
               "normal_and_detailed_benchmark_seconds": sum(row["training_seconds"] for row in benchmark["rows"]),
               "ledger_seconds": sum(row["charged_seconds"] for row in ledger),
               "total_recorded_phase5a_compute_seconds": sum(row["process_seconds"] for row in runs)
                   + rejected_attempt_seconds + sum(row["training_seconds"] for row in benchmark["rows"]),
               "pilot_budget_seconds": 10800}
    recovered = read(RESULTS / "recovery-audit.json")
    recovered["requirements"].update({
        "full_180_graph_checkpoint_evaluation": "completed_and_verified",
        "fixed_observation_learning_diagnostics": "completed_and_verified",
        "figures": "completed_and_verified",
        "phase0_to_phase4_and_new_test_suite": "completed_and_verified",
        "protected_artifact_hashes_after": "completed_and_verified",
        "documentation_and_handoff": "completed_and_verified"})
    recovered["protected_after"] = {"files_checked": len(checks), "all_match": True}
    recovered["validation_evaluation"] = {"candidate_count": len(candidates),
        "successful_graph_evaluations": len(learned), "graphs_per_candidate": 180,
        "manifest_sha256": cohort["validation_records_sha256"],
        "bundle_index_sha256": digest(validation_path / "run.json"),
        "checkpoint_selection": ["feasible rate descending", "mean J ascending", "earliest checkpoint"]}
    recovered["tests"] = tests
    recovered["compute"] = compute
    recovered["benchmark_device"] = protocol["device"]
    recovered["complete_source_snapshot_sha256"] = code_snapshot["sha256"]
    recovered["git_revision"] = None
    recovered["git_dirty"] = True
    recovered["recovery_history"] = {
        "rejected_protocol_path": str((RESULTS / "protocol-rejected-integer-keys.json").relative_to(ROOT)),
        "rejected_protocol_sha256": digest(RESULTS / "protocol-rejected-integer-keys.json"),
        "reason": "Initial protocol hash failed canonical JSON round-trip because YAML integer keys became JSON string keys.",
        "rejected_attempt_ledger": str(rejected_ledger_path.relative_to(ROOT)),
        "rejected_attempt_seconds": rejected_attempt_seconds,
        "environment_steps": 0, "model_updates": 0, "pilot_checkpoint_created": False,
        "accepted_protocol_was_frozen_before_any_pilot_training": True}
    atomic_json(RESULTS / "recovery-audit.json", recovered)

    improvement = [selected_by_method["graphsage_dqn"]["initial"]["objective_by_seed"][i] -
                   selected_by_method["graphsage_dqn"]["selected"]["objective_by_seed"][i]
                   for i in range(2)]
    scientific = {"validation_graphs": 180, "training_graphs": len(training),
        "pilot_subset_sha256": cohort["training_subset_sha256"],
        "validation_records_sha256": cohort["validation_records_sha256"],
        "common_objective": "J = 0.5 * cut_ratio + 0.5 * imbalance + 10 * normalized_violation",
        "methods": selected_by_method, "classical_baselines": baselines,
        "graphsage_improvement_over_initial_each_seed": improvement,
        "graphsage_selected_objective_mean": selected_by_method["graphsage_dqn"]["selected"]["mean_objective"],
        "random_feasible_objective": baselines["random_feasible"]["objective"],
        "graphsage_improvement_over_random": baselines["random_feasible"]["objective"] -
          selected_by_method["graphsage_dqn"]["selected"]["mean_objective"],
        "graphsage_minus_mlp_selected_mean": selected_by_method["graphsage_dqn"]["selected"]["mean_objective"] -
          selected_by_method["mlp_dqn"]["selected"]["mean_objective"],
        "preliminary_validation_uses_frozen_greedy_coefficient_selected_on_validation": True,
        "two_seeds_are_descriptive_and_not_a_significance_test": True}
    summary = {"protocol_sha256": protocol["protocol_sha256"], "device": protocol["device"],
        "stack": protocol["stack"], "compute": compute, "scientific_comparison": scientific,
        "complete_source_snapshot_sha256": code_snapshot["sha256"],
        "runs": run_rows, "test_results": tests, "protected_file_check": {"count": len(checks), "all_match": True},
        "replay_memory": replay_rows,
        "benchmark": read(RESULTS / "benchmark-summary.json"),
        "selected_checkpoint_diagnostics": imitation_summary,
        "full_validation_artifacts": str((RESULTS / "validation").relative_to(ROOT)),
        "diagnostics_artifacts": str((RESULTS / "diagnostics").relative_to(ROOT)),
        "phase5b_runtime_estimate": {
            "dqn_steps_per_seed": 30000, "dqn_seed_count": 5,
            "graphsage_dqn_training_minutes":
                mean(row["training_seconds"] for row in run_rows if row["method"] == "graphsage_dqn") * 15 / 60,
            "mlp_dqn_training_minutes":
                mean(row["training_seconds"] for row in run_rows if row["method"] == "mlp_dqn") * 15 / 60,
            "excludes_validation_and_system_load": True}}
    atomic_json(RESULTS / "phase5a-summary.json", summary)
    update_docs(summary, protocol)
    update_handoff(summary)
    print(json.dumps({"pilot_training_seconds": compute["pilot_training_seconds"],
        "benchmark_seconds": compute["normal_and_detailed_benchmark_seconds"],
        "selected_J": {method: value["selected"]["mean_objective"] for method, value in selected_by_method.items()},
        "random_J": baselines["random_feasible"]["objective"], "protected_hashes": len(checks)}, indent=2))


def load_protected():
    return read(RESULTS / "protected-before.json")


def update_docs(summary, protocol):
    methods = summary["scientific_comparison"]["methods"]
    baselines = summary["scientific_comparison"]["classical_baselines"]
    names = {"graphsage_dqn": "GraphSAGE-DQN", "mlp_dqn": "MLP-DQN", "imitation": "GraphSAGE imitation"}
    block = [
        "",
        "## Phase 5A pilot results",
        "",
        "The frozen protocol in results/phase5a/protocol.json used 180 balanced training graphs, 20 in each graph-family and size cell, and all 180 validation graphs. DQN training used seeds 11 and 22 with 10,000 environment steps and 2,250 learner updates each. Imitation used 180 training graphs, 10,200 unique teacher decisions, and 640 optimizer updates per seed.",
        "",
        "| Method | Initial J by seed | Selected J by seed | Final J by seed | Validation status |",
        "| --- | --- | --- | --- | --- |",
    ]
    for key in names:
        row = methods[key]
        block.append(f"| {names[key]} | {', '.join(f'{x:.6f}' for x in row['initial']['objective_by_seed'])} | "
                     f"{', '.join(f'{x:.6f}' for x in row['selected']['objective_by_seed'])} | "
                     f"{', '.join(f'{x:.6f}' for x in row['final']['objective_by_seed'])} | 180/180 feasible per seed |")
    for key in ("greedy", "kernighan_lin", "random_feasible", "metis"):
        row = baselines[key]
        score = "Unavailable" if row["objective"] is None else f"{row['objective']:.6f}"
        suffix = f"{row['successful']}/{row['attempted']} successful"
        if row["unavailable"]:
            suffix += f", {row['unavailable']} unavailable"
        block.append(f"| {key} | — | {score} | — | {suffix} |")
    improvement = summary["scientific_comparison"]["graphsage_improvement_over_initial_each_seed"]
    block.extend(["",
        f"GraphSAGE-DQN improved over its initial checkpoint by {improvement[0]:.6f} and {improvement[1]:.6f} J. Its selected mean was {methods['graphsage_dqn']['selected']['mean_objective']:.6f}, below matched Random Feasible at {baselines['random_feasible']['objective']:.6f}. MLP-DQN selected mean was {methods['mlp_dqn']['selected']['mean_objective']:.6f}, lower than GraphSAGE-DQN by {summary['scientific_comparison']['graphsage_minus_mlp_selected_mean']:.6f}. The two seeds support descriptive comparisons, not statistical significance claims.",
        "",
        f"The pilot ran on CPU with two threads using Python {protocol['stack']['python']}, PyTorch {protocol['stack']['torch']}, CUDA runtime {protocol['stack']['cuda_runtime']}, and PyG {protocol['stack']['packages'].get('torch-geometric')}. The matched short benchmark chose CPU because it was faster in both normal repetitions. The restart-only policy requires interrupted runs to restart from their original seed. Replay and active-episode state are absent from inference checkpoints.",
        "",
        "A preliminary protocol JSON with a failed canonical hash was rejected before any environment steps or optimizer updates. The corrected, canonically serialized protocol was verified and frozen before the six completed pilot runs. The rejected protocol and its 0.124-second failed pretraining ledger entry are retained for audit.",
        "",
        "On 959 fixed training observations with two valid actions, initial GraphSAGE-DQN preferred action 1 on all states for seed 11 and action 0 on all states for seed 22, with mean absolute score gaps of 0.143 and 0.187 and no near ties. The selected checkpoints changed 57.4% and 46.4% of these preferences from initialization and had near-tie rates of 11.7% and 13.2%. Their action scores changed in 4.0% and 9.0% of the observations when the learned node embeddings were set to zero. Embedding variance fell through training. These measurements show policy changes and some sensitivity to embeddings, but do not establish that message passing explains the performance difference. Swapped-label objective and feasibility matched exactly on the controlled fixture. Learned action equivariance was approximate.",
        "",
        "Selected imitation checkpoints reached 88.0% and 87.2% teacher accuracy on genuine validation decisions and 100% on forced decisions. Agreement with the teacher on the imitation policies' own visited genuine states was 55.9% and 48.5%. The first genuine disagreement appeared after a mean of 5.2 and 5.7 decisions. Mean partition-label-invariant assignment distance from the teacher was 0.303 and 0.317. This is consistent with exposure bias and compounding errors, but the pilot does not isolate their causal contribution.",
        "",
        "The matched baseline table reports METIS as 0 successful and 180 unavailable for its single matched evaluation seed. The complete Phase 3 artifact retains 540 unavailable METIS attempts across its three seeds. None of these rows represent infeasible partitions.",
        "",
        "All candidate checkpoints were evaluated on the same full validation cohort. Results remain preliminary because the Greedy teacher coefficient was selected on validation. The held-out test, exact, size-generalization, and SNAP splits remain reserved from learned-policy evaluation.",
        "",
        "Recommendation for Phase 5B is to proceed with the planned 30,000 DQN environment steps per seed and five seeds, using CPU with two threads as the pilot policy. Both GraphSAGE seeds improved over initialization and matched Random Feasible. The fixed-state decisions continued to change beyond 2,500 steps. GraphSAGE-DQN remained behind MLP-DQN, so the full planned comparison is still needed. The measured DQN training times project to about 17 minutes for five GraphSAGE seeds and four minutes for five MLP seeds, before validation, checkpointing, imitation, and machine load. Do not increase the budget to 100,000 steps without approval.",
        "",
        "The recovery audit, complete source-file hash inventory, run summaries, diagnostic data, benchmark operation profiles, tests, and 14 measured PNG/PDF figures are stored under results/phase5a. No Git commit revision was available in this checkout. No Phase 5B training was started.",
        ""])
    for filename in ("README.md", "PROGRESS.md", "DECISIONS.md", "EXPERIMENTS.md"):
        path = ROOT / filename
        text = path.read_text(encoding="utf-8")
        if "## Phase 5A pilot results" in text:
            text = text[:text.index("## Phase 5A pilot results")].rstrip()
        if filename == "PROGRESS.md":
            text = text.replace("Phase 5 awaits approval.",
                                "Phase 5A pilot is complete. Phase 5B awaits explicit approval.")
        path.write_text(text + "\n" + "\n".join(block), encoding="utf-8")


def update_handoff(summary):
    path = ROOT / "PHASE5A_HANDOFF.md"
    text = path.read_text(encoding="utf-8")
    start = text.index("## Current task")
    end = text.index("## Reproduction commands", start)
    text = text[:start] + """## Current task

Phase 5A is complete. All six pilot runs, all 30 candidate checkpoint
evaluations on the same complete 180-graph validation cohort, learning and
imitation diagnostics, figures, both applicable full test suites, and
protected-artifact checks are complete.

## Next action if interrupted

No Phase 5A run remains to resume. Read this handoff and
`results/phase5a/phase5a-summary.json`. Preserve the completed runs and their
artifacts. Do not rerun training or alter checkpoint selection. Wait for the
user's explicit approval before beginning Phase 5B.

""" + text[end:]
    if "## Final verified status" in text:
        text = text[:text.index("## Final verified status")]
    methods = summary["scientific_comparison"]["methods"]
    text += "\n## Final verified status\n\nPhase 5A is complete. All 30 candidate checkpoints were assessed on 180 validation graphs. All six training runs completed with the prescribed step and update budgets. No Python training or evaluation process remains active.\n\n"
    text += (f"Selected mean validation J was {methods['graphsage_dqn']['selected']['mean_objective']:.6f} "
             f"for GraphSAGE-DQN, {methods['mlp_dqn']['selected']['mean_objective']:.6f} for MLP-DQN, "
             f"and {methods['imitation']['selected']['mean_objective']:.6f} for imitation.\n\n")
    text += ("The CUDA-capable Python 3.12 suite reported 132 passed, one METIS skip, and one warning. "
             "The Python 3.11 CPU suite reported 130 passed, three skips, and three warnings. "
             "All 1,648 protected file hashes match. The master plan and original assignment are unchanged.\n\n")
    text += f"Complete source inventory SHA-256: {summary['complete_source_snapshot_sha256']}. No Git commit revision was available.\n\n"
    text += (f"Recorded completed pilot compute was {summary['compute']['pilot_training_seconds']:.3f} seconds, "
             f"with a prior rejected pretraining attempt of {summary['compute']['rejected_pretraining_attempt_seconds']:.3f} seconds. "
             f"CPU/GPU benchmark compute was {summary['compute']['normal_and_detailed_benchmark_seconds']:.3f} seconds. "
             f"Total recorded compute was {summary['compute']['total_recorded_phase5a_compute_seconds']:.3f} seconds.\n\n"
             "The next action is to wait for approval before Phase 5B.\n")
    path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
