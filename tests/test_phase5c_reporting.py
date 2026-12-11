"""Regression coverage for Phase 5B recovery reporting without running its CLI."""

import ast
import csv
import json
import math
import statistics
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
WRAPPER = ROOT / "results/phase5b/analysis_recovery.py"
sys.path.insert(0, str(ROOT / "scripts"))
import phase5c_diagnostics
from phase5c_analyze import make_aggregate_rows, paired_comparisons


def _load_paired_function(results_dir: Path):
    """Extract the pure paired aggregator; importing the wrapper runs its CLI."""
    tree = ast.parse(WRAPPER.read_text(encoding="utf-8"))
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == "paired_seed_differences")
    namespace = {"csv": csv, "json": json, "math": math, "Path": Path,
                 "mean": statistics.mean, "stdev": statistics.stdev, "RESULTS": results_dir}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(WRAPPER), "exec"), namespace)
    return namespace["paired_seed_differences"]


def _write_fixture(directory: Path, *, registry_schema: str = "both", missing_graph: bool = False):
    directory.mkdir(parents=True)
    seeds = [11, 22, 33, 44, 55]
    selected = []
    for method_index, method in enumerate(("graphsage_dqn", "mlp_dqn")):
        for seed_index, seed in enumerate(seeds):
            point = 5000 + seed_index * 5000 + method_index * 1000
            row = {"method": method, "seed": seed, "checkpoint_sha256": f"{method}-{seed}"}
            if registry_schema in {"both", "point_only"}:
                row["point"] = point
            if registry_schema in {"both", "selected_point_only"}:
                row["selected_point"] = point
            selected.append(row)

    registry = {"selected": selected}
    (directory / "checkpoint-registry.json").write_text(json.dumps(registry), encoding="utf-8")
    fields = ["method", "train_seed", "point", "status", "graph_id", "objective"]
    with (directory / "validation-results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for seed_index, seed in enumerate(seeds):
            for graph_index in range(180 - int(missing_graph)):
                graph_id = f"validation-{graph_index:03d}"
                difference = (seed_index - 2) * 0.01 + (graph_index % 2) * 0.02
                for method_index, method in enumerate(("graphsage_dqn", "mlp_dqn")):
                    point = 5000 + seed_index * 5000 + method_index * 1000
                    objective = 0.2 + graph_index / 10000 + (difference if method_index == 0 else 0.0)
                    writer.writerow({"method": method, "train_seed": seed, "point": point,
                                     "status": "ok", "graph_id": graph_id, "objective": objective})
                    # A nonselected point must not enter the paired comparison.
                    writer.writerow({"method": method, "train_seed": seed, "point": 0,
                                     "status": "ok", "graph_id": graph_id, "objective": 9.0})

    per_seed = [{"method": method, "seed": seed, "checkpoint_role": "selected"}
                for method in ("graphsage_dqn", "mlp_dqn") for seed in seeds]
    return per_seed


@pytest.mark.parametrize("schema", ["both", "selected_point_only"])
def test_recovery_wrapper_schema_and_paired_seed_aggregation(tmp_path, schema):
    per_seed_rows = _write_fixture(tmp_path / schema, registry_schema=schema)
    result = _load_paired_function(tmp_path / schema)(per_seed_rows)

    assert len(result) == 6
    assert [row["seed"] for row in result[:5]] == [11, 22, 33, 44, 55]
    assert all(row["paired_graphs"] == 180 for row in result)
    expected_seed_differences = [-0.01, 0.0, 0.01, 0.02, 0.03]
    assert [row["mean_objective_difference"] for row in result[:5]] == pytest.approx(
        expected_seed_differences)
    assert result[-1]["mean_objective_difference"] == pytest.approx(0.01)
    assert result[-1]["sample_sd_across_training_seed_differences"] == pytest.approx(
        statistics.stdev(expected_seed_differences))
    assert result[-1]["variation_unit"] == "training_seed"
    assert "not a claim of significance" in result[-1]["qualification"]


def test_recovery_wrapper_rejects_incomplete_paired_validation_cohort(tmp_path):
    per_seed_rows = _write_fixture(tmp_path / "incomplete", missing_graph=True)
    with pytest.raises(RuntimeError, match="Incomplete paired validation cohort"):
        _load_paired_function(tmp_path / "incomplete")(per_seed_rows)


def test_phase5c_paired_aggregation_uses_selected_points_and_seed_as_unit():
    seeds = [11, 22, 33, 44, 55]
    variants = ["graphsage_double_dqn", "graphsage_label_swap"]
    selected = [{"variant": variant, "seed": seed, "selected_point": 5000}
                for variant in variants for seed in seeds]
    registry = {"selected": selected}
    p5b_selected = [{"method": method, "seed": seed, "point": 10000}
                    for method in ("graphsage_dqn", "mlp_dqn", "imitation") for seed in seeds]
    p5c_rows, p5b_rows = [], []
    for seed_index, seed in enumerate(seeds):
        for graph_index in range(180):
            graph_id = f"validation-{graph_index:03d}"
            base = 0.2 + graph_index / 10000 + seed_index / 1000
            p5b_rows.extend([
                {"method": "graphsage_dqn", "train_seed": seed, "point": 10000,
                 "graph_id": graph_id, "status": "ok", "objective": base},
                {"method": "mlp_dqn", "train_seed": seed, "point": 10000,
                 "graph_id": graph_id, "status": "ok", "objective": base - 0.02},
                    {"method": "imitation", "train_seed": seed, "point": 10000,
                     "graph_id": graph_id, "status": "ok", "objective": base - 0.03},
            ])
            p5c_rows.extend([
                {"variant": variants[0], "seed": seed, "point": 5000,
                 "graph_id": graph_id, "status": "ok", "objective": base + 0.01},
                {"variant": variants[1], "seed": seed, "point": 5000,
                 "graph_id": graph_id, "status": "ok", "objective": base - 0.005},
                {"variant": variants[0], "seed": seed, "point": 30000,
                 "graph_id": graph_id, "status": "ok", "objective": 100.0},
            ])

    result = paired_comparisons(p5c_rows, p5b_rows, registry, p5b_selected, seeds)
    assert len(result) == 42
    double_vs_core = [row for row in result if row["comparison"] ==
                      "graphsage_double_dqn minus phase5b_graphsage_dqn"]
    assert len(double_vs_core) == 6
    assert [row["mean_objective_difference"] for row in double_vs_core[:5]] == pytest.approx([0.01] * 5)
    assert double_vs_core[-1]["mean_objective_difference"] == pytest.approx(0.01)
    assert double_vs_core[-1]["variation_unit"] == "training_seed"
    imitation_comparison = [row for row in result if row["comparison"] ==
                            "graphsage_label_swap minus phase5b_imitation"]
    assert len(imitation_comparison) == 6
    assert [row["mean_objective_difference"] for row in imitation_comparison[:5]] == pytest.approx([0.025] * 5)


def test_phase5c_driver_uses_frozen_protocol_for_progress_updates():
    driver = ROOT / "scripts/phase5c_run_matrix.py"
    tree = ast.parse(driver.read_text(encoding="utf-8"))
    execute = next(node for node in tree.body
                   if isinstance(node, ast.FunctionDef) and node.name == "execute")
    handoff_calls = [node for node in ast.walk(execute)
                     if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                     and node.func.id == "write_handoff"]
    assert handoff_calls
    assert all(call.args and isinstance(call.args[0], ast.Name)
               and call.args[0].id == "protocol" for call in handoff_calls)


def test_phase5c_td_error_diagnostics_resolve_candidate_by_variant_and_seed(tmp_path, monkeypatch):
    run_dir = tmp_path / "run-a"
    run_dir.mkdir()
    (run_dir / "steps.jsonl").write_text(json.dumps({
        "environment_steps": 5000,
        "loss": 0.25,
        "td_terminal": [-0.2, -0.4],
        "td_nonterminal": [0.1, -0.3],
    }) + "\n", encoding="utf-8")
    monkeypatch.setattr(phase5c_diagnostics, "ROOT", tmp_path)
    protocol = {"variants": ["graphsage_double_dqn"], "training_seeds": [11],
                "model": {"checkpoint_steps": [0, 5000]}}
    registry = {"candidates": [{"variant": "graphsage_double_dqn", "seed": 11,
                                "point": 30000, "run_directory": "run-a"}]}

    result = phase5c_diagnostics.td_error_rows(protocol, registry)

    assert len(result) == 2
    assert result[0]["transition_terminal"] is True
    assert result[0]["count"] == 2
    assert result[0]["mean"] == pytest.approx(-0.3)
    assert result[1]["transition_terminal"] is False
    assert result[1]["count"] == 2
    assert result[1]["mean"] == pytest.approx(-0.1)


def test_phase5c_aggregate_groups_selected_variants_and_phase5b_train_seed():
    variants = ["graphsage_double_dqn", "graphsage_label_swap"]
    p5b_methods = ["graphsage_dqn", "mlp_dqn", "imitation"]
    seed = 11
    selected = {(variant, seed): {"selected_point": 5000} for variant in variants}
    p5b_selected = [{"method": method, "seed": seed, "point": 5000}
                    for method in p5b_methods]
    common = {"status": "ok", "objective": 0.2, "cut_ratio": 0.3, "imbalance": 0.1,
              "feasible": True, "normalized_violation": 0.0, "empty_partitions": 0,
              "total_overload": 0, "fallback_count": 0, "inference_seconds": 0.01}
    families = [(family, nodes) for family in ("er", "ba", "sbm") for nodes in (20, 50, 100)]
    p5c_rows = [{**common, "variant": variant, "seed": seed, "point": 5000,
                 "family": family, "nodes": nodes}
                for variant in variants for family, nodes in families]
    p5b_rows = [{**common, "method": method, "train_seed": seed, "point": 5000,
                 "family": family, "n": nodes}
                for method in p5b_methods for family, nodes in families]
    baseline_rows = [{**common, "method": "kernighan_lin", "family": family, "n": nodes,
                      "fallback_count": None}
                     for family, nodes in families]

    result = make_aggregate_rows(p5c_rows, p5b_rows, baseline_rows, selected, p5b_selected)

    overall = [row for row in result if row["scope"] == "overall" and row["training_seeds"] == 1]
    assert {row["method"] for row in overall} == set(variants + p5b_methods)
    assert all(row["graphs_per_seed"] == 9 for row in overall)
    kl = next(row for row in result if row["method"] == "kernighan_lin" and row["scope"] == "overall")
    assert kl["fallback_count_mean_across_seeds"] is None
