from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.components.graph_view import visualization_frame
from dashboard.services.data import (
    DashboardDataError,
    load_cohort_results,
    load_evaluation_matrix,
    load_graph,
    load_phase5e_summary,
    load_table,
    read_json,
    read_table,
    unique_attempt_counts,
)
from dashboard.services.paths import project_root, resolve_relative
from dashboard.services.scientific import compare_saved_metrics, parse_json_cell, score_assignment
from graph_partitioning.data.serialization import topology_hash
from graph_partitioning.evaluation.objective import optimality_gap


ROOT = Path(__file__).resolve().parents[1]


def test_project_root_and_historical_windows_paths_are_portable(tmp_path):
    portable = tmp_path / "portable project with spaces"
    (portable / "results" / "phase5e").mkdir(parents=True)
    (portable / "results" / "phase5e" / "phase5e-summary.json").write_text("{}", encoding="utf-8")
    (portable / "dashboard" / "services").mkdir(parents=True)
    app_path = portable / "dashboard" / "app.py"
    app_path.write_text("", encoding="utf-8")
    assert project_root(app_path) == portable
    historical = r"C:\Users\Other\Project 3\experiments\phase5b\runs\model\checkpoints\000.pt"
    expected = portable / "experiments" / "phase5b" / "runs" / "model" / "checkpoints" / "000.pt"
    expected.parent.mkdir(parents=True)
    expected.write_bytes(b"checkpoint")
    assert resolve_relative(portable, historical) == expected.resolve()


def test_result_loaders_report_missing_and_malformed_files(tmp_path):
    with pytest.raises(DashboardDataError, match="unavailable"):
        read_json(tmp_path / "missing.json")
    malformed = tmp_path / "bad.json"
    malformed.write_text("{broken", encoding="utf-8")
    with pytest.raises(DashboardDataError, match="valid JSON"):
        read_json(malformed)
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("wrong\n1\n", encoding="utf-8")
    with pytest.raises(DashboardDataError, match="missing required columns"):
        read_table(bad_csv, ("graph_id",))


def test_phase5e_aliases_do_not_inflate_unique_evaluation_counts():
    matrix = load_evaluation_matrix(ROOT)
    counts = unique_attempt_counts(matrix)
    test_rows = load_cohort_results(ROOT, "test")
    test_matrix = matrix.loc[matrix.cohort == "test"]
    assert counts == {"evaluation_groups": 232, "unique_attempts": 29063}
    assert int(pd.to_numeric(test_matrix.attempted).sum()) == 11925
    assert len(test_rows) == 16425
    assert test_rows.evaluation_id.nunique() == 53
    assert bool(test_rows.is_alias.astype(str).str.lower().eq("true").any())
    summary = load_phase5e_summary(ROOT)
    assert summary["evaluation_counts"]["test"]["candidate_and_baseline_attempted_outcomes"] == 11925


def test_saved_assignment_metrics_match_canonical_project_metrics():
    results = load_cohort_results(ROOT, "test")
    row = results.loc[(results.graph_id == "test-ba-n100-000")
                      & (results.method_key == "graphsage_dqn")
                      & (pd.to_numeric(results.training_seed, errors="coerce") == 11)].iloc[0]
    graph = load_graph(ROOT, "test-ba-n100-000")
    assignment = parse_json_cell(row.assignment)
    metrics = score_assignment(graph, assignment)
    assert topology_hash(graph) == row.topology_sha256
    checks = compare_saved_metrics(row, metrics)
    assert all(record["matches"] for record in checks.values())
    assert metrics.feasible
    assert metrics.capacity == int(row.capacity)


def test_graph_visualization_inputs_are_deterministic_and_bounded():
    graph = load_graph(ROOT, "test-ba-n100-000")
    assignment = [0] * 50 + [1] * 50
    nodes1, edges1, meta1 = visualization_frame(graph, assignment, seed=17, max_nodes=100)
    nodes2, edges2, meta2 = visualization_frame(graph, assignment, seed=17, max_nodes=100)
    pd.testing.assert_frame_equal(nodes1, nodes2)
    pd.testing.assert_frame_equal(edges1, edges2)
    assert meta1 == meta2
    assert not meta1["sampled"]
    nodes_small, edges_small, bounded = visualization_frame(graph, assignment, seed=17, max_nodes=25)
    assert bounded["sampled"] and bounded["visible_nodes"] == 25
    assert len(nodes_small) == 25
    assert len(edges_small) == 2 * bounded["visible_edges"]
    with pytest.raises(ValueError, match="Assignment length"):
        visualization_frame(graph, [0, 1])


def test_exact_gap_zero_optimum_and_infeasible_cases_are_explicit():
    zero = optimality_gap(0.2, 0.0, feasible=True)
    assert (zero.status, zero.units, zero.value) == ("absolute", "objective", 0.2)
    relative = optimality_gap(0.2, 0.1, feasible=True)
    assert relative.status == "relative" and relative.units == "percent"
    unavailable = optimality_gap(0.2, 0.1, feasible=False)
    assert unavailable.status == "unavailable" and unavailable.value is None
    table = load_table(ROOT, "optimality-summary.csv")
    sage = table.loc[table.method_key == "graphsage_dqn"]
    matches = pd.to_numeric(sage.optimal_feasible_matches).sum()
    expected = pd.to_numeric(sage.expected_method_evaluations).sum()
    assert int(matches) == 70 and int(expected) == 450
    assert matches / expected == pytest.approx(0.15555555555555556)


def test_metis_unavailable_and_missing_timings_are_not_zero_performance():
    test = load_cohort_results(ROOT, "test")
    metis = test.loc[test.method_key == "metis"]
    assert len(metis) == 225
    assert set(metis.status) == {"backend_unavailable"}
    assert metis.common_objective.isna().all()
    from dashboard.services.scientific import completed_outcomes
    assert completed_outcomes(metis).empty
    assert metis.model_load_seconds.isna().all()
    assert metis.checkpoint_hash_seconds.isna().all()


def test_dashboard_startup_and_all_navigation_pages_render():
    app = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=60).run()
    assert not app.exception
    page_names = [
        "Overview", "Interactive Graph Explorer", "Method Comparison", "Training Analysis",
        "Exact Optimality", "Generalization and Robustness", "Ablations and Sensitivity",
        "Reproducibility and Provenance", "Methodology",
    ]
    for page in page_names[1:]:
        app.radio[0].set_value(page).run(timeout=60)
        assert not app.exception, f"Page {page} raised: {[str(e.value) for e in app.exception]}"
    assert any("Methodology" in str(item.value) for item in app.title)
