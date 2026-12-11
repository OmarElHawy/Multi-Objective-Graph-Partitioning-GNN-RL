"""Verify scalarization, explicit ablation weights, and gap units."""

import pytest

from graph_partitioning.evaluation.objective import ObjectiveWeights, optimality_gap


def test_weighted_objective_and_cut_coefficient_are_explicit() -> None:
    weights = ObjectiveWeights()
    assert weights.score(0.6, 0.2, 0.1) == pytest.approx(1.4)
    assert weights.cut_penalty(0.6) == pytest.approx(0.3)
    assert weights.terminal_penalty(0.2, 0.1) == pytest.approx(1.1)
    ablated = ObjectiveWeights(lambda_balance=0)
    assert ablated.lambda_cut == 0.5
    assert ablated.score(0.6, 0.2, 0.1) == pytest.approx(1.3)


@pytest.mark.parametrize("weight", [-1, float("inf"), float("nan"), False])
def test_invalid_objective_weights_raise(weight) -> None:
    with pytest.raises(ValueError, match="lambda_balance"):
        ObjectiveWeights(lambda_balance=weight)


def test_positive_and_zero_exact_objective_use_different_gap_units() -> None:
    relative = optimality_gap(0.3, 0.2)
    assert (relative.status, relative.units) == ("relative", "percent")
    assert relative.value == pytest.approx(50)
    absolute = optimality_gap(0.3, 0)
    assert (absolute.status, absolute.units) == ("absolute", "objective")
    assert absolute.value == pytest.approx(0.3)


@pytest.mark.parametrize("reference", [None, float("nan"), float("inf"), -0.2])
def test_missing_or_invalid_reference_yields_unavailable_status(reference) -> None:
    result = optimality_gap(0.3, reference)
    assert result.status == "unavailable" and result.value is None and result.units is None


def test_infeasible_candidate_or_reference_cannot_report_a_gap() -> None:
    assert optimality_gap(0.3, 0.2, feasible=False).status == "unavailable"
    assert optimality_gap(0.3, 0.2, exact_feasible=False).status == "unavailable"
