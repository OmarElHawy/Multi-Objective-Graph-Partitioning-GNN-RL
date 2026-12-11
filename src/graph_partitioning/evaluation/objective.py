"""Scalarization and exact-reference gap reporting for partition metrics."""

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Literal


def _finite_nonnegative(value: object) -> bool:
    if not isinstance(value, Real) or isinstance(value, bool):
        return False
    try:
        return isfinite(value) and value >= 0
    except OverflowError:
        return False


@dataclass(frozen=True, slots=True)
class ObjectiveWeights:
    """Use explicit, nonnegative weights, including unnormalized ablations."""

    lambda_cut: float = 0.5
    lambda_balance: float = 0.5
    lambda_violation: float = 10.0

    def __post_init__(self) -> None:
        for name in ("lambda_cut", "lambda_balance", "lambda_violation"):
            value = getattr(self, name)
            if not _finite_nonnegative(value):
                raise ValueError(f"{name} must be a finite nonnegative number")
            object.__setattr__(self, name, float(value))

    def cut_penalty(self, cut_ratio: float) -> float:
        return self.lambda_cut * cut_ratio

    def terminal_penalty(self, imbalance: float, violation: float) -> float:
        penalty = self.lambda_balance * imbalance + self.lambda_violation * violation
        if not isfinite(penalty):
            raise ValueError("Weighted terminal penalty exceeds the floating-point range")
        return penalty

    def score(self, cut_ratio: float, imbalance: float, violation: float) -> float:
        value = self.cut_penalty(cut_ratio) + self.terminal_penalty(imbalance, violation)
        if not isfinite(value):
            raise ValueError("Weighted objective exceeds the floating-point range")
        return value


DEFAULT_WEIGHTS = ObjectiveWeights()


@dataclass(frozen=True, slots=True)
class OptimalityGap:
    status: Literal["relative", "absolute", "unavailable"]
    value: float | None
    units: Literal["percent", "objective"] | None


def optimality_gap(
    objective: float | None,
    exact_objective: float | None,
    *,
    feasible: bool = True,
    exact_feasible: bool = True,
) -> OptimalityGap:
    """Report the gap for comparable feasible objectives with the same weights."""
    if (not feasible or not exact_feasible
            or not _finite_nonnegative(objective)
            or not _finite_nonnegative(exact_objective)):
        return OptimalityGap("unavailable", None, None)
    gap = float(objective) - float(exact_objective)
    if exact_objective == 0:
        return OptimalityGap("absolute", gap, "objective")
    percent = gap / float(exact_objective) * 100
    if not isfinite(percent):
        raise ValueError("Relative optimality gap exceeds the floating-point range")
    return OptimalityGap("relative", percent, "percent")
