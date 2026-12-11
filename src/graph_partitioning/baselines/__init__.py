"""Heuristic, classical, and exact partitioning methods."""

from .classical import kernighan_lin
from .exact_solver import exact_solver
from .greedy import greedy
from .metis import metis
from .random_policy import random_feasible

CLASSICAL_METHODS = {
    "random_feasible": random_feasible,
    "greedy": greedy,
    "kernighan_lin": kernighan_lin,
    "metis": metis,
}
METHODS = {**CLASSICAL_METHODS, "exact": exact_solver}
