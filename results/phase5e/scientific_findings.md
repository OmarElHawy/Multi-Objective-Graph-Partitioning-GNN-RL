# Phase 5E Scientific Findings

Protocol SHA-256: `8d120a5030b148fb07fafc26d9de08080fe1d1ac98721c3b6b955859497b2e0b`.
Evaluation was frozen and held-out outcomes were not used for checkpoint/model selection.

## Primary held-out findings

See `performance-metrics-summary.csv` for expected-denominator feasibility, common objective, raw metrics, matched Random Feasible improvements, paired Greedy/Kernighan–Lin differences, and runtimes.
The mean and sample SD for learned methods are across five seed-level means; graph instances are not counted as training runs.
No statistical significance claim is made.

## Required scope and limitations

METIS preflight: `{'available': False, 'error': "ModuleNotFoundError: No module named 'pymetis'", 'version': None}`. Unavailable backend attempts are retained as unavailable outcomes, not infeasible partitions.
SNAP is one external topology case study. Optional variable-load robustness was deferred.
Exact-gap summaries distinguish all-expected and conditional denominators; zero exact optima have absolute gaps only.
Validation-selected and held-out test cohorts are shown separately.

## Figures

- `results/phase5e/figures/main-objective.png`
- `results/phase5e/figures/feasibility.png`
- `results/phase5e/figures/cut-ratio.png`
- `results/phase5e/figures/imbalance.png`
- `results/phase5e/figures/family-performance.png`
- `results/phase5e/figures/size-performance.png`
- `results/phase5e/figures/exact-gap-distributions.png`
- `results/phase5e/figures/exact-optimal-solution-rate.png`
- `results/phase5e/figures/size-generalization.png`
- `results/phase5e/figures/runtime-comparison.png`
- `results/phase5e/figures/ablation-comparison.png`
- `results/phase5e/figures/reward-sensitivity-tradeoff.png`
- `results/phase5e/figures/node-order-robustness.png`
- `results/phase5e/figures/snap-case-study.png`
- `results/phase5e/figures/validation-vs-heldout.png`
- `results/phase5e/figures/representative-partition.png`
