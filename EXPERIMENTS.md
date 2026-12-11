# Experiments

[Phase 5B](results/phase5b/phase5b-summary.json) trained core policies and selected checkpoints on 180 validation graphs. [Phase 5C](results/phase5c/phase5c-summary.json) trained the independent Double DQN and label-swap variants. [Phase 5D](results/phase5d/phase5d-summary.json) examined action masking, removal of the balance penalty, and reward sensitivity. [Phase 5E](results/phase5e/protocol.json) fixed the candidate identities, evaluation seeds, graph sets, and common objective before held-out inference. It did not select checkpoints on held-out graphs.

## Frozen Phase 5E outputs

| Question | Evidence |
|---|---|
| Which runs and checkpoints were eligible? | [Registry](results/phase5e/frozen-checkpoint-registry.json), [canonical evaluation matrix](results/phase5e/evaluation-matrix.csv) |
| How did the policies perform on the 225 test graphs? | [Graph rows](results/phase5e/test-results.csv), [aggregate results](results/phase5e/aggregate-results.csv), [per-seed results](results/phase5e/per-seed-results.csv), [metric definitions and comparisons](results/phase5e/performance-metrics-summary.csv) |
| What is the gap to the exact optimum? | [Exact rows](results/phase5e/exact-results.csv), [optimality summary](results/phase5e/optimality-summary.csv), [gap distributions](results/phase5e/figures/exact-gap-distributions.png) |
| How do larger graphs and an external network compare? | [Larger graphs](results/phase5e/size-generalization-results.csv), [SNAP outcomes](results/phase5e/snap-results.csv) |
| What changes with the objective weights, action mask, and node order? | [Ablations](results/phase5e/ablation-results.csv), [sensitivity](results/phase5e/reward-sensitivity-results.csv), [order robustness](results/phase5e/order-robustness-results.csv) |
| How long does assignment take? | [Runtime summary](results/phase5e/runtime-summary.csv), [runtime figure](results/phase5e/figures/runtime-comparison.png) |
| Which outcomes are independently verified? | [Graph-level verification](results/phase5e/final-independent-verification.json), [scientific findings](results/phase5e/scientific_findings.md) |

## Validation and diagnostics

- [Validation learning curves](results/phase5b/figures/validation_learning_curves.png) and [training curves](results/phase5b/training-curves.csv) describe optimization on the original runs.
- [Phase 5B representation and calibration diagnostics](results/phase5b/diagnostics/diagnostic-summary.json) summarize recorded model behavior. [Imitation accuracy](results/phase5e/phase5b-imitation-accuracy.csv) comes from teacher-forced validation decisions.
- [Measured figures and source tables](results/phase5e/figures/) cover cut, imbalance, graph family and size, feasibility, exact optimality, node order and sensitivity.

There are 232 canonical groups and 29,063 attempts. The 16,425 reporting rows in the test table expand references such as the no-GraphSAGE alias for MLP-DQN. The canonical test matrix counts 11,925 attempts. METIS unavailable attempts are recorded separately from completed infeasible assignments. The [post-evaluation reporting correction](results/phase5e/reporting-correction.json) concerned duplicate SNAP reporting rows. It did not change inference outcomes.

Absolute prefixes in stored artifact paths were made relative for distribution. [Portable provenance](docs/portable-provenance.json) records original and distributed digests for affected files. Scientific values, assignments, selection identities, the frozen protocol and all 45 checkpoints were verified against the original project.
