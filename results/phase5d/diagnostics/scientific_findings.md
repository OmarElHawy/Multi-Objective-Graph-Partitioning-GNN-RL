# Phase 5D scientific findings

## Scope and protocol

Phase 5D completed four GraphSAGE-DQN variants with seeds 11, 22, 33, 44, and 55. Each run used exactly 30,000 environment steps and 7,250 learner updates. The frozen protocol SHA-256 is `4a4e3ff8cc248500a9426e6a33e30e2528d75c805b736c782c9049991beb3ecf`.

All 140 candidate checkpoints were evaluated on the same 180 validation graphs. Expected and attempted evaluations were both 25,200; 20,317 were feasible completed assignments and 4,883 were infeasible completed assignments. There were no missing, timeout, execution-error, or unavailable evaluation outcomes. Completed infeasible outcomes remain in aggregates. No reserved test, exact, larger-size, or SNAP dataset was used for learned-policy evaluation.

Common evaluation J was recomputed from raw metrics with weights (0.5, 0.5, 10). Each variant-specific objective was separately recomputed using its checkpoint's frozen training weights. The no-overload variant was evaluated with `mask_overload=false`; the nonempty-partition rule remained active, and no infeasible assignment was repaired. The other variants retained capacity masking.

## Preflight correctness audit

The focused audit found no material defect invalidating the implementation or earlier results. The six node features and shared eight-dimensional decision features, current-node extraction, PyG batch offsets, replay snapshot reconstruction, online/target recomputation, DQN action masks, evaluation mode, reward-return identity, and checkpoint identity were checked. Maximum absolute reward-return identity error over completed training episodes was `8.88e-16`. The variant-aware end-to-end regression uses a policy that repeatedly prefers one partition: the full mask prevents overload on a feasible unit-load graph, while the no-overload mask permits overload; nonempty enforcement remains active and standalone metrics preserve the infeasible completed assignment.

For every seed, the three capacity-masked reward variants had exactly the same initial assignments on all 180 validation graphs after canonicalizing a global swap of partition labels. This supports shared initialization and label symmetry as the explanation for their identical initial scores, rather than evaluator/checkpoint confusion. The no-overload variant changes action constraints, so its initial outcomes are not directly comparable.

Phase 5B/5C protocol hashes, archived source snapshots, and attestations were preserved. Historical strict source checks were not weakened. Phase 5D post-run analysis/reporting source changes are separately attested against the frozen training/evaluation inventory.

## Selected validation comparison

Entries are mean seed-level validation means +/- sample SD across five training seeds. Feasibility denominator is 180 graphs per seed. These are validation-selected descriptive results, not held-out estimates.

| Method | Common J, mean +/- SD | Feasibility | Cut ratio | Imbalance | Training objective mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Phase 5B GraphSAGE-DQN reference | 0.210797 +/- 0.033147 | 100% | 0.398260 | 0.023333 | n/a |
| Phase 5D no balance reward | 0.207869 +/- 0.031595 | 100% | 0.390983 | 0.024756 | 0.390983 |
| Phase 5D no overload mask | 0.395945 +/- 0.215413 | 64.89% | 0.426801 | 0.049533 | 0.395945 |
| Phase 5D sensitivity (0.2, 0.8, 10) | 0.218410 +/- 0.024933 | 100% | 0.411508 | 0.025311 | 0.102551 |
| Phase 5D sensitivity (0.8, 0.2, 10) | 0.207610 +/- 0.033103 | 100% | 0.390575 | 0.024644 | 0.317389 |
| Phase 5B MLP-DQN | 0.201956 +/- 0.033472 | 100% | see Phase 5B records | see Phase 5B records | n/a |
| Phase 5B GraphSAGE imitation | 0.163352 +/- 0.002442 | 100% | see Phase 5B records | see Phase 5B records | n/a |
| Greedy (`alpha=0.05`) | 0.163761 | 100% | 0.312188 | 0.015333 | n/a |
| Kernighan-Lin | 0.112570 | 100% | 0.225141 | 0.000000 | n/a |
| Random Feasible | 0.268303 | 100% | 0.509940 | 0.026667 | n/a |
| METIS | unavailable | 0/180 successful; 180 unavailable | n/a | n/a | n/a |

The three full-mask Phase 5D reward variants beat Random Feasible on mean common J but remain behind Greedy, Kernighan-Lin, MLP-DQN, and imitation. Paired mean common-J differences from the Phase 5B GraphSAGE-DQN reference were -0.002927 (no-balance), +0.007613 (sensitivity 0.2/0.8), and -0.003187 (sensitivity 0.8/0.2), with mixed seed-level differences. Five seeds do not establish significance. METIS's 180 unavailable attempts are not infeasible assignments.

Primary selection required complete coverage, then highest feasibility, lowest common J, and earliest checkpoint. Sensitivity variants were also selected under the prespecified variant-objective rule. Both rules' raw cut and imbalance are preserved in `sensitivity-secondary-aggregates.csv`. Nondominated results are descriptive feasible seed-level points, not an exact per-instance Pareto frontier.

## No-overload-mask learning trajectory

Every checkpoint below represents five complete seed cohorts, each evaluated on 180 graphs. Values are means across seed-level cohort metrics; non-monotonic results are retained.

| Steps | Feasibility | Common J | Normalized violation | Mean total overload | Imbalance | Cut ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.0278 | 4.0648 | 0.3587 | 20.5822 | 0.7438 | 0.2125 |
| 5,000 | 0.0056 | 3.3652 | 0.2965 | 16.8767 | 0.6197 | 0.1798 |
| 10,000 | 0.1200 | 1.6120 | 0.1296 | 7.3144 | 0.2847 | 0.3473 |
| 15,000 | 0.1667 | 0.6773 | 0.0412 | 2.0078 | 0.1070 | 0.4228 |
| 20,000 | 0.3289 | 1.1152 | 0.0831 | 4.7411 | 0.1897 | 0.3793 |
| 25,000 | 0.4933 | 0.5437 | 0.0291 | 1.4367 | 0.0800 | 0.4246 |
| 30,000 | 0.4322 | 0.6356 | 0.0382 | 1.7400 | 0.0981 | 0.4093 |

Selected checkpoints were 25k, 10k, 25k, 20k, and 30k for seeds 11, 22, 33, 44, and 55. Feasibility-first selection can favor an earlier checkpoint and conceal later deterioration if only the selected checkpoint is shown. All seven points per seed are in the result CSV and figure.

## Family and size breakdown

Selected-checkpoint breakdowns are means of five seed-level means (sample SD across seeds; 60 graphs per family or size per seed). The full rows are in `family-breakdown.csv` and `size-breakdown.csv`.

| Variant | BA J +/- SD | ER J +/- SD | SBM J +/- SD |
| --- | ---: | ---: | ---: |
| No balance reward | 0.23357 +/- 0.02307 | 0.20626 +/- 0.03420 | 0.18377 +/- 0.04490 |
| No overload mask | 0.39710 +/- 0.21836 | 0.38530 +/- 0.18722 | 0.40544 +/- 0.25173 |
| Sensitivity 0.2/0.8 | 0.23061 +/- 0.02287 | 0.22317 +/- 0.02307 | 0.20145 +/- 0.03200 |
| Sensitivity 0.8/0.2 | 0.23714 +/- 0.02386 | 0.20563 +/- 0.03454 | 0.18006 +/- 0.04683 |

| Variant | n=20 J +/- SD | n=50 J +/- SD | n=100 J +/- SD |
| --- | ---: | ---: | ---: |
| No balance reward | 0.19683 +/- 0.03146 | 0.21348 +/- 0.03360 | 0.21330 +/- 0.03157 |
| No overload mask | 0.47708 +/- 0.23056 | 0.34340 +/- 0.17145 | 0.36736 +/- 0.24975 |
| Sensitivity 0.2/0.8 | 0.21116 +/- 0.02277 | 0.22411 +/- 0.02672 | 0.21997 +/- 0.02630 |
| Sensitivity 0.8/0.2 | 0.19542 +/- 0.03240 | 0.21487 +/- 0.03390 | 0.21254 +/- 0.03327 |

All full-mask cohorts were 100% feasible. No-overload selected feasibility was 71.67% on BA, 64.00% on ER, and 59.00% on SBM; by size it was 59.67%, 69.67%, and 65.33% at 20, 50, and 100 nodes. These validation-selected breakdowns do not establish family-specific generalization.

## Learning and model diagnostics

For full-mask variants, final common J was below initialization for all five seeds. Mean seed J changed from `0.263091 +/- 0.021264` at step 0 to `0.225224 +/- 0.027048` for no-balance, `0.228174 +/- 0.023234` for sensitivity 0.2/0.8, and `0.226481 +/- 0.027837` for sensitivity 0.8/0.2. Selected means can be better than final means because selection uses validation. No-overload improved from initial `4.064751 +/- 1.660980` to final `0.635569 +/- 0.542235`, but remained poor and often infeasible.

Across fixed training observations, embedding variance and mean L2 norm fell from shared initialization (`0.005474`, `1.7527`) to `0.000432-0.001546` and `0.1317-0.2618`. Inactive-channel fraction rose from `0.159` to `0.534-0.694`. Effective rank moved in different directions: it decreased for no-overload and sensitivity 0.2/0.8, changed less for no-balance, and increased for sensitivity 0.8/0.2. This does not establish collapse or oversmoothing. Encoder parameter distance from initialization was nonzero (`3.94-6.88` L2); genuine action preferences changed on `37.0%-85.2%` of fixed observations. Zeroing the action-head embedding input changed only `2.2%-5.9%` of final choices. This is limited decision sensitivity on the measured states, not a causal test of message passing.

At initialization, 62.2% of valid predicted Q values in the fixed calibration cohort were positive despite nonpositive rewards/returns. At 30k, positive predictions ranged from 17.8% (no-balance) to 90.7% (sensitivity 0.2/0.8). Mean absolute difference from forced-first-action, policy-specific continuation returns ranged from 0.129 to 0.439. For no-overload, mean Q was -0.0224, mean continuation return -0.4352, and mean absolute gap 0.4391. A policy continuation return is not an optimal action value. This is a calibration concern, not proof of a target-equation defect.

Fixed-state label-swap action equivariance was 53.1% across 3,315 eligible comparisons, excluding 465 forced or near-tie comparisons. For 180 autonomous training rollouts (45 per variant), objective and feasibility were exactly invariant under consistent label swaps. Mean partition-label-invariant assignment distance was 0.198-0.276. The policy is not exactly action-equivariant, though the objective is symmetric.

## Runtime, tests, and interpretation

Training consumed 4,858.64 seconds (80.98 minutes), averaging 219.5-248.3 seconds per variant/run. Evaluation took approximately 743.4 seconds; fixed-state diagnostics took 180.20 seconds. Mean peak sampled process RSS was 0.657 GB; maximum was 0.672 GB across 20 runs. Training used Python 3.12.2, PyTorch 2.5.1+cu121, PyG 2.7.0, CPU, two threads; CUDA training was not used.

The full applicable regression suite passed: 178 passed, 1 skipped, 1 warning (PyMETIS unavailable for the skipped test; PyG deprecation warning). Reporting-pipeline smoke passed all 14 stages and focused pytest reported 20 passed, 1 warning. Synthetic fixtures were excluded from measured results.

Evidence supports that capacity masking matters for feasibility. The three full-mask reward variants improved over initialization and Random Feasible by common J, but remained behind Greedy and Kernighan-Lin. The current evidence does not isolate whether Q calibration, representation, reward preference, or another factor explains the remaining gap. Do not change architecture or start Phase 5E without separate approval.

## Artifacts

- Protocol and summary: `protocol.json`, `phase5d-summary.json`.
- Run/checkpoint/graph results: `run-matrix.csv`, `checkpoint-registry.json`, `checkpoint-evaluation-summary.csv`, `validation-results.csv`, `aggregate-results.csv`, `per-seed-results.csv`.
- Diagnostic data: `diagnostics/representation_health.csv`, `diagnostics/q_calibration.csv`, `diagnostics/partition_symmetry.csv`, `diagnostics/encoder_contribution.csv`, and this report.
- No-overload learning figure/data: `figures/no_overload_mask_learning_curve.png` and `.csv`; generator: `diagnostics/build_no_overload_trajectory_figure.py`.
- Other measured figures and matching numerical data: `figures/`.
- Synthetic pipeline smoke record: `smoke/pipeline-smoke.json`.
- Final review archive: `PHASE5D_CODE_REVIEW.zip` (verified CRC, file sizes, and SHA-256 manifest).

## Follow-up recommendation

No additional algorithmic improvement experiment is recommended from Phase 5D alone. Phase 5C already tested Double DQN and label-swap augmentation without improving on the Phase 5B GraphSAGE-DQN reference, while Phase 5D's reward-sensitivity differences are small and mixed by seed. The no-overload results show that removing the capacity mask harms feasibility. If further work is approved, use the frozen core and held-out protocol rather than add an exploratory variant; this is a recommendation, not authorization to proceed.
