# Phase 5B scientific findings

## Scope and frozen protocol

Phase 5B completed the approved five-seed core comparison using protocol SHA-256 `098a205b730b8de726a2415dc58658fda816ef7b81bc43e421b252f1f873c7d7`. The protocol used all 900 training graphs as the sampling pool, all 180 validation graphs, seeds 11, 22, 33, 44, and 55, the frozen Greedy teacher (`alpha=0.05`), and the approved common objective:

`J = 0.5 * cut_ratio + 0.5 * imbalance + 10 * normalized_violation`.

No learned-policy quality evaluation used the 225 main test graphs, 90 exact benchmark graphs, 150 larger-size graphs, or SNAP Email-Eu-core. Earlier Phase 2 environment-only checks on larger graphs and SNAP remain documented; those were not learned-policy evaluations.

## Preflight correctness audit

No material defect was found that invalidates Phase 5A results or prevents the approved architecture from proceeding. The audit verified feature and replay reconstruction, current-node extraction, PyG graph batching, bidirectional adjacency, gradient propagation, dropout and evaluation modes, terminal handling, action masks, reward-return identity, and target synchronization. All 105 Phase 5B checkpoint file hashes resolve to the intended registered files and model parameter identities.

The Phase 5A initial assignments were structurally identical under a global partition-label swap for seeds 11 and 22. The Phase 5B initial checkpoint records likewise show genuine label-symmetric outcomes on matching initial policies: GraphSAGE-DQN and imitation have identical initial model parameter hashes within each matched seed because they use the same architecture and original initialization seed; their checkpoint files and run metadata remain distinct. All 105 Phase 5B checkpoint files have distinct content hashes, and all evaluator identities were verified. This supports a real label-symmetry explanation for repeated initial objective values; it does not imply that every seed's initial partition is the same structure.

The frozen aggregation source has reporting-only schema/key defects, discovered after training and evaluation: it expected `selected[].point` instead of the recorded `selected_point`, unpacked nested paired-validation keys as flat tuples, and requested a checkpoint-level encoder training-gradient field not present in the representation table. `analysis_recovery.py` preserves the frozen source and uses an explicit alias and a correct paired-graph calculation. The representation plot uses the measured fixed-state score-gap sensitivity to embeddings and labels it accordingly. No training, checkpoint, validation, protocol, or source-inventory data were changed to address these report-generation defects.

## Run completion and exposure

All 15 runs completed from the original seeds. Each DQN run completed exactly 30,000 environment transitions and 7,250 learner updates. Target synchronization occurred 14 times at learner steps 500 through 7,000. Epsilon began at 1.0 and reached 0.05 on schedule. The GraphSAGE-DQN and MLP-DQN graph-sampling sequence SHA-256 matched for every paired seed.

Each DQN run visited 392–413 unique training graphs out of the 900 available. It is not accurate to say every run visited all 900. Matched DQN exposure was 32.88% BA, 34.79% ER, and 32.33% SBM transitions, and 12.53%, 28.49%, and 58.98% for sizes 20, 50, and 100, respectively. There were 2,677 completed episodes per DQN method. Four runs per method ended with an incomplete final episode (200 transitions total across those four runs); those were recorded separately and were not counted as completed episodes.

Imitation used teacher trajectories from all 900 training graphs: 51,000 unique training decisions, of which 48,632 were genuine two-action decisions and 2,368 were forced decisions. The frozen budget was 3,200 updates per seed, 204,800 sampled examples, or 4.015686 equivalent dataset passes; these are sampled-data passes, not conventional epochs. Teacher mean objectives were 0.163287 on the training graphs and 0.163761 on validation.

## Validation comparison

All 105 checkpoints were evaluated on the same 180 validation graphs (18,900 successful, feasible learned-policy graph evaluations). Checkpoint selection used feasibility, then lower mean J, then earliest checkpoint. Every selected checkpoint had 100% feasibility, no normalized constraint violation, and no fallback.

| Method | Selected mean J ± sample SD across 5 seeds | Mean cut ratio | Mean imbalance | Feasibility | Parameters | Mean training time per run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GraphSAGE-DQN | 0.210797 ± 0.033147 | 0.398260 | 0.023333 | 100% | 13,890 | 223.37 s |
| MLP-DQN | 0.201956 ± 0.033472 | 0.380357 | 0.023556 | 100% | 9,538 | 49.37 s |
| GraphSAGE imitation | 0.163352 ± 0.002442 | 0.308482 | 0.018222 | 100% | 13,890 | 62.19 s |
| Greedy (`alpha=0.05`) | 0.163761 | 0.312188 | 0.015333 | 100% | — | — |
| Kernighan–Lin | 0.112570 | 0.225141 | 0.000000 | 100% | — | — |
| Random Feasible | 0.268303 | 0.509940 | 0.026667 | 100% | — | — |
| METIS | unavailable | — | — | — | — | — |

METIS was attempted on 180 matched validation records, with 0 successful backend evaluations and 180 unavailable. The retained error is `ModuleNotFoundError: No module named 'pymetis'`. These are unavailable attempts, not infeasible assignments; Kernighan–Lin is the available classical fallback.

GraphSAGE-DQN improved over its own initial checkpoint on all five seeds at the selected checkpoint and at the final checkpoint. The five-seed means were 0.263091 initially, 0.210797 selected, and 0.233128 final. Selection was performed on this same validation cohort, so the selected score is preliminary and optimistic selection is possible. The final checkpoint mean also improved over initialization, but the improvement was small for seeds 22 and 33. The learning curve was not monotone.

Selected GraphSAGE-DQN beat matched Random Feasible on all five seeds. Against MLP-DQN, GraphSAGE-DQN was better on three seeds and worse on two. The mean paired difference (GraphSAGE minus MLP, lower is better) was `+0.008841` across seeds; per-seed differences were `-0.008572, +0.045601, +0.025385, -0.001497, -0.016714`. The descriptive five-seed interval spans zero; no significance claim is made. MLP-DQN also trained about 4.5 times faster in the recorded mean per-run training time.

Imitation's selected mean was close to the frozen Greedy teacher on the same validation cohort (0.163352 versus 0.163761). Checkpoint selection and the teacher coefficient both used validation, so this is not an unbiased claim of outperforming Greedy. Kernighan–Lin remained the best available classical method.

By family, selected means for GraphSAGE-DQN / MLP-DQN / imitation were: BA `0.2281 / 0.2222 / 0.1900`; ER `0.2129 / 0.2066 / 0.1701`; SBM `0.1914 / 0.1770 / 0.1299`. By size 20 / 50 / 100 they were: GraphSAGE-DQN `0.2033 / 0.2167 / 0.2123`; MLP-DQN `0.1907 / 0.2093 / 0.2058`; imitation `0.1668 / 0.1662 / 0.1570`. These are validation subgroup descriptions, not generalization results. GraphSAGE-DQN did not beat MLP-DQN in the family or size means.

## Imitation diagnostics

Teacher-forced accuracy on genuine decisions averaged 92.36% on training states and 92.90% on validation states across the five selected policies; forced-decision accuracy was 100% because only one action was valid. In autonomous validation rollouts, agreement on genuine decisions was 86.33%, the median first genuine divergence was step 6, and mean J was 0.163352. Autonomous metrics are reported separately from teacher-forced accuracy. The remaining disagreement is consistent with exposure bias and compounding errors, but does not isolate their causal role.

## Q calibration and reward checks

On the fixed diagnostic states used for selected checkpoints, GraphSAGE-DQN predicted positive Q values for 77.41% of valid action outputs; MLP-DQN did so for 33.33%. All corresponding realized policy-continuation returns were nonpositive. For GraphSAGE-DQN, mean predicted Q was `+0.02332`, mean realized continuation return was `-0.15122`, and mean absolute difference was `0.17532`. For MLP-DQN these were `-0.02570`, `-0.14825`, and `0.13390`. The continuation values follow the frozen checkpoint policy and are not optimal Q values. These measurements establish a calibration mismatch, not its cause. Training reward-return identity error was at most `5.56e-17`, and observed rewards/returns retained their approved nonpositive sign. No clipping or algorithm change was introduced.

## Representation, encoder, and label symmetry

Across GraphSAGE-DQN seeds, mean fixed-state embedding variance was 0.005474 initially, 0.000403 at selected checkpoints, and 0.000368 at the final checkpoints. Mean effective rank changed from 6.25 to 5.61 at selection; inactive-channel fraction rose from 15.94% to 62.19%; mean embedding L2 norm fell from 1.75 to 0.143. Mean pairwise cosine similarity fell from 0.889 to 0.387. The combined picture shows smaller, sparser embeddings with some reduction in effective rank, but lower cosine similarity argues against interpreting variance decline alone as oversmoothing. These statistics do not establish representation collapse.

Zeroing the current-node embedding changed the selected GraphSAGE-DQN action on 5.93% of fixed genuine decisions. The selected-state score-gap sensitivity norms were 0.780 for the embedding and 0.413 for shared decision features. Encoder weights changed and DQN loss gradients reached the encoder, but action-level sensitivity was modest. Zeroing is not a causal intervention on message passing; the data do not demonstrate a practical GraphSAGE advantage over shared-feature MLP-DQN.

On selected fixed genuine states excluding forced decisions and near ties, action equivariance under consistent label swapping was 69.6% for GraphSAGE-DQN, 65.0% for MLP-DQN, and 80.0% for imitation. The selected autonomous swap tests preserved feasibility and objective exactly (maximum objective error 0.0), while mean partition-label-invariant structural distances were 0.179, 0.229, and 0.298, respectively. The policy is not exactly label-equivariant; this is a measured symmetry sensitivity, not a correctness failure.

## Runtime, memory, and integrity

Training ran sequentially on CPU with two threads in the frozen Python 3.12.2 / PyTorch 2.5.1+cu121 / PyG 2.7.0 environment. The CUDA-capable stack was selected for package consistency, but CUDA was not used because the approved device policy chose CPU after the Phase 5A matched benchmark. The detected GPU was an NVIDIA RTX 3060 Laptop GPU with 6,144 MiB VRAM; no Phase 5B training VRAM claim is made.

The compute ledger records 1,797.93 seconds of learned-method CLI training time. Mean throughput was 134.40 environment steps/s and 32.48 learner updates/s for GraphSAGE-DQN, versus 607.71 steps/s and 146.86 updates/s for MLP-DQN; imitation averaged about 51.45 supervised updates/s. The evaluator used 522.60 seconds for all 105 checkpoints and 180 validation graphs (18,900 graph evaluations); detailed diagnostics took 196.91 seconds. Peak sampled training RSS was 0.628 GiB for GraphSAGE-DQN, 0.614 GiB for MLP-DQN, and 0.656 GiB for imitation. The diagnostics process peaked at 2,034,446,336 bytes (1.895 GiB). Main analysis plotting took 11.34 seconds and supplemental diagnostic plotting took 6.46 seconds. All per-run and total compute limits were respected.

The pre/post protected inventory check covers 1,648 Phase 0–5A files and reports no mismatches. The project checkout has no commit at `HEAD`; `source-inventory.json` provides the frozen source fingerprint, and the local Phase 5B reproducibility snapshot supplies a reviewable copy. No remote push was made.

## Decision and possible follow-up

Evidence answers the Phase 5B questions as follows:

- GraphSAGE-DQN improved over initialization at selected and final checkpoints in 5/5 seeds, but selected scores are validation-selected and the trajectories are not monotonic.
- It beat Random Feasible in 5/5 selected seeds.
- It did not consistently beat MLP-DQN (3/5 seeds; worse mean J by 0.008841).
- The learned encoder changed and received gradients; the current diagnostics do not establish useful structural information beyond shared features.
- Additional training altered policies and improved validation objectives over initialization, but the final checkpoint was worse than the selected checkpoint on average.
- Imitation matched the frozen Greedy validation performance closely, but validation-based teacher and checkpoint choices limit interpretation.
- GraphSAGE-DQN did not beat MLP-DQN on any family or size mean; SBM and size-100 graphs had lower observed objectives for imitation among these validation subgroups.
- The remaining gap is consistent with Q calibration concerns and label-symmetry sensitivity as well as representation limitations; the measured evidence cannot isolate a single cause or claim insufficient training.

Two controlled, separately approved follow-ups are justified before relying on learned-policy held-out results: (1) a matched standard-DQN versus Double-DQN comparison focused on the observed positive-Q calibration gap; (2) a small label-swap augmentation comparison focused on measured non-equivariance. Neither was implemented in Phase 5B. Keep the approved core result intact, and do not infer that a longer budget alone will fix the gap.

## Reproduction and artifacts

The frozen protocol, source inventory, package lock files, run logs, all inference checkpoints, full validation records, analyses, figures, and diagnostic source scripts are retained in the project. See `PHASE5B_HANDOFF.md` for exact commands, hashes, paths, test results, and the reproducibility snapshot. Main outputs are under `results/phase5b/`, `results/phase5b/diagnostics/`, `results/phase5b/figures/`, and `experiments/phase5b/`.
