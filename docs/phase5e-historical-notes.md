# Phase 5E Evaluation and Reporting Notes

## Frozen evaluation status

- Protocol SHA-256: `8d120a5030b148fb07fafc26d9de08080fe1d1ac98721c3b6b955859497b2e0b`.
- Evaluation complete: 232 groups, 29,063 outcome attempts; no training, fine-tuning, held-out tuning, or held-out checkpoint selection.
- Candidate identities: 45 unique checkpoints; 65 frozen selection records including aliases.
- Evaluation runtime recorded by the runner: 1,629.9 seconds (27.2 minutes), CPU, two threads.
- Protected pre-Phase-5E inventory: passed for 3,238 files; no protected files missing or changed. Authorized documentation updates are separately hash-recorded.

## Completed outcomes

| Cohort | Feasible completed | Infeasible completed | METIS unavailable | Other failures or missing |
| --- | ---: | ---: | ---: | ---: |
| Test, 225 graphs | 11,295 | 405 | 225 | 0 |
| Exact, 90 graphs plus solver | 4,649 | 121 | 90 | 0 |
| Size generalization, 150 graphs | 7,498 | 302 | 150 | 0 |
| SNAP, one graph | 51 | 1 | 1 | 0 |
| Shuffled test order, 225 graphs | 4,275 | 0 | 0 | 0 |

The 466 METIS backend-unavailable attempts are not infeasible assignments. The exact solver completed all 90 exact-benchmark graphs. All evaluation-group content hashes and sidecars passed; independent graph-level objective recomputation found zero mismatches for test, exact, size-generalization, and SNAP cohorts.

## Verification and reporting correction

- The Phase 5E regression suite recorded 195 passed, 1 skipped because `pymetis` was unavailable, and 1 upstream PyG deprecation warning.
- Independent graph-level CSV verification: passed for 73 test method/seed rows; see `results/phase5e/final-independent-verification.json`.
- The initial analyzer stopped at the SNAP plot because it expanded selection aliases twice and grouped different baseline evaluation seeds together. Only reporting code and a regression test were corrected after inference; outcomes, protocol, and checkpoints were unchanged. Full record: `results/phase5e/reporting-correction.json`.
- Original frozen analyzer source is preserved at `results/phase5e/frozen-source-snapshot/scripts/phase5e_analyze.py.txt`; its SHA-256 matches the frozen protocol.
- The corrected analyzer completed and generated 16 figures.

## Primary held-out comparison

Mean common objective on the 225 test graphs: GraphSAGE-DQN `0.210181 ± 0.034385`, MLP-DQN `0.204119 ± 0.034928`, GraphSAGE imitation `0.163655 ± 0.002248`; feasibility was 100% for each. Values for learned methods are mean and sample SD across five training seeds. GraphSAGE-DQN minus MLP-DQN paired mean was `+0.006062` (higher is worse), with GraphSAGE-DQN lower in 3/5 seed pairs. Greedy averaged `0.165057`, Kernighan–Lin `0.110433`, and Random Feasible `0.266135`. METIS was unavailable.

Complete results, strata, exact gaps, order robustness, and figures are in `results/phase5e/`. Summary: `results/phase5e/phase5e-summary.json`; findings: `results/phase5e/scientific_findings.md`.
