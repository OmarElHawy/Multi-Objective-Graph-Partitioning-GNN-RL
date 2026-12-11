# Phase 5C diagnostic findings

Protocol: `77991c1771a24382ae934783ca210f720011d18ce1e0a5d48d8b7a21362e3599`. The fixed-state cohort contains 27 genuine two-action states from training graphs only. Candidate checkpoints: 70 across the two prespecified variants and five seeds.

- Q calibration compares each valid action score with the realized return after forcing that action and following the same frozen checkpoint policy. This continuation return is policy-specific, not the optimal action value.
- The Double DQN diagnostic checks calibration and TD-error behavior separately from its validation objective. A better calibration result does not by itself establish better partition quality.
- The label-swap variant is assessed for action equivariance, Q-value swap error, near ties, and autonomous label-invariant structural distance. Exact equivariance is not guaranteed by this architecture.
- Representation variance, norms, inactive channels, effective rank, cosine similarity, parameter drift, gradient norms, input sensitivity, and embedding-zeroing are descriptive measurements. They do not alone prove representation collapse, oversmoothing, or causal message-passing benefit.
- All fixed diagnostic observations and autonomous diagnostic rollouts use training graphs. The 180 validation graphs are used only for checkpoint selection and the prespecified final validation assessment. Reserved test, exact, larger-size, and SNAP learned-policy evaluations were not performed.
