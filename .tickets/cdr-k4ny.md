---
id: cdr-k4ny
status: open
deps: []
links: [cgir-a7rb]
created: 2026-12-17T19:57:30Z
type: task
priority: 3
assignee: coopwilliams
tags: [derivation, gaussian, planning, bounded-control, parked]
---
# Qualify sequential Cholesky QMC box moments and entropy on 15-command CSTR plans

## User Story

As a process or robotics control engineer planning a 15-step horizon of correlated, saturation-limited commands, I want an error-budgeted exact-law truncated-Gaussian evaluator for blocks past `d <= 2` that returns feasible log-mass, first commands, full action/state covariances, and truncated entropy together—and refuses to emit a command when QMC error exceeds budget—so today's action anticipates future saturation and benchmarks in-graph interval EP (`cgir-a7rb`).

## Why / Capability

`D15` (`src/cffg/agents/bounded_actions.py`) rejects connected marginal action blocks of size $d \ge 3$, while `tools/cstr_box_oracle.py` estimates only offline mass $\alpha$ and scalar $a_0$. Extending sequential Cholesky conditional-CDF separation (Genz 1992; Peterlin 2026, `10.1007/s00180-026-01794-8`) to accumulate centered first and second moments in one $O(d^3 + R m d^2)$ scrambled-Sobol pass recovers $(\log\alpha, F_B = F_G - \log\alpha, a, V, H_B)$ and `D15.2` lifted state moments (`-0.196754` vs. `-0.196749`, $-\log\alpha = 5.162443$ vs. `5.162435`, $H_B = 6.275999$ vs. `6.276010` on the 15-D $\rho = 0.6$ box). Qualifying this evaluator on actual 15-command CSTR plans determines whether to lift `D15`'s frozen-block cap alongside `cgir-a7rb`.

## Acceptance Criteria

1. Extend `docs/derivations/D15-bounded-actuator-planning.md` and implement an explicit-PRNG-keyed, centered single-pass sequential Cholesky + scrambled-Sobol box integrator returning $(\log\alpha, F_B, a, V, H_B)$, lifted state moments (`D15.2`), narrowest-interval-first variable ordering, and multi-scramble bias/SE diagnostics (charging $-\log\alpha$ once and never substituting untruncated Gaussian entropy for $H_B$).
2. Enforce a falsifiable error-budget contract: distinguish `CONVERGED` (replicate SE and ordering-permutation drift within tolerance) from `BUDGET_EXHAUSTED` (unresolved Monte Carlo variance or log-mass/moment ratio bias—returning no command rather than a noisy mean, and documenting that scramble SE is empirical rather than a deterministic enclosure) and `INFEASIBLE` / `DIVERGED`.
3. Reproduce the 15-D equicorrelated ($\rho = 0.6$, $u_0 \in [-1.5, 1.5]$, $u_{1..14} \in [-1, 0.5]$) latent-$Z$ quadrature benchmark across coordinate permutations, then qualify across the archived 50 H15 CSTR reactor windows (including Seed 1 Decision 0 and `cff-wt1c` Seed 1 Tick 20) in `float32` and `float64`, supplying the full-covariance and entropy reference for `cgir-a7rb`.
4. Hostile inputs & decision gate: test deep rare tails ($\alpha < 10^{-8}$), narrow intervals, near-collinear covariances ($d \in [15, 50]$), vacuous/improper inputs, and `float32` precision limits; record an evidence-backed go/no-go decision on lifting `BoundedGaussianPlan`'s frozen-block cap (vs. adaptive-relinearization `cgir-a7rb` EP) in `D15` and `notes/benchmarks/`.

## Design & Guardrails

- Change-path row: **Runtime numerical or status invariant** (`src/cffg/agents/bounded_actions.py`, `tools/cstr_box_oracle.py`, `docs/derivations/D15-bounded-actuator-planning.md`, `notes/benchmarks/`).
- Duplicated execution surfaces: verify `host/JIT` and `single-instance/vmap` scramble batching where applicable; `flooding/scheduled` and `current/legacy checkpoint` are `N/A` for closed frozen-block evaluation.

## Notes

**2026-12-26T08:00:00Z**

Parked (P3 / Deferred Cordon) during roadmap hygiene pruning (zero active dependents). Reopen only when shipped interval EP (D15a) fails a real multi-step continuous box-control task.
