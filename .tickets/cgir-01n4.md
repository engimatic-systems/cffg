---
id: cgir-01n4
status: closed
deps: [cgir-zmb5]
links: []
created: 2026-12-12T20:46:05Z
type: feature
priority: 1
assignee: coopwilliams
parent: cgir-a7rb
tags: [gaussian, inference, colony]
---
# Solve interval sites jointly with nonlinear, hybrid and batched models


## Why / Capability

A bound must influence the other actions and the world model during inference.
The same graph should work with learned sensors, branches and nonlinear
dynamics without requiring a one-pass directed-chain certificate.

## Acceptance Criteria

1. Run the registered sites on correlated trajectories with a second sensor,
   declared learning, Taylor and sigma-point transitions, and a hybrid model
   with a discrete selector. Show the affected neighboring beliefs and
   adaptive coefficients change when a bound becomes active.
2. Use the coupled solver where needed. Check undamped site and model
   residuals, valid cavities and finite free energy at the returned state.
   Globalize updates, remove applicable gauge freedoms and distinguish
   convergence, exhaustion, infeasibility and divergence. Mask invalid
   commands. A stale unconstrained certificate cannot authorize a decision.
3. Match the derived node and edge ledger in totals, breakdowns, metadata
   and policy comparisons. Exercise single-site exact cases, the D15 pair,
   a 15-D centered unit-variance equicorrelated Gaussian box control
   ($\rho = 0.6$, $u_0 \in [-1.5, 1.5]$, $u_{1..14} \in [-1, 0.5]$, feasible
   mode `0.0`: compare coordinate-permuted solver runs against the 15-site EP
   fixed point $\mu_{\text{EP}, 0} = -0.1967518405$,
   $-\log Z_{\text{EP}} = 5.1624455570$ at stationarity tolerance, and against
   exact latent-$Z$ quadrature $\mathbb{E}[u_0 \mid \text{box}] = -0.1967491060$,
   $-\log P(\text{box}) = 5.1624353968$ under predeclared EP approximation
   tolerances, checking the normalizer once in the ledger), and connected H15.
   Report approximation error against frozen references.
4. Match host/JIT, flooding/scheduled and standalone/Colony results in
   float32 and float64. Check vmapped updates on distinct members, including
   impossible support beside a healthy peer, vacuous startup, sharp tails
   and a 50- or 500-site graph. Exercise CPU and available accelerators.
   Record any host control and untested devices. Keep site math device-native.
5. Narrow the directed-only and backend caveats in `docs/LIMITATIONS.md`.
   Document remaining schedule, batching and convergence limits in README
   and align ARCHITECTURE, DERIVATIONS and runtime status descriptions.

## Design & Guardrails

- Change paths are New factor or rule family and Runtime numerical or status
  invariant. Check scheduled and compiled sweeps, startup, solver fallback,
  objective, diagnostics, estimate and Colony execution. Preserve D15 and
  existing unconstrained behavior. A per-instance wrapper around D15 fails.
- Use the model round trip from cgir-zmb5. New current/legacy checkpoint
  formats are N/A to solver execution. Agent continuity belongs to cgir-9sok.

## Notes

**2026-12-16T07:02:29Z**

Registered interval sites now participate in nonlinear and hybrid updates. The checked command requires convergence, finite energy and agreement with current tilted marginals. CPU only. Adaptive solves remain host controlled per member, with JIT and vmap for the step. Nine coupled tests including slow passed, plus the independent quadrature rerun. The 15-D EP first mean differs from exact by 2.735e-6 and the energy by 1.016e-5 nats. Fixed core imports on cgir-zmb5 after the first combined gate. Full dashboard then passed 3745 tests in 674.781s, runtime follow-up cff-o339. Rolling and Studio next on cgir-9sok.
