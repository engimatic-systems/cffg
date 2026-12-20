---
id: cgir-a7rb
status: closed
deps: [cgir-01n4, cgir-9sok]
links: [cdr-k4ny]
created: 2026-12-12T20:46:05Z
type: epic
priority: 1
assignee: coopwilliams
tags: [reduce-limitations, gaussian, planning]
---
# Plan with correlated action bounds and interval evidence inside the graph


## Why / Capability

A controller must plan all fifteen correlated coolant commands together.
A later limit can change the first move. Today the graph-backed D15 readout
accepts two coordinates on a frozen CPU Taylor chain. Even a converged float32
fallback can leave the controller without a bounded command.

Use one Gaussian interval factor for actuator feasibility, box preferences
and interval-valued sensor evidence. Constraints participate in inference
so revised beliefs can affect earlier actions and nonlinear approximations.

## Acceptance Criteria

1. Complete the derivation and registered factor, then both consumer tracks.
   Use the same serialized model and inference objective across Engine, Colony,
   rolling execution and Studio. No external bounded readout is required.
2. Before the reactor test, qualify the 15-D centered unit-variance
   equicorrelated asymmetric box ($\rho = 0.6$, $u_0 \in [-1.5, 1.5]$,
   $u_{1..14} \in [-1, 0.5]$, feasible mode `0.0` vs. exact
   $\mathbb{E}[u_0 \mid \text{box}] = -0.1967491060$ and
   $-\log P(\text{box}) = 5.1624353968$, 15-site EP fixed point
   $-0.1967518405$ and $5.1624455570$) under coordinate permutation and
   two-tier EP-fixed-point vs. quadrature tolerances. Then qualify a connected
   H15 CSTR window with all fifteen bounds active. Compare the frozen case with
   independent estimates from `tools/cstr_box_oracle.py` and `cdr-k4ny`'s
   centered single-pass Cholesky + scrambled-Sobol conditioned covariance,
   lifted state uncertainty (`D15.2`), and truncated entropy $H_B$ (with
   narrowest-first interval ordering and an explicit QMC error-budget gate,
   never treating raw scramble variation as a hard enclosure or substituting
   Gaussian entropy for $H_B$). Report uncertainty, mean and energy errors
   against the agreed tolerances. Separately demonstrate adaptive feedback and a
   feasible command.
3. Replay the archived seed 1, tick 20 case from cff-wt1c in float32 and
   float64. Require a converged bounded decision in both. Report the applied
   action, status, residuals and objective alongside the unconstrained solve
   and clipping baseline. Neither clipping nor a refusal satisfies this gate.
4. Exercise connected 50- and 500-coordinate models. Report accuracy checks,
   iterations, wall time and storage separately from local site cost.

## Design & Guardrails

- Retain D15 as a frozen reference. Preserve exact D13a interval forests.
  A Gaussian interval likelihood alone does not implement arbitrary interval
  networks, contingent search or the specialized hybrid planning API.
- Follow the child change paths for rule, IR, runtime, checkpoint and Studio
  work. The final gate compares host/JIT, flooding/scheduled, single/batched
  and restored execution. Record the devices and precisions actually exercised.
- This addresses capability audit 2.2–2.4 and the Gaussian interval use of
  3.7. Cover the relevant agent and Studio boundaries in 2.1 and 6.6.

## Notes

**2026-12-12T20:47:37Z**

Roadmap handoff at 9af4050. Can D15 serve as the open site? D15.2–3 require a new projected objective, and gaussian_agent.py:131–138 rejects the new window today. High confidence from source and audit probes. Start with cgir-d7lm. Leave the epic open through H15 qualification.

**2026-12-20T04:43:34Z**

Where are the qualification inputs? Archived 50 matched H15 windows under ~/agent-share/cffg-reactor-paired/run include seed 1 tick 20. The earlier refusal used just e0..e6 at H2. Frozen charts are per-transition from pred + obs, distinct from a shared tangent. High confidence from cstr_box_oracle.py, pcgym_followup.py and tests/test_pcgym_followup.py. The asymmetric two-order quadrature and EP gate passed before reactor work. Use the D15a well-scaled tolerances as a comparison and report empirical QMC diagnostics separately.

**2026-12-20T04:54:13Z**

The asymmetric two-order control, connected 50/500 tests, QMC lift/withholding tests and archived H2 replay passed. H15 frozen failed at 100 cold but converged at 137 of 256, or 57 total with staged limits. Cold adaptive converged in 91. See notes/benchmarks/interval-ep.md for the full moment, evidence and entropy comparisons. The distinct 50-window study and D15 cap decision remain cdr-k4ny.

**2026-12-20T05:08:55Z**

The final Wave 0 dashboard at b516d25f passed all 3,915 short tests in 328.464 seconds with four workers. The previous run exposed a missing batched MAP certificate. The Colony fix is included in the preceding tree MAP change. The archived H15 comparison covers one window. See cdr-k4ny for broader validation.

**2026-12-20T20:38:05Z**

Docs review #341 marked Wave 0 and Wave 1 complete in the overview, retaining links to interval qualification and the adaptive robot example. Verified the roadmap rows. The docs, six hygiene and README tests, dependency and diff checks passed.
