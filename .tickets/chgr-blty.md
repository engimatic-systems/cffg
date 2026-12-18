---
id: chgr-blty
status: closed
deps: []
links: []
created: 2026-12-13T04:35:46Z
type: bug
priority: 1
assignee: coopwilliams
parent: chgr-tnds
tags: [hybrid, inference, diagnostics]
---
# Report informative mixture messages lost during backward inference

## Why / Capability

Audit 3.1. A D3.3 position goal informs one direction of a two-dimensional
state. mixlin_backward sends zero for the whole state, so a converged run
can ignore the destination. Conversely, an observation orthogonal to every
live transition can legitimately have no influence on the preceding state.

## Acceptance Criteria

1. Distinguish transient initialization, genuinely vacuous input, an exact
   constant state likelihood, preserved information, unresolved rank and
   informative directions discarded by the approximation. Classify after
   propagation through supported components. Test the orthogonal case in
   tests/test_mixture_rank.py. Preserve selector odds and constant evidence.
2. On D3.3 and a two-axis switching graph, any persistent dropped information
   must identify the factor, direction and cause in public results. A bare
   CONVERGED or a successful require_converged() must never authorize that
   decision. Once a direction is supported, test it passes without a warning.
3. Ignore exact-zero selector branches in all admission checks. Exercise
   single-live, empty, mixed-rank and disjoint support, missing observations
   and a warm start. Avoid false alarms on early vacuous sweeps and on a
   valid constant likelihood with nonzero precision on the output edge.
4. Separate unsupported approximation from exhaustion and numerical failure.
   Invalid arithmetic or nonfinite final FE must fail loudly with attribution.
   Verify float32/64, rotated and rescaled nullspaces and 10× more factors.
5. Explain public status and diagnostic semantics in README, ARCHITECTURE,
   DERIVATIONS D3 and LIMITATIONS S1d. Replace stale fallback assertions.

## Design & Guardrails

- docs/ARCHITECTURE.md **Runtime numerical or status invariant**. Follow
  gaussian_components.py, mixg.py, execution/cross_domain.py, runtime_types.py
  and result finalization through Engine, Colony, rolling and Studio callers.
- Check host/JIT, flood/scheduled and single/vmap parity and per-member
  isolation. Checkpoint migration is N/A unless a persisted status changes.
  Preserve forward behavior in the shared helper. Use dtype-relative rank
  evidence from the producer. Never turn rounding noise into a direction.

## Notes

**2026-12-16T07:15:59Z**

The producer certifies rank after propagation. A final backward check distinguishes constant or missing likelihoods, retained information, numerical uncertainty and dropped information. Engine and batched Colony results carry UNSUPPORTED with factor, phase and reason. Existing scalar-goal expectations now require the diagnostic before the shared-subspace implementation. Passed 45 hybrid and rank cases including slow, then three focused rank and Colony cases. Next chgr-g6k8 admits common subspaces and updates the reference.

**2026-12-18T06:12:26Z**

PR #316 re-review. Reproduced zero backward precision under a tight sibling in both dtypes and a false CONVERGED on a nullspace tilt. b3d49ccf factors the likelihood with process noise before testing rank. e067ee56 checks the final natural vector on each live transition and reports dropped_linear_term for a lost tilt. Passed 55 rank, hybrid and switching tests including slow cases, 76 related Gaussian and collapse cases, docs and dependency checks. Combined dashboard gate follows with chgr-g6k8 in #317.

**2026-12-18T06:25:59Z**

Additional correlated-channel stress exposed cancellation in the first QR formulation. The final generator stacks the process and source residuals at the conditional mode, with an explicit subtraction error bound. All 36 rank cases including correlated and nullspace checks passed. The largest component error on correlations 0.25, 0.5 and 0.9 was 1.2e-7 in float32 and 2.3e-16 in float64.

**2026-12-18T18:31:35Z**

Second review of #316 reproduced phantom rank and hidden linear tilts in f32/f64. 0f37877b uses pivoted QR on the supported whitened channels, retains the source rank and integrates the flat term before testing for lost information. Derivatives use the conditional Gaussian integral with a fixed rank decision. Passed 96 focused cases including slow, both JVP and VJP, the earlier correlated siblings, 720 additional rank-one cavities across 2/3/6 dimensions, docs and ticket checks. Combined dashboard follows on #317.
