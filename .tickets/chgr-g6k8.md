---
id: chgr-g6k8
status: closed
deps: [chgr-blty]
links: []
created: 2026-12-13T04:35:46Z
type: feature
priority: 1
assignee: coopwilliams
parent: chgr-tnds
tags: [hybrid, inference, free-energy]
---
# Propagate partial Gaussian information through shared-subspace mixtures

## Why / Capability

Audit 3.1. Position goals can constrain one combination of position and
velocity. Carry that information through gaussian_mixture_linear so another
branch can constrain the complementary direction in an ordinary Engine run.

## Acceptance Criteria

1. Derive and test moment matching on the common informative subspace of
   every live component. Include component scales and projected normalizers
   in the weights. Lift to a PSD canonical message, exactly flat on the
   nullspace. Handle one live action, full rank and constant cases correctly.
2. Reproduce the D3.3 switch with raw Engine.run. At goal 2 compare action 2
   against the scalar calculation (96.9940%) and nine paths (97.0204%).
   Check both targets, then a branching graph outside plan_hybrid where
   two partial likelihoods together inform the full state.
3. Independently check held node terms, edge entropy corrections and total
   BFE. Resolve the bound direction in D3.1 and S1d. Measure action and FE
   errors separately at horizons 2 and 15. The scalar probe for goal 2 gave
   BFE 417.413 versus exact 422.725 at two steps. Explain the gap and any
   bound's assumptions. Check quadrature and path scores independently.
4. Test equal rank with different ranges, exact log zeros, improper and
   vacuous inputs, near-null rotations, float32/64 and 10× dimensions.
   Use chgr-blty diagnostics for lost information. Preserve convergence,
   exhaustion and divergence distinctions. Nonfinite deltas or FE must fail.
5. Update README, ARCHITECTURE, LIMITATIONS and DERIVATIONS D3 with a plain
   explanation, equations and executable tests. Retire superseded regressions.

## Design & Guardrails

- docs/ARCHITECTURE.md **New factor or rule family** and **Runtime numerical
  or status invariant**. Check mixg.py, gaussian_components.py, cross-domain
  execution, ledger_terms.py, readouts and learning statistics. Compare
  host/JIT, flood/scheduled and single/vmap. Legacy checkpoints are N/A.
- Use dtype-relative rank tests without artificial precision. Test actual
  mixture messages on general graphs. No dispatch to a chain solver.

## Notes

**2026-12-13T04:37:55Z**

What does 96.9940% establish? The D3.3 Gaussian approximation to later pushes
recovers this switch. At 15 steps it overstates log evidence by 67.785 nats.
High confidence for this fixture only (tools/partial_goal_comparison.py).
tests/test_mixg.py checks the entropy inequality. Since ledger_terms.py adds
+H, the claimed lower bound needs a separate argument.

**2026-12-16T07:16:18Z**

Does local mixture collapse bound evidence? No general bound. The fixed-moment Gaussian edge replacement adds KL to the entropy correction. The projected outgoing message times its prior can disagree with the actual tilted node marginal. Only a consistent global variational family gives the usual upper bound. Check both signs with a symmetric two-offset scalar likelihood and use independent Kalman path scores at H15. Sources D03.1–D03.5, docs/LIMITATIONS.md S1d and tools/partial_goal_comparison.py. High confidence.

**2026-12-16T07:48:29Z**

Common ranges now use a projected Gaussian partition with component scales and flat nullspace, both for DATA and ordinary cavities. Independent moments and held ledger match H1/2/15. At H2 target 2, P(2)=.96993970 vs .97020396 exact and BFE gap is -5.3120 nats. At H15 the largest gap is -174.2204 nats. Both signs are possible by direct quadrature. D3 records all comparisons. Verified 62 focused tests, 14 planning cases including slow, 4 branching and quadrature cases and fresh-process restore. Legacy switching and post-learning non-shared directions now assert refusal. Full gate passed 3753 tests in 675.635s (cost follow-up cff-o339). chgr-m5hj and chgr-6xdy handle exact planning after learning.

**2026-12-18T06:44:45Z**

PR #317 re-review. 590e73b6 removes the remaining D3 bound claims. 87c8ebf4 scales shared columns before rows and checks all live generators with pivoted QR. 5ecaf2a0 verifies 0.9456867 vs 0.0543133 under opposite targets in both dtypes and schedules. 1e50875c retains small translations during relative scoring without relaxing the sparse-action tolerance. The #316 conditional residuals and cpr-8fix observed odds are included. Independent rotated rank-2 trials passed with zero-support distractions and all three orders. Passed 55 focused checks separately on #316 and 185 on this stack including slow checks. The four-worker dashboard passed 3,794 tests in 708.88 s. Ready for re-review. The approximate ledger has no general evidence bound.

**2026-12-18T18:44:40Z**

Second review of #317. Integrated the corrected rank and tilt checks from #316, split the README paragraph, and verified the real sensor graph in both schedules and dtypes. Shared rotated likelihoods matched the analytic mean, covariance and BFE. Incompatible directions returned UNSUPPORTED at mix. On this stack 53 focused cases passed including long-run, restart and D3 checks. The dashboard passed all 3,799 default tests at 917efe5e in 726.418 s. Runtime is tracked in cff-o339. Ready for re-review.
