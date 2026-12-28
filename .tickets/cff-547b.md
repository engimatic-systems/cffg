---
id: cff-547b
status: closed
deps: [cwp-ga0j]
links: []
created: 2026-12-27T07:42:49Z
type: task
priority: 2
assignee: coopwilliams
tags: [runtime, parity]
---
# Probe whether reserved storage changes reachable Anderson history rank

A two-dimensional three-point history gives a different acceleration direction
after zero padding to 128 rows. Both host and device currently scale the rank
threshold with storage. Public reachability and the effect on accepted steps
remain open.

## Design

Runtime numerical or status invariant. Compare vm/outer.py least squares with
vm/outer_fixed.py _anderson on identical active history. For coordinates y and
residuals r take the last three rows y=(0,0),(0,0),(0,1) and
r=(0,0),(1,0),(1,8 eps), scale one. With f32 and f64 the second component
changes from -1 to 8 eps on padding. Keep gauge, FE and acceptance safeguards.
No checkpoint change.

## Acceptance Criteria

Exhibit a reachable public history or establish why the boundary cannot occur.
Compare proposal, handoff, work, certificate and beliefs on host and JIT,
single and permuted vmap, flood and scheduled. Cover both dtypes, sparse
faces, rank deficiency, malformed input and 10–100x reserve. Only adjust the
rank policy if a demonstrated discrepancy warrants it.

## Notes

**2026-12-28T20:56:40Z**

Pre-code design check — Runtime numerical or status invariant. Reconstruct the shadow histories from public Engine.run / Colony.run and trace accepted trials and fixed-to-host handoff. A padded synthetic least-squares system alone is insufficient. If behavior separates, share one relative rank rule driven by the existing active chart size and occupied differences. Reuse both solvers and their current masks, objective, gauge projection, globalization and certificates. No IR, compiler, checkpoint or model change. Unify the two cutoff calculations only with evidence.

Compare tight and 10–100× reserve in f32/f64, host and JIT, single and permuted vmap, flood and auto scheduling. Include rank deficiency, sparse or vacuous inputs and invalid evaluations. Check accepted work, diagnostics and normalized beliefs, and preserve failure status. Current/legacy migration N/A for a stateless cutoff.

**2026-12-28T21:02:03Z**

Probes — Is a discrepancy reachable? Yes, in a symmetric binary GFE sensor and the same computation through a scheduled equality. For response H(x) = logit(.25 + .5 sigmoid(x − H(x)/2)), choose 4H(x/2) = 3H(x) and invert two half steps. Perturb the warm prediction by −68 machine epsilons. This yields two nearly parallel residual differences in a real three-point history. On unmodified 1c267b06, fp32/fp64, flood/auto, host/compiled, five iterations and tolerance 1024 eps, changing 4 or 6 active coordinates to 256 storage slots flips rank 2 to 1. Trials change from 19 to 23 and the terminal certificate from exhausted (residual .261) to converged. Changing only rcond on the tight host trace reproduces the flip. A separate warm start at input log odds 16 reverses the effect on the compiled f32 certificate at the tight tolerance. Neither rank wins universally.

Which dimension? OuterChart.active_size is the live prefix and CoordinateTables.active_size sums the per-member mask (outer_chart.py, outer_coordinates.py). The number of occupied differences is history length minus one. D7's relative cutoff applies to those dimensions. High confidence from the two targeted probes, public Engine calls and algebra. Preserve tight behavior.

**2026-12-28T21:19:04Z**

Confirmed with warm states built by normal parameter changes and Engine.step. The two fast public regressions fail on the original solvers. Host least squares now uses the active prefix. The fixed controller uses each member's active size and occupied differences for the same relative cutoff. Both retain rank 2 in the witness, with matching proposals, work within each controller, beliefs and certificates across widths. Both exhaust at 5 and certify P(z=1)=.5 with the analytic free energy at budget 7. No relaxation of root or trust checks.

D07 gives the construction. AGENTS.md now requires public tight vs oversized checks for size-dependent decisions. The separate one-trial difference before any Anderson mixing is tracked in cff-gyvd.

Validation — uv run pytest on mixed_controller, outer_failures, outer_coordinates and outer_gfe_formalism (64 passed), -m slow tests/test_mixed_controller.py (4 passed), hygiene/readme (16 passed), docs, tk dep cycle and git diff --check clean. uv run python tools/dashboard.py --run-suite passed all 4,178 tests in 390.114 s. Ready for review on #385.
