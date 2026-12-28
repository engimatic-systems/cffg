---
id: cff-gyvd
status: open
deps: [cff-547b]
links: []
created: 2026-12-28T21:11:55Z
type: task
priority: 3
assignee: coopwilliams
tags: [runtime, parity]
---
# Check when near-duplicate trust trials affect more than work

A sparse scheduled sensor can evaluate one extra trial after padding. Both
layouts certify the same root. Establish whether a rounded difference in
the first step can also change a meaningful decision before changing policy.

## Design

Runtime numerical or status invariant. Start with _rank_model("auto") in
tests/test_mixed_controller.py and float64 init_state. In slots s.slot1,
z.slot0 and x.slot1 set log messages [0,v] for v = NEG, −b/2 and b
respectively, b = 3.064264763897208 − 68 eps. Compare outer_coordinates
6 and 256, 5 iterations, tol = 1024 eps, compute_root_gradient=True.
Five active rows. On CPU the host's first fixed-point step matches the
selected step exactly at 6 and differs by 2.78e−17 at 256. Both host and
compiled use 8 vs 9 trials and accept once. This precedes Anderson mixing.

Check np.array_equal in vm/outer.py and the exact difference mask in
vm/outer_fixed.py. Preserve diagnostics, trust and FE checks. Do not
introduce an arbitrary tolerance to combine distinct candidates.

## Acceptance Criteria

Compare work, status, residual, ledger and beliefs with reachable warm
states, single and permuted batches, host/JIT, scheduled and flood where
admitted. Cover sparse and vacuous support, invalid inputs, f32/f64 and
10–100× reserve. Characterize roundoff against the active solve. Record
a work-only result if appropriate. Require evidence of a decision change
before altering trial selection. Current/legacy N/A for a stateless probe.
