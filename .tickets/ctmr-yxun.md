---
id: ctmr-yxun
status: closed
deps: []
links: []
created: 2026-12-13T05:01:32Z
type: bug
priority: 1
assignee: coopwilliams
parent: ctmr-wqr8
tags: [map, traceback, csp]
---
# Trace one coherent MAP assignment through ordinary and constrained trees

## Why / Capability

Audit 5.1. Each maximizing edge label belongs to some best solution. The
labels need not belong to the same solution. Replace independent argmax
decoding on max-product forests with deterministic conditional traceback.

## Acceptance Criteria

1. Root each component. Choose an optimal root configuration, then choose
   each factor's remaining labels jointly, conditioned on the selected
   parent label. Document a stable tie order. Preserve all max-marginals.
2. Check both symmetric matrix_cat cases in ctmr-wqr8. Set `w=float32(0.9)`
   and `z=nextafter(w, float32(1))`. With uniform priors and conditional rows
   `[[1-z,w],[z,1-w]]` indexed by y then x, recover the unique (x,y)=(0,1).
   Both probability readouts round to 50/50. Select in log space.
3. For three uniform ternary priors on alldifferent return a permutation.
   For three uniform binary priors on exactly_k with k=1 return one set bit.
   Both currently decode to all zeros and diverge under mixed and flood.
   Cover at_most_k, sparse tables, equality fan-out, transition mixtures,
   registered max kernels and disconnected components with clamped DATA.
4. Compare with enumeration in float32/64 including exact zeros, vacuous
   leaves, empty support, rebinds and warm starts. Scale the 100-step
   Viterbi test 10×. Measure time and space at increasing factor arity.
5. Derive the recursion and tie contract in `docs/derivations/` and update the
   `decode` docstring. Extend `tests/test_csp.py` and `tests/test_schedule.py`,
   including the current tie-free schedule check.

## Design & Guardrails

- `docs/architecture/README.md` **New factor or rule family** and **Runtime numerical
  or status invariant**. Trace through schedule.py, kernel_bindings.py,
  rules.py, csp.py and readouts/discrete.py. Recognize acyclic factor
  components including hard factors, independently of schedule.kind.
- Store maximizing tuples or recompute conditional choices from inward
  scores. Retain subset/count dynamic programs and sparse support. Avoid
  dense expansion of structured constraints. Require linear cost in tree
  size for fixed local factor sizes. Keep sum-mode marginal decoding intact.
- Exercise two_pass, mixed and forced flood, host/JIT and single/vmap.
  Keep per-state choices isolated across members and parameter updates.
  Rebuild from current bundles. Legacy checkpoint fields are N/A.

## Notes

**2026-12-20T04:38:49Z**

Research question — can the current arena support independent traceback? Yes. Group and constraint scatter slots give incidence. Live registered potentials support dense rows, while subset/count reductions and table rows keep hard constraints compact. Preserve native support before exact addition and condition equality components on hard DATA. Sources include kernel_runtime.py, ledger.py and observed_hubs.py. High confidence from code inspection.

**2026-12-20T04:41:11Z**

Conditional traceback uses exact sums of stored log values, live support, subset and count DP. 15 focused checks passed plus the opt-in 1000-step Viterbi case. Warm host all-different arities 3/6/9 took 0.48/2.94/44.52 ms with 7209/31628/228985 peak traced Python bytes. Next comes independent certification.

**2026-12-20T16:37:32Z**

PR #339 review found a repeated variable in two roles of one factor. An active self-loop must use cyclic decoding, while a singleton clamp fixes both roles and permits exact traceback. Check the public decode and diagonal energy in both precisions. This is the same host forest check for all schedules. No new kernels or numerical thresholds are involved.

**2026-12-20T16:39:03Z**

Fixed #339 by rejecting duplicate active wires before constructing forest adjacency. Singleton clamps still admit exact traceback and score the diagonal entry. A column-normalized self-loop with damp=0.5 decoded the wrong label before the fix in float32 and float64. Both regressions and 57 selected CSP and schedule tests now pass. D21, documentation checks and dependency checks are current. The integrated gate runs at the stack tip.

**2026-12-20T20:37:53Z**

Docs review #339 aligned D21 with D20, including the index link, four summary fields and code and test anchors. Checked the table fields and ran the docs, six hygiene and README tests, dependency and diff checks successfully.
