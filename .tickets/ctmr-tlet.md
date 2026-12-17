---
id: ctmr-tlet
status: closed
deps: []
links: []
created: 2026-12-13T05:01:32Z
type: bug
priority: 1
assignee: coopwilliams
parent: ctmr-wqr8
tags: [map, ledger, support]
---
# Score forbidden discrete assignments as impossible and distinguish empty support

## Why / Capability

Audit 5.1. With two independent uniform binary priors and a matrix_cat
link whose only positive entries are off diagonal, scoring (0,0) returns
about 1e30. That is a finite number, so the current objective check passes
a forbidden tuple. Both off-diagonal assignments are feasible.

## Acceptance Criteria

1. Score supplied assignments directly from live factor parameters. A
   forbidden entry in a categorical, matrix, transition or registered
   discrete potential yields positive infinity, as do failed equality,
   table, count and alldifferent indicators. Preserve factor attribution.
2. In the binary case score (0,1) at log(4) nats. Change the diagonal to
   0.1 and verify (0,0) now has finite energy −log(0.025). Exercise changed
   parameters without recompilation, sparse tables and shared factors.
3. Keep candidate rejection distinct from proof of empty model support.
   An impossible candidate alone cannot establish INFEASIBLE. Reject NaN
   and invalid arithmetic separately. Preserve the public max-mode BFE guard.
   Verify that each rejected tuple identifies the offending factor.
4. Compare float32/64 and a 10× longer factor chain. Include exact log
   zeros, extremely small supported masses, a vacuous boundary and a
   contradictory clamp. Never threshold a score by magnitude to infer support.
5. Extend tests/test_ledger.py and tests/test_iteration_checks.py. Document
   impossible assignment scores and model feasibility in README,
   docs/ARCHITECTURE.md, docs/LIMITATIONS.md and the ledger contract.

## Design & Guardrails

- Follow docs/ARCHITECTURE.md **Runtime numerical or status invariant**.
  Check ledger.py assignment_energy, execution/support.py, discrete_potential
  and constraint parameters. Classify the exact NEG sentinel in its native
  dtype before summation. Preserve current registered factor semantics.
- Keep explicit assignment scoring independent of message decoding. Enforce
  bound DATA in the state-aware validation path. Score each factor once.
  Compare host scoring and JIT support checks, scheduled/flooding and
  single/batched calls. No iterative update or checkpoint format change.
  Incoming message propriety and legacy decoding are N/A for this scorer.

## Notes

**2026-12-16T05:00:59Z**

Live assignment scores now report per-factor costs and conflicting DATA. Forbidden candidates reject with +inf. Invalid computations yield NaN. Independent tied modes can still fail certification until ctmr-yxun. Focused ledger, iteration checks, CSP, constraint DATA, registered kernels, hygiene and README passed (99). Documentation checks, dependency cycle and diff checks passed. Full suite follows on the stack.

**2026-12-17T17:21:14Z**

PR 307 review. Check all external DATA entries for NaN and positive infinity while preserving native log zeros, reject both Boolean label types, and score individual D19 tuples from live compact parameters. Compare to small dense potentials, sparse rows and large 17/33-parent fixtures in float32/64. Follow the runtime numerical invariant and registered factor rows for the host ledger. Message updates, schedules, solver limits and checkpoints are unchanged.

**2026-12-17T17:38:56Z**

Addressed all three PR 307 findings in 3b8860a9 and 27dbc9b7. Invalid DATA has named attribution and NaN precedence. Boolean labels fail consistently. D19 kernels read only the selected parent columns. Wide regressions forbid Cartesian reads. CPU float32 first / median 20 more scores were 353 / 0.685 ms for 17-parent Noisy-MAX and 255 / 0.585 ms for 33-parent additive logits, with 64 child states. Passed 103 focused cases, two slow ones, docs and cycles. Dashboard 3683 passed and two optional Studio skips in 606.292 s. All 11 Studio tests passed after installing extras. JIT of the small reference tables cut two 6 s checks to about 1.3 s each locally. Remaining timing work is cff-o339. A local integration with #311 preserved clamp attribution and passed 25 targeted cases. Reconcile the ledger there when restacking.
