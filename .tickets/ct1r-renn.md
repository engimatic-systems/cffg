---
id: ct1r-renn
status: closed
deps: []
links: []
created: 2026-12-12T21:12:49Z
type: bug
priority: 1
assignee: coopwilliams
tags: [colony, studio, delta]
---
# Align DELTA hardening across Engine, Colony, Studio Run and Profile

## Why / Capability

Tier 1 audit 5.2 + 6.2. A point decision should mean the same thing when a
model moves from Engine to a population or to the Studio workstation.

- Put DELTA on two binary wires with priors (0.6, 0.4) and (0.3, 0.7), joined
  by an identity matrix. At 20 sweeps and tol 1e-6, Engine reaches (1,1) in
  five sweeps. Two Colony members both report infeasible after one. With
  diagonal 0.95 they oscillate to the budget. Hardening throughout reproduces
  both failures in Engine under sum and max.
- In `tests/test_agent_spec.py` use `_two_block_builder(past=0, steps=1, cards=(2,2))`,
  habit [0.6, 0.4] and DELTA on choice. At 20 sweeps and tol 1e-5 Studio Run,
  Profile and Trace give [0.273, 0.727], FE 1.5141. Engine gives [0, 1], FE 1.8326.

## Acceptance Criteria

1. Default Colony and Studio Run and Profile (cold and warm) use Engine's
   `harden_last` policy, half the budget rounded down for DELTA. Compare
   marginals, FE, status and completed sweeps against direct runs on the same
   state and settings, including both coupled cases and the saved Studio bundle.
2. Expose Colony's former behavior via explicit `harden_last=n_iters`
   (cff-wbhu §5.28). Match Engine for zero, intermediate and full hardening,
   short budgets and invalid values. Keep exact dispatch on non-DELTA models.
3. Trace keeps soft replay from the same initial state (`harden_last=0`).
   Show the effective policy in Studio results and saved provenance for each
   mode. Label soft decisions visibly in Trace (cff-djod, cff-5mf2).
4. Check float32/64, structural zeros, incompatible evidence, vacuous initial
   messages and a 10× batch. Preserve truthful per-member failure and exhaustion.
   A soft phase gives evidence time to propagate without guaranteeing convergence.

## Design & Guardrails

- Use **Runtime numerical or status invariant** and
  **Studio model editing & experiments** in `docs/architecture/README.md`.
  Share policy resolution (cff-iovq) across Engine, Colony and the Studio worker.
  Check host/JIT, single/vmap, ordinary and mixed GFE paths, flooding for
  DELTA and scheduled non-DELTA controls.
  Current/legacy checkpoints are N/A. Retain vectorized iteration.
- Extend `tests/test_exact_colony.py` and `tests/test_studio.py`.

## Notes

**2026-12-20T04:31:14Z**

Engine and Colony use one budget resolver. Studio saves the requested hardening budget and Trace labels soft decisions. Batch structure scoring explicitly retains its previous full hardening policy. Five focused delta/hardening tests passed across both precisions, including worker replays. Final dashboard gate at the stack tip.
