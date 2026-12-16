---
id: cff-ic9i
status: closed
deps: [cff-94mg, cff-0a1g, cff-tn98, cff-zndo, cgir-01n4, cgir-9sok, chgr-6xdy, chgr-g6k8, cff-y4dd, cff-al0s]
links: []
created: 2026-12-14T21:50:53Z
type: epic
priority: 1
assignee: coopwilliams
tags: [reduce-limitations, robot, hybrid, bounded-control]
---
# Qualify adaptive robot control across hidden regimes, learned affine plant, active bounds and dropouts

## Why / Capability

Open PR #300 chooses discrete pushes while PR #298 bounds continuous commands;
neither proves that one closed-loop agent can combine a hidden regime (`1.4`),
an in-place learned controlled plant (`1.3`), active continuous actuator bounds
(`2.2`–`2.4`) and multi-step partial-rank goals (`3.1`) across dropouts and
checkpoints, or defines Decision 3's warned solver-fallback contract.

## Acceptance Criteria

1. Integrate and qualify one 2D `[position, velocity]` robot solved through
   coupled `Engine.run` with an additive-effect or switching-sensor hidden
   regime, one MNIW-learned `gaussian_affine` controlled plant, active in-graph
   EP actuator bounds (`cgir-01n4`/`cgir-9sok`), and shared-subspace partial
   position goals (`chgr-g6k8`). Keep bilinear switching $A_s x + B_s u$ outside
   this milestone.
2. Prove (a) a sensor reading shifts the continuous command via hidden-regime
   belief, and (b) tightening a future actuator bound shifts the first command.
   Score a small horizon against an independent numerical reference so two
   equally blind runs cannot pass.
3. Execute an end-to-end episode with destination reversal, post-proposal
   command override, a full-row sensor dropout, and mid-episode checkpoint and
   restore right after a proposed command. Require uninterrupted and restored
   runs with identical PRNG keys to match on filtered beliefs, carried
   correlations, learned statistics, next action law, feasibility, score and
   random stream in float32 and float64.
4. Enforce Decision 3's **problem-preserving fallback contract**: automatic
   warned solver switches must preserve bound `DATA`/masks, hard support,
   actuator bounds, requested BFE/GFE objective and boundary factorization,
   recording `(requested_mode, effective_mode, approximation, reason)` across
   Studio and restart. Demonstrate one valid solver fallback, one case where
   every alternative would drop a hard bound (failing closed before applying a
   command), and—on a separate `chgr-jy7r` categorical-push switching fixture
   where learning one branch exposes $8{,}192 > 4{,}096$ live paths (since the
   bounded continuous robot shares one affine plant)—the two-tick `H=13`
   post-learning dispatch transition.
5. Update `README.md`, `docs/ARCHITECTURE.md` and `docs/LIMITATIONS.md`.

## Design & Guardrails

- Change-path rows: **Runtime numerical or status invariant** and **Learnable
  or checkpoint feature** across `engine.py`, `gaussian_agent.py` and Studio
  run metadata. Dedicated regressions remain mandatory for non-robot defects.
- Duplicated execution surfaces: compare `host/JIT`, `flooding/scheduled`,
  `single-instance/vmap` (3-member permuted `Colony` isolation check) and
  `current/legacy checkpoint` restore parity.

## Notes

**2026-12-16T09:43:48Z**

Qualified the switching-sensor robot in examples/adaptive_robot.py. Changing only regime weights changes the command. Tightening the future range moved the command from 0.268676 to 0.295492. Across all three bands in float32/64, absolute errors vs 48/80-point tensor quadrature stayed below 0.00116 in action and 0.0111 nats in score. Both slow interventions passed including exact restart of pending dispatch, action moments, MNIW, correlations and RNG. CLI, Studio, Colony permutation, hold refusal and H13 dispatch passed. The two integration defects have standalone regressions in cff-y4dd and cff-al0s. Full dashboard passed 3802 tests in 709.176 s after fixing the result comparator. Runtime work remains cff-o339. The score is approximate, with no general evidence bound. Bilinear mode-specific plants remain cff-831g.
