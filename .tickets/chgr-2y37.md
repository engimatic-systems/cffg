---
id: chgr-2y37
status: open
deps: [chgr-m5hj]
links: []
created: 2026-12-13T04:35:46Z
type: feature
priority: 2
assignee: coopwilliams
parent: chgr-tnds
tags: [hybrid, planning, studio]
---
# Expose hybrid goal planning and its objective in Studio

## Why / Capability

Audit 6.6, hybrid control. Studio Run reports action 0 at 78.69% for both
destinations in the two-step D3.3 example. The exact planner on those same
inputs switches from action 0 at 98.87% to action 2 at 97.02%. A modeler
needs to request and inspect the plan from the bundle already open in Studio.

## Acceptance Criteria

1. Add an explicit hybrid planning operation to the browser and command API.
   Bind the exact revision, bundle, learned points, observations and goals.
   Support auto, exact and paired options with the public planner's budgets
   and clique widths. Preserve existing Run, Trace and Profile behavior.
2. Reproduce both D3.3 targets after import. Compare named action marginals,
   first choice, support, mode, path count or sweeps, termination and score
   with Engine.plan_hybrid. Show exact log evidence only when available.
   Label paired free energy and expose its convergence trace.
3. Open a prepared rolling snapshot with the carried prior and updated
   learner points. Match its plan. Replay after editing the target.
   Verify old results still identify their own inputs. Exercise
   equivalent DATA and BFE preferences, float32/64, exact zeros and a 10×
   longer paired plan. Match direct results within dtype-aware tolerances.
4. Show unsupported topology, improper parameters, budget overflow, exhausted
   solves and numerical failures without a successful action recommendation.
   Check cancellation and stale revisions. Never substitute an ordinary run.
5. Add a runnable README example, update ARCHITECTURE and narrow Studio
   LIMITATIONS. Keep paid-cue contingent policies explicitly separate.

## Design & Guardrails

- docs/ARCHITECTURE.md **Studio model editing and experiments**. Follow
  studio/server.py, worker.py, browser controls, results and persisted
  artifacts. Extend tests/test_studio.py with worker and UI checks (cff-djod).
- Use the same host API on both schedules. JIT/vmap, legacy agent checkpoints
  and incoming message handling are N/A. No new planner or duplicate math.
