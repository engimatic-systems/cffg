---
id: chgr-tnds
status: closed
deps: [chgr-6xdy, chgr-2y37, chgr-g6k8, cff-mlah, cff-nnzx]
links: []
created: 2026-12-13T04:35:46Z
type: epic
priority: 1
assignee: coopwilliams
tags: [hybrid, planning, reduce-limitations]
---
# Plan toward partial Gaussian goals across learning, rolling control and Studio

## Why / Capability

When reversing a destination reverses the best move, a controller should
respond even after learning from the move actually applied. At two steps,
the rolling fixture gives 50/50 for either destination while enumeration
reverses the preferred action. Studio can report convergence on the same
class of problem without answering the planning question.

This covers audit 3.1, 3.2 and the hybrid portion of 6.6. The specialized
chain planner and general graph inference serve different workflows.

## Acceptance Criteria

1. Use one rolling position-and-velocity controller with categorical pushes,
   a partial position target and learned dynamics throughout the first two
   checks. Plan from its serialized windows with live parameters.
   Equivalent Gaussian DATA and native BFE preferences give the same action
   law and absolute score. Compare against independent path enumeration.
2. Propose a command, apply a different one, observe, learn, replan,
   checkpoint, restore and replan. Load the same prepared planning snapshot
   in Studio. Compare its named action law, mode, status and objective with
   the rolling decision and direct planner call. Check both target directions.
3. Also exercise raw Engine.run. Recover the first-action switch
   on D3.3 and carry partial information through a branching graph where
   chain extraction cannot apply. Report irreducible information loss at
   the responsible factor. Never pass by pruning actions or ignoring goals.
4. Qualify exact and paired planning within their published domains. Surface
   eligibility changes after learning, including the 13-step case in
   chgr-jy7r. Keep planner scores distinct from ordinary inference BFE.

## Design & Guardrails

- Five implementation children gate delivery. Research chgr-jy7r and
  chgr-vm5m can proceed independently. Neither requires shipping a new solver.
  Contingent policy search and interval factors remain separate work.
- Follow the child change paths in `docs/architecture/README.md` for rule, runtime,
  learning, checkpoint and Studio changes. Compare applicable host/JIT,
  flooding/scheduled, single/batched and restored execution in both dtypes.

## Notes

**2026-12-20T04:38:49Z**

All five children are implemented. Tested live point updates with an applied override and both goal directions through Studio, and the thirteen-step budget refusal in rolling. Planner scores and ordinary BP remain distinct. Longer-horizon research stays separate.
