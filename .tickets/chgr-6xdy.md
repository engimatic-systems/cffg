---
id: chgr-6xdy
status: closed
deps: [chgr-m5hj]
links: []
created: 2026-12-13T04:35:46Z
type: bug
priority: 1
assignee: coopwilliams
parent: chgr-tnds
tags: [hybrid, planning, rolling, checkpoint]
---
# Use hybrid planning for rolling decisions and learn from applied actions

## Why / Capability

Audit 3.1. With equal habits, horizon two and targets −2 and +2, the hybrid
fixture in tests/test_hybrid_rolling_agent.py assigns action 0 probability
0.5 for both. Enumerating four paths gives 0.264678 and 0.735322. The rolling
agent currently uses ordinary inference even on supported planning chains.

## Acceptance Criteria

1. RollingAgent.from_gaussian_bundles uses plan_hybrid by default for eligible
   hybrid chains. Bind carried moments, current learned points, preview DATA
   and lowered goals. Read the declared action. Compare horizons 1–3, both
   targets and float32/64 with enumeration. Test a 10× longer paired case.
2. Exercise MAP and seeded sampling. Repeated propose samples once. Apply
   a different command, filter with Engine.run and update only observed
   sources once. Verify missing feedback, retries and unchanged preview
   statistics. Match an independent filter and next plan after learning.
   Extend tests/test_gaussian_rolling_goals.py alongside the hybrid fixture.
3. Restore before and after feedback. Preserve pending command, RNG, mode,
   budget, score provenance, goal progress and learned state. Check legacy
   compatibility explicitly. Preserve affine control and other valid windows.
4. Recheck dispatch every tick including the 13-step case in chgr-jy7r.
   Test zero-support actions, invalid inputs, exact cap, paired exhaustion
   and nonfinite results. Respect raise/hold, identify held decisions and
   never silently fall back to an ordinary marginal or alter the model.
5. Document the default, explicit compatibility path and failures in README
   and ARCHITECTURE. Reduce rolling restrictions in LIMITATIONS S1d.

## Design & Guardrails

- docs/ARCHITECTURE.md **Learnable or checkpoint feature** and
  **Runtime numerical or status invariant**. Follow gaussian_agent.py, rolling goal
  layouts, Learnables and _gaussian_agent_checkpoint.py (cff-wdhj).
- Distinguish exact negative log evidence, paired variational free energy
  and filter BFE. Verify the same prepared state through the public planner.
  Exercise host/JIT and scheduled/flooding filter paths where supported.
  Single-agent control makes vmap N/A. No incoming message rule changes.

## Notes

**2026-12-16T08:09:25Z**

Rolling selector chains now recheck current dynamics and budget every tick. Exact negative log evidence, paired variational FE, ordinary BP and explicit holds are identifiable. Version 4 captures provenance and settings, with planner=bp for legacy versions 2 and 3. H1–3 match independent enumeration. H10 changes paired to exact after learning, including both fresh-process restart cuts. H13 exceeds 4096 paths after an applied override and fails or holds without consuming another sample. 21 focused checks and 3765 dashboard tests passed in 686.1s. cff-o339 tracks runtime. Remaining robot integration uses cff-ic9i.
