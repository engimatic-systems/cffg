---
id: cap-d9ci
status: in_progress
deps: [cff-7i74, cff-03s5, cwp-ploz, cwp-723z]
links: [cap-wy3h, cwp-184a]
created: 2026-12-23T20:09:47Z
type: epic
priority: 1
assignee: coopwilliams
tags: [time, wave15]
---
# Wave 1.5 · Give model components a common notion of time

## Why / Capability

Holding a destination must allow sensing to continue. A model author can
choose which components are due, which action stays in force and which
parameter is updated, with one replayable account of what happened.

## Acceptance Criteria

- Replay the existing single-rate API unchanged. No clock vocabulary is
  required for models that only need one tick.
- Demonstrate two independent rates, two siblings and an interrupted option
  with a held action, missing data and restart at a nonzero phase.
- Discharge cap-toqt, cap-fffn, cff-03s5, cap-ttwq, cap-t93p and
  cff-7i74 against unrolled reference graphs. Use cwp-tw3w for the facing
  preference and cwp-sn63 for credit. Run cwp-ploz with both topologies.
  Use cwp-723z to restore the same logical phase in both rolling families.
  Check common ownership on a controlled Engine graph outside Hierarchy.
  General interior substitution and hidden hazards can proceed separately.
- Report agreement of beliefs, consumed observations, parameter statistics,
  applied commands, signed FE terms and failure status. Document where an
  approximation begins. A combined application score is never a graph BFE.

## Design & Guardrails

- D16 and the existing Hierarchy are starting points. Maintain one source
  of causal ordering. The numerical message scheduler remains independent.
- Downstream callers (Aelfrice/FGBench) own environment policies and agent
  wiring. No LLM callbacks, sleep loops or domain-specific runner in the
  mathematical package.
- Architecture change-paths and duplicated surfaces are assigned to each
  child. Epic-only changes to execution are N/A.
- Close on executable proof and updated capability matrix. The optional
  wider-clock experiment cap-a2pw is a separate Wave 2 decision.

## Notes

**2026-12-27T11:28:00Z**

Pre-code design check — Exit proof only, zero production code. Reuse the scheduled and unclocked public paths, existing two-rate fixture, independent elimination, affine reference and replay helpers in tests. Show a 24-tick regime with a cue at 8, then a held option with interruption, sibling rates, topology controls and restart at a nonzero phase. Compare explicit applied records, solver and inference status, owners, parameter states and signed terms. Keep planning, observation and application scores apart. No new language, compiler, engine, scheduler or scenario shipped in src.

Children own execution paths. Recheck host/JIT, flood/scheduled, single/vmap, current/legacy and f32/f64 via their proofs and the integrated trace. No change to any duplicate execution surface. No downstream experiment or memory adoption decision belongs to this exit.
