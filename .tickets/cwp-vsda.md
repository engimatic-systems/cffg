---
id: cwp-vsda
status: in_progress
deps: [cap-d9ci, cff-831g, cwp-h6o0, cwp-rvqi, cwp-f4cu, cwp-4tox, cw-ao0e]
links: []
created: 2026-12-24T18:47:21Z
type: epic
priority: 2
assignee: coopwilliams
tags: [wave2, hybrid, qualification]
---
# Qualify closed-loop two-rate control with a learned switched plant and live goals

## Why / Capability

A slow commitment can stay in force when a fast measurement changes control
authority. Establish that the public combination works with learning and
restart. Qualifying each operation alone cannot demonstrate this.

## Acceptance Criteria

- From one serialized model couple a slow context to both preference and
  continuous dynamics. Hold a decision for 24 ticks. Include bounded fast
  controls, an optional informative sensor, a revealing on-time cue at tick
  eight, an override and a restart mid-hold. Require one public rolling path
  with no external inference or score correction.
- Use cwp-rvqi on the fixed-context control. With switching enabled, check
  small windows by independently enumerating switching paths and conditioning
  Gaussian states. Compare actions, posterior moments, pending and committed
  Dirichlet and MNIW credit, signed terms and status. Distinguish projected
  estimates, exact conditionals and the planning objective.
- Verify a kept and a revised commitment, restored keys, actual input, missing
  and duplicate readings, impossible and vacuous support, f32/f64, 100× ticks,
  failure rollback and bounded memory. Compare one-rate and shared-gain
  controls. Export and replay without a simulator.
- State separately whether delayed packets can be assimilated. A refusal must
  be atomic. A delayed replay claim also requires the cwp-9w2u trace on this
  model.
- Use four independent tool entrants for any scored control experiment.
  Keep the switched model identity and replay tests runnable alone.

## Design & Guardrails

- Runtime numerical or status invariant and Learnable or checkpoint feature.
  Verify host/JIT, flooding/scheduled on eligible references, single/vmap
  where batched and current/legacy restoration.
- No task-specific policy, environment or downstream success condition. Keep
  the categorical proof and baseline consumer trials independent.

## Notes

**2026-12-30T21:38:13Z**

Pre-code design check — Runtime numerical or status invariant and Learnable or checkpoint feature. Extend the existing GaussianPlanSpec by an optional named set of finite preview values at one DATA port. Score those alternatives with the normal solver at TerminationGate renewal. Recompute the fast primitive at each tick using only the applied option inside its interval. Reuse proposal receipts, serialized window pair, applied input, interruption, clock cursor and held recovery. No environment, controller rule, goal translator or new counter in src. Share vm/ticks publication between ordinary and conditioned updates. Resume deferred sufficient statistics before folding actual evidence, freeze deployed parameters for inference until phases.learn and validate both owners before installation. Validate current and legacy shapes, JSON, hash, scoping, restart, invalid inputs and readouts, host/JIT, scheduled/flood and mapped conditional references. Test actual bounded decisions, withheld support, sparse and vacuous readings, nonfinite/budget failures, conditional elimination and projected moments, signed ledger, f32/f64, long and 100× traces. Delayed packets remain unsupported. CFFG identity and replay only.

**2026-12-30T21:38:13Z**

Can conditional credit use deferred publication? Extract the vm/ticks.stage_learning publication loop. Keep scoring and the transition on committed parameters, fold into resume_learning(committed, cursor) only after all conditionals succeed and publish on phases.learn even at a missing boundary. Preserve exclusions, informative_counts, promotion and actual controls. Validate candidate deployment including on restore. Existing checkpoint owns cursor carry, empty in legacy. Sources agents/{gaussian_agent,regime_filter,_gaussian_agent_checkpoint,_rolling}.py, vm/ticks.py, core/clock.py. High confidence by inspection.
Can a slow choice stay fixed while control updates? Existing _choose holds the entire command, Execution(applied=option,primitive=u) needs caller choices and cap-d9ci used separate traces. Add a serialized finite binding for one plan DATA port. Score options by conditional free energies only at renewal, retain the applied choice in the existing TerminationGate interval and plan its fast action every tick. Separate option held vs command held. Restore the requested option, preview digest, feedback lock, actual primitive and interval atomically. Sources core/{clock,phases}, agents/{_rolling,gaussian_agent,regime_filter,_gaussian_agent_checkpoint}. High confidence by inspection.

**2026-12-30T21:39:26Z**

Conditional commits now score with the deployed bank and publish accumulated natural statistics at independent owner boundaries. Missing readings still trigger publication. 38 affected tests passed, then 5 focused checks including both precisions, restarts before independent deadlines, one observed event followed by two missing boundaries and the concentrated transition tail.

**2026-12-30T21:43:46Z**

The optional PlanOptions binding gives the named gate one DATA table. The agent scores every eligible value on renewal, then solves fast controls using the selected applied value alone. A v8 pending record preserves costs and selection and checks agreement against the active interval. Legacy plans omit the binding, preserving hashes and checkpoint versions. A test caught a held option labeled by its temporary row number. The public receipt now reports its gate index. 42 focused scheduling, option, hybrid and Gaussian regressions passed.

**2026-12-30T21:53:22Z**

Projected measurement audit — the boundary aggregates each signed conditional owner weighted by q(j,i), then reports regime_kl once against the entering mass × transition. Separate command terms use the conditional planning ledger. The 4, 8, 16 path reference matches through two ticks, then distinguishes a 4.16e-5 projected loss gap at three. A test-only archive with the two serialized windows and inputs reproduces every proposal, revision, receipt and published owner without a simulator. Stale packets are rejected atomically. The 24-tick on-time negative cue reversed the fast control while retaining the slow target until renewal. A one-rate version switched immediately. The same cue with shared gains taught the plant, left transition credit at zero and changed the renewal relative to a frozen plant. The opposite cue kept the choice. Four explicit slow comparisons passed. The 100-hold stress exposed cw-ao0e, now fixed at unchanged tolerance.
