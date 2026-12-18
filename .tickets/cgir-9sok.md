---
id: cgir-9sok
status: closed
deps: [cgir-zmb5]
links: []
created: 2026-12-12T20:46:05Z
type: feature
priority: 1
assignee: coopwilliams
parent: cgir-a7rb
tags: [gaussian, agent, studio]
---
# Run interval observations and bounded decisions through rolling agents and Studio


## Why / Capability

A user should be able to run a saved bounded controller in Studio, resume it
as a rolling agent, and feed back the command actually applied. A sensor that
reports a range should be usable in the same graph as a Gaussian state.

## Acceptance Criteria

1. Use the cgir-zmb5 fixture through the public rolling and Studio APIs.
   Admit the new constraints on augmented vector states and a learned sensor.
   Exercise a changing interval reading, a box goal and bounded actions in a
   multi-step plan. Integrate the nonlinear case with cgir-01n4 at epic qualification.
2. Apply the declared bounded mean only after convergence. Verify that moving
   a later bound changes the first decision. Preserve the actual applied
   action, learned counts, pending decision and restored next tick. Failed
   solves must not silently execute, clip or advance learning.
3. In Studio verify import, edit, rendering, save, reload, Run, Trace and
   Profile. Match native status, action, beliefs, energy and resource
   accounting for equivalent settings. Expose the approximation and any
   trace differences. Include multiple sensors and a discrete selector.
4. Check absent evidence, contradictory and malformed ranges, narrow tail
   events and long sequences in float32/64. Test 15 coupled actions and
   10–100× the small fixture. Preserve the last valid state on bad input.
5. Reduce the rolling and Studio caveats in `docs/LIMITATIONS.md`. Update
   README recipes, API descriptions, ARCHITECTURE and relevant docstrings.
   Keep independent limitations of the exact interval worker (cmw34-mxyy),
   specialized hybrid decisions and contingent policies visible.

## Design & Guardrails

- Change paths are Studio model editing and experiments, Learnable or
  checkpoint feature, and Runtime numerical or status invariant. Check
  browser/API, isolated worker, plan/filter, and current/legacy model and
  checkpoint identity. Reject incompatible state before mutation.
- Compare host and compiled inference with matching schedules. Separate
  flooding/scheduled and single/vmap kernel implementations are N/A in these
  consumers. Reuse the engine checks in cgir-01n4 and the ordinary ledger.

## Notes

**2026-12-16T07:11:29Z**

Rolling windows accept projected restrictions and sensor ranges. Only certified tilted actions can execute. Applied feedback and learner counts survive restore. Studio supports range inputs, isolated Run, Trace and Profile. The checked example prints 0.18859857 and 0.17141712 in f32. Passed five controller checks including 15D and selector, two 20-tick streams (f32/f64), isolated Studio job parity, 43 focused regressions after fixing a logical input name, docs and browser help (Playwright 1.63). Trace replays budgets. No changes to the exact interval worker, specialized planner or contingent policies. Combined full gate follows with rank qualification.

**2026-12-18T05:52:25Z**

PR #315 re-review. Reproduced both Studio findings in five failing regressions. 046100e1 follows retained Gaussian coordinates across permutation, plate edits and resizing, and rejects removal of referenced components. A reload after each of five edits kept BFE at 1.0970665 nats. 738f58df checks explicit and saved ranges at worker precision before enqueueing. A null endpoint represents an open tail, a whole null reading is missing, and integer endpoints retain their tape digest. Passed 51 focused tests, both isolated Studio tests, Chromium help, and 3,778 default tests on four workers in 693.01 s. Runtime remains tracked in cff-o339. Ready for re-review.
