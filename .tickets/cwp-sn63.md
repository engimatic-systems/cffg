---
id: cwp-sn63
status: closed
deps: []
links: [cwp-9w2u]
created: 2026-12-23T20:50:50Z
type: task
priority: 1
assignee: coopwilliams
parent: cap-d9ci
tags: [learning, time, wave15]
---
# Distinguish predicted rollovers from evidence for learning

## Why / Capability

A slow boundary counts a completed interval. Its new destination may still be
entirely unobserved. Copying this forecast to a learner would create
confidence without data.

## Acceptance Criteria

- Extend D16 with joint source, applied action and destination
  responsibilities. Separate a filtering estimate at tick t, an estimate
  conditioned through a declared later cutoff, and the irreversible learner
  commit. Freeze kernels within the reference window. Derive the terms that
  can be aggregated conditional on endpoints.
- Start at 0. Request HOLD but apply PROBE, giving a fair next bit. Miss the
  reading. COPY the bit and see 1 with probabilities (.1,.9) given (0,1).
  Require F = log 2, PROBE credit .5 filtered vs .9 smoothed, diagonal COPY
  counts (.1,.9), zero HOLD and first-sensor counts.
- With known source and Beta(1,1) transition, no destination evidence leaves
  variance 1/12. Adding (.5,.5) gives 1/16 and must fail this control. After
  the cue the exact law is .9 Beta(2,1) + .1 Beta(1,2). Identify any
  fractional-count projection and quantify its predictive error.
- Compare every term to exhaustive paths on small windows. Test exact zeros,
  missing or contradictory cues, vacuous inputs, f32/f64, and 10–100× longer
  runs against a bounded recursion. State bias and storage for the chosen lag.

## Design & Guardrails

- Runtime numerical or status invariant and Learnable or checkpoint feature.
  Check host/JIT and flooding/scheduled reference parity. Single/vmap and
  current/legacy N/A for derivation. cap-fffn owns persistence.
- See hierarchy_kernel.rollover and Hierarchy.parent_statistics. Do not change
  an existing diagnostic into training data.

## Notes

**2026-12-23T20:52:12Z**

When is an update earned? A rollover predicts T(r′|r)q(r) before new evidence. Endpoint-conditioned additive statistics permit delayed attribution with frozen kernels. See hierarchy_kernel.py rollover, D16 and Cappé §2.2 Prop. 1 (https://arxiv.org/abs/0908.2359). High confidence for the frozen model. An online parameter projection requires its own error check.

**2026-12-27T09:51:09Z**

Pre-code design check — Runtime numerical or status invariant and Learnable or checkpoint feature. Extend D16, testing its own child_message/parent_message reverse conditionals on applied kernels against exhaustive independent paths and a cold build_rollout, including auto/flood, eager/JIT, exact zeros, f32/f64, conflicting and missing cues and 100× ticks. No IR/Arena/Engine changes or second runtime. Single/vmap and current/legacy N/A to this derivation. Leave Hierarchy diagnostic accumulators unchanged and persistence to cap-fffn.
Research — How does endpoint credit cross a slow prediction? Retain the fast coordinate through reverse rollover and test informativeness per owner before pooling. hierarchy_kernel.rollover and hierarchy.parent_statistics show prediction loses that conditional. Compare native tm axes [dest,source,action] as in test_b_learning plus the seven terms separately. Learnables._update and vm/ticks.stage_learning fold contributions before publication, so unresolved events need separate ownership, never an ordinary deferred count. High confidence from the three local probes and direct inspection. Fractional Beta projection underestimates the next two-success probability by 3/400.

**2026-12-27T10:00:04Z**

D16 now derives the conditional count recursion and applied-action law, separates filtered, smoothed and committed quantities and quantifies cutoff and Beta projection error. The one-tick cutoff misses a .4 change when an exact-copy cue is delayed one more tick. Frozen diagnostic summaries remained constant size through 200 ticks. A changing source posterior can leave the destination score exactly zero. Keep the fast coordinate through rollover. cap-fffn implements earned publication.
37 focused tests passed (eager/JIT, explicit native two-pass/flood and exhaustive, f32/f64, missing, source-only, impossible). uv run python tools/dashboard.py --run-suite 4080 passed in 350s. No production changes.
