---
id: cff-7i74
status: open
deps: [cap-t93p, cap-fffn]
links: []
created: 2026-12-15T06:04:11Z
type: feature
priority: 1
assignee: coopwilliams
parent: cff-4ya5
tags: [gamer-roadmap, nethack, hierarchy, options]
---
# Account for observed completion, interruption and timeout on the same tick

## Why / Capability

A held command can finish normally, be interrupted by an external decision or
time out. The learner needs one unambiguous record of what ended and why.

## Acceptance Criteria

- Admit declared observed binary endings and externally applied stops on a
  shared grid. State which events provide evidence, which advance the parent
  transition, and which censor an attempt. Resolve expiry, override and
  observed success on the same tick once, including after retry.
- Compare 1–17 tick options and a 50-tick hold against a product-state
  unrolling with explicit elapsed time. Preserve joint regime and state during
  holds. Verify parent odds, applied actions, pending statistics, all ledger
  terms and the next due decision. Never count an interruption as a success by
  default.
- For hazard .25, observed survival through two checks contributes .5625,
  natural termination on check two contributes .1875, and an external cutoff
  before check two after one survival contributes .75. Declare any informative
  stopping mechanism. Do not invent a hazard observation on a forced stop.
- With prior .5 on danger and a 90% accurate binary alarm, stop exactly
  when it fires. STOP implies .9 danger probability and F=log 2. A copied stop
  flag and a later report of the same alarm leave both unchanged. A forced
  STOP independent of the alarm initially leaves .5. Count one applied
  transition and zero hazard checks if the stop preempted the check.
- Test impossible ends, exact-zero transitions, missing observations, f32/f64,
  100× holds, an aborted last commit and restore before and after expiry.

## Design & Guardrails

- Use cap-ttwq with D16 and Hierarchy as references. Aelfrice supplies
  domain events. cwp-7sud handles unobserved endings. cff-464o handles
  external suspend and resume.
- New IR field, Runtime numerical or status invariant and Learnable or
  checkpoint feature. Verify host/JIT, flooding/scheduled on the oracle,
  current/legacy checkpoints and single/vmap on batched Engine paths.
- Use one cap-ttwq transition for controlled Engine templates, both
  rolling families and the dense Hierarchy oracle. Run the same end
  trace off the dense path. cwp-t43s extends it to sparse control.

## Notes

**2026-12-24T18:47:16Z**

Can event IDs deduplicate a safety override? No. Distinct ports can share an alarm. With two independent positive sensors the posterior instead rises to 81/82. Direct Bayes enumeration checked against Aelfrice 36b8bea tests/test_override.py on bc4868af in both precisions. High confidence on the observation law. Tick ownership still needs proof.
