---
id: cpgh-81gw
status: in_progress
deps: [cpgh-tday]
links: []
created: 2026-11-28T05:19:01Z
type: feature
priority: 2
assignee: coopwilliams
parent: cff-xa6z
tags: [needs-cooper, partial-goals]
---
# Decide whether to implement a bounded partial-goal planning method after the retained-fixture comparison

Cooper authorized a comparison only. A new planning algorithm or factor binding changes the approximation, supported input geometry and interpretation of its energy. The retained comparison and proposed measure must be reviewed before implementation.

## Design

Read cpgh-tday, including the exact path reference, projected prediction and concrete failure cases. If Cooper chooses a candidate, specify its input and fallback semantics, messages and a consistently derived energy, source precision, schedules, statuses and serialized admission. Keep the current rule available. If no candidate is chosen, retain the documented scope and record that disposition.

## Acceptance Criteria

Record an explicit decision after comparison. Production work needs a sound joint ledger and exact-reference cases, including sparse control support, rank changes and genuine f32. A negative comparison or decision to retain existing behavior closes the proposal without a runtime change.


## Notes

**2026-11-28T05:20:06Z**

Dependency direction: cpgh-tday exact/approximate comparison --> cpgh-81gw separate review of any runtime proposal. Waiting for an explicit post-comparison choice from Cooper. The authorization for cpgh-tday is not authorization to ship even an opt-in runtime.

**2026-11-28T18:05:48Z**

Cooper approved the two-step correction and asked for broadly useful backward destination machinery. Use the same serialized CFFG, live point parameters and bound goal DATA through Engine.plan_hybrid. Keep the existing iterative assumed-density inference API available. For a short chain with independent controls and proper Gaussian noise, retain a separate backward likelihood for every supported action sequence, its normalizing constant and its flat directions. Sum the weighted likelihoods at the initial belief. Publish every action marginal and the exact goal evidence with its conditional energy and discrete entropy terms. The user can control the supported path budget. Exceeding it or encountering unsupported geometry must fail explicitly.

Acceptance includes both final destinations against all nine paths, normalized absolute scores, exact zero action support, a true float32 caller, rebinding and restored bundles, dimensions or goals that span some, all or none of state space, and a state-dependent comparison with no shared fixture naming assumptions. Host double accumulation acts on the represented inputs. The method is an explicit host calculation on a single compiled State. Flooding and scheduled Engine construction use the same readout. It requires no seeded approximate messages, JIT/vmap kernels, new stored State or schema. The nearest change paths are public inference/readout and runtime numerical or status invariant. The existing mixture BP ledger and its engine/BFE tests remain its owners. The oracle for the distinct exact path ledger is the full joint Gaussian observation density for each action sequence.
