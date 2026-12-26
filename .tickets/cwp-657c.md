---
id: cwp-657c
status: closed
deps: []
links: [cap-toqt, cwp-wgcm]
created: 2026-12-23T21:00:28Z
type: task
priority: 2
assignee: coopwilliams
tags: [wave2, time]
---
# Advance persistent variables across unequal gaps and reset transient state without observing it

## Why / Capability

A model can retain a learned association, let one state decay through an
irregular interval and initialize a fresh transient state. Resetting one
variable must not amount to observing its previous value.

## Acceptance Criteria

- Start with a declared matrix_cat or finite transition_mixture menu. With
  s=2^(−Δ/h) use columns (1,0) and (1−s,s). For h=2 and prior .8 on state 1,
  gaps 1 and 3 yield .2, like gap 4 with no intervening observations or
  controls. Check identity at zero and reject negative gaps.
- Reset transient S with identical columns while retaining the joint of
  persistent X and parameter θ. If initially S=X, setting S freshly to zero at
  zero gap keeps P(X=1)=.8. Conditioning on old S=0 gives zero. Test gap plus
  reset with correlated parameters.
- Require zero incremental evidence cost and no new observation counts under
  pure normalized propagation. Resume on both sides of reset, deliver an
  informative observation, and verify next beliefs, signed terms, action and
  count ownership.
- Cover sparse, vacuous and contradictory messages, f32/f64, tiny and 100×
  gaps and repeated restarts. Document any gap underflow. Demonstrate the
  static graph first. Isolate a missing public variable-gap operation before
  adding machinery.

## Design & Guardrails

- Learnable or checkpoint feature and Runtime numerical or status invariant.
  Compare host/JIT, flooding/scheduled, single/vmap where supported and
  current/legacy reload.
- No domain clock or callback computes a posterior. The caller supplies
  elapsed time.

## Notes

**2026-12-23T21:00:29Z**

Is per-session dynamics a new rule? For a fixed half-life, no. Settles & Meeder Eq. 1 (https://aclanthology.org/P16-1174/) motivates the decay. The absorbing transition, independent reset and composition example are modeling choices verified by multiplication. High confidence for the stated discrete case.

**2026-12-26T07:57:32Z**

Folded into cwp-huea as a static-graph gap-and-reset recipe (no new engine rule required).
