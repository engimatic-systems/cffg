---
id: cff-03s5
status: open
deps: [cff-czln, cap-fffn, cwp-tw3w]
links: [cwp-d5o8]
created: 2026-12-14T21:52:30Z
type: feature
priority: 1
assignee: coopwilliams
tags: [reduce-limitations, hierarchy, learning, goals]
---
# Couple two-clock Hierarchy learning and child goal planning via extrinsic cavity messages

## Why / Capability

Keep a slow commitment active while new evidence can change the next child
decision. Audit what the child learned separately from what the parent already
knew.

## Acceptance Criteria

- Use cwp-tw3w on a controlled two-rate categorical model. Preserve joint
  context and state through rollover. Where context drives both dynamics and
  preference, derive the conditional or joint region explicitly. A detached
  marginal copied into a fixed goal is insufficient.
- Exchange only extrinsic likelihoods. Under all-missing or uninformative
  readings preserve prior odds for a fixed regime with normalized transitions.
  Test exact-zero priors without subtraction of infinities. Reverse context to
  flip the child decision and condition on the actual applied action.
- Verify cap-fffn with fully observed and late-credit cases. Compare joint
  beliefs, learner states, every signed term, next decision and failure status
  to a single explicitly unrolled Template with identical approximations. No
  planning message trains the filter.
- Check f32/f64, impossible evidence, vacuity, 10–100× longer periods,
  mid-period restart and a failed retry. Keep predictive planning scores
  separate from the realized observation ledger.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Learnable or checkpoint feature and Runtime numerical or status invariant.
  Extend hierarchy, hierarchy_model, hierarchy_goals and hierarchy_io. Reuse
  cap-toqt ordering. No imperative second coordinator.
- Verify host/JIT, flooding/scheduled on the unrolled graph and current/legacy
  archives. Single/vmap N/A for host Hierarchy. cwp-rvqi owns continuous
  coupling.
