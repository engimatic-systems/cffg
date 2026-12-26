---
id: cap-fffn
status: open
deps: [cap-toqt, cwp-sn63]
links: []
created: 2026-12-23T20:09:47Z
type: feature
priority: 1
assignee: coopwilliams
parent: cap-d9ci
tags: [time, wave15, learning]
---
# Commit two-rate transition statistics once at their declared boundaries

## Why / Capability

A journey provides many motor observations but at most one slow transition.
Learn at two rates without counting an unobserved destination as a label.

## Acceptance Criteria

- Use cwp-sn63 on realized fast commands and joint states. Track due, pending,
  committed and censored statistics by owner and evidence cutoff. Freeze
  parameter versions for each window. Replanning cannot train. Persist pending
  summaries, phase, masks and parameter identity.
- For period two and three fully observed moves including the slow
  destination, prove three fast commits, one slow commit and the right
  incomplete period. Withhold the destination, then reveal it. Check exactly
  when the contribution changes from pending to final. Never update a sensor
  from missing data.
- Compare the late cue, all-missing and observed cases with an unrolled model
  using the same update law. Report filtered vs smoothed differences and any
  parameter projection separately. A later cue is distinct from out-of-order
  delivery (cwp-9w2u).
- Restore halfway, fail a sibling on the final step and retry. Verify all
  counts, keys, predictions, signed FE and status. Exercise sparse support,
  vacuity, impossible data, f32/f64 and 10–100× longer periods with bounded
  state.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Extend D16, Hierarchy and Learnables independently of planning. cff-03s5
  owns coupling. No duplicate learner or slow prior as evidence.
- Learnable or checkpoint feature and Runtime numerical or status invariant.
  Verify host/JIT and current/legacy restore, flooding/scheduled on unrolling.
  Single/vmap N/A for host Hierarchy.
