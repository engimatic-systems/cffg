---
id: cap-fffn
status: closed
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

## Notes

**2026-12-27T10:03:29Z**

Pre-code design check — Extend the D16 elimination boundary with a bounded ring of fast/slow reverse conditionals, an immutable per-period kernel snapshot and atomic owner dispositions. Reuse ordinary Template/ClockSpec and the factored deterministic selector for (regime, actual primitive), LearnableSpec and compiled Dirichlet plans. No new IR, Arena, or Engine operation. Reuse both level compiles and extract the validated per-plan fold from Learnables._update. Preserve diagnostic prediction totals separately from earned credit. No planning coordinator. Keep v1 structure hashes and v1–3 replay, bind the new pending masks, parameter identity, counts and cursor to a single checkpoint.

Owner probe — can tick learning publish delayed responsibilities unchanged? No, vm/ticks.py stages every eligible solve and vm/learn.py expects a converged RunResult. Feed only certified D16 statistics into the shared fold. Use normalized means for the stochastic D16 path law. D16 kernel and unrolling probes in cwp-sn63 confirm the retained slow reverse must include the fast coordinate. High confidence.

Change paths Learnable or checkpoint feature + Runtime numerical or status invariant. Compare host credit with JIT elimination and flooding/scheduled unrolled models. Current/legacy checkpoint replay, sibling rollback, late and vacuous cues, zeros, impossible support, f32/f64 and 100× periods. Single/vmap N/A for this deterministic host reference. No experiment.

**2026-12-27T10:15:31Z**

Shared the Learnables fold, added applied-action selection, finite-lag reverse conditionals, first informative cutoff and period-frozen predictive means. Checkpoints keep unresolved masks, applied controls, active tables and counts. D16 §6 documents the projected update and bounded state. Fully observed through tick 3 gives three B commits and one T. A cue at tick 4 can settle tick 2 with lag two. Source-only feedback and missing sensors add no predictive counts. No RNG in this exact reference.

Validation passed 87 learner/readout and 66 focused hierarchy/clock/hygiene tests, docs checks, dependency cycle, diff check, dashboard 4,093 passed in 352 s. Downstream cff-03s5 must consume the same credit boundary, keeping predictive goals separate.
