---
id: cw-pc51
status: closed
deps: []
links: []
created: 2026-12-30T14:08:57Z
type: bug
priority: 2
assignee: coopwilliams
---
# Keep implicit learner priors local to each grouped candidate

A grouped comparison of two opposite Beta priors returned 2.0794 nats for both. Single execution returned 0.1335 for the second. A shared compilation cannot own every member’s numerical prior.

## Design

Learnable or checkpoint feature. Resolve implicit prior targets from each base state. Host learner state feeds both grouped and single kernels. No new family, energy formula, solver or serialization. Invalid priors remain subject to existing validation.

## Acceptance Criteria

Grouped and separate scores, fitted fingerprints and order reversals agree for independent implicit priors in both dtypes. Explicit prior validation and checkpoint copies still use the same family rules.


## Notes

**2026-12-30T14:08:57Z**

Pre-code design check — Resolve missing priors through a per-instance parameter mapping in Learnables. Route batch and sequential comparisons through one constructor. No compiler, IR or learner duplication. Host, grouped vmap, single, f32/f64 and initial prior checks apply. No new JIT, flood, scheduled or restart surface.

**2026-12-30T14:09:53Z**

Single and grouped reverse orders now match the two analytic losses at both precisions. The host family reads the instance parameter mapping instead of assuming a shared numerical prior. No new solver or state format. Structure-scoring and scalar-learning checks passed (19 tests). Full gate follows on the cwp-wdcz tip.
