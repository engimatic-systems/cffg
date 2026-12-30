---
id: cwp-cplw
status: open
deps: [cff-6lri, cwp-tw3w]
links: [cff-y8xx]
created: 2026-12-23T20:55:21Z
type: feature
priority: 2
assignee: coopwilliams
parent: cff-wgf9
tags: [wave3, inverse]
---
# Update competing latent goals from normalized action predictions

## Why / Capability

A modeler wants to infer another decision maker’s goals from actions while
respecting what each participant could see.

## Acceptance Criteria

- Use normalized action likelihoods given each model’s beliefs, goal, known
  precision, legal mask and information. Marginalize unseen cues and carried
  histories. A latent goal is an ordinary variable. Different internal FE
  offsets with the same observable policy must preserve odds.
- Use two equally available actions. Models predicting left with .75 vs .25
  update prior odds 2:1 to 6:1 on left. An unobserved fair cue swapping those
  likelihoods leaves odds 2:1. Distinguish a hidden action, a forced action
  and impossible data under all models.
- Verify posterior prediction, calibration and private-data isolation after
  permutation and restart. Test zero support, f32/f64, 100× hypotheses,
  unknown rationality confounded with a goal and independent updates. Label
  non-identifiability and failed members.
- Combine cwp-tw3w and cff-6lri in one homogeneous bucket. Compare a
  permuted mixed-status triple and 100 hypotheses against individual
  runs. Preserve diagnostics and keys with no serial per-member host
  fallback or new compilations after warmup.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Runtime numerical or status invariant and Learnable or checkpoint feature.
  Exercise host/JIT, flooding/scheduled on admitted models, single/vmap in
  Colony, current/legacy archives.
- Fixed candidate hypotheses and facing preferences suffice. No SMC, general
  interior rule or warm start required.
