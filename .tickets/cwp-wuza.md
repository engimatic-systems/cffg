---
id: cwp-wuza
status: open
deps: [cff-ur3s, cwp-jms4]
links: []
created: 2026-12-23T20:58:43Z
type: feature
priority: 2
assignee: coopwilliams
parent: cff-gftu
tags: [wave4, information]
---
# Score adaptive probes using the information in a whole observable history

## Why / Capability

A later action can depend on what an earlier probe revealed. Give an
experimenter the value of following a contingent plan without access to hidden
branches.

## Acceptance Criteria

- Score the mutual information between the model and the observable history
  under the policy. Use one nonanticipating policy for all models. Do
  not condition on the final action tape when the second action copies the
  first observation.
- Verify exact history enumeration and the conditional chain rule on a
  four-model problem with a paid cue. Vary the cost to reverse the optimal
  decision. Account for pragmatic loss separately, including a misleading but
  high-entropy sensor and a useless intervention.
- Include missing cues, zero-probability branches, unexpanded positive mass,
  f32/f64 and 100× reachable histories. Report bounds and status on
  exhaustion. Verify branch-local keys, checkpoints and immutable source
  beliefs.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Share the information calculation from cff-ur3s directly (zero duplicate EIG/MI implementation).
- Runtime numerical or status invariant and Learnable or checkpoint feature.
  Verify host/JIT, flooding/scheduled on the models, single/vmap and
  current/legacy archives. Reuse contingent planning and fixed-design
  predictions.
- Policies may express preferences using ordinary factors. A planning metric
  alone is not a GFE term.

## Notes

**2026-12-23T20:58:44Z**

Why keep action sequences separate? A policy can encode the observation in its next action. Conditioning on that action erases the very information sought. See Foster et al. Theorem 1 (https://arxiv.org/abs/2103.02438). High confidence for fixed causal policies with independent randomization.
