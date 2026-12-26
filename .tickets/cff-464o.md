---
id: cff-464o
status: open
deps: [cff-zndo, cff-94mg, cap-ttwq, cff-sq28, cpr-k1ou]
links: [cwp-e76h]
created: 2026-12-15T06:04:11Z
type: feature
priority: 1
assignee: coopwilliams
parent: cff-4ya5
tags: [gamer-roadmap, symbiont, agent, hierarchy, async]
---
# Expose interrupt facts and atomic resume across rolling and two-clock agents

## Why / Capability

Report why a model stopped and support a deterministic retry or resume. The
surrounding process may be slow or disconnected. It must not overwrite a newer
observation.

## Acceptance Criteria

- Expose stable boundaries on RollingAgent, GaussianRollingAgent and
  Hierarchy. Provide a compact versioned digest with revision, observation
  cutoff, goals due, boundary beliefs, applied input, owner contributions,
  slot capacity, action ties and FailureDiagnostic when available.
- Distinguish proven impossible evidence, lost approximate support, budget
  exhaustion and divergence. Preserve FE comparability facts including masks
  and amounts of evidence. A missing reading alone cannot establish surprise.
  Never combine unrelated local energies into global confidence.
- Compare immediate continuation with checkpoint, delayed reply and resume.
  Duplicate, stale or conflicting revisions must leave state, keys and
  learning unchanged. Include exact zeros, vacuity, f32/f64, 10,000 ticks and
  bounded carry. Inject failed siblings at each commit boundary.
- Verify facts replay across all three public agent families, even if their
  payloads differ. Reuse one validation rule where semantics agree. Retain
  archive identity and explicit migration failures.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Runtime numerical or status invariant and Learnable or checkpoint feature.
  Exercise host/JIT, flooding/scheduled through Engine and current/legacy
  checkpoints. Single/vmap N/A for the coordinator.
- cwp-mm2t handles changed structure. External workers and delay policy stay
  downstream. No LLM callbacks, threshold heuristic or network service.
