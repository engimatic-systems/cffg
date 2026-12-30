---
id: cff-464o
status: in_progress
deps: [cff-zndo, cff-94mg, cap-ttwq, cff-sq28, cpr-k1ou]
links: [cwp-e76h]
created: 2026-12-15T06:04:11Z
type: feature
priority: 1
assignee: coopwilliams
parent: cff-4ya5
tags: [gamer-roadmap, symbiont, agent, hierarchy, async]
---
# Expose interrupt facts and atomic resume on Engine and RollingAgent

## Why / Capability

Report why a model stopped and support a deterministic retry or resume. The
surrounding process may be slow or disconnected. It must not overwrite a newer
observation.

## Acceptance Criteria

- Shrink strictly onto shipped Wave 1.5 `Engine.run_tick`, locked feedback,
  and atomic checkpoint recovery (`cwp-723z`/`cwp-e76h` — no new parallel
  runtime): expose a compact versioned boundary digest across categorical,
  Gaussian, and scheduled two-rate windows carrying revision, observation
  cutoff, goals due, boundary beliefs, applied input, owner contributions,
  slot capacity, action ties, and `FailureDiagnostic` when available.
- Distinguish proven impossible evidence, lost approximate support, budget
  exhaustion, and divergence. Preserve FE comparability facts including masks
  and amounts of evidence. A missing reading alone cannot establish surprise.
  Never combine unrelated local energies into global confidence.
- Compare immediate continuation with checkpoint, delayed reply, and resume.
  **Check revision and evidence cutoff beyond tick equality** (a same-tick
  observation can invalidate earlier advice). Duplicate, stale, or conflicting
  revisions must leave state, keys, and learning unchanged. Include exact
  zeros, vacuity, `f32`/`f64`, 10,000 ticks, and bounded carry. Inject failed
  siblings at each commit boundary.
- Verify replay across all three window types through the shared lifecycle.
  Keep Hierarchy frozen as the D16 reference. Reuse one validation rule where
  semantics agree. Retain archive identity and explicit migration failures.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Runtime numerical or status invariant and Learnable or checkpoint feature.
  Exercise host/JIT, flooding/scheduled through Engine and current/legacy
  checkpoints. Single/vmap N/A for the coordinator.
- cwp-mm2t handles changed structure. External workers and delay policy stay
  downstream. No LLM callbacks, threshold heuristic or network service.

## Notes

**2026-12-30T13:15:56Z**

Pre-code design check — Runtime numerical or status invariant and Learnable or checkpoint feature. Attach one versioned host boundary with a shared revision and evidence check to Engine.run_tick and the locked RollingLifecycle. Preserve typed binders, filter ledgers and existing atomic readers, including direct and legacy retries. Check before selection, feedback or learning. Persist bounded facts, no external callbacks or new executor. Exercise eager/JIT, auto/flood, categorical, Gaussian and scheduled two-rate replay, exact zeros, missing evidence, both precisions, rollback and 10,000 ticks. Coordinator vmap N/A, no change to solver math or Hierarchy.

**2026-12-30T13:15:56Z**

What invalidates advice? core/clock.py receipts can change at elapsed=0, and agents/_rolling.py feedback locks after a failed attempt without committing a cursor. Use one guard under the existing lock and persist its revision, also covering cancel/reproposal. What constitutes comparable evidence? Keep the current filter ledger with its own source mask, counts and bound, separately from planning and the joint period ledger. Source checks in vm/ticks.py, vm/readouts/energy.py, agents/_period.py, goals/timing.py and all three snapshot readers. High confidence from two code audits.
