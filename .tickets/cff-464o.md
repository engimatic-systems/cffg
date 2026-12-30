---
id: cff-464o
status: closed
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

**2026-12-30T13:32:15Z**

Engine.boundary and RollingAgent.boundary expose a versioned receipt. Optional expected= guards the live revision and cutoff through same-tick evidence, outstanding feedback, overrides and restart. Signed owner rows stay local to the scored graph, filter or period. Unavailable marginals, missing observations and unproven infeasibility are explicit.

One host guard and one rolling receipt extension across all three existing checkpoint formats replace separate window-specific acceptance checks. No parallel runtime, callbacks or threshold policy. The host keeps a bounded digest, one latest filter result for optional ledger readout and the existing source watermarks. No production fixture or domain vocabulary.

Against `wave2/04-cap-uqt0`, `src/cffg/` has +445 / −22 lines (net +423). No file moves. Core totals 58412 nonblank, non-comment Python lines excluding Studio, below the 100k–120k soft ceiling.

Runtime numerical or status invariant and Learnable or checkpoint feature. Engine.run_tick and locked RollingLifecycle share the check. Typed binders, JIT and eager solvers, automatic and flooding schedules, and current and legacy readers retain their responsibilities. The caller supplies the latest immutable Engine triple. Hierarchy and vmap are unchanged.

Validation — `uv run python tools/dashboard.py --run-suite` passed with 4,228 passed, 3 skipped in 374.5 s. The focused slow checks exercised 10,000 two-rate ticks per dtype with mid-period reset and restart, v1 functional migration, and failed sibling replay. Focused same-tick, race, ties, goal progress and failed diagnostic checks passed. Docs, hygiene, dependency cycles and whitespace checked.

The guard is opt-in. Older receipts cannot establish past evidence counts. Structural migration and policy for delayed workers remain separate.

**2026-12-30T13:35:38Z**

Review check — a one-category sensor lost its observed/missing mask despite the external slot retaining signed zero. An Engine.run_tick probe returned mask None on both bound zero and absent readings at both precisions. Reuse the sensing readout predicate across EIG and boundary evidence, and verify the mask and cutoff when a reading clears. Same execution surfaces as the original check.

**2026-12-30T13:43:52Z**

A second review probe used an overridden option where the primitive had a different value. A two-rate goal reset retained physical evidence but the applied option fell back to its primitive after cursor reset. Preserve both in the existing physical receipt and cover checkpoint replay across that boundary in both dtypes.

**2026-12-30T13:53:14Z**

After the first review, the sensing and boundary readouts now share a signed-zero presence check for single-category DATA. The two-rate physical receipt preserves applied option and primitive across goal reset and restart. The guard also rejects boolean tick aliases. The 27 focused clock and boundary checks (including the 10,000-tick replays) and seven strict guard cases passed. Final `uv run python tools/dashboard.py --run-suite` passed with 4,230 passed, 3 skipped in 378.6 s. Full PR source delta +464 / −31 (net +433), no moves. Core totals 58,421 lines. Same execution paths and pre-code check.
