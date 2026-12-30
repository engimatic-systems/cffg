---
id: cff-7i74
status: closed
deps: [cap-t93p, cap-fffn]
links: []
created: 2026-12-15T06:04:11Z
type: feature
priority: 1
assignee: coopwilliams
parent: cff-4ya5
tags: [gamer-roadmap, nethack, hierarchy, options]
---
# Account for observed completion, interruption and timeout on the same tick

## Why / Capability

A held command can finish normally, be interrupted by an external decision or
time out. The learner needs one unambiguous record of what ended and why.

## Acceptance Criteria

- Admit declared observed binary endings and externally applied stops on a
  shared grid. State which events provide evidence, which advance the parent
  transition, and which censor an attempt. Resolve expiry, override and
  observed success on the same tick once, including after retry.
- Compare 1–17 tick options and a 50-tick hold against a product-state
  unrolling with explicit elapsed time. Preserve joint regime and state during
  holds. Verify parent odds, applied actions, pending statistics, all ledger
  terms and the next due decision. Never count an interruption as a success by
  default.
- For hazard .25, observed survival through two checks contributes .5625,
  natural termination on check two contributes .1875, and an external cutoff
  before check two after one survival contributes .75. Declare any informative
  stopping mechanism. Do not invent a hazard observation on a forced stop.
- With prior .5 on danger and a 90% accurate binary alarm, stop exactly
  when it fires. STOP implies .9 danger probability and F=log 2. A copied stop
  flag and a later report of the same alarm leave both unchanged. A forced
  STOP independent of the alarm initially leaves .5. Count one applied
  transition and zero hazard checks if the stop preempted the check.
- Test impossible ends, exact-zero transitions, missing observations, f32/f64,
  100× holds, an aborted last commit and restore before and after expiry.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest IR/Arena/Engine
  extension that passes the oracle and what code gets unified or deleted (`none`
  with evidence). Share one binary termination-gate schema with `cap-t93p`
  ahead of `cwp-7sud` (deterministic expiry carries zero survival evidence).
- Use one `cap-ttwq` transition for controlled Engine templates, rolling
  agents and the dense `Hierarchy` oracle (`cwp-t43s` extends to sparse
  control; FGBench/downstream callers supply domain events; `cff-464o` handles
  suspend/resume).
- New IR field, Runtime numerical or status invariant and Learnable or
  checkpoint feature (`AGENTS.md` standing surfaces).

## Notes

**2026-12-24T18:47:16Z**

Can event IDs deduplicate a safety override? No. Distinct ports can share an alarm. With two independent positive sensors the posterior instead rises to 81/82. Direct Bayes enumeration checked against Aelfrice 36b8bea tests/test_override.py on bc4868af in both precisions. High confidence on the observation law. Tick ownership still needs proof.

**2026-12-27T11:13:34Z**

Pre-code design check — Extend the existing TerminationGate with one optional observed binary source (an ordinary DATA owner) and let a source-free component infer on the gate's ending. No extra likelihood, Arena, Engine solver or termination runtime. TickCursor.stage remains the only transition for Engine, rolling families and the D16 comparison. Use the shared PeriodFilter for a parent advancing at actual endings, keeping hierarchy_kernel, hierarchy_model and the frozen observer unchanged. Replace fixed-division credit versions with the actual rollover count minus the T bridges traversed. Retain fixed-clock replay.

Targeted local probes — (1) What is evidence? Score one real binary draw through the sensor, including survival. A forced stop preempting a check supplies no such draw. An actual positive draw wins over simultaneous override and timeout, retaining the interruption flag. Otherwise cutoff censors ahead of deterministic expiry. No inferred gate. (2) What owns the event? Gate names one unbuffered binary DATA source. Stop may be a separate applied signal or a likelihood with copies. A late echo cannot interrupt a later option. Preserve old hashes by omitting absent fields. (3) How to verify? Compare the independent elapsed × regime × state path law, backward pair statistics, signed terms and a separate controlled Engine graph, without a dense quadratic time bank. Sources core/{clock,phases}, vm/ticks, agents/{_period,hierarchy_credit}, D16 §§1–6, D26, tests/test_{clock,action_intervals}. High confidence on the existing code. Tie convention specified here.

New IR field, Runtime numerical or status invariant, Learnable or checkpoint feature. Check validation, scope, JSON/hash, host/JIT, auto/flood, single/vmap, current/legacy, exact zero, missing and impossible evidence, f32/f64, 100× duration, rollback and pre/post expiry restore. No hidden hazards, sparse-control or external-worker changes.

**2026-12-27T11:18:48Z**

Pre-code amendment from the required 100× hold regression — With identical .75 survival likelihood across states at 4,999 ticks, f32 parent mass drifted from .46 to .460091. The existing D16 reference accumulated regime-dependent logsumexp roundoff even though transitions are normalized. Repair this numerical defect at the existing child_message normalization. When the entire supported sensor row is a finite constant, factor that scalar out of the conditional, accumulate it once for each reachable regime, and leave impossible support impossible. Do not relax the tolerance. The frozen hierarchy API and exact algebra remain the same.

**2026-12-27T11:27:00Z**

Implemented the observed binary gate, one disposition and check count, and source-free infer="ending" for a parent that follows actual option closures. A positive completion takes precedence over simultaneous override and timeout, with the interruption flag retained. A forced cutoff with no report pays no hazard. The level runtime now counts actual parent transitions and recovers the generating version across reverse bridges. v5 is scoped to irregular parent replay. v1–4 remain supported.

Both dtypes verified durations 1–17 and 50 vs an elapsed product with backward likelihoods, signed seven-term ledger and all pending/earned credit, the three analytic hazard probabilities, applied stops and copied alarms, failed last commit, restart, impossible ends, sparse transitions, independent vmap lanes and a 5,000-tick hold. The common-likelihood correction passed the original tolerance. 86 integrated checks and 53 reference/credit checks passed. uv run python tools/dashboard.py --run-suite passed 4,143 in 366.71s. Next cap-d9ci. Inferred hazard times remain cwp-7sud.
