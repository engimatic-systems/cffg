---
id: cff-03s5
status: closed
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

## Notes

**2026-12-27T10:41:36Z**

Pre-code design check — Reuse the native fast and slow Template declarations plus a one-step categorical planning Template. No new IR or Arena, Engine primitive, factor, or goal language. Lower one conditional region per supported regime and candidate onto the existing interior GFE kernel. A single context prior combines the branch messages. Extract the certified D16 numerical boundary from Hierarchy._run and share it with scheduled RollingAgent.from_templates. Reuse RollingLifecycle for staging, held commands, proposal selection, retry and publication, reuse CreditState and the checkpoint/proposal codecs. No second delivery or planning-based training.

Probes — (1) Does a shared regime require a coupled mean-field node? Condition on regime and applied candidate, use separate live w within each branch and optimize the predictive regime law with KL to the actual parent once (D05.1a, D16, tests/test_{interior_gfe,two_rate_credit}). Keep forecast and realized ledgers disjoint. (2) Where is the handoff? _rolling.observe supplies the validated primitive and cursor, so reuse the categorical proposal path and only apply exact numerical elimination after feedback locking. (3) Can ordinary flat state binding recover this? A joint product is a useful test reference, but its size alone loses the axes and lag. Keep the declared level ports, Period rate and the fast/slow ClockSpec order. Sources agents/{agent,_rolling,hierarchy_model,hierarchy_credit}, models/{rollout,factored}. High confidence, independent graph parity to verify.

Learnable or checkpoint feature + Runtime numerical or status invariant. Host/JIT elimination, flooding/mixed unroll, current and legacy replay, zero support and vacuity, both precisions and 100× periods. Single/vmap N/A for the host reference, conditional messages batch in JAX.

**2026-12-27T10:58:31Z**

Implemented the D16 conditional region on the scheduled RollingAgent pair. The two native levels and an ordinary live-parent planning window share one physical boundary. Forecast exposes the eight signed local terms, regime and action costs. It never writes to evidence or earned counts. Scope is one primitive, uniform action prior and a stationary conditional solution, with no global optimum claim.

Validation — 93 focused tests including tests/test_context_planning.py. One unrolled Template with a physical path and a fully duplicated, regime-clamped prefix per candidate agreed under automatic and flooding schedules on both dtypes, immediate and delayed credit, every signed term and action. Also tested failed and retried commits, 100× period, disabled JIT, locked feedback recovery, no support, zero priors and vacuity. uv run python tools/dashboard.py --run-suite passed 4,123 in 376.90s. Next cwp-e76h verifies the optional episode goal and remaining archive parity before removing duplicate wrapper paths.
