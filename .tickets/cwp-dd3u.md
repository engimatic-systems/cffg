---
id: cwp-dd3u
status: closed
deps: [cff-czln, ct1r-ul0i, cw-1vqs, cw-7j4c, cw-m1sx]
links: [cff-toie]
created: 2026-12-23T20:50:50Z
type: feature
priority: 2
assignee: coopwilliams
tags: [goals, learning, wave2]
---
# Lower learned sensors and separate realized evidence from pending preferences

## Why / Capability

A sensor can learn from real observations even when a preference for its
output is itself learned. Their commit clocks must stay separate.

## Acceptance Criteria

- Support goals.lower with Dirichlet-learned matrix_cat sensors under BFE and
  GFE on a terminal preference. Preserve the parameter owner and verify the
  exact scope of any substitution, novelty or projection.
- Compare sensor A alone, preference C alone and both together on a rolling
  model. A only consumes realized observe evidence. C uses the Fig. 5
  idempotent plan stage and reset_episode commit. Planning, replay or
  overriding cannot manufacture sensor data.
- Compare learned tables, pending stages, signed FE, chosen actions and
  statuses against explicit updates. Exercise sparse support, impossible
  outcomes, vacuous missing readings, f32/f64 and 100× replanning. Fail,
  restore and retry after each type of stage.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Learnable or checkpoint feature and Runtime numerical or status invariant.
  Exercise goals/lowering, agent, learn plans and bundles across host/JIT,
  flooding/scheduled, single/vmap with three permuted members and
  current/legacy archives.
- No general interior edge required. Verify later composition with cff-toie.

## Notes

**2026-12-30T23:21:15Z**

Pre-code design check — Learnable or checkpoint feature + Runtime numerical or status invariant. Keep the declared Dirichlet owner and existing counts/expected-log LearnTargets. Exclude terminal forecasts from sufficient statistics while retaining tied realized sources. Scope P-substitution and analytic novelty to the selected GFE sensor. Remove the blanket A/C exclusion for the existing Fig. 5 plan stage, retain the functional μ3 incompatibility and existing observation/reset commit paths. Reuse the current IR, Arena, ledger and checkpoint schema. Verify signed FE and actions against explicit digamma, beta and realized-count updates. Exercise f32/f64, sparse and impossible evidence, missing data, 100× replanning, rollback and retry, both schedules, host/JIT, single/permuted vmap, active support and current/legacy archives. No new iterative solver or domain branching.

**2026-12-30T23:21:15Z**

Research — How to check both clocks and signed FE? For identical column means but different concentrations the BFE expected-log weights favor precision, while analytic GFE favors lower expected entropy. Compare KL(q||d) − H(Āq) + q·E[h] + log B(β) − log B(β+Āq) for a shared goal. Reuse GoalCounts and the filter, verify outstanding proposal count dtype across JSON restore. Sources: kernels/rules.py, vm/ledger_terms.py, agents/_agent_checkpoint.py, compiler/resolution/addresses.py. High confidence from two independent local source audits, to be probed.

**2026-12-30T23:39:46Z**

Lower terminal Dirichlet matrix_cat sensors without detaching tied readers. BFE consumes expected log columns and GFE uses held concentrations for analytic novelty. A learns only from realized readings after the applied command. Predicted preferences pool once and the latest stage commits on episode reset. Functional μ₃ and an interior preference parent still require their existing separate configurations.

Removed three blanket A/C exclusions. Reused the existing Fig. 5 ledger, target forms, terminal substitution and rolling proposal. Direct structural energy avoids cancellation. Focused repairs preserve the float32 stage and signed receipt on restart (cw-1vqs), report infinite hard-goal risk (cw-7j4c), and prevent missing terminal observations from favoring precise columns (cw-m1sx). All model examples and reference calculations stay in tests.

Against `wave2/19-cdr-x1ei`, `src/cffg/` has +116 / −57 lines (net +59). No file moves. Core totals 61099 nonblank, non-comment Python lines excluding Studio, within the 75,000-line limit through 2C.

Learnable or checkpoint feature and Runtime numerical or status invariant. Shared host/device support, expected-log or raw-count writes, Engine.run_tick and RollingAgent. Flooding and automatic schedules, single and permuted compiled Colony runs, active and padded storage, bundles and legacy checkpoints use the same owner inventory. No new IR, arena layout, solver, checkpoint field, or benchmark adapter.

Validation — Focused runs passed (193 related checks, then 93 including restart and energy refinements). Float32/64 explicit policy, FE and beta-ratio oracles, missing/overridden evidence, failure/retry and 100 fresh plans. `uv run python tools/dashboard.py --run-suite` passed 4,467, skipped 3 in 492 s. Documentation checks, hygiene, dependency cycle and whitespace gates passed.

Next in Wave 2C is cpi-l6nv. Conditional preference feedback remains scoped to the existing fixed-table contract.
