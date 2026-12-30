---
id: cwp-h6o0
status: closed
deps: [cff-0a1g, cap-sflr, cw-4hyk]
links: []
created: 2026-12-23T20:54:11Z
type: feature
priority: 2
assignee: coopwilliams
tags: [wave2, hybrid, goals]
---
# Run a substituted hybrid sensor through unified RollingAgent (Gaussian window)

## Why / Capability

Engine admission of a fixed hybrid preference alone does not let a rolling
model seek an informative observation. The native Gaussian rolling window
(`agents/gaussian_agent.py` behind unified `RollingAgent`) currently rejects
the planning constraint before inference.

## Acceptance Criteria

- Give the same leaf `P_SUBSTITUTION` model to `Engine` and the unified public
  `RollingAgent` constructor (`cwp-723z`). Qualify a supported hidden-selector
  window with sensing cost and a probe/idle reversal. Compare signed terms,
  selected method, bounds, action, and next filter posterior with fresh
  horizon solves.
- One admission decision must cover construction, restore, replanning, and an
  applied override. Explain any loss of guarantees before execution. Do not
  simply delete the constraint check. Resolve absent and partial readings
  without treating planned evidence as observed.
- Check `f32`/`f64`, vacuous and exact-zero selector inputs, rank loss,
  contradictory observations, `10×` horizons, failed retry, and restore before
  and after a probe. Separate unsupported geometry from divergence.
- Trace `damp` handling through `RollingAgent.act` / `propose` and hybrid
  groups as well as Gaussian dispatch. Compare effective options with
  `Engine.run`. Route eligibility through `cap-sflr` wherever behavior is
  identical.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Runtime numerical or status invariant and Learnable or checkpoint feature.
  Audit `agents/_rolling.py`, `agents/gaussian_agent.py`, `core/gaussian_agent.py`,
  and dispatch. Verify host/JIT and current/legacy restore. Compare
  flooding/scheduled on `Engine`. Single/vmap N/A for the host wrapper.
- Start with fixed preferences. Interior preferences and a new control gain
  are independent.

## Notes

**2026-12-30T18:38:56Z**

Pre-code design check — Runtime numerical or status invariant and Learnable or checkpoint feature. Reuse the existing Gaussian and hybrid plan/filter declarations, Engine.run / plan, D05 diagnostics, signed ledger and RollingLifecycle. Allow a compiled hybrid substituted leaf only in planning. A command may select a mixture directly or via one matrix_cat whose hidden output is drawn afresh given the applied command. Preserve the ban on carrying an undeclared hidden regime. No IR, arena, objective, optimizer, or forecast-as-feedback channel. Coalesce duplicated action normalization and solver admission. Expose the last single solve using the existing last_plan_result convention, keep it ephemeral and persist nondefault planning options by identity. Check admission on every compiled horizon, including restore. Preserve existing checkpoints and explicit fallback consent.

Test actual command versus requested selection, partial and missing feedback, locked retries, restart, exact zeros, contradicted support, vacuous and rank-deficient inputs, f32/f64, direct versus grouped/flood solves and a ten-step horizon. Verify signed terms, entropy method, bounds and decision against fresh solves and an independent oracle. Audit damp through propose/act and both message families. The host lifecycle has no vmap. Reuse the existing JIT and batch checks for unchanged D05 kernels.

**2026-12-30T18:38:57Z**

Side audits — Which path preserves the sensor and solver contract? agents/agent.py and _rolling.py show act reuses one pending proposal. vm/engine.py, vm/planning.py and _gaussian_agent_checkpoint.py confirm automatic chain exclusion and planning-only solver identity. Use source-precision action normalization. D05 and hybrid_gfe.linear_update confirm zero backward Gaussian message. Comparing two external previews would require the caller to rank them. Instead propagate the selector utility through a stochastic command channel in one plan and verify the hidden-selector forecast independently. RegimeFilter retains responsibility for persistent hidden-state carry. High confidence from source, numerical checks below.

**2026-12-30T18:45:21Z**

Pre-code admission refinement — ObjectiveLedger.contract currently reports no approximation flag when all mixture factors have been absorbed by hybrid GFE. Reuse that shared owner for the planning dispatch and factor metadata as well. Keep bounds local, record the original mode in the configuration, and retain the existing categorical builder convention that damping only applies to ordinary BP.

**2026-12-30T18:48:33Z**

cw-4hyk pre-code — the named-goal path changes the active objective when a timed goal enters the horizon. Source the method from the active Engine and validate checkpoint decisions against the restored progress instead of the initial or previous layout.

**2026-12-30T19:00:08Z**

A Gaussian rolling window can now use a fixed substituted hybrid sensor for planning, including hidden selectors driven by the applied command. Read the signed ledger and entropy diagnostics on the last single solve. Only actual feedback updates the filter. A matched-prediction experiment reverses the chosen command at cost log(29/11), and restoring a pending timed goal now retains its active objective (cw-4hyk).

Removed duplicate solver-option checks and unified Gaussian window planning on Engine admission. Reused the existing selector channel, checkpoint inventory and rolling boundary. Selection carries local entropy bounds with no certificate of a global optimum. Persistent hidden modes still require a regime declaration.

Against `wave2/14-cwp-f4cu`, `src/cffg/` has +191 / −86 lines (net +105). No file moves. Core totals 60525 nonblank, non-comment Python lines excluding Studio, within the 68,000-line limit through 2B.

Runtime numerical or status invariant and Learnable or checkpoint feature. Checked direct and rolling damped updates, scheduled and flooding paths, fallback consent, active-goal layouts, override, failed and partial feedback, missing readings and checkpoint reload. No new IR or host vmap. Existing JAX rules retain their batching.

Validation — 112 rolling, control, hybrid ledger and public API cases including slow variants passed. All 10 sensing cases passed after the timed-goal fix, including both dtypes and the 10-step solve. `uv run python tools/dashboard.py --run-suite` passed 4,385 with 3 skipped in 485.262 seconds. Docs, hygiene, README, ticket cycles and whitespace checked.

Next in the stack, cff-toie addresses a live Gaussian preference parent. This change covers fixed leaves.
