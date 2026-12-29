---
id: cff-ozgl
status: open
deps: [cff-94mg]
links: [cff-wgf9, cff-y8xx]
created: 2026-12-15T03:04:30Z
type: feature
priority: 3
assignee: coopwilliams
parent: cff-wgf9
tags: [reduce-limitations, amortization, gaussian, solver]
---
# Condition Gaussian warm-start hints on observation context and prior summaries with cold retry

## Why / Capability

Audit 2.6 (`vm/amortization.py`). `GaussianAmortizer` invalidates or misaligns
whenever learned parameters, rolling incoming priors, or observation masks
change between ticks, preventing continual-learning and nonstationary rolling
controllers from safely reusing amortized or previous-tick message proposals.

## Acceptance Criteria

1. Condition Gaussian warm-start message proposals on `(observations,
   observation_mask, incoming_prior_summary)` and treat proposals strictly as
   uncertified solver initializations rather than trusted fixed points.
2. Gate hint application on matching variable, coordinate, factor-owner and
   exact-support signatures, and clear stale evidence contributions whenever an
   observation mask transitions from observed to missing before iterating.
   Include positive controls with a valid online parameter update and a
   supported mask flip (preserving owners, coordinates and exact support),
   verifying the proposed coordinates actually reach the solver and remain
   invariant to masked dummy payloads rather than falling back to blanket
   rejection (`vm/amortization.py:144–153`).
3. Certify every hinted solve through `cff-94mg`'s undamped fixed-point residual
   gate, counting `skipped` hints separately from `attempted` hints. Force an
   admitted hint to exhaust its iteration budget (or diverge), automatically
   retry cold from that tick's original inputs while consuming the rolling tick
   only once, and preserve separate diagnostics `(hint_status, hint_iterations,
   hint_residual, cold_retry_used, final_status)` matching a fresh cold run.
4. Benchmark cold vs. warm sweep counts and converged free energies across
   abrupt target reversals, online parameter drift, partial/full mask changes,
   vacuous priors, float32/64 and $10\times$ state horizons—claiming
   stationarity rather than basin identity or global-optimum superiority on
   multi-basin nonlinear landscapes.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- `docs/architecture/README.md` **Runtime numerical or status invariant** and
  **Learnable or checkpoint feature** (`vm/amortization.py`, `vm/engine.py`,
  `agents/gaussian_agent.py`, `vm/runtime_types.py`). Never bypass stationarity checks or
  conceal a failed hint inside an unlabeled fallback.
- Duplicated execution surfaces: verify `host/JIT`, `flooding/scheduled`,
  `single-instance/vmap` (`Colony` per-member cold-retry isolation without
  restarting already converged neighbors) and `current/legacy checkpoint`
  compatibility.
