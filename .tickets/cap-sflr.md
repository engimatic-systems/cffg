---
id: cap-sflr
status: in_progress
deps: []
links: [cwp-184a, cwp-ga0j]
created: 2026-12-23T20:09:47Z
type: feature
priority: 1
assignee: coopwilliams
tags: [modeling, compiler, wave2]
---
# Explain model lowering and automatic dispatch through one public contract

## Why / Capability

Someone modeling a sensor directly in CFFG should be able to follow a
declared variable to a factor, its bound data, the selected inference path
and its score without knowing how an arena stores that factor.

## Acceptance Criteria

- Use existing Template, ports, compose, lint, validation, Engine.plan,
  schedule_for and SolverDispatch. Demonstrate a short standalone model,
  a shared observation and a rolling learned-dynamics case without Aelfrice,
  private test builders or opaque closures. Round-trip the ordinary template.
- On a shared sensor change the observed label from 0 to missing to 1
  on one compiled structure. Explain the switch from two-pass to grouped
  updates and back. Check an impossible independent member and distinguish
  its status from an invalid joint. cwp-a33l owns exact localization.
- Explain a method lost after a motor update, exact path counts and
  fallback consent. Disallow silent loss of guarantees. Report any available
  approximation, score meaning, and which assumption invalidated a shortcut.
- Consolidate overlapping predicates across Engine, Colony and rolling
  adapters where semantics agree. Document remaining differences and delete
  superseded decision paths. No second model language or parallel runtime.
- Verify sparse/impossible and missing cases, f32/f64, larger models,
  signed ledger and identical results before and after consolidation.
- Compare legal methods with identical declared guarantees on one
  observation change. Disclose decision, approximation, cost and restart
  differences. Expose a reproducible override and reject incompatible
  choices. Persist model requirements independently of transient caches.
- Audit `Colony.run`, unified `RollingAgent` (`agents/_rolling.py` and
  `agents/gaussian_agent.py`), `SolverDispatch`, and the Studio worker against
  `Engine.plan` and `schedule_for`. Replace duplicated GFE, adaptive, damping,
  and fallback checks when logically equivalent (`<= 0` net core LOC target
  while **explicitly preserving fallback consent**). Expose remaining
  differences as tested capability limits.
- Keep `cwp-wath`'s slim 18-symbol lazy `cffg.__all__` (where `Learnables`,
  `Colony`, `RollingAgent`, `Engine`, and `Template` already export lazily)
  and keep `Hierarchy` frozen under `cffg.agents.hierarchy` (`cwp-e76h`, never
  re-exported at root). Expose structured `SolverDispatch` / explanation
  output cleanly without eager backend initialization or duplicate classes.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Architecture rows Runtime numerical or status invariant and Studio model
  editing & experiments. Test public authoring, lowering and diagnostics.
  Verify host/JIT, flooding/scheduled, single/vmap. Current/legacy schema
  change N/A for explanations. Check restored decisions under existing I/O.
- cff-6lri owns vectorization. Avoid duplicating its throughput criteria.

## Notes

**2026-12-30T12:18:21Z**

Pre-code design check — Runtime numerical or status invariant + Studio model editing & experiments. Keep IR/Arena unchanged. Extend existing planning result and SolverDispatch reasons with live path count, schedule, and failed shortcut. Engine owns outer eligibility. Remove repeated Colony/estimator/rolling GFE, damping and fallback checks. Preserve explicit budget vs solver consent, structured four-string checkpoint dispatch and slim root exports. Test host/JIT, exact/flood, single/vmap, rolling replay and worker. No new solver or legacy schema. Verify impossible/zero support, missing labels, both dtypes and larger counts against existing reference paths.
Research: where can eligibility be shared? Engine.run and Colony.run share outer validation, rolling checkpoint repeats categorical selection, Studio reports a static schedule. Existing public oracles in tests/test_component_topology.py, test_observed_hubs.py and test_hybrid_rolling_agent.py cover ledger, rebinding and motor path loss. Source inspection at 983c657f, high confidence.
