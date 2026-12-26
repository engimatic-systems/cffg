---
id: cff-wu6k
status: closed
deps: [ctmr-wqr8, cwp-zxso]
links: []
created: 2026-12-15T06:04:11Z
type: feature
priority: 2
assignee: coopwilliams
parent: cff-gftu
tags: [gamer-roadmap, symbiont, dsl, lint, multiparent]
---
# Lower declarative symbolic causal rules and sparse transitions into validated Templates (cffg.symbolic)

## Why / Capability

Targets FGBench `fgb-4jg7`, `fgb-lukq`, `fgb-ip9y`, `fgb-pq43`, `fgb-bkh0` and
`fgb-siyn`. LLMs frequently fail `S9` normalization and tensor-axis checks when
hand-authoring 4D/5D `.npy` CPTs; compiling typed symbolic enums, sparse
`WHEN/THEN` transition rules, multi-cause log-odds/noisy-OR rules and CSP
constraints into `Template` + arrays makes LLM world-model encoding reliable.

## Acceptance Criteria

1. Build `cffg.symbolic` (extending `cffg.goals`'s JAX-free categorical
   probability compiler): lower typed discrete state/action/sensor declarations,
   sparse guarded transition clauses (with explicit default/frame-axiom
   self-loop completion), `noisy_max` / `additive_logit` causal links
   (ordinary likelihoods first), and `csp` constraints (`ctmr-wqr8`) into a canonical
   `Template`, normalized external arrays, and `ScopedAddress` plates
   (cwp-zxso).
2. Return structured, line-attributed diagnostics (unhandled condition support,
   sub-ulp/unnormalized probability sums, conflicting deterministic clauses, and
   `cml-hj19` epistemic lint warnings) before compilation—never silently
   clipping or renormalizing negative/invalid weights.
3. Hostile inputs: test exact structural zeros (`p = 0.0` preserved as exact
   `NEG`), vacuous/unconstrained clauses, float32 vs. float64 normalization
   within `S9` tolerances (`jnp.finfo(dtype).eps`), and 100-variable / 16-parent
   rule sets compiling without Cartesian intermediate materialization.
4. Prove round-trip serialization (`save_bundle` / `load_bundle`) and
   Engine.run marginal and ledger agreement against hand-built
   build_factored_rollout and noisy_max references. Verify GFE on admitted
   families. Add multi-parent GFE parity with cff-dft8 on delivery.
   Report unsupported objectives before lowering. Only general rule
   semantics belong here. Interpretation of game events stays downstream.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Target FGBench tickets: `fgb-4jg7`, `fgb-lukq`, `fgb-ip9y`, `fgb-pq43`,
  `fgb-bkh0`, `fgb-siyn`.
- Change-path row: **New IR field** / authoring lowering (`src/cffg/goals/`, new
  `src/cffg/symbolic/`, `core/validate.py`); lowers strictly to existing IR
  factors with zero private runtime executor.
- Duplicated execution surfaces: lowered `Template`s execute identically across
  `host/JIT`, `flooding/scheduled`, `single-instance/vmap` and `current/legacy
  checkpoint` bundles.

## Notes

**2026-12-26T22:42:55Z**

Moved downstream to Aelfrice aw-il1i per Cooper Decision 2 (declarative WHEN/THEN symbolic DSL belongs outside src/cffg/).
