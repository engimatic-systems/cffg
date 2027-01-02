---
id: cff-d8li
status: open
deps: []
links: []
created: 2027-01-02T07:11:29Z
type: feature
priority: 1
assignee: coopwilliams
tags: [wave25, carry, compose, agents]
---
# Replace singleton Template.agent with composable CarrySpec declarations

## Why / Capability

- **User story:** On the solar rover, an engineer wants to wire an independent traction filter and battery monitor into one template so each remembers its own boundary belief across ticks; similarly, a chemical-plant operator wants to couple separate reactor-temperature and valve-wear trackers into one control graph without rewriting their shared state plumbing by hand.
- **Approach & North Star:** Split merge-safe, namespaced, serializable per-region boundary carry declarations (`CarrySpec`) from the optional outer rolling lifecycle (`RollingAgent`), normalizing legacy `Template.agent` onto the same single carry runtime path—advancing North Star modularity and true graph composition (`compose.merge` without parallel wrappers).
- **Before vs. after:** Today `Template.agent` holds one monolithic `AgentSpec`/`GaussianPlanSpec`/`GaussianFilterSpec`, and `compose.merge` (`src/cffg/core/compose.py`) refuses to merge any two templates that both declare rolling state. Afterward, any number of independently authored regions carry their own namespaced boundary beliefs across ticks and compose cleanly under one optional outer lifecycle.
- **Not included yet:** Composing multiple `ClockSpec`s (`cff-i60c`) and retiring the legacy `_GaussianWindows` factor whitelists (`cff-fqqd`).

## Acceptance Criteria

- Define serializable, namespaced `CarrySpec` declarations on `Template` (supporting discrete, Gaussian, and hybrid boundary variables, explicit `JOINT` vs. `MEAN_FIELD` factorization, and compact plates) while separating the optional outer lifecycle config. Normalize legacy single `Template.agent` onto the same `CarrySpec` runtime path (no parallel `Template.agent` vs. `CarrySpec` execution branch) while preserving `structure_hash` / wire bytes for legacy templates without `CarrySpec`.
- Lift `compose.merge` (`src/cffg/core/compose.py`) so merging two or more templates with disjoint/scoped `CarrySpec` declarations succeeds, detects name/variable collisions loudly, and preserves independent carry semantics when unbonded and coupled semantics when bonded via `PortRole.GLUE`.
- Verify `RollingAgent` restart, mid-window checkpoint round-trip across current and legacy checkpoints (discrete `v1–v2`, Gaussian `v2–v8`, including current `v5` regime format), and exactly-once evidence commit when two independently authored carried components run in one merged template.
- Numerical robustness: check zero-probability / sparse discrete support, vacuous/improper incoming boundary messages (refused loudly, never silently reset), `float32` and `float64` agreement, `10×` component count (20+ merged carried regions without quadratic host overhead), and active-dimension padding invariance on plated carry.

## Design & Guardrails

- **Pre-code design check:** Record in `tk` the smallest extension to `Template` / `AgentSpec` / `compose.py` that passes the oracle and what existing single-agent dispatch glue gets unified or deleted.
- **Architecture change-path row:** `New IR field` and `Learnable or checkpoint feature` (`docs/architecture/README.md`). Check all four duplicated surfaces: host vs. JIT boundary carry, flooding vs. scheduled execution, single `Engine` vs. `Colony` batched state, and current vs. legacy checkpoints.
- Keep `src/cffg/` domain-agnostic; preserve `cap-d9ci` and `cwp-vsda` parity with zero Wave 2 regressions.
