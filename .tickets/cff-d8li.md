---
id: cff-d8li
status: in_progress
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

## Notes

**2027-01-02T07:24:45Z**

Pre-code design check, 8d7b5629 + #418. North Star compositional, serializable graph boundaries. Change paths New IR field and Learnable or checkpoint feature. Extend BeliefBinding into CarrySpec, scope declarations through both plate paths and bond aliases, resolve legacy agent bindings into one inventory at the execution boundary, reuse the existing grouped prior writes, posterior reads and lifecycle. Preserve absent-field wire hashes and existing checkpoint formats. Remove duplicated binding conversion and prior handling. No extra inference loop.
Research check — how do compact copies stay independent? core/plates.py, compiler/plate_lowering.py and vm/params.py show tied blobs can broadcast writes, so target active factor members directly (high confidence). How does restart avoid double credit? vm/ticks.py and agents/_rolling.py stage one delivery and checkpoint only committed boundaries, with regime-specific joint conditionals retained (high confidence). Check host/JIT numerical equivalence, flooding/scheduled, Engine/Colony state and current/legacy checkpoints. Require sparse support, improper refusal, both dtypes, 20+ regions and padded replay.
