---
id: cff-d8li
status: closed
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

**2027-01-02T08:02:57Z**

Implemented 604260f1. Template.carries scopes through merges, GLUE, compact plates, Studio and bundle serialization. Legacy RollingAgent resolves CarrySpec once, then shares grouped member-local updates and batched reads. Explicit declarations opt Engine.run_tick into rollover. Solver retries and cursor recovery commit once. Gaussian DATA point masses refuse, finite log tails and exact support survive cursor replay. One outer lifecycle remains.
Subtraction and modularity — core declarations and validation, compiler wiring, vm boundary I/O, agents and goals. Removed duplicated per-agent checks, write paths and Studio rebinding. +442/-198 = +244 src/cffg lines (81,823 tracked lines, zero file moves). Pre-code and surfaces above. Host carry on the converged state, no extra JIT or schedule. Engine and Colony agree. Discrete and Gaussian pending checkpoints, projected regime v5 and unchanged absent-field forms pass.
Validation — focused carry, checkpoint, clock, prequential, Colony, hygiene and README tests, uv run python tools/check_docs.py, tk dep cycle, git diff --check. uv run python tools/dashboard.py --run-suite at 604260f1 passed 4,579 with 3 skips in 672.524 s (goal <600 s, see cff-26gs). Removing an unused auxiliary sensor cut this file's summed test time from 57.5 to 35.4 s. No coverage dropped. Next cff-zwmp.
