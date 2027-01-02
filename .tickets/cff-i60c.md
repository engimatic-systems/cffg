---
id: cff-i60c
status: open
deps: [cff-d8li]
links: []
created: 2027-01-02T07:11:29Z
type: feature
priority: 1
assignee: coopwilliams
tags: [wave25, time, hierarchy, clocks]
---
# Lift ClockSpec, scoped composition, and nested gates to arbitrary N levels

## Why / Capability

- **User story:** In NetHack, a mission-level goal ("reach Sokoban") spans branch-level subgoals ("clear room") which span single-turn actions; similarly, in warehouse logistics, a weekly fleet schedule governs daily zone dispatches which govern minute-by-minute robot trajectories, where cancelling one zone dispatch must cascade down to its robots without resetting the weekly plan.
- **Approach & North Star:** Remove all structural depth-2 ceilings in `ClockSpec`, `Component`, `TerminationGate`, `Execution`, and `compose.merge` by adding explicit parent nesting (`Component.under`), full internal ID scoping (`ClockSpec.scoped()`), source-free `EndingOf(child)` listeners, ancestor-preemption-first settlement, targeted cascading stops, and keyed interval/ending state—advancing North Star composable multi-scale logical time.
- **Before vs. after:** Today `compose.merge` forbids merging two clocks, `phases.py` allows at most one `TerminationGate`, `ClockSpec.scoped()` leaves internal IDs unscoped, `Execution` assumes 2 tiers, and `stop` is global. Afterward, arbitrary $N$-level clock forests compose from independent templates with collision-free settlement, targeted downward-cascading stops, and full wire compatibility for legacy 1–2 level clocks.
- **Not included yet:** Recursive multi-level planning/learning across `L3 → L2 → L1` (`cff-xwu0`) and contextual/inferred scheduling (`cwp-xbdp`, parked `P3`).

## Acceptance Criteria

- Add `Component.under: str | None = None` (validated acyclic forest) and namespace all internal `EventSource` and `Component` IDs/refs (`name`, `sources`, `after`, `copy_of`, `under`, `gate.observed`, `EndingOf` refs, and `stop` `targets`) in `ClockSpec.scoped()`, enabling `compose.merge` to merge clocks safely while `compose.bond` continues protecting physical `clock.ports` `DATA` (inter-level links use `PortRole.GLUE`). Resolve competing `action_port` bindings explicitly (validation refusal or component-keyed binding).
- Support source-free `EndingOf(child)` rollover listeners (keeping `check_filter()` clean; intermediate `L2` pairs a periodic sensor component with a source-free `EndingOf(L1_gate)` rollover component in one `Template`; anonymous `"ending"` stays valid only for `<= 1` gate; forced readings never manufacture endings).
- Enforce collision-free settlement: stage evidence once → compute ancestor preemption masks (from stops, observed completions, and scheduled renewals) before bottom-up settlement → settle gates bottom-up (`observed completion > interruption > expiry`, unobserved censored, physical-tick durations by default; child closure wakes listener without auto-completing parent) → renew top-down (`LN → ... → L1`) with frozen sibling inputs → commit or roll back atomically.
- Add `EventSource(kind="stop", targets=())` (empty = legacy global stop; named targets cascade down `under` subtrees while sparing ancestors/siblings) and key `intervals`, `endings`, and `Execution.options` by component while preserving ergonomic 1-level usage.
- Guard serialization across `clock.py` (`document`, `stage`, `checkpoint`), `phases.py` (`Component` serialization of `under`), `structure_scoring.py` (`Execution` hashing), and versioned `BoundaryDigest` so default new fields are omitted in legacy v1–v3 `ClockSpec` / v1–v2 `TickCursor` bytes (selecting v4/v3 by active features, including nesting even with 1 gate), preserving `ClockSpec.identity`, duplicate-delivery hashes, and 2-level performance parity. Keep `Hierarchy`/`PeriodFilter` frozen (`cwp-e76h`).
- Numerical/scale robustness: validate zero-duration / expired / cyclic-`under` (loudly refused), duplicate delivery (identical retries are no-ops; conflicting duplicates fail loudly), `float32`/`float64` where applicable, and 10-level / 50-component clock forests without quadratic blowup.

## Design & Guardrails

- **Pre-code design check:** Record in `tk` how all 8 audited depth-2 walls (`compose.py`, `clock.py`, `phases.py`, `Execution`, `TickCursor`, `BoundaryDigest`, `run_tick`, checkpoints) are generalized cleanly atop `cff-d8li` (`CarrySpec`) with zero parallel clock runtime.
- **Architecture change-path row:** `New IR field` and `Learnable or checkpoint feature` (`docs/architecture/README.md`). Check host vs. JIT (`N/A` clock orchestration), flooding vs. scheduled, `Engine` vs. `Colony` (caller-owned cursor), and current vs. legacy checkpoints (`v1–v3` `ClockSpec` & `v1–v2` `TickCursor` exact byte/hash tests).
- Preserve all `cap-d9ci`, `cap-a2pw`, and `cwp-vsda` clock tests unchanged.
