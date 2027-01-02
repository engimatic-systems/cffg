---
id: cff-i60c
status: closed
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

## Notes

**2027-01-02T09:22:31Z**

Pre-code design check on #421. North Star reusable time declarations, New IR field + Learnable or checkpoint feature. Extend the existing ClockSpec/TickCursor host transaction. Scope every internal ID and reference, compose disjoint clocks, reject competing physical action ports and guard DATA bonds. Validate an acyclic under forest, explicit source-free EndingOf listeners, one owner per reading, stop targets and keyed Execution. Stage packet lineage once, determine ancestor preemption top-down, settle keyed intervals bottom-up (local observation beats interruption beats deadline), emit renewals top-down from the frozen boundary. Keep run_tick on one write, solve, carry and learning commit or rollback. D16 Hierarchy and PeriodFilter remain frozen. Recursive planning and joint credit belong to cff-xwu0.
Research — which singleton consumers and implicit asdict sites threaten compatibility? High confidence from core/{clock,phases,compose,validate}, vm/{ticks,boundary}, agents/{structure_scoring,_rolling,option_planning,_agent_checkpoint,_gaussian_agent_checkpoint}. Share guarded Execution documents for stage/scoring/checkpoints. Omit inactive component/source fields and use clock v4, cursor v3 and boundary v2 only for new features. Preserve legacy scalar reads and reject ambiguous reads. Matched independent pre-change byte hashes for v1–v3 clocks, v1/v2 cursor, execution receipt and identical retries. Pin these as literals. No second runtime or domain logic.
Check host (JIT numerical kernels unchanged), scheduled/flooded and caller-owned Colony states, current/legacy serializations, 10 levels/50 components, invalid deadlines/parents, sparse reports, action/stop ties, rollback, retries and f32/f64 where applicable. Keep cap-d9ci, cap-a2pw and cwp-vsda coverage unchanged.

**2027-01-02T09:41:36Z**

Implemented in 08542c27. Scope names and GLUE readouts, preserve a single physical action, stage and settle the forest once, then read renewals from one graph solve. Source-free EndingOf, subtree stops, keyed holds, boundary v2 and guarded cursor v3 share the existing host transaction. Clock v1–3, cursor v1/v2, execution receipt and prequential history match independent old bytes. Atomic refusal, exact retries, rollback and 50 components over 10 levels pass on the declared surfaces. No changes to D16 or the protected exit, replay or control tests.
Subtraction and modularity — core declarations, VM acceptance, scoring and option reads now share one implementation. Removed singleton gate and clock-merge restrictions. No extra kernel or solver. Core +440/−143, net +297 and no moves, 82,785 tracked lines (77,298 Python). Two-level matched 7 × 2,000 medians at 25f25bba vs this change ~17.52 vs 17.52 µs for stage and ~14.56 vs 13.36 µs for checkpoint.
Validation — 121 related and 68 final focused tests passed (overlap). uv run python tools/dashboard.py --run-suite passed 4,616, 3 skipped, 553.251 s including 11 new tests (0.72 worker seconds). tools/check_docs.py, git diff --check and tk dep cycle passed. Recursive control, learning and parity carry follow in cff-xwu0.
