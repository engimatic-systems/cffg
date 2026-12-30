---
id: cwp-e76h
status: closed
deps: [cwp-723z, cap-ttwq, cff-03s5]
links: [cff-464o, cff-1xig, cff-r864]
created: 2026-12-26T07:57:06Z
type: task
priority: 2
assignee: coopwilliams
tags: [wave15, agents, cleanup]
---
# Freeze Hierarchy as D16 oracle and retire duplicated two-rate agent plumbing

## Why / Capability

Maintaining `Hierarchy` as a parallel production runtime alongside the
scheduled `Template` + unified `RollingAgent` forces Wave 2–4 features
(`cff-464o`, `cwp-xbdp`, `cwp-7sud`) to duplicate lifecycle, goal-window, and
checkpoint code. Once `cff-03s5` proves full two-rate parity on the scheduled
path, freezing `Hierarchy` as the compact D16 exact reference cuts surface
area without losing exact verification.

## Acceptance Criteria

- Verify that `Template` + `cap-ttwq` + `cwp-723z` + `cff-03s5` reproduce
  `Hierarchy`'s joint rollover, pending and committed slow credit, signed
  7-term BFE, learned goal window, and checkpoint continuation in `f32`/`f64`
  (including zero support, missing readings, and 100× ticks).
- Freeze `Hierarchy` (`hierarchy_kernel.py` + `hierarchy_model.py`) strictly
  as the D16 exact categorical reference oracle while preserving legacy
  checkpoint replay compatibility.
- Retire duplicated production wrappers (`hierarchy_goals.py` and
  `hierarchy_io.py` duplication where superseded by the unified rolling
  lifecycle) only on proven replay parity, and update Wave 2–4 tickets
  (`cff-464o`, `cwp-xbdp`, `cwp-7sud`) so they target the unified rolling
  runtime plus `Engine` instead of adding a third `Hierarchy` runtime path.
- Update `docs/CAPABILITIES.md`, `docs/architecture/runtime-and-agents.md`,
  and `docs/architecture/time.md`, and pass `tools/check_docs.py` and
  `uv run python tools/dashboard.py --run-suite`.

## Design & Guardrails

- Pre-code check: record in `tk` every duplicated `Hierarchy` path retired
  and verify zero loss of D16 mathematical oracle coverage.
- Change-path row: **Learnable or checkpoint feature**. Verify `host/JIT`,
  `flooding/scheduled` reference, and `current/legacy` replay; `vmap` N/A for
  host D16 reference.

## Notes

**2026-12-27T10:59:36Z**

Pre-code design check — No new IR, Arena, Engine operation or second coordinator. Prove the scheduled Template + RollingAgent path matches the D16 observer at both precisions first. Keep the exact hierarchy_kernel and hierarchy_model math and the legacy entry points. Isolate the observer from production by moving the shared conditional boundary, planning and numeric replay into the rolling implementation. Retire hierarchy_goals as a separate episode owner by sharing the categorical goal counts, staging and rollover. Retire hierarchy_io's duplicated count validation and same-directory publication in favor of the existing rolling checkpoint rules. Preserve its NPZ v1–4 reader and nested CFFGZ adapter for legacy replay. No new behavior targets Hierarchy.

Learnable or checkpoint feature — compare host/JIT, automatic/flooding unroll, current and legacy archive replay, fast-only and rollover, pending and committed slow counts, all seven terms, missing and zero support, f32/f64 and 100× ticks, failed publication. Single/vmap N/A for host D16. Update cff-464o, cwp-xbdp and cwp-7sud owners without changing their dependency gates.

**2026-12-27T11:11:20Z**

Scheduled windows matched the D16 observer before and after cleanup in f32/f64 over 202 ticks including zero prior, missing observations, all seven signed terms, slow credit cutoffs, goal episodes, pre/post rollover and pending-proposal restart. Preserved old unscheduled and v1–4 replay, isolated the observer, unified goal state, positive-count checks and atomic file publication. Native CFFGZ levels are now encoded in memory. Docs and the three future tickets target Engine and RollingAgent.

149 focused tests passed with the host/JIT and auto/flood reference. uv run python tools/dashboard.py --run-suite completed all 4,126 in 359.93s, exit 0, JAX GC warning after final test. No lost D16 coverage. Next cff-7i74.

Prerequisite --> dependent (unchanged tk edges)
[x] cap-ttwq + cwp-723z + cff-03s5 --> [x] cwp-e76h
[x] cap-t93p + cap-fffn --> [ ] cff-7i74 (ready)
                              +--> [ ] cwp-7sud --> [ ] cwp-wgcm
                              +--> [ ] cwp-xbdp (+ [x] cwp-ploz)
[ ] cff-464o (parallel, ready) --> [ ] cwp-mm2t (+ cff-m3xj, cwp-zxso)
