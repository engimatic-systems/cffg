---
id: cwp-e76h
status: open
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
