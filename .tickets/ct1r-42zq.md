---
id: ct1r-42zq
status: closed
deps: []
links: []
created: 2026-12-12T21:12:49Z
type: bug
priority: 1
assignee: coopwilliams
tags: [studio, agent]
---
# Rename wires in Gaussian and hybrid rolling agent windows in Studio

## Why / Capability

Tier 1 audit 6.5. A sensor wire can be reviewed in Studio, but renaming
it fails on certified Gaussian and hybrid rolling models. In the plan and
filter fixtures from `tests/test_gaussian_agent.py` and
`tests/test_hybrid_rolling_agent.py`, send `rename_variable` from y to signal.
All four specs raise `AttributeError` because `rename_refs` reads categorical
`beliefs`. The categorical agent correctly rewrites a posterior and reloads.

## Acceptance Criteria

1. Preview and commit sensor, plan action and filter posterior renames on
   Gaussian and hybrid windows. Reopen exported models and execute a rolling
   step against the originals. Match carried beliefs, actions, FE and status.
   Keep categorical action and multi-belief posterior coverage.
2. Rewrite matching factor edge references, port variable targets, edge
   constraints, agent wire bindings, axes and stable annotation anchors.
   Preserve prior and transition factor names, port IDs, control blobs,
   command labels and coordinate order even when a name matches the wire.
3. Reject collisions or invalid bindings with a command diagnostic and no
   revision change. Check `connect_ports` as another caller of the same helper,
   including a connection that would remove a required boundary port.

## Design & Guardrails

- **Studio model editing & experiments** and **New IR field** for existing
  bindings in `docs/architecture/README.md`. Follow cff-7piw, cff-3nr4 and cff-wdhj.
  Check `studio/editing.py` against `core/gaussian_agent.py` and `AgentSpec`,
  browser/API admission, template JSON, compiler validation and native bundles.
- Host/JIT, flooding/scheduled, single/vmap and current/legacy checkpoints
  are N/A for a host reference edit. Exercise float32/64 and a 10× wider state
  vector. Preserve array values and exact-zero selector support. No rule change.
- Extend `tests/test_studio.py`.

## Notes

**2026-12-20T04:32:12Z**

Rewrites wire fields by agent type and guards required boundary ports. Five rename tests passed including export, rolling feedback, exact-zero selector support and categorical multi-belief declarations. References to ports, blobs and labels remain stable.
