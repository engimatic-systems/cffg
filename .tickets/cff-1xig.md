---
id: cff-1xig
status: open
deps: [cff-jilz, cff-r864, cap-d9ci, cwp-8nyk, cff-831g, cff-sq28, cwp-wath]
links: [cff-gnpn, cff-x6c0, cwp-e76h]
created: 2026-09-13T15:23:02Z
type: task
priority: 2
assignee: coopwilliams
tags: [serialization, bundle, compatibility, release]
---
# Pin immutable CFFGZ golden fixtures at the first stable release

## Why / Capability

Cooper set the `.cffgz` compatibility policy on 2026-11-27: the **first stable release** establishes the guaranteed backward-compatibility floor, pre-1.0 alpha bundles (including schema 2) remain best-effort, and legacy schema-1 archives lacking learning priors/provenance remain explicitly refused. When CFFG cuts its first stable release tag, we must pin immutable `.cffgz` golden archives produced by that release writer so future versions verify real historical bytes rather than only freshly written test archives.

## Acceptance Criteria

- Schedule this cut after cap-d9ci, cwp-8nyk, cff-831g, cff-sq28 and
  cff-r864. Review clock fields, learned gains, scoped ownership and failure
  metadata on the candidate. Separate bundle fields from live checkpoints.
  For each change show reader compatibility, explicit migration or named
  refusal. Check old files never acquire invented phases or diagnostics.
- The actual first stable writer fixes the floor. If the release is moved
  earlier, explicitly replan unshipped prerequisites before tagging and
  still commit fixtures for that first writer. Never reset the guarantee.
- At the first stable release cut, commit immutable `.cffgz` golden fixture files produced by that release writer covering point-only models and every shipped `Learnables` family (Dirichlet, NIW, MNIW, and component-NIW/MNIW in both `float32` and `float64`).
- Automated `load_bundle` regression tests verify that loading each pinned stable fixture restores exact `Template` structure, immutable priors, posterior values, point arrays, ownership, shapes, and dtypes, while continuing to refuse unsupported or provenance-missing legacy schemas explicitly (never silently promoting point-only archives to resumable learning state).
- Record the concrete first-stable release tag and archive schema version as the backward-compatibility floor in bundle documentation.

## Design & Guardrails

- Test restored array values, dtypes, and read-only prior invariants through the public `load_bundle` API rather than comparing raw ZIP archive bytes.
- Architecture change-path row: **Learnable or checkpoint feature** (`src/cffg/vm/bundle.py`, `tests/test_bundle_learning.py`).
- Duplicated execution surfaces: `current/legacy checkpoint` (explicitly exercised between pinned stable fixtures and refused pre-floor archives); `host/JIT`, `flooding/scheduled`, and `single-instance/vmap` are `N/A`.

## Notes

**2026-11-28T05:17:06Z**

Policy settled (Cooper, 2026-11-27): first stable writer is the guaranteed compatibility floor; alpha schema-2 imports are best-effort; schema-1 (`tests/fixtures/rslds-base-4d790231.cffgz`) refusal stands because priors/ownership cannot be reconstructed from point arrays alone. Docs updated; remaining work is gated on cutting the first stable release.

**2026-12-30T06:40:00Z**

Release cut explicitly deferred by Cooper (`cwp-4tox`) pending DevOps release-setup review; `cff-1xig` remains gated on whichever 1.0 release Cooper schedules and always pins that first stable writer.
