---
id: cff-1xig
status: open
deps: [cff-jilz]
links: [cff-gnpn, cff-x6c0]
created: 2026-09-13T15:23:02Z
type: task
priority: 2
assignee: coopwilliams
tags: [serialization, bundle, compatibility, release]
---
# Pin immutable CFFGZ golden fixtures at the first stable release

## Why / Capability

Cooper set the `.cffgz` compatibility policy on 2026-11-27: the **first stable release** establishes the guaranteed backward-compatibility floor, pre-1.0 alpha bundles (including schema 2) remain best-effort, and legacy schema-1 archives lacking learning priors/provenance remain explicitly refused (`README.md`, `docs/ARCHITECTURE.md`, and `docs/LIMITATIONS.md` already document this policy). When CFFG cuts its first stable release tag, we must pin immutable `.cffgz` golden archives produced by that release writer so future versions verify real historical bytes rather than only freshly written test archives.

## Acceptance Criteria

1. At the first stable release cut, commit immutable `.cffgz` golden fixture files produced by that release writer covering point-only models and every shipped `Learnables` family (Dirichlet, NIW, MNIW, and component-NIW/MNIW in both `float32` and `float64`).
2. Automated `load_bundle` regression tests verify that loading each pinned stable fixture restores exact `Template` structure, immutable priors, posterior values, point arrays, ownership, shapes, and dtypes, while continuing to refuse unsupported or provenance-missing legacy schemas explicitly (never silently promoting point-only archives to resumable learning state).
3. Update the version-support table in `README.md`, `docs/ARCHITECTURE.md`, and `docs/LIMITATIONS.md` to name the concrete first-stable release tag and archive schema version.

## Design & Guardrails

- Test restored array values, dtypes, and read-only prior invariants through the public `load_bundle` API rather than comparing raw ZIP archive bytes.
- Architecture change-path row: **Learnable or checkpoint feature** (`src/cffg/bundle.py`, `tests/test_bundle_learning.py`, `README.md`, `docs/ARCHITECTURE.md`, `docs/LIMITATIONS.md`).
- Duplicated execution surfaces: `current/legacy checkpoint` (explicitly exercised between pinned stable fixtures and refused pre-floor archives); `host/JIT`, `flooding/scheduled`, and `single-instance/vmap` are `N/A`.

## Notes

**2026-11-28T05:17:06Z**

Policy settled (Cooper, 2026-11-27): first stable writer is the guaranteed compatibility floor; alpha schema-2 imports are best-effort; schema-1 (`tests/fixtures/rslds-base-4d790231.cffgz`) refusal stands because priors/ownership cannot be reconstructed from point arrays alone. Docs updated; remaining work is gated on cutting the first stable release.
