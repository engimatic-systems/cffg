---
id: cff-dscg
status: closed
deps: [cff-dw1s, cff-tdpg]
links: []
created: 2026-12-20T12:40:00Z
type: chore
priority: 1
assignee: coopwilliams
tags: [docs, hygiene]
---
# Enforce facade summary counts, derivation headers, and architecture heading hierarchy in check_docs.py

## Why / Capability

Reviewing the Wave 0 PR chain (`#332–#341`) surfaced three recurring mechanical
documentation slips:
1. `<summary><code>cffg*</code> ... (N)</summary>` export counts in `docs/CAPABILITIES.md`
   drifted from `len(module.__all__)` when symbols were added (`#337`).
2. Newly authored `docs/derivations/D*.md` files (`D15a`, `D21` in `#339`) omitted
   `[← Back to Derivations Index](README.md)` and the standard `| Field | Summary |`
   header table.
3. `docs/architecture/*.md` edits placed `###` subsections either above the first `## `
   heading (`factor-kernels.md`) or appended at EOF under `## Dependency and Interchange
   Policy` (`#338` `tooling-and-studio.md`).

Automating all three checks in `tools/check_docs.py` (with `tests/test_hygiene.py`
coverage and a concise `AGENTS.md` scannability rule) catches them deterministically
during local doc validation.

## Acceptance Criteria

1. Verify `docs/CAPABILITIES.md` `<summary><code>{module}</code> ... (N)</summary>` counts
   against `len(module.__all__)` across `cffg`, `cffg.core`, `cffg.models`, and `cffg.viz`.
2. Add `check_derivation_headers(repo)` requiring every `docs/derivations/D*.md` file to
   include `[← Back to Derivations Index](README.md)` and a `| Field | Summary |` table
   before the first `## ` section.
3. Add `check_architecture_headings(repo)` (and Scannability Rule 6 in `AGENTS.md`)
   rejecting `###` subsections placed before the first `## ` heading or under terminal
   `## Dependency and Interchange Policy` in `docs/architecture/*.md`.
4. Cover both the live repository and synthetic failure cases in `tests/test_hygiene.py`.

## Design & Guardrails

- Change-path row: isolated documentation hygiene tooling (`tools/check_docs.py`,
  `tests/test_hygiene.py`, `AGENTS.md`); no `src/cffg/` runtime, compiler, solver, or
  serialization behavior changes.
- Duplicated execution surfaces: `N/A`.

## Handoff

- **2026-12-20 (`docs/tighten-doc-structure-checks`, stacked on `#343`):**
  - Added `<summary>` export-count parity, `check_derivation_headers`, and `check_architecture_headings` to `tools/check_docs.py`, Scannability Rule 6 to `AGENTS.md`, and live + synthetic unit tests in `tests/test_hygiene.py`.
  - **Isolated validation rationale & results:** Documentation hygiene checks only. Verified `tools/check_docs.py` (0 errors across all 25 `D*.md` files, 7 `docs/architecture/*.md` files, and 4 package facades), `pytest tests/test_hygiene.py tests/test_readme.py`, `tk dep cycle`, and `git diff --check`.
