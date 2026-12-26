---
id: cff-bq1r
status: closed
deps: []
links: []
created: 2026-12-21T22:34:00Z
type: chore
priority: 3
assignee: coopwilliams
tags: [docs, hygiene]
---
# Extend check_docs.py deleted-doc-path guard to docs/ and clean stale monolithic doc references

## Why / Capability

`tools/check_docs.py:365` (`DELETED_DOC_RE`) currently checks active tickets in
`.tickets/` for references to the retired monolithic architecture and
derivations filenames, but does not scan `docs/` or `src/cffg/`—leaving stale
citations in `docs/READING.md:6` (plain-text D5 mention instead of linking to
`docs/derivations/D05-hybrid-gfe-epistemics.md`),
`docs/todo-notes/glucose-cffg-agent.md:45` (retired `continuous-gaussian.md`),
and twelve module comments/docstrings under `src/cffg/` (`conj.py`,
`core/__init__.py`, `core/ir.py`, `core/validate.py`, `ef.py`, `efrules.py`,
`execution/synchronous.py`, `experiments/hybrid_epistemics.py`, `gauss.py`,
`hybrid_gfe.py`, `mixg.py`, and `structured_recurrence.py`).

## Acceptance Criteria

1. Replace the stale plain-text D5 citation in `docs/READING.md:6` with a
   verified link to `derivations/D05-hybrid-gfe-epistemics.md`, update
   `continuous-gaussian.md` in `docs/todo-notes/glucose-cffg-agent.md:45` to
   point to `docs/guides/03-continuous-and-hybrid.md`, and update the twelve
   `src/cffg/` comments/docstrings to cite their modular `docs/architecture/*.md`
   and `docs/derivations/D*.md` files.
2. Extend `DELETED_DOC_RE` enforcement in `tools/check_docs.py` (including
   `continuous-gaussian.md`) across `find_repo_markdown`,
   `docs/todo-notes/*.md`, and `src/cffg/**/*.py`, with synthetic regression
   tests in `tests/test_hygiene.py`.
3. Pass `uv run python tools/check_docs.py`,
   `uv run pytest tests/test_hygiene.py tests/test_readme.py`, and
   `uv run python tools/dashboard.py --run-suite`.

## Design & Guardrails

- Comment/docstring and documentation-checker hygiene only; zero behavior or
  numerical changes in `src/cffg/`.
- Change-path row: `N/A` (documentation & `tools/check_docs.py` path hygiene).
- Duplicated execution surfaces: `N/A`.

## Notes

**2026-12-26T07:57:32Z**

Consolidated into cff-2hf1 (single P3 doc and gate hygiene sweep).
