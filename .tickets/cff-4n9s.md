---
id: cff-4n9s
status: closed
deps: []
links: []
created: 2026-12-21T22:34:00Z
type: chore
priority: 3
assignee: coopwilliams
tags: [docs, architecture, citations]
---
# Add studio and dev extras to tooling-and-studio.md Dependency Policy and refine Part II Fig. 8/9 citations

## Why / Capability

`docs/architecture/tooling-and-studio.md` has two minor as-built discrepancies:
(1) `## Dependency and Interchange Policy` (line 171) omits the `studio`
optional extra (`fastapi`, `httpx`, `uvicorn`, `watchfiles`) and `dev` packages
`pytest-xdist` and `pyyaml` declared in `pyproject.toml:22-31`; and (2)
Verification Tier 3 (line 20) cites `(Part II Fig. 9)` alone for *"multi-trial
A-learning win-rate curves where GFE outperforms single-bead BFE ablations"*,
whereas in Part II §7.1 (`notes/pt2.txt:1454-1535`) **Fig. 8** gives the
100-trial GFE-vs-single-bead-BFE ablation and **Fig. 9** gives the $R = 100$-run
win-average curve and bimodal local-optima histogram.

## Acceptance Criteria

1. Update `Dev & optional groups` in `docs/architecture/tooling-and-studio.md`
   (`## Dependency and Interchange Policy`) to include the `studio` optional
   extra (`fastapi`, `httpx`, `uvicorn`, `watchfiles`) and `dev` dependencies
   `pytest-xdist` and `pyyaml` matching `pyproject.toml`.
2. Update Verification Tier 3 in `docs/architecture/tooling-and-studio.md:20` to
   cite `Part II §7.1 Figs. 8–9` (Fig. 8 single-bead BFE ablation; Fig. 9
   100-run win-rate and local-optima reliability), and refine
   `docs/LIMITATIONS.md:16` (`H6`) to cite `Part II §4.5, §7.1 Fig. 9`.
3. Keep `## Dependency and Interchange Policy` free of child `###` subsections
   (`check_architecture_headings` in `tools/check_docs.py`), and pass
   `uv run python tools/check_docs.py`,
   `uv run pytest tests/test_hygiene.py tests/test_readme.py`, `tk dep cycle`,
   and `git diff --check`.

## Design & Guardrails

- Documentation-only accuracy update; do not alter `pyproject.toml` dependencies.
- Change-path row: `N/A` (architecture & limitations citation accuracy).
- Duplicated execution surfaces: `N/A`.

## Notes

**2026-12-26T07:57:32Z**

Consolidated into cff-2hf1 (single P3 doc and gate hygiene sweep).
