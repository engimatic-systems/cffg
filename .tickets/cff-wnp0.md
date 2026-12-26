---
id: cff-wnp0
status: closed
deps: []
links: []
created: 2026-12-21T22:34:00Z
type: chore
priority: 3
assignee: coopwilliams
tags: [docs, derivations, hybrid]
---
# Label D05 Proposition 6 continuous parameter novelty as an unshipped analytical extension

## Why / Capability

`docs/derivations/D05-hybrid-gfe-epistemics.md` is indexed under *Shipped Engine
Rules & Planners* in `docs/derivations/README.md`, and Proposition 6 (lines
86–91) presents closed-form continuous parameter novelty
$I(x; \mu_s \mid s) = \frac{1}{2}(\log|V_s + U_s| - \log|V_s|)$ (plus full NIW
Student-$t$ extensions) directly beside shipped Propositions 1–5 without noting
that `src/cffg/specialized/discovery.py` and `src/cffg/hybrid_gfe.py` currently
accept fixed point component arrays `(m, W)` only (`docs/LIMITATIONS.md`
"Between-trial EM rollover").

## Acceptance Criteria

1. Label Proposition 6 in `docs/derivations/D05-hybrid-gfe-epistemics.md`
   explicitly as an *Analytical Extension (Unshipped)* and state in
   `## Scope & Executable Anchors` that shipped `HybridGfePlan` consumes point
   component parameters while `Learnables` rolls forward expected point
   parameters between trials (`docs/LIMITATIONS.md`).
2. Preserve `D05`'s `[← Back to Derivations Index](README.md)` preamble link,
   `| Field | Summary |` table, and `<= 600`-line budget.
3. Pass `uv run python tools/check_docs.py`,
   `uv run pytest tests/test_hygiene.py tests/test_readme.py`, `tk dep cycle`,
   and `git diff --check`.

## Design & Guardrails

- Documentation-only boundary clarification; coordinate with `cdr-d5zu` /
  `cff-toie` if `D05` is edited concurrently.
- Change-path row: `N/A` (derivation scope labeling).
- Duplicated execution surfaces: `N/A`.

## Notes

**2026-12-26T07:57:32Z**

Consolidated into cff-2hf1 (single P3 doc and gate hygiene sweep).
