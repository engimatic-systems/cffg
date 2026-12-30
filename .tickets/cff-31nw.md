---
id: cff-31nw
status: closed
deps: []
links: [cff-2eif]
created: 2026-12-21T19:03:37Z
type: bug
priority: 1
assignee: coopwilliams
tags: [viz, docs, notation, studio]
---
# Replace partial-derivative glyph ∂ with Dirac delta δ in cffg.viz beads, SVGs, and docs

## Why / Capability

In CFFG graphical notation (Part I §5.3 Eq. 30, Figs. 10–11), point-mass form
constraints and clamped data terminals represent $g(s_i) = \delta(s_i - \hat{s}_i)$
with an inscribed lowercase Greek delta `δ` (`U+03B4`). While Studio's browser
canvas (`src/cffg/studio/static/graph.js:311`) already renders `"δ"`,
`src/cffg/viz/svg.py:37` defines `_BEAD_SYMBOLS["delta"] = "∂"` (`U+2202`, the
partial-differential operator), propagating `∂` into every rendered SVG in
`docs/assets/*.svg`, `tests/golden/*.svg`, `docs/CAPABILITIES.md`, and
`docs/guides/01-mental-model.md`. Aligning `cffg.viz` and the docs on `δ`
restores mathematical notation parity with Part I/II and Studio.

## Acceptance Criteria

1. Update `_BEAD_SYMBOLS["delta"]` in `src/cffg/viz/svg.py` from `"∂"` (`U+2202`)
   to `"δ"` (`U+03B4`), matching `src/cffg/studio/static/graph.js:311`.
2. Regenerate all canonical documentation diagrams via
   `uv run python tools/render_doc_diagrams.py` (`docs/assets/*.svg`) and update
   `tests/golden/*.svg` plus glyph assertions in `tests/test_kalman.py` and
   `tests/test_viz_layout.py`.
3. Replace `∂` bead references with `δ` in `docs/CAPABILITIES.md` (§3
   `ConstraintKind`) and `docs/guides/01-mental-model.md` ("Reading a CFFG
   Diagram"), and verify zero remaining `"∂"` bead glyphs across `src/`, `docs/`,
   and `tests/`.
4. Pass `uv run python tools/check_docs.py` and the full short suite via
   `uv run python tools/dashboard.py --run-suite`.

## Design & Guardrails

- Change-path row: **Studio model editing & experiments** / `cffg.viz` diagram
  pipeline (`docs/architecture/README.md`, `src/cffg/viz/svg.py`,
  `tools/render_doc_diagrams.py`, `tests/test_viz_layout.py`).
- Duplicated execution surfaces: verify `cffg.viz` SVG output agrees with Studio
  canvas rendering (`src/cffg/studio/static/graph.js`); `host/JIT`,
  `flooding/scheduled`, `single-instance/vmap`, and `current/legacy checkpoint`
  are `N/A`.

## Notes

**2026-12-27T07:51:59Z**

Pre-code design check — Studio model editing & experiments / viz diagrams. Change the existing delta symbol and regenerate canonical SVGs. Browser beads already use δ, but DATA terminals draw a short horizontal stroke. Share the browser glyph there too, preserving dark contrast on filled terminals. Verify SVG control coordinates and filled terminals, Studio mark output and rendered docs. No IR, Arena, Engine or numerical change. Host/JIT, schedules, batching and current/legacy checkpoints N/A.

**2026-12-27T07:58:34Z**

SVGs and Studio use δ on both DELTA and DATA. Regenerated assets and goldens differ in exactly 18 glyphs across nine files. No partial-derivative bead remains in src, tests or docs. Node drawRecord check, 96 focused tests, docs check and all 3,970 dashboard tests passed (326 s). Next is cff-2eif.
