---
id: cff-2eif
status: open
deps: []
links: [cff-31nw, cff-p233]
created: 2026-12-21T19:03:37Z
type: bug
priority: 1
assignee: coopwilliams
tags: [docs, gfe, notation]
---
# Clarify expectation-only P-substitution semantics in CAPABILITIES.md and Guide 01

## Why / Capability

`docs/CAPABILITIES.md` (§3 `ConstraintKind`) and `docs/guides/01-mental-model.md`
("Reading a CFFG Diagram") summarize `ConstraintKind.P_SUBSTITUTION` as
*"Substitutes $p(x \mid \text{rest})$ for $q(x)$ locally"*. Taken literally in
$\iint q(x, z)\log[q(x, z)/p(x \mid z)]\,dx\,dz$, replacing $q(x)$ everywhere by
$p(x \mid z)$ cancels $p(x \mid z)$ between numerator and denominator and leaves
$\log q(z)$ with **zero** epistemic mutual information. Per Part I (§4 Eq. 24;
§5.5 Eq. 32), P-substitution imposes mean-field factorization inside the
log-numerator while substituting $q(x) \mapsto p(x \mid \text{rest})$ **in the
local expectation weight only** (retaining the posterior-predictive marginal
$\log q(x)$ inside the numerator), which is the exact asymmetry producing
$-I(X; \text{rest})$.

## Acceptance Criteria

1. Update the `p_substitution` rows in `docs/CAPABILITIES.md` (§3) and
   `docs/guides/01-mental-model.md` ("Reading a CFFG Diagram") to state explicitly
   that `P_SUBSTITUTION` substitutes $p(x \mid \text{rest})$ for $q(x)$ *in the
   local expectation weight* while retaining predictive $\log q(x)$ in the
   entropy numerator (consistent with `docs/derivations/D01-dynamics-curiosity.md`
   and `docs/derivations/D05-hybrid-gfe-epistemics.md`).
2. Keep both table cells concise (single-sentence scannability) and within root
   and guide line caps (`CAPABILITIES.md` <= 260, `01-mental-model.md` <= 420).
3. Pass `uv run python tools/check_docs.py`,
   `uv run pytest tests/test_hygiene.py tests/test_readme.py`, `tk dep cycle`,
   and `git diff --check`.

## Design & Guardrails

- Ticket- and documentation-only change; no runtime or serialization edits.
- Change-path row: `N/A` (documentation accuracy in `docs/CAPABILITIES.md` and
  `docs/guides/01-mental-model.md`).
- Duplicated execution surfaces: `N/A`.
