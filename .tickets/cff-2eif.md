---
id: cff-2eif
status: open
deps: []
links: [cff-31nw]
created: 2026-12-21T19:03:37Z
type: bug
priority: 1
assignee: coopwilliams
tags: [docs, gfe, notation, learning]
---
# Clarify expectation-only P-substitution and closed-form A-novelty vs mu3(A) tilt in docs

## Why / Capability

Consolidates `cff-2eif` and `cff-p233` into one P1 GFE documentation accuracy
fix: (1) `docs/CAPABILITIES.md` (§3) and `docs/guides/01-mental-model.md`
describe `P_SUBSTITUTION` as replacing $q(x)$ everywhere (which would cancel
$p(x \mid \text{rest})$ and zero out MI) instead of substituting only in the
local expectation weight while retaining predictive $\log q(x)$ in the
numerator; and (2) `docs/guides/02-discrete-aif.md` omits that
`learned_a=True, mu3=False` already drives closed-form single-slice
`A`-parameter novelty via `DIRICHLET.expected_probability_log_probability`
(`src/cffg/kernels/efrules.py:283-288`), whereas `mu3=True` (`cffg.mu3_is.v1`) adds
the backward multi-slice functional tilt $\mu_3(A)$ (`D06b`).

## Acceptance Criteria

1. Update the `p_substitution` rows in `docs/CAPABILITIES.md` (§3) and
   `docs/guides/01-mental-model.md` ("Reading a CFFG Diagram") to state that
   `P_SUBSTITUTION` substitutes $p(x \mid \text{rest})$ for $q(x)$ *in the
   local expectation weight only* while retaining predictive $\log q(x)$ in
   the entropy numerator (`D01`, `D05`).
2. Update `docs/guides/02-discrete-aif.md` ("Epistemic Channels at a Glance")
   so `learned_a=True, mu3=False` documents both state disambiguation and
   closed-form single-slice `A`-novelty (crediting Part II App. C.1 and
   exact Dirichlet $\mathbb{E}_{q(A)}[A\log A]$ at held $q_0(A)$), and
   `learned_a=True, mu3=True` documents what `cffg.mu3_is.v1` adds: the
   backward multi-slice functional tilt $\mu_3(A)$ via self-normalized IS.
3. Keep `CAPABILITIES.md <= 260`, `01-mental-model.md <= 420`,
   `02-discrete-aif.md <= 420` (<=3-sentence paragraphs), and pass
   `uv run python tools/check_docs.py`,
   `uv run pytest tests/test_hygiene.py tests/test_readme.py`, `tk dep cycle`,
   and `git diff --check`.

## Design & Guardrails

- Documentation-only accuracy fix verified against `src/cffg/kernels/rules.py`,
  `src/cffg/kernels/efrules.py:283-288`, `src/cffg/models/rollout.py`, and
  `src/cffg/vm/ledger_terms.py`.
- Change-path row and duplicated execution surfaces: `N/A`.
