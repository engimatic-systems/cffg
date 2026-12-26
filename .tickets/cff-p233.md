---
id: cff-p233
status: closed
deps: []
links: [cff-2eif]
created: 2026-12-21T19:03:37Z
type: bug
priority: 1
assignee: coopwilliams
tags: [docs, gfe, learning]
---
# Clarify closed-form A-novelty (mu3=False) vs multi-slice functional mu3(A) tilt in Guide 02

## Why / Capability

In `docs/guides/02-discrete-aif.md` ("Epistemic Channels at a Glance"), row 2
describes `learned_a=True, mu3=False` as *"State disambiguation under expected
Dirichlet sensor moments"* while row 3 describes `learned_a=True, mu3=True` as
*"Novelty about uncertain sensor columns (`A`) via `cffg.mu3_is.v1`"*. In actual
engine execution (`src/cffg/rules.py:_dirichlet_stats`,
`src/cffg/efrules.py:283-288`, and `src/cffg/ledger_terms.py:253`),
`learned_a=True, mu3=False` pairs Part II Appendix C.1's column-entropy
expression $\overline{\mathbf{h}(\mathbf{A})}$ (and tentative-decision predictive
$\log(\overline{\mathbf{A}}\overline{\mathbf{z}})$, where Appendix C.1 wrote a
point-mass $q(\mathbf{A}) = \delta(\mathbf{A} - \overline{\mathbf{A}})$
approximation) with CFFG's exact closed-form Dirichlet expectation
`DIRICHLET.expected_probability_log_probability`
($\mathbb{E}_{q(A)}[A_{xz}\log A_{xz}] = \frac{\alpha_{xz}}{\alpha_{0z}}[\psi(\alpha_{xz}+1) - \psi(\alpha_{0z}+1)]$),
driving single-slice `A`-parameter novelty $\mathbb{E}_{q(z)}[I(X; A \mid Z)]$
through $\mu_2(z)$ (`parameter_aware_epistemic` in `fe_breakdown`) without
particles. What `mu3=True` adds is the backward functional planning message
$\mu_3(A)$ tilting $q^*(A) \propto q_0(A)\exp(\sum_t \varphi_t(A))$ across future
slices (`D06b`).

## Acceptance Criteria

1. Update `docs/guides/02-discrete-aif.md` ("Epistemic Channels at a Glance") so
   `learned_a=True, mu3=False` states that it drives both state disambiguation
   and closed-form single-slice `A`-parameter novelty, crediting Part II
   Appendix C.1 for the column-entropy expression (and tentative-decision
   $\log(\bar{A}\bar{z})$ predictive) alongside CFFG's exact Dirichlet
   $\mathbb{E}_{q(A)}[A \log A]$ digamma moment (`src/cffg/efrules.py:283-288`)
   at held $q_0(A)$.
2. Update the `learned_a=True, mu3=True` row to state what `cffg.mu3_is.v1`
   actually adds: the backward functional planning message $\mu_3(A)$ tilting
   $q^*(A)$ across future slices via self-normalized importance sampling
   (`docs/derivations/D06b-functional-mu3.md`).
3. Keep `docs/guides/02-discrete-aif.md` within its <= 420-line budget and
   3-sentence paragraph rule, and pass `uv run python tools/check_docs.py`,
   `uv run pytest tests/test_hygiene.py tests/test_readme.py`, `tk dep cycle`,
   and `git diff --check`.

## Design & Guardrails

- Documentation-only correction verified against `src/cffg/rules.py:_dirichlet_stats`,
  `src/cffg/efrules.py:283-288`, `src/cffg/models/rollout.py`, and
  `src/cffg/ledger_terms.py`.
- Change-path row: `N/A` (user-guide accuracy).
- Duplicated execution surfaces: `N/A`.

## Notes

**2026-12-26T07:57:32Z**

Consolidated into cff-2eif (single P1 GFE documentation accuracy ticket).
