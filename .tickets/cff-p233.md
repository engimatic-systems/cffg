---
id: cff-p233
status: open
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
engine execution (`src/cffg/rules.py:_dirichlet_stats` and
`src/cffg/ledger_terms.py:253`), `learned_a=True, mu3=False` already evaluates
exact closed-form Dirichlet conditional entropy
$\tilde{h}_z = -\sum_x \mathbb{E}_{q(A)}[A_{xz}\log A_{xz}]$, driving full
single-slice `A`-parameter novelty $\mathbb{E}_{q(z)}[I(X; A \mid Z)]$ through
$\mu_2(z)$ (`parameter_aware_epistemic` in `fe_breakdown`) without particles.
What `mu3=True` adds is the backward non-conjugate functional planning message
$\mu_3(A)$ that tilts $q^*(A) \propto q_0(A)\exp(\sum_t \varphi_t(A))$ across
future planning slices (`D06b`), at the cost of fixed-particle IS and host-serial
`Colony` execution. Fixing this table prevents users from paying IS overhead
when analytic Dirichlet novelty suffices.

## Acceptance Criteria

1. Update `docs/guides/02-discrete-aif.md` ("Epistemic Channels at a Glance") so
   `learned_a=True, mu3=False` explicitly states that it drives both state
   disambiguation and closed-form `A`-parameter novelty via exact Dirichlet
   $\mathbb{E}[A \log A]$ moments at held $q_0(A)$ (Part II App. C.1).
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
  `src/cffg/models/rollout.py`, and `src/cffg/ledger_terms.py`.
- Change-path row: `N/A` (user-guide accuracy).
- Duplicated execution surfaces: `N/A`.
