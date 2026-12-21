---
id: cff-mlah
status: closed
deps: [chgr-g6k8]
links: []
created: 2026-12-17T04:31:24Z
type: bug
priority: 1
assignee: coopwilliams
parent: chgr-tnds
tags: [hybrid, ledger, scoring, contract]
---
# Mark Gaussian mixture ledgers approximate and guard batch BFE structure scoring

## Why / Capability

D03.2 (`chgr-g6k8`) showed ordinary assumed-density Gaussian mixture BP
(`gaussian_mixture`, `gaussian_mixture_linear`) has no global evidence bound in
either direction (quadrature gives `-0.04167` at $z=0$ and `+0.04026` at
$z=1.5$; multi-step chains can understate $-\log p(y)$ by $>170$ nats). Yet
`ObjectiveLedger.contract` still returns `approximate=None` for
`arena.mix_groups` (omitting them from `objective_metadata`), and
`structure_scoring.compare_candidates` ranks acyclic `gaussian_mixture*` graphs
on raw `total_bfe` with `approximation=None`—allowing a spurious switching
model to beat an exact linear-Gaussian model via negative collapse bias.

## Acceptance Criteria

1. **Ledger contract & metadata (`src/cffg/ledger.py`):** For non-empty
   `arena.mix_groups` (alone or with `interval EP` / `gaussian_nonlinear`),
   `engine.objective_contract` reports `approximate=True`,
   `evidence_bound=None`, and names moment-collapsed Gaussian mixtures without
   breaking exact trees, `semiring="max"`, or interval/nonlinear contracts.
   Populate `objective_metadata` for `mix_groups` (`approximate=True`,
   `evidence_bound=None`), keeping D05's node-local `hybrid_gfe` optimistic
   bound distinct from graph-level bounds across D03 edges.
2. **Batch-BFE scoring guard (`src/cffg/structure_scoring.py`):** Reject
   `gaussian_mixture*` candidates from legacy raw-BFE `compare_candidates`
   (alongside `adaptive_gaussian` and GFE) with an actionable error pointing to
   causal prequential predictive scoring (`cff-m3xj`). Add a regression proving
   a spurious 2-regime `gaussian_mixture_linear` model cannot beat a true
   1-regime `gaussian_linear` model via negative collapse bias.
3. **Hostile inputs & scale:** Cover exact-zero (`NEG`) selector support
   (including single-active-component mixtures), missing `DATA` rows, improper
   noise/cavities, composed `mix_groups` + `interval EP` + `gaussian_nonlinear`,
   `float32`/`float64`, and a $10\times$ switching chain across single `Engine`
   (`grouped=False`) and `Colony` (`grouped=True`).
4. **Doc & test parity:** Clear any remaining stale D03 "lower-bound BFE"
   claims (`docs/architecture/README.md`, `docs/architecture/arenas-and-hybrid.md`,
   `docs/derivations/README.md`, `docs/guides/01-mental-model.md`,
   `tests/test_mixg.py`, `tests/test_switching_kf.py`) and update
   `docs/LIMITATIONS.md`.

## Design & Guardrails

- Change-path row: `docs/architecture/README.md` **Runtime numerical or status
  invariant** (`ledger.py`, `structure_scoring.py`, `tests/test_ledger.py`,
  `tests/test_structure_scoring.py`).
- Duplicated surfaces: verify `host/JIT`, `flooding/scheduled` (`auto`,
  `two_pass`, `flood`), and `single-instance/vmap` (`grouped=True` `Colony` vs.
  `grouped=False` `Engine`); `current/legacy checkpoint` is `N/A`.
- North Star guardrail (`docs/NORTH_STAR.md`): never invent a heuristic
  tolerance margin around raw `Engine.bfe` to admit collapsed mixtures into
  batch BFE ranking.



## Notes

**2026-12-20T04:34:50Z**

Graph contract and per-node metadata identify moment collapse with no evidence bound. Both candidate paths exclude mixtures before fitting. Three focused objective and ranking tests passed including a ten-step switch. Audited D3 docs and numerical tests already distinguish the local projection from global bounds.
