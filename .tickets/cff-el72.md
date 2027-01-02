---
id: cff-el72
status: open
deps: [cff-zwmp]
links: []
created: 2027-01-02T07:11:29Z
type: feature
priority: 1
assignee: coopwilliams
tags: [wave25, separator, hybrid, exact]
---
# Factor condition_discrete across Gaussian components with Boolean support calibration

## Why / Capability

- **User story:** In a NetHack-scale multi-room dungeon or multi-subsystem rover, one shared global state drives 40 independent local continuous sensors—each local sensor only depends on its own binary mode plus the shared state; similarly, in a regional power grid, one grid-stress regime drives dozens of independent substation meters whose continuous readings should update the shared regime without enumerating $2^{41}$ global combinations.
- **Approach & North Star:** Replace flat Cartesian enumeration in `Engine.condition_discrete` (`src/cffg/vm/separator.py`) with exact factored conditioning: collapse categorical equality classes, split clamped Gaussian forests into connected continuous components $G_r$ conditioned only on their incident discrete subset $D(G_r)$, run global two-pass Boolean support calibration on the discrete junction tree before solving any Gaussian, emit exact local log-evidence tables $\psi_r(D(G_r))$, and calibrate the reduced discrete graph—advancing North Star scalable exact inference.
- **Before vs. after:** Today `condition_discrete(..., max_assignments=...)` enumerates the full product $\prod K_i$ across every discrete variable, refusing a `1 shared + 40 local` model at $2^{41}$ solves even though exact inference takes only `160` local Gaussian solves. Afterward, one unified `condition_discrete(..., budget=...)` API solves factored graphs in $O(\sum_r |D(G_r)|)$ local solves while returning exact marginals, exact `-log Z` ledgers, and budgeted joint queries.
- **Not included yet:** Approximate hypothesis pruning when a graph genuinely exceeds exact separator budget (parked `P3` in `cff-69qb`) and recurrent `x_t → z_{t+1}` gating (`cff-qv2d`, `cff-zqn3`).

## Acceptance Criteria

- Replace `max_assignments=` with a required `budget=` parameter on `Engine.condition_discrete` (clean pre-1.0 break, no parallel entry point). `SeparatorCost` preflights `local_solves`, `table_work`, `peak_bytes` (including intermediate calibration/query cliques), `max_clique`, `flat_assignments`, and names any bottleneck clique or continuous bridge.
- `SeparatorResult` returns $O(\text{solves})$ factored outputs (no eager $2^N$ flat tuples): `discrete_marginals`, `gaussian_marginals`, per-component `conditional_stats`, exact clique-minus-separator discrete entropy plus per-component conditional `ledger` (`total == -log Z`), and budgeted `joint_query(variables, budget=...)` including lazy between-branch $\operatorname{Cov}(x_a, x_b)$. Reuse `cff-zwmp` multi-parent `gaussian_switched_affine` lowering.
- Run exact two-pass Boolean (`any`) support calibration on the discrete junction tree *before* solving any Gaussian component (incorporating equality, hard constraints, DATA, clamps): remotely excluded improper branches never poison valid posteriors, tiny positive mass stays supported despite floating-point underflow, supported improper branches fail loudly (`DIVERGED`), and empty support returns `INFEASIBLE`.
- Qualification witnesses: (1) small exhaustive twins (`f32`/`f64`, variable permutations, hard zeros, remotely excluded improper branch, exact signed ledger vs. `-log Z`); (2) `1 shared + 40 local` model instrumented for zero Cartesian allocation (`2^41 → 160` solves, exact `50% → 79.95%` remote update); (3) 2-branch continuous bridge succeeds exactly (`38×4 + 8 = 160`) while a 40-branch tree bridge returns named `BUDGET_EXHAUSTED`; (4) `x_t → z_{t+1}` recurrence refuses loudly (`UNSUPPORTED`), never silently switching `Engine.run` between BP and exact conditioning.

## Design & Guardrails

- **Pre-code design check:** Record in `tk` how factored conditioning fits inside `src/cffg/vm/separator.py` (`<= +500` net LOC target) and how legacy flat tuple assembly gets deleted rather than kept beside it.
- **Architecture change-path row:** `Runtime numerical or status invariant` (`docs/architecture/README.md`). Check host vs. JIT (where jitted), flooding vs. scheduled (`N/A` for exact conditioner), single `Engine` vs. `Colony` (`vmap`/cost consistency), and checkpoints (`N/A` ephemeral result).
- Update `docs/LIMITATIONS.md` (`L5`) and `docs/CAPABILITIES.md` in the delivering commit; keep `src/cffg/` strictly domain-agnostic.
