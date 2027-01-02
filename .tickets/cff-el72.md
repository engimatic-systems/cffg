---
id: cff-el72
status: closed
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
- **Approach & North Star:** Replace flat Cartesian enumeration in `Engine.condition_discrete` (`src/cffg/vm/separator.py`) with exact factored conditioning: build on existing equality-class collapsing to split clamped Gaussian forests into connected continuous components $G_r$ conditioned only on their incident discrete subset $D(G_r)$, run global two-pass Boolean support calibration on the discrete junction tree before solving any Gaussian, emit exact local log-evidence tables $\psi_r(D(G_r))$, and calibrate the reduced discrete graph—advancing North Star scalable exact inference.
- **Before vs. after:** Today `condition_discrete(..., max_assignments=...)` enumerates the full product $\prod K_i$ across every discrete variable, refusing a `1 shared + 40 local` model at $2^{41}$ solves even though exact inference takes only `160` local Gaussian solves. Afterward, one unified `condition_discrete(..., budget=...)` API solves factored graphs in $O(\sum_r \prod_{v \in D(G_r)} K_v)$ local Gaussian solves plus discrete calibration tables while returning exact marginals, exact `-log Z` ledgers, and budgeted joint queries.
- **Not included yet:** Approximate hypothesis pruning when a graph genuinely exceeds exact separator budget (parked `P3` in `cff-69qb`) and recurrent `x_t → z_{t+1}` gating (`cff-qv2d`, `cff-zqn3`).

## Acceptance Criteria

- Replace `max_assignments=` with a required `budget=` parameter on `Engine.condition_discrete` (clean pre-1.0 break, no parallel entry point) and migrate all existing `max_assignments` callers/tests. `SeparatorCost` preflights `local_solves`, `table_work`, `peak_bytes` (including intermediate calibration/query cliques), `max_clique`, `flat_assignments`, and names any bottleneck clique or continuous bridge.
- `SeparatorResult` returns factored outputs bounded by local conditional statistics plus discrete tables and readouts (no eager $2^N$ flat tuples): `discrete_marginals`, `gaussian_marginals`, per-component `conditional_stats`, exact clique-minus-separator discrete entropy plus per-component conditional `ledger` (`total == -log Z`), and budgeted `joint_query(variables, budget=...)` including lazy between-branch $\operatorname{Cov}(x_a, x_b)$ and query budget refusal. Support pure discrete graphs (no dummy Gaussian mixtures required) and reuse `cff-zwmp` multi-parent `gaussian_switched_affine` lowering.
- Run exact two-pass Boolean (`any`) support calibration on the discrete junction tree *before* solving any Gaussian component (incorporating equality, hard constraints, DATA, clamps): remotely excluded improper branches never poison valid posteriors, tiny positive mass stays supported despite floating-point underflow, supported improper branches fail loudly (`DIVERGED`), and empty support returns `INFEASIBLE`.
- Qualification witnesses: (1) small exhaustive twins (`f32`/`f64`, variable permutations, hard zeros, remotely excluded improper branch, exact signed ledger vs. `-log Z`, lazy joint covariance); (2) `1 shared + 40 local` fixture (`S ~ Bern(0.5)`, `P(L_i = S | S) = 0.85`, `x_i | (S, L_i) ~ N(2*S + L_i, 1.0)`, `x_0 = 3.0` observed, `x_{1..39}` unobserved) verified against its 2-branch exhaustive twin (`2^41 → 160` solves, zero Cartesian allocation, exact `P(S=1) = 0.969360` and remote `P(L_j=1) = 0.50 → 0.828552`); (3) 2-branch continuous bridge succeeds (`38×4 + 8 = 160`) while a 40-branch tree bridge returns named `BUDGET_EXHAUSTED`; (4) discrete cross-branch bridge replans (raising `max_clique`) or refuses over budget; (5) cyclic Gaussian components and `x_t → z_{t+1}` recurrence refuse loudly (`UNSUPPORTED`), never silently falling back to BP and never letting `Engine.run` silently switch between loopy BP and exact conditioning.

## Design & Guardrails

- **Pre-code design check:** Record in `tk` how factored conditioning fits inside `src/cffg/vm/separator.py` (`<= +500` net LOC target) and how legacy flat tuple assembly gets deleted rather than kept beside it.
- **Architecture change-path row:** `Runtime numerical or status invariant` (`docs/architecture/README.md`). Check host vs. JIT (where jitted), flooding vs. scheduled (`N/A` for exact conditioner), single `Engine` vs. `Colony` (`vmap`/cost consistency), and checkpoints (`N/A` ephemeral result).
- Update `docs/LIMITATIONS.md` (`L5`) and `docs/CAPABILITIES.md` in the delivering commit; keep `src/cffg/` strictly domain-agnostic.

## Notes

**2027-01-02T08:56:07Z**

Pre-code design check on #420. North Star exact structured inference, architecture Runtime numerical or status invariant. Replace vm/separator.py's global product, tuple posterior, score loop and flat result with one budgeted junction-tree plan and local conditional tables (+500 lines target). Preserve active slot identities, typed statuses and the existing two-pass Gaussian engine. A discrete-only graph uses the same calibration. No switch from or to Engine.run. Public cost reports equality classes, local work, maximum clique and dense storage before allocating tables. Joint queries reuse solved local moments and replan only discrete scopes under explicit budget.
Research — can the current runtime calibrate discrete support and certify independent Gaussian components without global enumeration? High confidence from vm/{tree_map,ticks,separator}, vm/execution/support and D03.7. Collapse equality, read actual potentials and constraints, test NEG in source dtype. Min-fill elimination with both collect/distribute passes over Boolean support before solving any local row, then logsumexp. Signed F = expected factors and conditional ledgers minus clique entropy plus separator entropy. Split Gaussian endpoints via factor_components and lower with _as_gaussian. Batch only supported local assignments, gather their parameters by member, reuse two-pass BP and the live certificate. Lazy covariances combine conditional path blocks and between-branch means. No adaptive pruning.
Surfaces — host planning, JAX vmap Gaussian solves, Engine/Colony member consistency, capacity vs active edges. Flood/scheduled execution independent, no checkpoints (ephemeral). Verify f32/f64 sparse and underflow support, vacuous/improper and remotely excluded branches, pure discrete cycles, permutations, 1+40 and bridge controls, 2^80 refusal and bounded queries before allocation. No iterative optimization beyond two-pass residual certification, loud failure on nonfinite energy or moments.

**2027-01-02T09:20:44Z**

Delivered one required budget= API. Structural cost precedes tables. Active tree-MAP inputs feed exact Boolean then log calibration. Gaussian forests batch by supported row count, retain one cache partition and expose centered local moments. Signed clique and separator owners reconstruct -log Z. Queries preflight output and intermediate scopes, reuse local solutions and recover conditional path plus between-branch covariance. Old max_assignments callers and global result tuples removed. No change to Engine.run, no retention policy.
Subtraction and modularity — vm/separator.py +321 net, vm/junction.py owns only discrete elimination. Total core +613/−166 net +447, zero moves, 82,488 tracked lines (77,001 Python) vs 100k–120k. Host/JIT vmap, flood/auto callers, reserved Colony and bundle/live rows checked, no checkpoint change.
Validation — 5,527 random finite/Boolean projections vs exhaustive. Both dtypes, remote exclusions, signed ledger, exact parity, recurrence and cycle refusals, 40×4 and 38×4+8 witnessed with instrumentation. 58 migrated/factored tests, 13 final signed-owner/path tests, 73 CSP/ledger, 35 hygiene/README/affine and 3 opt-in slow cases passed (overlap). uv run python tools/dashboard.py --run-suite 4,605 passed, 3 skipped in 620.403s, above 600s aim (cff-26gs). New file 31.41 worker seconds, largest 9.56s. Preserved coverage. check_docs, git diff --check and tk dep cycle clean. Next cff-i60c, then cff-xwu0 can reuse joint_query.
