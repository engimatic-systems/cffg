[← Back to Architecture Index](README.md)

# Inference VM, Schedules, Agent Runtime, and Colony

`cffg.schedule` and `cffg.engine` partition compiled arenas into topological islands,
dispatching each graph to the strongest execution strategy it admits—from single-dispatch
fused two-pass propagation to gauge-reduced trust-region GFE solving. Above `Engine`,
`RollingAgent`, `Hierarchy`, `AxiomAgent`, `Colony`, `BoundedGaussianPlan`, and
`ContingentPlanner` orchestrate receding-horizon control, multi-timescale filtering,
batched inference, and causal branching.

## 1. Topology-Driven Schedules and Solvers (`cffg.schedule`, `cffg.engine`)

```mermaid
flowchart TD
    A["Compiled Arena"] --> P["Partition Schedulable BP Islands (Discrete BP, Gaussian, EF)"]
    P -->|"All schedulable & acyclic"| TP["two_pass — Fused XLA propagate + certify + support + FE"]
    P -->|"Pure BP with cycles"| COL["colored — Exact forest pass + greedy-colored Gauss-Seidel loop"]
    P -->|"VMP / GFE / Constraints / Hybrid / Nonlinear"| MIX["mixed — Synchronous iterative phase + forest elimination / colored BP"]
    P -->|"Explicit or DELTA hardening"| FL["flood — Global synchronous damped sweeps"]
    MIX -->|"GFE composites"| TR["D7 Fixed-Support Gauge-Reduced Trust-Region Solver"]
    MIX -->|"Adaptive Gaussian"| AD["Anderson Proposals + Matrix-Free Trust Solver"]
    MIX -->|"Other mixed graphs"| SW["Compiled Damped Sweep Loop"]
```

Schedules are deterministic functions of `Arena` (`Schedule.describe()` emits the canonical
textual summary, and arena-bound fingerprints reject stale prebuilt schedules). Periodic
forest chains compile into registerized `jax.lax.scan` stages carrying only cross-step
message blocks, keeping XLA compile cost $O(1)$ in chain length.

| Schedule mode | Admissibility & execution mechanics |
|---|---|
| `two_pass` | Pure acyclic BP graphs. Fires factors by decreasing BFS depth (rooted at a diameter endpoint per component) and back in $O(E)$ work—one fused XLA dispatch running propagation, elementwise mixed abs/rel certification, support flags, and the FE ledger (certifies even with `tol=None`). |
| `colored` | Cyclic pure-BP graphs. Runs exact passes on forest islands once, then iterates greedy-colored Gauss–Seidel sweeps on cyclic islands to identical BP fixed points with faster information travel per sweep. |
| `mixed` | Graphs with VMP beads, GFE composites, hard constraints, mixtures, `recurrence_link`, `gaussian_prec`, or nonlinear Gaussians. Eliminates conditionally unique forest slots from the outer chart (reconstructing them via exact two-pass) while advancing cyclic BP coordinates one colored sweep per outer map. |
| `flood` | Explicit option and required fallback for `ConstraintKind.DELTA` per-sweep hardening (`Schedule.reason` records what forced it). |

### Convergence, Exact Support, D7 Chart, and Stochastic `mu3`

- **Falsifiable `RunResult` statuses**: Distinguishes `converged`, `budget_exhausted`,
  `diverged`, and `infeasible` (`tests/test_runtime_status.py`,
  `tests/test_engine_contracts.py`, `tests/test_run_strategies.py`). Mixed-GFE results
  expose outer residual/merit, merit-gradient norm, trust radius, step/Krylov/compile
  counts, and `OuterTerminationReason` (merit guides step acceptance only and never enters
  `ledger.make_belief_energy` or policy scoring). Max-product checks the decoded tuple against live potentials and bound
  DATA. Independent marginal ties can select an impossible tuple even on a tree.
  A nonfinite candidate objective fails certification. Only a separate proof of
  empty support warrants `INFEASIBLE`.
- **Returned-state verification**. Ordinary host and compiled iterations use
  the step size and FE change only to trigger an undamped sweep on the candidate.
  The categorical support must agree exactly. Normalized categorical log messages,
  other natural parameters and the FE change must pass the dtype-scaled tolerance.
  Dirichlet priors and counts share message storage with categorical slots.
  Compare their raw values, including every alias of a learned goal.
  Max-product checks the decoded cost in place of FE. Verification leaves the
  candidate and sweep counts unchanged. The accepted damping range is `0 <= damp < 1`.
- **Gaussian/EF propagation warmup & NaN preservation**: Sum-mode continuous graphs may
  start with an undefined ledger while proper information propagates, converging after two
  finite energies and a small message delta (ending without finite FE reports
  `undefined_objective`/divergence; turning non-finite after becoming finite fails
  immediately; `tests/test_hybrid_planning.py`). Any `NaN` message delta propagates
  unmasked into traces and divergence status.
- **Exact `NEG` log-zero sentinel**: Proven empty support (`infeasible`, $\text{FE} = +\infty$)
  is tested by intersecting binary masks against the exact `NEG` sentinel in log
  space—never by `exp()` (which underflows near $-745$) or magnitude thresholds. Dirichlet
  rollover nudges accidental float-cast collisions with `NEG` by 1 ULP toward zero.
- **Discrete decimation**. Two Boolean arrays aligned to `State.messages`
  retain commitments across scheduled writes, scans and batched retries.
  Rebinding an observed equality hub clears stale inferences and reapplies the
  commitments. Adaptive hybrid solvers also project them at startup, during
  reconstruction and in every host or compiled update.
  `SATISFIED` requires finite assignment energy under the original DATA.
  `INFEASIBLE_PROVEN` requires a support contradiction or exhaustive exclusion.
  Mean-field beliefs only rank branches. Each child starts from the original
  evidence and its commitments so a variational zero cannot prune a valid tuple.
  A greedy dead end or an exhausted depth or node cap gives `SEARCH_FAILED`
  and returns the original state for retry.
- **D7 fixed-support chart & sequential `DELTA` hardening**: Packs supported categorical
  messages as log ratios, Gaussians in fixed initial whitening, and minimal EF messages in
  fixed Fisher metrics (exact zeros omitted; dtype-derived scale frozen per solve).
  Multiple `DELTA` edges harden in deterministic sequential phases. Bounded damped/Anderson
  shadow sequences bypass Cauchy/reduction checks only if they pass the full undamped root,
  support, inner-solver, feasibility, and FE certificate; solvers always return the
  certified point, never its unchecked successor.
- **Fixed-particle `mu3_is_v1`**: Samples and validates `A` particles once per attempt
  (non-negative finite entries, columns summing to 1 within $128\varepsilon$; malformed
  particles fail their bank in `test_malformed_particle_fails_only_its_own_bank`). Shared-`A`
  future slices sum functional scores before normalizing; positive sampled mass over a zero
  marginal predictive diverges loudly (`tests/test_mu3.py`:
  `test_mu3_hostile_support_weight_collapse_float32_and_scale`,
  `test_incoherent_predictive_support_diverges_through_engine`). `Engine.score_mu3_epochs`
  averages post-burn-in converged epochs.
- **Inference modes as constraint presets**: Filtering/smoothing (past `DATA`), planning
  (future goals + `P_SUBSTITUTION`), what-if (clamped `DELTA`), and backward inference
  (goals without `DATA`) operate over the same grounded model vocabulary.

## 2. Agent Runtimes and Candidate Structure Search

### Receding-Horizon `RollingAgent` (`cffg.agent`)

`RollingAgent` pairs two immutable compiled windows (planning and filtering) with plain
Python sensor/actuator callbacks to run unbounded episodes in constant memory
(`tests/test_agent*.py`):

- **Tick & episode learning cadences**: `act()` is strictly read-only. Perception node
  beliefs update observation, transition, and habit posteriors each tick (`learn_a` /
  `learn_b` remain aliases for `learn=("A",)` / `learn=("B",)`). Episode learnables
  accumulate on tick 1 and re-anchor boundary priors at `reset_episode()`.
- **Functional `mu3` lifecycle**: Controlled solely by compiled `cffg.mu3_is.v1` evaluators
  in the planning arena (`filter` compiles with `mu3=False`). `Learnables.write` installs
  raw `A` counts and `Engine.prepare_mu3` draws particles from an explicit key. Results
  cache across repeated `act()` calls, invalidate on observation/reset or `base_alpha`
  mismatch, keep ESS exhaustion distinct from budget exhaustion, and support `trial` vs.
  context-preserving `posterior` particle refresh modes.
- **Validated `.npz` checkpoints**: Binds both window structure hashes, static parameter
  hashes, horizon/solver/damping/action/precision settings, named beliefs, cadence, NumPy
  action RNG, `Learnables`, and prepared `mu3` state (`_constraint_checkpoint.py` migrates
  older functional caches saved before constraint values moved into `State`).
  A live rewind validates changing-transition identity against the original reset
  prior digest and hazard before installing any saved posterior, clock or RNG state.
  Legacy payloads without that identity cannot restore changing transitions.

A connected set of discrete rolling bindings requires either a single joint
categorical carrier or explicit mean-field markers at every separate posterior.
Disconnected components may carry independent joint beliefs. Learned categorical
goal priors follow their compiled blob owners through planning, pending checkpoints
and episode reset.

Static parameter particle banks with `move_steps=0` retain no reading history.
Legacy histories are validated before being discarded. Banks with rejuvenation
enabled require the complete sequence of applied inputs and readings.

### Two-Clock Categorical Filtering (`cffg.hierarchy.Hierarchy`, D16)

`Hierarchy` compiles a slow categorical transition template and a regime-selected fast
transition/emission template into an exact two-clock elimination schedule. Each fast tick
predicts and updates the fast state per regime, returning the normalized
`(regime, fast_state)` joint and per-regime child log likelihoods; at the declared period
boundary, the slow transition acts directly on that correlated joint before committing
statistics and clocks.

The child transports cost differences relative to the most likely predecessor.
This keeps reverse-probability roundoff from multiplying the accumulated history.
Checkpoint v2 preserves the rounding remainders of both cost and cavity sums.
Version 1 restores with zero remainders. Restore checks each supported endpoint
against its independently accumulated log mass at the same dtype-scaled tolerance
as the joint ledger, including immediately before a slow transition.

### AXIOM Agent and Checkpoint Boundary (`cffg.axiom_agent`, `cffg.axiom_checkpoint`)

`AxiomAgent` manages observed object-slot scenes, tick/key-token-validated pending actions,
and scheduled model-reduction histories (backing the installed Gameworld tools).
`axiom_checkpoint` writes version-2 exact (default) and compact (omitting posterior low
compensation words against zero-remainder factory priors) envelopes bound to trace
prefixes, scene/planner settings, keys, clocks, and reduction tapes, while preserving
version-1 exact format compatibility.

### Held-Out Candidate Comparison and Search (`structure_scoring`, `structure_search`)

`structure_scoring.compare_candidates` fits conjugate parameters sequentially on training
artifacts via `Learnables.accumulate` and `write`, then evaluates identical held-out
bindings on fresh message state via `Colony` or `Engine` (ranking only complete finite
Bethe runs and flagging loopy approximations). `structure_search.search_round` replays
built-in operators and external edit records from the current incumbent; `ProposalTrigger`
fires search rounds after consecutive monitoring streaks above threshold, optionally
preceded by an active D5 measurement selection step.

## 3. Batched Multi-Graph Execution (`Colony`)

`Colony` keeps per-member `State`s separate while caching compiled `Engine`s and lowered
plans across compatible structure hashes, kernel bindings, learning schemas, and JAX
precision (`PortRole.GLUE` retains domain-neutral composition; per-instance structural
changes spawn distinct cached engines; `tests/test_colony*.py`):

| Instance class | `Colony` execution path |
|---|---|
| Ordinary iterative (flood / colored / non-GFE mixed) | Grouped by `(plan, State pytree, array shapes, dtypes)` and vectorized via `jax.vmap` with per-member convergence freeze latches and host trace truncation (`tools/benchmark_ordinary_iteration.py`). On CPU fixed-sweep flooding with $\ge 8$ members sharing a large built-in transition table, indexes supported atoms directly with underflow range guards and dense replay fallback near the per-atom cutoff (`tools/probe_sparse_transition.py`). |
| Exact `two_pass` | Dispatches per-instance `Engine.run` propagation and certification while isolating failed members (`tests/test_exact_colony.py`). |
| Mixed GFE & stochastic `mu3` | Shares compiled trust kernels across instances (`compiled_trust_region` batches deterministic fixed-chart phases; host controllers manage per-instance trust radii, active supports, and explicit `mu3` PRNG cursors). |

A `Colony.run` request stages every group's results before publishing any member.
A rejected request leaves all bindings, states, cached results, fixed particles and
PRNG cursors intact, so the caller can correct the option and retry. A completed
request publishes each member's own outcome, including infeasibility or exhaustion.

Pre-priming checks classify non-finite (`diverged`, $\infty$ residual) and empty-support
(`infeasible`) inputs at iteration 0 without disrupting healthy `vmap` neighbors
(`tests/test_colony_failures.py`, `tests/test_constraint_data.py`,
`tests/test_constraint_reconstruction.py`).

## 4. Bounded Gaussian Actuators and Contingent Planning

`Engine.plan` and rolling selector windows use the same live chain extraction. Only
a topology rejection selects ordinary inference automatically. A path overflow
after learning requires explicit `allow_budget_fallback=True` to switch objectives.
Checkpoint v7 keeps pending dispatch details and reads earlier v4 chain decisions.
Ordinary v2 and v3 windows retain their existing checkpoint formats.

- **Closed Gaussian actuator bounds (`cffg.bounded_actions`, D15)**: `BoundedGaussianPlan`
  represents hard box indicators over ordered action vectors (`solve_joint` conditions
  densely against action covariance; `solve` consumes independent action block widths and
  shared state conditionals directly; `unit_interval_belief` exposes scalar interval
  integrals). `BoundedChainRegion` verifies the directed chain certificate on a converged
  trajectory, reconstructs the smoothed joint Gaussian from Taylor cavities and innovation
  costs, and evaluates dual-order-checked box quadrature under eager/JIT/`vmap` (masking
  decision readouts on non-success).
- **Causal contingent planning (`cffg.contingent*`, D17)**:
  `cffg.contingent_search.ContingentSearch` enumerates reachable causal branches under an
  action-evaluation budget. `cffg.models.contingent.build_contingent` (and
  `build_contingent_rollout` via causal forward filtering) expands 1–2 categorical
  observation layers into action-prefix variables wired through copy-and-append transitions
  and balanced ternary equality trees. `cffg.contingent.ContingentPlanner` runs exact
  max-product (integrating passive responses) for MAP policies and action-clamped
  sum-product for conditional branch scores, reducing post-commitment execution to a
  history lookup.
