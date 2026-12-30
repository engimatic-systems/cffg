[← Back to Architecture Index](README.md)

# Inference VM, Schedules, Agent Runtime, and Colony

`cffg.vm.schedule` and `cffg.vm.engine` partition compiled arenas into topological islands,
dispatching each graph to the strongest execution strategy it admits—from single-dispatch
fused two-pass propagation to gauge-reduced trust-region GFE solving. Above `Engine`,
`RollingAgent`, `Hierarchy`, `Colony`, `BoundedGaussianPlan`, and
`ContingentPlanner` orchestrate receding-horizon control, multi-timescale filtering,
batched inference, and causal branching.

## 1. Topology-Driven Schedules and Solvers (`cffg.vm.schedule`, `cffg.vm.engine`)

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
  `diverged`, `variational_collapse`, `unsupported` and `infeasible` (`tests/test_runtime_status.py`,
  `tests/test_engine_contracts.py`, `tests/test_run_strategies.py`). Mixed-GFE results
  expose outer residual/merit, merit-gradient norm, trust radius, step/Krylov/compile
  counts, and `OuterTerminationReason` (merit guides step acceptance only and never enters
  `ledger.make_belief_energy` or policy scoring). Max-product validates decoded labels
  against live potentials, bound `DATA`, and exact forest optima (`RunResult.map_certificate`,
  [D21](../derivations/D21-tree-map.md); non-finite or suboptimal decoded cost fails
  certification while `INFEASIBLE` requires an independent empty-support proof).
- **Returned-state undamped verification**: Ordinary host and compiled loops use damped step
  deltas and FE changes solely to trigger an undamped verification sweep at the candidate
  state (`0 <= damp < 1`). Categorical support must match exactly, raw Dirichlet priors/counts
  (including every learned-goal alias) are compared unnormalized, and normalized log messages,
  continuous natural parameters, and FE (or max-product decoded cost) deltas must satisfy
  dtype-scaled tolerances without mutating the returned candidate or sweep count.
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
- **Mean-field support** — A fractional average of log zeros can empty a belief
  despite a finite assignment. When a VMP group is present, the finalizer
  checks for a contradiction using vacuous messages plus DATA and commitments.
  A failed trajectory without this proof gets `variational_collapse`. Both
  cases retain infinite FE, with distinct support entries in `fe_breakdown`.
- **Discrete decimation**: Two Boolean commitment masks aligned to `State.messages` persist
  across scheduled writes, `lax.scan` chains, and batched retries (rebinding an observed
  equality hub clears stale inferences and reapplies commitments, and adaptive hybrid
  solvers project them at startup, reconstruction, and every outer update). Mean-field
  beliefs only rank branches (children start from original evidence + commitments so
  variational zeros never prune valid tuples); `SATISFIED` requires finite assignment energy
  under original `DATA`, `INFEASIBLE_PROVEN` requires a support contradiction or exhaustive
  exclusion, and dead ends or depth/node caps return `SEARCH_FAILED` with the original state
  intact.
- **D7 fixed-support chart & sequential `DELTA` hardening**: Packs supported categorical
  messages as log ratios, Gaussians in fixed initial whitening, and minimal EF messages in
  fixed Fisher metrics (exact zeros omitted; dtype-derived scale frozen per solve).
  The host and compiled phases scale the gradient floor by the active dimension
  of each member after support and gauge reduction. The Anderson rank cutoff
  uses that dimension and the number of occupied history differences.
  Reserved slots never count.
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

### Shared event ownership

[Logical time](time.md#boundary-contract) is host state. Give a filter template a
`ClockSpec` covering its observation ports and any explicit motor DATA port.
A plan uses the committed belief. The filter alone consumes feedback.
The [edit and replay check](../../notes/benchmarks/edit-replay.md) combines
compact owners, a held command and an independent clean-process restore.

| Entry point | Committed boundary |
|---|---|
| `engine.run_tick(state, cursor, n_iters, events=packets, execution=command)` | Keep the returned state and cursor together. An unsuccessful solve exposes its diagnostics alongside the unchanged boundary. |
| `agent.observe(command, events=packets)` | A command may be a raw primitive or `Execution`. Supply `tick=decision.tick` to check the proposal boundary. Exact retries return the current belief. |
| `Hierarchy.from_tables(..., clock=clock)` | Declare the child `reading` port. `preview(events=packets)` leaves the cursor untouched. `step(events=packets)` commits once and returns `None` on an exact retry. |

Use `events=()` for an interval with no packets. The latest receipt for each
source survives restart. Checkpoints with no clock keep their existing formats.

An explicit motor DATA binding gives the executed control its own connected
component. A disconnected learner needs a fresh observation in its component
to claim a sample. Tying a parameter across copies pools eligible statistics
without connecting their observation paths. For direct `Learnables.accumulate`
calls, the caller specifies unused factor sources with `exclude_sources`.

### Receding-Horizon `RollingAgent` (`cffg.agents.agent`)

`RollingAgent.from_bundles(plan, filter)` reads both serialized specifications once.
Categorical, Gaussian and hybrid windows share [one lifecycle](../../src/cffg/agents/_rolling.py)
and [logical bindings](../../src/cffg/agents/_feedback.py). Native windows own their
planning and filtering solves. See `tests/test_rolling_lifecycle.py` for restart traces.

| Boundary on disk | Safe next operation |
|---|---|
| Committed | Resume from the same windows, learned posteriors, goal prefix and clock. A fresh `propose(preview)` draws once. Categorical windows take an empty preview. |
| Proposed, unexecuted | Repeat `propose` with the same preview to inspect a detached command. `abandon()` discards just that request and its proposed goal update. It leaves time and the consumed random draw alone. |
| Execution uncertain | A failed `step` callback or `abandon(executed=None)` records uncertainty. Reconcile with `observe(applied, readings)` if executed or `abandon(executed=False)` after confirming no execution. |
| Executed, feedback incomplete | `abandon(executed=True)` records execution and raises until feedback arrives. Correct malformed inputs. After validation, retry the identical feedback from the caller's journal, including event IDs. The checkpoint retains its digest. |
| Feedback committed | Only this transition advances time. A clocked redelivery with the same receipts is idempotent. `reset_episode()` requires no outstanding decision and rolls the staged preference once. |

Use `observe(applied, events=..., tick=decision.tick)` with a declared clock.
`act` is the command shorthand. Unclocked categorical `act()` alone retains its
historical fresh draw on each call and stages the latest converged learned preference
for reset. Use `propose()` to own a cancellable request across a restart.

Checkpoints use a temporary file in the destination directory. Flush and sync,
compare all array bytes and restore on a detached probe before atomic replacement.
A failure before replacement preserves the previous checkpoint. After replacement,
reopen the new file even if directory sync reported an error. External actuation
and the caller's feedback journal remain outside this transaction.

- **Tick & episode learning cadences**: `act()` can stage a request and leaves physical time and learning counts unchanged. Perception node
  beliefs update observation, transition, and habit posteriors each tick (`learn_a` /
  `learn_b` remain aliases for `learn=("A",)` / `learn=("B",)`). Episode learnables
  accumulate on tick 1 and re-anchor boundary priors at `reset_episode()`.
- **Functional `mu3` lifecycle**: Controlled solely by compiled `cffg.mu3_is.v1` evaluators
  in the planning arena (`filter` compiles with `mu3=False`). `Learnables.write` installs
  raw `A` counts and `Engine.prepare_mu3` draws particles from an explicit key. Results
  cache across repeated `act()` calls, invalidate on observation/reset or `base_alpha`
  mismatch, keep ESS exhaustion distinct from budget exhaustion, and support `trial` vs.
  context-preserving `posterior` particle refresh modes.
- **Validated `.npz` checkpoints & live rewind**: Binds both window structure hashes, static
  parameter hashes, horizon/solver/damping/action/precision settings, named beliefs, cadence,
  NumPy action RNG, `Learnables`, and prepared `mu3` state (`agents/_constraint_checkpoint.py`
  migrates older functional caches saved before constraint values moved into `State`). Live
  rewinds validate changing-transition identity against the original reset-prior digest and
  hazard before restoring posteriors, clocks, or RNG state (legacy payloads lacking that
  identity cannot rewind changing transitions).
- **Coupled boundaries, goal owners & zero-move particles**: Connected discrete rolling
  blocks require one `JOINT` carrier or explicit `MEAN_FIELD` markers on every separate
  posterior (disconnected components may carry independent joints), while learned categorical
  goal priors track their compiled blob owners across planning, checkpoints, and
  `reset_episode`. `StaticParameterParticles` banks with `move_steps=0` omit reading history
  (validating and dropping legacy histories on load), whereas rejuvenating banks require the
  full applied-input and observation tape.

### Two-Clock Categorical Filtering (`cffg.agents.hierarchy.Hierarchy`, D16)

`Hierarchy` is the frozen D16 observer for numerical checks and legacy replay.
Use `RollingAgent` and `Engine` for new scheduling, recovery and learning work.
The observer and the scheduled implementation share the same numerical boundary.
The independent unrolled reference lives in `tests/test_context_planning.py`.

The D16 boundary compiles a slow categorical transition template and a regime-selected fast
transition/emission template into an exact two-clock elimination schedule. Each fast tick
predicts and updates the fast state per regime, returning the normalized
`(regime, fast_state)` joint and per-regime child log likelihoods; at the declared period
boundary, the slow transition acts directly on that correlated joint before committing
statistics and clocks.

Child slices transport cost differences relative to the modal predecessor so reverse-pass
roundoff never compounds across long histories. Version-2 checkpoints persist compensated
rounding remainders for both cost and cavity sums (v1 restores with zero remainders), and
`restore` verifies every supported endpoint against its independently accumulated log mass at
the joint ledger's dtype-scaled tolerance, including immediately prior to a slow transition.

The optional `priors` mapping on `from_tables` declares Dirichlet counts matching
the initial stochastic tables. A controlled child takes `B[regime,primitive,next,old]`.
Supply `events=...` and `execution=Execution(...)` with each tick. The default
source is `reading`. The deterministic selector joins regime and primitive in
C order in the native template and in `concentrations["B"]`.

| Owner | First eligible cutoff | Diagnostic |
|---|---|---|
| `A` | Current actual reading only | Missing data is censored immediately |
| `B` | Applied move through `credit_lag` later ticks (default 1) | `child_statistics` sums filtered path counts including predictions |
| `T` | First informative destination evidence within the same lag after rollover | `parent_statistics` sums predictions even when credit expires |

`HierarchyResult.credit` reports the filtered and latest smoothed estimates,
the contribution on the selected action slice, and the disposition for each
unresolved or newly finalized event. `credit_totals` reports due, committed and
censored counts. Declaring `credit_lag=0` disables later evidence, so a slow
prediction always expires. Version 4 persists masks, reverse kernels, cursor,
active period tables and exact `Learnables` state under a joint digest.
The [D16 cutoff rule](../derivations/D16-two-timescale-filtering.md#6-realized-learning)
specifies the projection and its limits.

#### Controlled planning on a scheduled pair

Use `canonical_model` and `preference_window` in `cffg.agents.hierarchy_model`.
For a controlled fast level, the default clock fires the fast filter on every
tick before any due slow rollover. Fast feedback is consumed once.

```python
levels = canonical_model(p, T, d, B, A, thickness, learn=priors, credit_lag=lag)
agent = RollingAgent.from_templates(
    slow=levels[:3], filter=levels[3:], plan=preference_window(A, C, E), priors=priors,
)
forecast = agent.forecast().require_converged()
decision = agent.propose()
joint = agent.observe(applied, events=readings)
```

The matrices are `C[outcome,parent]` and `E[parent,regime]`. The
[conditional forecast](../derivations/D16-two-timescale-filtering.md#7-one-step-conditional-planning)
uses a uniform action prior and a single future primitive. It returns signed
terms per regime and command. The predictive regime distribution may differ
by command. Only `observe` changes the physical joint and earned credit.
`last_filter_result` contains the realized ledger before any rollover.
`current_joint` includes that rollover. `checkpoint` and `restore` cover the
pending proposal, selection state, clock, active tables and pending credit.

An optional `goal_window=(template, arrays)` solves a separate native
learned-goal problem on renewal. Each successful execution stages the latest
posterior. A cancelled proposal leaves the earlier posterior untouched.
`reset_episode()` rolls the staged counts once, preserving the physical
joint and slow phase. The observer exposes that transfer as `finish_episode()`.

The [shared codec](../../src/cffg/agents/_period_checkpoint.py) retains the
observer's checkpoint versions 1–4 and nested bundle format. Version 5
records the actual count of [ending-driven parent transitions](time.md#holding-an-applied-option)
and checks the retained reverse path against the current interval. Finish
or interrupt such an interval before resetting the goal episode. A rolling
checkpoint also requires the selection and outstanding feedback fields.
Keep each format with its entry point. `tests/test_period_replay.py` compares
the two continuations across both a pending goal and a pending transition.

### Repository-only AXIOM checkpoint compatibility

[AxiomAgent](../../tools/axiom/axiom_models/axiom_agent.py) manages observed object-slot scenes, tick/key-token-validated pending actions,
and scheduled model-reduction histories (in the repository Gameworld tools).
[The codec](../../tools/axiom/axiom_models/axiom_checkpoint.py) writes version-2 exact (default) and compact (omitting posterior low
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

`compare_predictions` scores an ordered stream at a common cutoff. For each applied
primitive it binds a fresh slice with the previous boundary and any held context.
Solve with the next port missing, record its normalized log probability or density,
bind the reading and repeat in clock source order. This is the chain rule even when
a stop reveals a later observation. A deterministic echo must match its origin.
Each owner learns only after the final conditional, respecting scheduled publication.

| Surface | Meaning |
| --- | --- |
| Law | Categorical scores retain exact log zeros and finite tails. Linear Gaussian paths use predictive covariances. A mixture followed by affine sensors retains conditional moments and weights through the final log sum. |
| Approximation | Inspect `row.approximation` for loops, moment projections, factorized carry and plug-in parameter messages. Independent ledger ranking remains a separate API. |
| Boundary | The agent declares rollover. `Candidate.carry` can explicitly map prior factors to posterior edges. Across multiple bindings the carried state is the product of the marginals. |
| Restart | A JSON checkpoint carries an input history fingerprint, cursor, scheduled context, learner and boundary. Resume all rows at the same cutoff. A failed update leaves the last complete checkpoint. |
| Status | An impossible reading incurs infinite loss. An invalid update or failed solve withholds the total. A resumed total covers the suffix only. |

### Transferring conjugate evidence

`structure_migration.propose_learned` stages an edit using the current parameter
estimates. For each affected owner it transfers the posterior minus its initial
prior in additive coordinates. The receiving prior enters once, even for a merge.

| Owner | Additive coordinates and transfer |
| --- | --- |
| Dirichlet | Use concentration differences. Move both axes of a self-transition, and pool each tied owner once. Split by the declared share. Supplied child likelihoods weight the split of sensor counts conditional on each reading. |
| NIW | Use $\kappa,\kappa m,\Psi+\kappa mm^T,\nu$ centered on the new mean. A merge retains between-group scatter. |
| MNIW | Use $\Lambda,M\Lambda,\Psi+M\Lambda M^T,\nu$ with $\Lambda=R^TR$ for a root. Drop the removed design block on both precision axes and the cross moment. Keep the intercept. |
| Scalar and gate | Hyperparameter increments and Gaussian information increments transfer within the declared owner layout. |
| Component bank | Resolve live identities, subtract each slot reset using both stored words and transpose categorical counts to graph axes. Each head has its own missingness. Promotion leaves the bank unchanged. |

Projected hazard histories cannot be recovered from a count difference. Reject
incompatible transfers and use chronological replay. Split allocations are warm
starts because the hidden joint assignment history is generally unavailable.

## 3. Batched Multi-Graph Execution (`Colony`)

`Colony` keeps per-member `State`s separate while caching compiled `Engine`s and lowered
plans across compatible structure hashes, kernel bindings, learning schemas, JAX
precision, requested schedule, observed-data cutting policy and reserve limits.
Changes to Colony settings apply to future spawns. Existing members keep the
engines that admitted them. See [reuse and invalidation](../../notes/benchmarks/schedules-and-colony.md#7-reuse-and-invalidation).

| Instance class | `Colony` execution path |
|---|---|
| Ordinary iterative (flood / colored / non-GFE mixed) | Grouped by `(plan, State pytree, array shapes, dtypes)` and vectorized via `jax.vmap` with per-member convergence freeze latches and host trace truncation (`tools/benchmark_ordinary_iteration.py`). On CPU fixed-sweep flooding with $\ge 8$ members sharing a large built-in transition table, indexes supported atoms directly with dense replay when the log-weight range guard fails. Dense and indexed ledgers retain every representable positive atom (`tools/probe_sparse_transition.py`). |
| Exact `two_pass` | Dispatches per-instance `Engine.run` propagation and certification while isolating failed members (`tests/test_exact_colony.py`). |
| Mixed GFE & stochastic `mu3` | Shares compiled trust kernels across instances (`compiled_trust_region` batches deterministic fixed-chart phases; host controllers manage per-instance trust radii, active supports, and explicit `mu3` PRNG cursors). |

`Colony.run` stages all group results atomically before mutating any member: a rejected
option leaves every member's bindings, `State`, cached results, fixed particles, and PRNG
cursors untouched for retry, whereas a valid run publishes each member's individual status
(including `infeasible` or `budget_exhausted`).

Pre-priming checks classify non-finite (`diverged`, $\infty$ residual) and empty-support
(`infeasible`) inputs at iteration 0 without disrupting healthy `vmap` neighbors
(`tests/test_colony_failures.py`, `tests/test_constraint_data.py`,
`tests/test_constraint_reconstruction.py`).

## 4. Bounded Gaussian Actuators and Contingent Planning

- **Closed Gaussian actuator bounds (`cffg.agents.bounded_actions`, D15)**: `BoundedGaussianPlan`
  represents hard box indicators over ordered action vectors (`solve_joint` conditions
  densely against action covariance; `solve` consumes independent action block widths and
  shared state conditionals directly; `unit_interval_belief` exposes scalar interval
  integrals). `BoundedChainRegion` verifies the directed chain certificate on a converged
  trajectory, reconstructs the smoothed joint Gaussian from Taylor cavities and innovation
  costs, and evaluates dual-order-checked box quadrature under eager/JIT/`vmap` (masking
  decision readouts on non-success).
- **Causal contingent planning (`cffg.agents.contingent*`, D17)**:
  `cffg.agents.contingent_search.ContingentSearch` enumerates reachable causal branches under an
  action-evaluation budget. `cffg.models.contingent.build_contingent` (and
  `build_contingent_rollout` via causal forward filtering) expands 1–2 categorical
  observation layers into action-prefix variables wired through copy-and-append transitions
  and balanced ternary equality trees. `cffg.agents.contingent.ContingentPlanner` runs exact
  max-product (integrating passive responses) for MAP policies and action-clamped
  sum-product for conditional branch scores, reducing post-commitment execution to a
  history lookup.
