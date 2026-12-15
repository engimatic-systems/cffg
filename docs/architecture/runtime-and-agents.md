[← Back to Architecture Index](README.md)

# Inference VM, Agent Runtime, Colony, and Contingent Planning

### 4. Inference VM (`cffg.engine`)

- Schedules (cff-d56d, `cffg.schedule`): the engine builds a schedule from
  the compiled arena instead of always flooding. The factor graph over the
  schedulable arenas (discrete BP, Gaussian, EF conjugate-BP) is
  partitioned into islands, and each model gets the strongest schedule its
  topology admits:
  - two_pass (everything schedulable, all islands forests): factors fire by
    decreasing BFS depth (rooted at a diameter endpoint per component),
    then in reverse. Each directed message is updated O(1) times, so a
    chain costs O(E) instead of flooding's O(E × diameter). One execution
    reaches the BP fixed point; the warm status-bearing run is a single
    fused XLA dispatch (propagation + certification sweep + support flags +
    FE ledger). The certification sweep re-derives every message and its
    elementwise mixed absolute/relative change gates `converged` at a
    dtype-derived threshold. No unrelated block or graph depth can widen
    the certificate, so a stale message can only surface as a non-converged
    status, never as silently wrong marginals.
  - colored (pure BP with cycles): forest islands still run their exact
    pass once; cyclic islands iterate greedy-colored Gauss–Seidel sweeps
    (no two adjacent factors share a color) under the ordinary convergence
    loop — same fixed points as flooding, information travels further per
    sweep.
  - mixed (iterative structures present — vmp beads, GFE composites, hard
    constraints, hybrid mixtures, recurrence links, gaussian_prec): each
    undamped outer map updates the iterative phase synchronously, then
    refreshes the BP islands.
    Forest messages whose conditional solution is unique are eliminated from
    the outer chart and reconstructed by an exact full two-pass; cyclic BP
    messages remain coordinates and advance one colored sweep per map.
    Plans containing GFE composites solve the resulting fixed-point residual
    with the D7 fixed-support, gauge-reduced trust-region method. A bounded
    damped sequence first proposes a common-case root, but can return only
    after the same undamped residual, exact-support, inner-solver, feasibility,
    and FE certificates pass; otherwise the trust controller takes over. Mu3
    skips this phase so its total budget remains available for outer-root and
    particle-moment block alternation.
    Derivative kernels are cached by exact chart support, dtype, layout and
    hardening phase, with solve-fixed continuous metrics, parameters and
    observations as dynamic inputs. Gaussian-only adaptive plans also use
    the bounded, certificate-gated compiled proposal phase described above.
    Other mixed plans retain the ordinary sweep loop and its
    optional damping.
  - flood: retained as an explicit option, and the fallback for δ form
    constraints (whose per-sweep hardening is defined against flooding) and
    models with nothing schedulable. `Schedule.reason` names what forced it.
  Periodic runs of forest rounds compile to a single `lax.scan` whose carry
  holds only the message blocks that cross steps (registerized; chains
  classify automatically), so compile cost is O(1) in chain length and the
  warm kernel has no per-step dispatch. The schedule is a pure function of
  the arena (which is a pure function of the template), so it reconstructs
  deterministically from a serialized bundle; `Schedule.describe()` is the
  stable textual form, and its fingerprint (arena structure hash + content)
  lets the engine reject stale or doctored prebuilt schedules.
- The runtime records a `RunResult` with converged / budget-exhausted /
  diverged / infeasible status, iteration count, FE and message-delta
  traces, and final residual. Mixed-GFE results additionally expose the
  accepted outer residual/merit, merit-gradient norm, trust radius,
  accepted/rejected counts, outer-map/trial/Krylov operation counts, solver
  compilation count, and a machine-readable termination reason. The merit is
  numerical step-acceptance machinery and never enters `ledger.make_belief_energy` or policy
  scoring. GFE convergence requires a root of the complete
  undamped outer map, converged local solves, unchanged exact support, and a
  finite stationary FE ledger; a nonzero stationary merit is exhaustion.
  Max mode uses its message fixed-point residual and validates the decoded
  objective. Non-finite arenas/residuals are divergence, while proven empty
  exact support is infeasible with FE = +∞.
  Ordinary sum-mode Gaussian/EF initialization may start with an undefined ledger while
  proper information propagates, provided state and local updates stay valid.
  This consumes the caller's existing sweep budget. Two finite energies and a
  small message delta are required for convergence; a positive budget ending
  without any finite energy reports `undefined_objective`/divergence. Once the
  ledger becomes finite, a later nonfinite value fails immediately. Zero budget
  remains budget exhaustion. Engine and iterative Colony share this policy;
  no hidden damping/retry loop is layered over hardening, functional updates,
  recurrence fitting, or the separate adaptive/GFE controller. The retained
  hybrid planning fixture pins initialization and the declared approximation's
  partial-goal limitation in `tests/test_hybrid_planning.py`.
  Ordinary Engine and Colony delta reductions preserve NaN from any message
  representation; a finite change in another block cannot hide it. Their
  failed-run traces therefore retain the non-finite change as well as reporting
  divergence. Finite deltas and successful-run stopping rules are unchanged.
  "Proven empty" is decided in log space by exact comparison with the
  reserved `NEG` sentinel, never by exponentiating or applying a magnitude
  threshold. `exp` underflows below about -745, while a threshold merely
  moves the same false-zero boundary: a proper sparse Dirichlet can produce
  any finite negative E[log θ], including values below `NEG`. Edge support
  intersects the two facing messages' support masks before doing log-space
  arithmetic, so one actual `NEG` term remains distinguishable from two
  legitimate small terms. Dirichlet rollover reserves the sentinel bit
  pattern too: if a dtype cast makes a proper E[log θ] exactly equal `NEG`,
  that one value moves one ULP toward zero rather than becoming false
  zero-support.
  On a two-pass schedule there is no sweep budget: one execution either
  certifies (converged, also with `tol=None`) or reports honestly that it
  did not.
- The D7 chart packs supported categorical messages as log ratios, Gaussian
  messages in a fixed initial whitening, and other minimal EF messages in a
  fixed Fisher metric. Exact zeros are absent coordinates. Its residual scale
  is dtype-derived and frozen for one trust solve; a support or hardening
  change rebuilds the chart, while a finite nonroot termination may begin a
  new solve with a newly frozen scale. Hard δ support is selected once per
  hard phase rather than changing inside a trust model; multiple δ variables
  activate in deterministic sequential phases so later decisions condition
  on earlier commitments. Successful candidate, trust and auxiliary paths
  return the point whose residual and energy change were certified, not its
  unchecked successor. Eliminated slots are reconstructed at that point;
  the final solve energy entry belongs to it. The compiled matrix-free JVP/VJP
  and Steihaug kernels accept per-instance coordinates, scales, and radii under `vmap`;
  the host controller owns active-set and status transitions until cff-wbhu
  moves that carry into a compiled scan.
  A bounded shadow Anderson/Picard sequence may supply candidates, but a
  nonroot shadow point still needs the trust model's Cauchy and reduction
  safeguards. The only bypass is a shadow state that independently passes
  the complete raw-root, support, inner-status, and FE certificate.
- Ordinary and analytic learned-parameter GFE nodes are deterministic. A
  `mu3_is_v1` node fixes its sampled A matrices for the whole inference
  attempt, making every sweep and its FE trace deterministic conditional on
  the explicit key. Shared-A future slices add their functional scores before
  one normalization; the weighted `E[A]` and `E[h(A)]` feed the Fig. 5
  composite without moment-matching back to a Dirichlet. `RunResult` exposes
  ESS, log-normalizer, and converged/budget-exhausted/diverged stochastic
  status. Each fixed particle must be finite and nonnegative, with outcome
  columns summing to one within 128 eps of the particle dtype. A malformed
  table fails its entire bank in both direct and batched importance updates
  (`test_malformed_particle_fails_only_its_own_bank`). Exact-zero sampled
  mass is inert, goal-excluded positive mass has
  zero weight, and positive sampled mass over a zero marginal predictive is an
  incoherent cavity reported as divergence; the independent D6b formula and
  Engine propagation are pinned in
  `test_mu3_hostile_support_weight_collapse_float32_and_scale` and
  `test_incoherent_predictive_support_diverges_through_engine`.
  `Engine.score_mu3_epochs` refreshes independent particle sets, accepts only
  converged epochs, and applies burn-in solely to the final policy-score
  average.
- Inference *modes* are just constraint presets on the same grounded model:
  filtering/smoothing (data on past), planning (goals on future, P-substitution
  on), what-if (clamp hypothetical δs), backward inference (goals only, no data).

### 5. Agent runtime (`cffg.agent`)

- **Receding-horizon loop**: at each tick, bind new observation (the logical
  constraint changes from planning to observed data), re-anchor each declared
  planning prior on its latest filtering posterior, re-infer, and read the
  declared control marginal (or its MAP under a δ-constraint). The runtime
  realizes that lifecycle with separate immutable planning and filtering
  templates; it does not mutate the paper's literal graph. Two compiled windows
  cover an unbounded episode without graph growth or recompilation. The exact
  two-step oracle in §3c validates this transformation for a fixed-A binary
  discrete joint boundary; other boundary families retain the named
  fixed-memory realization claim only.
- **Continual learning**: driven entirely by declared learnables (§3b). The
  agent contributes cadence, while `AgentSpec` supplies all addressing.
  Observation, transition and habit posteriors update every tick from the
  perception graph's node beliefs. Each boundary's optional episode learnable
  accumulates on the first tick and re-anchors that boundary at
  `reset_episode()`.
  `act()` is read-only: planning an action is not evidence that it was taken.
  `learn_a` / `learn_b` remain as the older spelling of `learn=("A",)` /
  `learn=("B",)`. Checkpoints carry every learnable's hyperparameters, the
  named beliefs and episode cadence, so a resumed agent does not re-fire the
  episode-start statistic. The versioned envelope also binds the payload to
  both serialized window structure hashes, the non-checkpointed static
  parameter values, and the horizon, solver, damping, action-selection, and JAX
  precision configuration; it inventories every logical and physical field,
  checks normalized beliefs and learned-state shapes, restores the NumPy action
  RNG, and commits only after complete validation. Unknown versions,
  structures, parameterizations, configurations, shapes, fields, and duplicate
  archive members fail specifically. Legacy single `belief` and `counts` /
  `b_counts` spellings are complete and unambiguous or refused, never silently
  dropped.
- **Functional A-message lifecycle**: `mu3=True` asks the planning builder to
  serialize `parameter_message=mu3_is_v1`; the compiled arena declaration,
  not `learn_a` or a factor name, decides whether the runtime is stochastic.
  The filter is built with `mu3=False`. Before an epoch, `Learnables.write`
  installs the current raw A posterior and `Engine.prepare_mu3` consumes the
  explicit key. One particle set remains fixed through the attempt. Repeated
  unchanged `act()` calls reuse the result; observation/reset invalidates it,
  and exact comparison with `base_alpha` prevents stale-posterior reuse.
  `trial` refreshes on every invalidated trial, while `posterior` can rerun a
  context-only change with the same particles. An action requires the ordinary
  and all evaluator statuses to be converged, leaving ESS exhaustion distinct
  from inference-budget exhaustion. The typed planning runtime retains the
  status-bearing result and next-key cursor separately from NumPy action RNG.
  For a prepared functional epoch, that envelope additionally stores the full
  `State`, result trace, evaluator and schedule identity, particle
  configuration, refresh flags, and JAX key representation. Restore validates
  prepared-state array shapes and dtypes, base-posterior identity, solver
  diagnostics, and the derived `mu3` particles, weights, moments, ESS,
  log-normalizer, ledger, and status before atomically mutating the live agent;
  analytic legacy checkpoints remain supported, while a functional legacy
  restore is loud.
  Legacy analytic envelopes that lack fixed-parameter hashes cannot detect a
  change to supplied fixed model data. Their initial runtime parameters still
  come from the supplied template and arrays; strict identity checks belong to
  the current envelope.
  Prepared functional caches with the exact older parameter layout, before
  constraints were stored in State, reconstruct only those fixed arrays from
  the supplied model data. Their other parameter fields, physical inventory,
  shapes, dtypes and cached-result checks remain mandatory. The migration lives
  in `_constraint_checkpoint.py`. New checkpoints use the existing parameter-
  array encoding for these values; no new envelope version or model field is
  introduced.
- Sensor/actuator adapters are plain Python callbacks mapping env observations to
  one-hot data bindings and control marginals to env actions.

### Two-clock categorical filtering

`cffg.hierarchy.Hierarchy` executes a categorical slow transition and a
regime-selected fast transition with an observed categorical emission. Both
levels have a serialized template and parameter arrays. The declared binding
selects the regime axis of the fast transition. Compiling the templates gives
the registered numerical parameters to a dedicated exact elimination schedule.

For each fast tick the schedule predicts the fast state separately in each
regime and multiplies by the observation likelihood. It returns the normalized
joint regime/state posterior and the child log likelihood for each regime. At
the declared period boundary the slow transition acts on that joint, preserving
the correlation needed for the next period. The runtime commits inference
statistics and clocks after a successful joint certificate. A supplied budget
of zero returns the corresponding unfinished stage. See DERIVATIONS D16 for
the region entropy correction and its path-enumeration oracle.

### AXIOM observation and restart boundary

`cffg.axiom_agent.AxiomAgent` owns the observed scene, sampled proposal,
pending action, planning key and scheduled reduction history. A proposed
action carries its tick and key. The feedback boundary validates that token
and stages both the actual transition and optional reset before publication.
The executable Gameworld tools delegate to this installed implementation.

`cffg.axiom_checkpoint` binds the version-2 actor file to an independent
trace prefix, selected scene settings, planner and key configuration, and a
digest of the fixed priors reconstructed at initialization. Exact is the
default. Compact saves use the factory's zero-remainder priors and omit
only posterior low words in the two component banks. Both modes validate
complete inventory, layout, lifecycle IDs, numeric state, keys, clock and
reduction tape before replacing live state. The original version-1 evaluation
reader and writer preserve the historical exact format. The simulator has
its own restart contract.

### Held-out comparison of explicit candidates

`structure_scoring.compare_candidates` fits declared conjugate parameters in
training artifact order through `Learnables.accumulate` and `write`. It then
reuses the fitted parameters and fresh message state for each independent
held-out binding. Each candidate receives the same observations. The report
retains partition and artifact IDs, template and fitted parameter hashes,
the schedule, and the native status and raw energy sequence for each run.
The grouped path uses Colony. The single path uses Engine with the same
schedule and hardening budget. Both preserve the underlying ledger. Only
complete, finite ordinary Bethe results enter the ranking. Loops carry an
explicit approximation notice. Template and checkpoint formats are unchanged.

`structure_search.search_round` checks that each child names the current
incumbent and starts from its retained graph and numeric values. Built-in
operations and external edit records enter the same replay and scoring path.
Selection reads the ranks produced by the ordinary scorer. A failed edit
retains its proposal index and reason. A failed model run retains its status.
`ProposalTrigger` counts consecutive completed monitoring totals above a
caller-supplied threshold and fires once per streak. An acting D5 composite
may select the measurement before a round. Its policy score belongs to the
acting graph. Each candidate scores the recorded measurement through its
own ordinary observation model.

### 5b. Colony execution (many small graphs, one machine)

`Colony` keeps each member's `State` separate and caches the Engine and
lowered compiler plan for compatible declarations, executable registry
bindings and the active JAX precision setting. Each spawn resolves the
incoming template's current blob sources, validates and packs the arrays,
and binds that member's observations. The cached plan supplies wiring,
parameter addresses and observation rows. The compile-time abstract kernel
checks run again when a packed parameter layout changes. A new learning
schema uses its own Engine.

Ordinary iterative instances are grouped by executable plan, State pytree
layout, array shapes and dtypes before stacking. Each compatible batch
vectorizes the compiled controller with `jax.vmap`. Different allowed-tuple
table lengths therefore use separate batches. Same-shaped tables with
different contents retain vectorized execution.
Exact-eligible instances reuse `Engine.run` propagation and certification
individually, including initial failure checks. Engine and Colony share the
exact-dispatch predicate. A valid hardening request has no effect when there
are no delta constraints; actual Colony delta constraints still harden for
the whole requested budget. Damping and zero budgets retain their ordinary
iteration behavior. Exact-member vectorization is separate performance work;
`tests/test_exact_colony.py` checks exact results and failed-member isolation.
Mixed-GFE instances reuse the same compiled
trust kernels but currently run one host controller per instance so each keeps
its own trust radius, active support, and termination reason. Inter-instance
coupling happens through host-side data binding and marginal reads, never by
merging graphs.

Initial non-finite and proven empty-support states are classified before
schedule priming. Rejected members retain their input values and report zero
iterations. Non-finite input reports both overall and inner divergence, with
an infinite inner residual, matching standalone `Engine.run`. Healthy peers
continue through the vmapped updates; a fully rejected group skips priming and
updates. `tests/test_colony_failures.py` checks complete result/state parity
across both float precisions, zero/positive budgets and mixed/flood schedules.
Later divergence or infeasibility reports an infinite public residual, even
when earlier updates produced a finite residual. Inner-solver facts and FE
trace entries are retained; a budget stop with a defined ledger keeps its
existing residual. Controlled-failure tests compare every public result field
with standalone execution and verify that healthy batch members continue.
`tests/test_constraint_data.py` additionally checks distinct per-instance limits
and tables, both spawn orders, all four numeric consumers, and actual batching
of mixed float precisions and table lengths. `test_constraint_reconstruction.py`
checks bundles, current and supported legacy agent reconstruction, and strict
fixed-data mismatch rejection.

Ordinary Colony runs use the same compiled iteration and public result
finalization as Engine. Each member's reason and performed count freeze its
state and trace independently inside the vectorized loop. At exit the host
truncates the trace buffers to each member’s recorded counts. Trace storage scales
with batch width times sweep budget. `tools/benchmark_ordinary_iteration.py`
compares the two public entry points on 32 distinct Hallway priors and 60
ordinary sweeps, including synchronized wall time and device submissions.

The ordinary CPU sum-product controller can index the supported atoms of a large
built-in transition table when a batch of at least eight members shares that
table. This applies to fixed-sweep flooding, including damped runs of a
two-pass graph. Each table keeps its original potential and role order. The
controller checks live parameter arrays before reusing a table and caches the
check for each immutable array. The three outgoing contractions, exact local
support test and atom-level Bethe term consume the same indexed support.
Only the indexed path uses the admission limits for minimum table size and
work reduction.

The indexed message rule retains the rounding behavior of the finite log-zero
sentinel when an outgoing category has no supported contribution. Its range
checks cover nonpositive log messages and require a supported joint score that
forces omitted weights to underflow. The objective keeps the ordinary
per-atom cutoff. Near the cutoff or outside the range of the indexed rule,
the controller replays the batch through the dense rule from the original
states before returning any trace or status. The scalar Engine and other
schedules continue to use their existing rules. The matched public runtime
probe is `tools/probe_sparse_transition.py`.

For functional `mu3`, Colony initializes each member from its own resolved
parameters and calls `Engine.prepare_mu3` with its explicit key. The member
holds the returned cursor and the particles in its runtime state. Only an
explicit refresh consumes more randomness. The host controller returns each
member's FE trace, ESS, log normalizers and evaluator statuses. The compiled
trust-region controller accepts deterministic mixed GFE only. PRNG cursors,
particle draws and weighted moments are runtime values outside the serialized
template. `PortRole.GLUE` retains its domain-neutral composition semantics.
Per-instance structure changes also fragment
batching because each distinct hash owns a compiled engine.

### Closed Gaussian actuator planning

`cffg.bounded_actions.BoundedGaussianPlan` represents an unnormalized hard
indicator on an ordered vector of actions. The versioned declaration stores
finite endpoints and independent marginal block widths. The numerical inputs
are the baseline energy and frozen Gaussian supplied at decision time. The
dense constructor path in `solve_joint` forms the state conditional by solving
against the action covariance. The factorized path in `solve` takes the
independent action covariances and shared state conditional directly. It never
selects a partition by thresholding observed correlations.

The graph-backed `BoundedChainRegion` transports the complete source template
and an ordered edge/coordinate selection. Compilation checks directed
recognition for the whole source and resolves equality leg aliases to unique
nonterminal trajectory coordinates. Its engine records result identity for
the lifetime of each result. Evaluation reconstructs the full trajectory from
the returned state's live prior, normalized linear observations and registered
Taylor evaluations at the directed plan's transition-input cavity slots.
Appending the joint cross-covariance and conditioning all past states on each
present observation gives the smoothed Gaussian. Summing innovation costs
gives its normalized evidence. The directed certificate rechecks that evidence
and both ledgers on the supplied state before box conditioning. Output order
lists the selected actions first, followed by remaining time-major coordinates.
Missing DATA outputs integrate to one. This readout is host-driven and stages
the final box solve.

The same box kernel runs eagerly, under JIT and under vmap. It batches
equal-width integrals and checks two quadrature orders for agreement before
lifting centered moments. A non-success status masks every decision readout.
The region owns its full objective, including the single log-mass adjustment.
It executes outside template compilation, engine sweeps and their ledger.
The local unit-message integral is available separately in
`unit_interval_belief`. Equations and independent references are in D15.

### Hierarchical and sophisticated inference

- A fixed two-level categorical hierarchy is implemented in §5. Extending the
  binding to continuous states, additional levels or learned transition
  parameters requires corresponding message and ledger rules.
- `cffg.contingent_search.ContingentSearch` enumerates reachable causal branches
  directly from normalized transition and sensor tables. Its budget counts
  action evaluations and its results own the beliefs needed for a conditional
  replan. D17 derives the loss bounds and commitment.
- `cffg.models.contingent.build_contingent` expands one or two categorical
  observation layers into action-prefix variables. Copy-and-append transitions
  share the pre-observation actions. Balanced equality trees connect each
  prefix to its children, a DATA tap and its preference and response factors.
  `build_contingent_rollout` obtains the same inputs by causal forward filtering
  of a categorical controlled state model. The stored template and CPT blobs
  suffice to compile both native traversals.
- `cffg.contingent.ContingentPlanner` checks source layout, uniform action
  priors and physical history masses. For MAP it integrates the passive
  response leaves and runs an exact max-product tree. For scores and
  conditional branch distributions it clamps earlier decisions on the
  sum-product tree. Execution after commitment is a history lookup. D17
  derives the two ledgers and the fixed-policy expected loss. S4 gives
  the bounded domain and resource limits.
