[← Back to Architecture Index](README.md)

# Factor Kernels, Execution Owners, and Extension Boundaries

`cffg.kernels` and `kernels/bindings.py` let single-arena discrete, Gaussian, and
exponential-family factors register their schemas, message updates, node energies,
conditioning rules, and readouts without adding factor-type branches to the compiler or
`Engine`. Around that registry, modular runtime packages own adaptive nonlinear Gaussian
fixed-point solving and implicit differentiation, scheduled/synchronous message transport,
failure provenance, the Bethe/GFE objective ledger, and typed state readouts.

## 1. `FactorKernel` Registration and Arena Bindings (`cffg.kernels`)

A `FactorKernel` encapsulates a structural `FactorType`, per-role edge-family pins,
`ParameterSpec` declarations, message/energy callbacks, observation conditioning, allowed
constraint modes, and optional statistics/readout hooks (`tests/test_kernels.py`).

- **Loud registration & manifest identity**: `register_kernel` requires a `HostileInputs`
  checklist (sparse support, improper messages, float32, uncomfortable scale), a namespaced
  `impl` ID (`cffg.` is reserved for built-ins), and a `MAJOR.MINOR.PATCH` version. External
  `(impl, version)` identities are persisted in `kernels.manifest`; missing implementations
  or major-version mismatches fail loudly on template load. (Before 1.0, the Python
  `register_kernel` API is internal-unstable while the serialized `kernels` manifest
  contract is stable.)
- **Parameter packing & abstract shape checks**: `ParameterSpec` declares source shapes and
  optional writable packed-row metadata (built-ins retain bare `group` addresses; external
  kernels use `group:key`; duplicate or aliased addresses fail compilation). Covariance
  validators execute in the source dtype before float64 host widening, and
  `compile_template` verifies callback output shapes via abstract JAX evaluation in
  `kernels/runtime.py` without passing concrete values.

| Arena binding (`kernels/bindings.py`) | Callback inputs & conditioning contract | Energy, support, and readout hooks |
|---|---|---|
| `DiscreteBinding` | Ordered role cardinalities + named packed parameters. BP receives padded opposite-side cavities; VMP receives normalized `(q, log_q)` from both sides (`categorical`, `matrix_cat`, `transition_mixture`, and external discrete factors). | Mode-specific node energy, a log-potential accessor for BP joint beliefs and optional compact support and assignment callbacks (`tests/test_discrete_kernels.py`). |
| `GaussianBinding` | Local information-form `(eta, Lambda)` blocks, named parameters, ordered dimensions, and optional `(obs_role_idx, value, mask)` declared by `GaussianConditioning` on *any* role (`gaussian_linear_obs` is an internal lowering of `gaussian_linear`). Missing observations marginalize the conditioned role. | Node energy callback, host `statistics` callback feeding `gaussian_node_stats`, and optional `readout` feeding `kernel_readouts` (`tests/test_gaussian_kernels.py`, `tests/test_gaussian_kernel_schedules.py`). |
| `EFBinding` | Scalar `[2]` natural-parameter cavities, edge-family pins, and optional terminating observation conditioning (preserving the legacy EF constructor and lookup timing). | Conjugate natural-parameter energy and `vm/readouts/exponential_family.py` marginals. |

## 2. Nonlinear Gaussian Factors, Interval EP Sites, Implicit Differentiation, and Amortization

`FactorSpec.function` attaches an immutable, JAX-free `FunctionSpec` (`kernels/mean_functions.py` /
`MeanImplementation`): a namespaced mean ID, semver requirement, JSON configuration, and
`linearization` or `sigma_point` method (`out, in` structural roles; `parameters, cov`
blobs). `kernels/neural.py` and `kernels/neural.py` register `cffg.mean.mlp` (`tanh` or `identity`
hidden layers, affine output, row-major flat weights, `Estimate.declared_work` counts, zero
serialized callables). `examples/cstr_planning.py` and `tests/test_cstr_envelope.py`
exercise custom installed physics means (`install_mean()` precedes `load_bundle()`).

```mermaid
flowchart LR
    S["Startup / Directed Chain Fast-Path"] --> RP["fixed_point.RootProgram (RootContext)"]
    RP --> AP["adaptive_proposals (Anderson) / OuterTrustRegionStrategy"]
    AP --> CERT["Certified Undamped Fixed Point"]
    CERT --> IMP["vm/implicit.py / FixedPointDifferentiator (Transposed Adjoint, D14)"]
    IMP --> TR["MeanTrainer / NeuralTrainer & vm/amortization.py"]
```

- **Configured bindings & approximate ledger (D13)**: `GaussianBinding.configure`
  specializes bindings by canonical `FunctionSpec` and incident dimensions before shape
  inference, grouping identical configurations while allocating distinct leading `theta`
  and noise-precision `W` rows per member (`kernels/nonlinear.py`, `kernels/nonlinear_kernels.py`).
  `ObjectiveLedger.metadata` (`Engine.objective_metadata`) and `Engine.objective_contract`
  label adaptive energies as approximate (claiming frozen-coefficient stationarity only;
  `tests/test_nonlinear_rules.py`, `tests/test_nonlinear_schema.py`,
  `tests/test_nonlinear_engine.py`).
- **Guarded startup & directed chain fast-path**: `kernels/gaussian_readiness.py` classifies
  proper, compatible-partial, or unresolved Gaussian inputs (`tests/test_gaussian_readiness.py`);
  `vm/execution/startup.py` and `vm/outer_startup.py` latch site eligibility through a bounded
  pre-solve startup phase (`ScheduleProgram.startup`). On acyclic chains from a proper
  prior through Taylor transitions and linear `DATA` emissions, `compiler/directed_chain_plan.py`
  and `vm/directed_chain.py` run a single forward-backward pass that
  `vm/directed_chain_certificate.py` validates against a compiled public step, sequential
  innovation cost, and both raw/successor ledgers before falling back to the coupled solver
  (`RunResult.directed_attempts`).
- **Coupled outer solve & Anderson proposals**: Adaptive bindings exclude the factor from
  directed exact islands and select the matrix-free outer trust solver
  (`fixed_point.RootProgram` with dynamic `RootContext` metrics, observations, masks, and
  parameters, cached by `vm/outer_kernels.py:OuterKernelProvider`). On Gaussian-only adaptive
  graphs without functional updates, `vm/adaptive_proposals.py` and `vm/adaptive_runtime.py` run
  certificate-gated fixed-chart Anderson proposals (reserving $\ge \max(8, \text{budget}/8)$
  steps) before entering trust-region solves (`vm/outer.py`, `vm/outer_chart.py`,
  `vm/outer_coordinates.py`, `vm/outer_trust.py`, plus device-loop batching in `vm/outer_fixed.py`,
  `vm/outer_batch.py`, `vm/outer_candidate.py`). Sum-product graphs with fixed categorical sensors
  and eliminated Gaussian forests can short-circuit derivative kernels via D7.6 sensitivity
  certificates.
- **Implicit fixed-point training & amortization (D14)**: `vm/implicit.py` and
  `FixedPointDifferentiator` differentiate certified roots via a matrix-free transposed
  solve, exposing gradients only when both root and adjoint residual certificates pass.
  `MeanTrainer` (aliased as `NeuralTrainer`) pairs `vm/trainable.py` (fanning parameter
  coordinates into tied `point_trainable=True` blobs) with `vm/training.py` (full-batch Adam)
  and `kernels/neural_artifacts.py` (versioned checkpoints). `vm/amortization.py` trains affine
  recognition maps from polynomial observation features into fixed-chart Gaussian proposals
  certified by `Engine.run`.

### In-Graph Gaussian Interval EP Sites ([D15a](../derivations/D15a-gaussian-interval-ep.md))

Each scalar interval site selects an `interval_coordinate` on a Gaussian `in` wire and
requires `moment_matching(name, "in", MomentProjection.GAUSSIAN)` (attach multiple sites to
one vector via `equality` branches; see [kernels/gaussian_interval.py](../../examples/gaussian_interval.py)
and [rolling_interval.py](../../examples/rolling_interval.py)):

| Factor | Parameter / `DATA` input | Local potential & normalization |
|---|---|---|
| `gaussian_interval` | `bounds` blob `[low, high]` (finite or one-sided) | Unit-height feasibility indicator $\mathbf{1}_{[l, h]}(u)$ |
| `gaussian_box` | Finite `bounds` blob with $l < h$ | Normalized box preference $\mathbf{1}_{[l, h]}(u)/(h - l)$, charging $+\log(h - l)$ |
| `gaussian_range` | Two-endpoint `out` `DATA` vector or `None` | Interval sensor likelihood on one coordinate (neutral when `None`) |

- **Rank-one replacement sites & ledger**: Consumes the incoming exclusive Gaussian cavity
  and emits a replacement rank-one site $(\eta', \tau')$. Equality-linked restrictions on the
  same coordinate intersect before projection while preserving preference normalizers (a
  singleton carries zero continuous mass). The ledger charges negative tilted entropy
  (retaining unchanged transverse conditional entropy) alongside standard Gaussian edge
  corrections; `Engine.gaussian_node_stats` exposes tilted moments, site parameters, log
  mass, energy, and `IntervalStatus`.
- **Coupled solve & command certification**: Coupled EP sites share adaptive startup
  (deferring unready flat cavities until proper) and the globalized outer residual solver
  (`mixed` schedules eliminate affine subtrees between outer steps; `Colony` runs the outer
  controller per member while batching local updates; `nonlinear` readouts expose effective
  $(A, b, Q)$ at the accepted cavity). Before releasing any command,
  `Engine.interval_command(result, edge, indices)` recomputes live free energy against the
  solver trace and verifies that every coupled interval's tilted mean and variance match its
  Gaussian marginal across downstream sites and equality branches, returning an all-`NaN`
  vector on failure, budget exhaustion, stale rebinds, or support violation
  (`RollingAgent` checks range widths in the execution dtype, and Studio
  `Run`/`Profile`/`Trace` publish the interval contract and certified action at the stored
  revision).

### Binary Gaussian box events

`gaussian_box_event` consumes a vector `in`, a binary `selector` and a `bounds`
blob shaped `(dimension, 2)` with ordered lower and upper endpoints per row.
Declare `moment_matching(name, "in", MomentProjection.GAUSSIAN)`. A discrete
`DATA` port can report 0 outside, 1 inside or `None` for a missing reading.
A categorical neighbour instead supplies live likelihoods on these two labels.

The Gaussian binding declares a structural selector support function. Lowering
allocates opposite and owned selector slots in the discrete arena. Sweeps,
readouts and the ledger gather the same live cavity alongside Gaussian inputs.
A guarded startup retains both outputs on deferral. `HybridMessages` carries a
signed site and two log masses through the usual damping and residual checks.

`Engine.gaussian_node_stats` and `kernel_readouts` expose `selector`, `log_mass`
(outgoing, before multiplying the selector cavity), `tilted_mean`,
`tilted_covariance`, `site_eta`, `site_precision`, `proper`, `cavity_proper`,
`feasible` and `energy`. [D15a §5](../derivations/D15a-gaussian-interval-ep.md#5-binary-membership-of-a-vector-box)
gives the projection scope and the joint entropy correction.
`Engine.interval_command` only certifies convex interval restrictions.

## 3. Modular Runtime, Schedule, Lifecycle, Ledger, and Readout Owners

`Engine` is a pure wiring facade over leaf value types (`vm/runtime_types.py` owning `State`,
`RunResult`, and `OuterTerminationReason`; `vm/iteration_types.py` owning `IterationOutcome`,
`StepFacts`, and `TerminationFacts`) and modular execution packages:

| Subsystem | Module owners | Architectural responsibility |
|---|---|---|
| Run strategies & finalization | `vm/compiled_iteration.py`, `vm/iteration.py`, `vm/exact_strategy.py`, `vm/outer_strategy.py`, `vm/run_results.py` | Device `lax.while_loop` soft/hard phases (`vm/compiled_iteration.py`), host/functional reference (`vm/iteration.py`), `ExactRunStrategy` (`ExactOutcome`), and `OuterTrustRegionStrategy` (`OuterStructure` $\to$ `OuterOutcome`). `vm/run_results.py` (`finalize_iteration`, `finalize_exact`, `finalize_outer`) constructs `RunResult`, preserving `NOT_RUN` and `LEGACY_PICARD` tags (`tests/test_iteration.py`). |
| Interior categorical GFE | `compiler/specialized/composites.py`, `kernels/{interior_gfe,predictive_discrete}.py`, `vm/execution/composites.py`, `vm/ledger_terms.py` | A fixed `matrix_cat`, `noisy_max` or `additive_logit` sensor with `P_SUBSTITUTION` on `out` can face a fixed `matrix_cat` preference with `MEAN_FIELD`. Keep the preference input distinct from all sensor inputs. The composite owns both factors, the predictive marginal and its single net negative entropy. [D05.1a](../derivations/D05-hybrid-gfe-epistemics.md#d051a-categorical-prediction-with-a-live-preference-parent) derives each outgoing message. |
| Local & synchronous transport | `vm/execution/registered.py`, `kernels/runtime.py`, `cross_domain.py`, `composites.py`, `constraints.py`, `parameters.py`, `functional.py`, `synchronous.py` | Executes local blocks (`execute_discrete`, `execute_gaussian`, `execute_ef`, `execute_recurrence`, `execute_hybrid_gfe`, `execute_constraint`) into `ExecutionDelta` without global regathers. `make_sweep` owns synchronous gather, cross-domain writes, shared-goal pooling, damping, flooring, and `DELTA` hardening; `ConstraintPlan` (`parameter_key`) reads live values from `State.params` (`tests/test_execution.py`, `tests/test_execution_specialized.py`). |
| Failure provenance & checks | `kernels/failure_facts.py`, `vm/execution/failures.py`, `vm/execution/support.py`, `vm/outer_evidence.py`, `vm/runtime_checks.py` | Tracks deterministic chronology-then-factor-rank `FailureFact` / `FailureAt` records on device and decodes them once into `RunResult.failure` (`None` on convergence, excluded from differentiated coordinates). Functional planning caches and held Gaussian decisions retain the optional diagnostic. Legacy caches can omit it. `StateChecks` and `state_is_finite` own host finiteness and exact `NEG`-sentinel support checks. |
| Schedule programs & scans | `vm/schedule.py`, `vm/schedule_program.py`, `vm/schedule_contracts.py`, `ArenaTables`, `vm/execution/transport.py`, `scans.py`, `hmm_scan.py` | Builds `ScheduleProgram` (`ScheduledExecutors`) over device `ArenaTables`: supports domain-bucket capacity reservation ($\le 16$ states with masked discard rows and last-real-state GFE gauge pinning), `stage_unroll_limit` folding, dynamic equality-hub forest splitting on hard categorical `DATA` bindings, registerized scans, and 1-carry/7-write square `hmm_scan` (`tests/test_schedule_program.py`, `tests/test_schedule.py`). |
| State & `mu3` lifecycles | `vm/lifecycle.py:StateLifecycle`, `vm/mu3_lifecycle.py:Mu3Lifecycle` | `StateLifecycle` handles active-precision `State` init, precomputed-slice atomic `bind_data`, and `with_goal_priors`. `Mu3Lifecycle` owns functional particle defaults, preparation, ESS checks, moment installation, and epoch scoring (`tests/test_lifecycle.py`). |
| Objective ledger | `vm/ledger.py:ObjectiveLedger`, `make_belief_energy`, `vm/ledger_terms.py` | Separates `free_energy` (sum-product BFE/GFE with empty-support $+\infty$ short-circuit; aliased by `engine._make_bfe`) from max-product `assignment_energy`, and traces per-member nats in `Engine.fe_breakdown`. |

### Variational discrete messages

`DiscreteBinding.variational_log_joint` selects the iterative mode for a registered rule with its own fitted belief.
`additive_logit` shares one conditional tilt solve across BP, the local upper bound, pairwise sensing and explicit joint readout
([D19](../derivations/D19-multiparent-categorical.md)). Both transport paths propagate its `ExecutionDelta`.
A tree schedule alone cannot certify this solve. Point assignments use physical logits.

### Discrete Assignment Ledger (`Engine.score_assignment`, `Engine.objective`)

`Engine.score_assignment(state, labels)` scores any complete integer assignment (rejecting
Python/NumPy booleans), summing each factor once across distinct uses of tied blobs and
reading external evidence exclusively from `DATA` slots (vacuous ports add zero cost;
`invalid_data` flags `DATA` rows containing `NaN` or $+\infty$). Factors implementing
`DiscreteBinding.assignment(params, cards, labels)` evaluate selected rows directly without
materializing dense joint tables ([D19](../derivations/D19-multiparent-categorical.md)
`noisy_max` and `additive_logit` score selected parent columns in $O(\text{parents})$ space):

| `energy` value | Diagnostic fields & contract |
|---|---|
| Finite float | Exact sum of negative live log-potentials in nats (no magnitude cutoff). |
| $+\infty$ | Tuple is excluded: `rejected_factors` lists violated indicators or exact-zero entries, `conflicting_data` lists mismatched observations, and `conflicting_clamps` lists violated decimation clamps (other tuples may still be feasible). |
| `NaN` | Invalid arithmetic (takes precedence over $+\infty$, with per-factor terms preserved in `factor_energies`). |

`Engine.objective(state)` scores `decode(state)` through the same contract (using conditional
forest traceback [D21](../derivations/D21-tree-map.md) and exact dyadic rescoring in
`RunResult.map_certificate`, while checking global empty support separately).

### Typed Posterior and Diagnostic Readouts (`src/cffg/vm/readouts/`)

Readout owners consume read-only structural views of `Arena` without per-call copies and
accept optional ordered name subsets on both `Engine` and `Colony`
(`tests/test_readout_owners.py`):

| Readout module | Exposed quantities |
|---|---|
| `vm/readouts/discrete.py` | Categorical edge marginals, BP/VMP node beliefs, and assignment decoding |
| `vm/readouts/sensing.py` | `Engine.eig` validates the query tree and ordered missing `DATA` candidates. Categorical paths use log-space beliefs and component-wide support checks. |
| `vm/readouts/gaussian_sensing.py` | Exact linear Gaussian sensor information in nats. Live parameters and clamps determine local square roots in both directions ([D20](../derivations/D20-multiparent-gaussian-affine.md#4-information-from-a-missing-sensor)). |
| `vm/readouts/parameters.py` | Dirichlet parameter/goal concentrations, means, expected logs, and next-trial goal prior updates |
| `vm/readouts/gaussian.py` | Gaussian marginals, node sufficient statistics, and mixture cavity predictives |
| `vm/readouts/recurrence.py` | Normalized recurrence `(source, destination)` pair beliefs and `[R; r]` PG weight statistics |
| `vm/readouts/exponential_family.py` | Scalar exponential-family edge marginals |
| `vm/readouts/hybrid.py` & `registered.py` | D5 hybrid-GFE sandwich diagnostics (`hybrid.py`), custom `FactorKernel` readouts (`registered.py`), and value records (`types.py`) |

## 4. Bounded Factor Extension Matrix

Same-arena factors register a `FactorKernel`. An iterative Gaussian binding
can also own a binary selector. The remaining cross-domain, composite and
combinatorial rules use explicit `specialized/` stages
(`tests/test_extension_ownership.py`). Unknown factor types fail admission.

| Extension class | Structural lowering | Local execution | Ledger & readout owner | Supported semantics & boundaries |
|---|---|---|---|---|
| Ordinary discrete | `compiler/registered/capabilities.py` + `compiler/registered/lowering.py` (`DiscreteBinding`) | `execute_discrete` $\to$ `kernel_runtime.discrete_message` | `kernel_runtime.discrete_energy` + `ledger`; `vm/readouts/discrete.py`, `registered.py` | Sum/max BP cavities; sum-only VMP on both-sided beliefs; max-product scores assignments without BFE; no automatic P-substitution. |
| Ordinary Gaussian | Same registered pipeline (`GaussianBinding` + `GaussianConditioning`) | `execute_gaussian` $\to$ `kernel_runtime.gaussian_message` | `ledger_terms.gaussian_energy`; `vm/readouts/gaussian.py`, `registered.py` | Sum-mode information BP + single-role `DATA` conditioning; exact first/second moment matching on prior/linear bindings; no registered VMP or P-substitution. |
| Gaussian box event | Registered iterative `GaussianBinding` with binary selector | `execute_gaussian` returns `HybridMessages` | `ledger_terms.gaussian_energy`, `readouts/gaussian.py`, `registered.py` | EP on a continuous input with a discrete indicator. No P-substitution. |
| Scalar EF | Same registered pipeline (`EFBinding` + family pins) | `execute_ef` | `ledger_terms.ef_energy`; `vm/readouts/exponential_family.py`, `registered.py` | Sum-mode conjugate natural-parameter BP and terminating `DATA` conditioning; capabilities strictly gated by binding declarations. |
| Multi-arena `recurrence_link` | `compiler/specialized/discovery.py` + `specialized/mixed.lower_recurrence` | `execute_recurrence` (`cross_domain.py`) | `ledger_terms.recurrence_energy` (D9 pair region); `vm/readouts/recurrence.py` | Sum-mode categorical pair + Gaussian drive; no facing prior/goal absorption or GFE output exclusion (`tests/test_structured_recurrence_engine.py`). |
| Hybrid GFE composite | `compiler/specialized/discovery.py` + `specialized/composites.lower_hybrid_gfe` | `execute_hybrid_gfe` (`composites.py`) | `ledger_terms.hybrid_gfe_energy`; `vm/readouts/hybrid.py` | Sum-mode mixture + absorbed Gaussian leaf or linear preference. Preserve the parent edge correction (`tests/test_gaussian_preference.py`). |
| Hard constraint (`exactly_k`, etc.) | `compiler/specialized/discovery.py` + `specialized/constraints.lower_constraints` | `execute_constraint` (reads `State.params`) | `ledger_terms.add_constraint_terms` & `ledger.constraint_satisfied` | Finite-domain sum/max combinatorial reductions; no VMP/GFE (`tests/test_constraint_data.py`, `tests/test_constraint_reconstruction.py`). |

### Composite and Overlay Ownership Summary

| Plan / overlay | Factor absorption, entropy exclusions, and shared terms | Canonical test authority |
|---|---|---|
| Fixed vs. transition GFE | Observation GFE absorbs its categorical goal and excludes only the substituted output; transition GFE retains facing factors and output edge entropy. | `tests/test_specialized.py`, `tests/test_gfe.py` |
| Dirichlet parameter edge | Absorbs its `dirichlet` prior; carrier slots hold positive concentrations/counts and contribute no categorical edge entropy. | `tests/test_compiler_contracts.py` |
| Shared learned goal | One `GoalParameterPlan` per serialized prior blob name across shape groups (equal arrays under distinct blob names stay independent). | `tests/test_shared_goals.py` (D6c), `tests/test_assembly.py` |
| Functional `mu3` | Non-duplicating overlay on GFE composites; tied future slices pool functional log weights and charge one shared KL term per parameter group. | `tests/test_mu3.py` (D6b), `tests/test_ledger.py` |
