[← Back to Architecture Index](README.md)

# Factor Kernels, Execution Owners, and Extension Boundaries

`cffg.kernels` and `kernel_bindings.py` let single-arena discrete, Gaussian, and
exponential-family factors register their schemas, message updates, node energies,
conditioning rules, and readouts without adding factor-type branches to the compiler or
`Engine`. Around that registry, modular runtime packages own adaptive nonlinear Gaussian
fixed-point solving and implicit differentiation, scheduled/synchronous message transport,
failure provenance, the Bethe/GFE objective ledger, and typed state readouts.

### Backward information in linear mixtures

The Gaussian producer tests rank on the generator before forming a rounded Gram
matrix. Exact-zero selector entries cannot affect the test. A missing observation
or an empty output cavity is neutral. An informative cavity may also be constant
in the state when its information annihilates every live transition.
A pivoted QR preserves the source rank through process noise. The final check
uses the same noise-adjusted linear term as the message. A tilt outside the
propagated precision range gives `dropped_linear_term`, even if the output
precision is zero.

For a common nonzero range, `mixture_subspace.common_subspace` constructs a
shared coordinate system. It scales columns across all live transitions,
normalizes rows and selects independent input coordinates by pivoted QR.
Ordinary and observed backward updates include
component scales and the projected log partitions before lifting the matched
moments. Incompatible ranges cannot use a single normalized projection.

At stationarity `run_results.check_mixtures` reads the final opposing slots of
each member. Unresolved rank or loss of informative directions blocks action
with `UNSUPPORTED` and a `mixture_backward` diagnostic. This preserves the
solver trace, selector evidence and FE for inspection. Transient startup, exhausted
budgets and numerical failures retain their own outcomes.

### Coordinate bounds and range readings

The [runnable affine example](../../examples/gaussian_interval.py) saves and reloads
a two-control box model. Each scalar site specifies an `interval_coordinate` on the
Gaussian `in` edge and requires `moment_matching(name, "in", MomentProjection.GAUSSIAN)`.
Use equality branches to attach independent sites to the same vector.

| Factor | Data | Contribution |
|---|---|---|
| `gaussian_interval` | `bounds` blob containing two ordered endpoints | Unit-height feasible set, optionally one-sided |
| `gaussian_box` | Finite `bounds` with positive width | Uniform preference including its log-width term |
| `gaussian_range` | Two-endpoint `out` DATA vector or `None` | Likelihood for the reported sensor bin or a neutral observation |

The [D15a](../derivations/D15a-gaussian-interval-ep.md) rule uses the incoming
Gaussian cavity and returns a replacement rank-one site. The opposite slot excludes
the prior site. The ledger adds the negative tilted entropy, including the unchanged
conditional entropy of other coordinates, and the usual Gaussian edge correction.
Equality-linked restrictions on one coordinate are intersected before projecting.
Each preference retains its normalization. A singleton gives zero continuous mass.

`Engine.gaussian_node_stats` reports tilted moments, site parameters, log mass,
energy and `IntervalStatus`. A finite box under a flat cavity has uniform local
moments but no normalized cavity probability. Startup defers unready sites.
The solver requires proper cavities and projected beliefs at convergence.

Coupled EP sites use the adaptive startup and globalized residual solver. The
scheduled path eliminates affine subtrees between iterative updates. Flooding
retains the full system. The host checks the final undamped successor and FE.
`Colony` runs the adaptive controller per member. JAX can batch the local updates.
The nonlinear readout includes the effective matrix, offset and noise for checking
the frozen Taylor or sigma-point approximation at the accepted cavity.

Before releasing any coordinate, `Engine.interval_command(result, edge, indices)`
recomputes free energy and checks it against the solver trace. Each interval's
tilted mean and variance must match its Gaussian marginal, including downstream
sites and equality branches. A bounded action uses the agreed tilted mean.
The command is a full NaN vector on failure, exhaustion, or support violation.
After rebinding observations, rerun inference before requesting a command.

The [rolling example](../../examples/rolling_interval.py) carries a joint Gaussian
and passes the actual command to the filter. `GaussianRollingAgent` checks range
width at the execution dtype before staging a preview or accepting feedback.
A failed plan raises or reports a separately marked hold under an explicit hold policy.

Studio Run, Profile and Trace evaluate the stored revision at its saved prior and
learning state. They publish the interval approximation and the checked action
(or MAP selector for a hybrid plan). Trace restarts from the same initial state for
each budget, so intermediate residuals can differ from a single uninterrupted run.
Exact interval forests retain their own worker restrictions.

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
  `kernel_runtime.py` without passing concrete values.

| Arena binding (`kernel_bindings.py`) | Callback inputs & conditioning contract | Energy, support, and readout hooks |
|---|---|---|
| `DiscreteBinding` | Ordered role cardinalities + named packed parameters. BP receives padded opposite-side cavities; VMP receives normalized `(q, log_q)` from both sides (`categorical`, `matrix_cat`, `transition_mixture`, and external discrete factors). | Mode-specific node energy, a log-potential accessor for BP joint beliefs and optional compact support and assignment callbacks (`tests/test_discrete_kernels.py`). |
| `GaussianBinding` | Local information-form `(eta, Lambda)` blocks, named parameters, ordered dimensions, and optional `(obs_role_idx, value, mask)` declared by `GaussianConditioning` on *any* role (`gaussian_linear_obs` is an internal lowering of `gaussian_linear`). Missing observations marginalize the conditioned role. | Node energy callback, host `statistics` callback feeding `gaussian_node_stats`, and optional `readout` feeding `kernel_readouts` (`tests/test_gaussian_kernels.py`, `tests/test_gaussian_kernel_schedules.py`). |
| `EFBinding` | Scalar `[2]` natural-parameter cavities, edge-family pins, and optional terminating observation conditioning (preserving the legacy EF constructor and lookup timing). | Conjugate natural-parameter energy and `readouts/exponential_family.py` marginals. |

## 2. Nonlinear Gaussian Factors, Implicit Differentiation, and Amortization

`FactorSpec.function` attaches an immutable, JAX-free `FunctionSpec` (`mean_functions.py` /
`MeanImplementation`): a namespaced mean ID, semver requirement, JSON configuration, and
`linearization` or `sigma_point` method (`out, in` structural roles; `parameters, cov`
blobs). `neural_schema.py` and `neural.py` register `cffg.mean.mlp` (`tanh` or `identity`
hidden layers, affine output, row-major flat weights, `Estimate.declared_work` counts, zero
serialized callables). `examples/cstr_planning.py` and `tests/test_cstr_envelope.py`
exercise custom installed physics means (`install_mean()` precedes `load_bundle()`).

```mermaid
flowchart LR
    S["Startup / Directed Chain Fast-Path"] --> RP["fixed_point.RootProgram (RootContext)"]
    RP --> AP["adaptive_proposals (Anderson) / OuterTrustRegionStrategy"]
    AP --> CERT["Certified Undamped Fixed Point"]
    CERT --> IMP["implicit.py / FixedPointDifferentiator (Transposed Adjoint, D14)"]
    IMP --> TR["MeanTrainer / NeuralTrainer & amortization.py"]
```

- **Configured bindings & approximate ledger (D13)**: `GaussianBinding.configure`
  specializes bindings by canonical `FunctionSpec` and incident dimensions before shape
  inference, grouping identical configurations while allocating distinct leading `theta`
  and noise-precision `W` rows per member (`nonlinear.py`, `nonlinear_kernels.py`).
  `ObjectiveLedger.metadata` (`Engine.objective_metadata`) and `Engine.objective_contract`
  label adaptive energies as approximate (claiming frozen-coefficient stationarity only;
  `tests/test_nonlinear_rules.py`, `tests/test_nonlinear_schema.py`,
  `tests/test_nonlinear_engine.py`).
- **Guarded startup & directed chain fast-path**: `gaussian_readiness.py` classifies
  proper, compatible-partial, or unresolved Gaussian inputs (`tests/test_gaussian_readiness.py`);
  `execution/startup.py` and `outer_startup.py` latch site eligibility through a bounded
  pre-solve startup phase (`ScheduleProgram.startup`). On acyclic chains from a proper
  prior through Taylor transitions and linear `DATA` emissions, `directed_chain_plan.py`
  and `directed_chain.py` run a single forward-backward pass that
  `directed_chain_certificate.py` validates against a compiled public step, sequential
  innovation cost, and both raw/successor ledgers before falling back to the coupled solver
  (`RunResult.directed_attempts`).
- **Coupled outer solve & Anderson proposals**: Adaptive bindings exclude the factor from
  directed exact islands and select the matrix-free outer trust solver
  (`fixed_point.RootProgram` with dynamic `RootContext` metrics, observations, masks, and
  parameters, cached by `outer_kernels.py:OuterKernelProvider`). On Gaussian-only adaptive
  graphs without functional updates, `adaptive_proposals.py` and `adaptive_runtime.py` run
  certificate-gated fixed-chart Anderson proposals (reserving $\ge \max(8, \text{budget}/8)$
  steps) before entering trust-region solves (`outer.py`, `outer_chart.py`,
  `outer_coordinates.py`, `outer_trust.py`, plus device-loop batching in `outer_fixed.py`,
  `outer_batch.py`, `outer_candidate.py`). Sum-product graphs with fixed categorical sensors
  and eliminated Gaussian forests can short-circuit derivative kernels via D7.6 sensitivity
  certificates.
- **Implicit fixed-point training & amortization (D14)**: `implicit.py` and
  `FixedPointDifferentiator` differentiate certified roots via a matrix-free transposed
  solve, exposing gradients only when both root and adjoint residual certificates pass.
  `MeanTrainer` (aliased as `NeuralTrainer`) pairs `trainable.py` (fanning parameter
  coordinates into tied `point_trainable=True` blobs) with `training.py` (full-batch Adam)
  and `neural_artifacts.py` (versioned checkpoints). `amortization.py` trains affine
  recognition maps from polynomial observation features into fixed-chart Gaussian proposals
  certified by `Engine.run`.

## 3. Modular Runtime, Schedule, Lifecycle, Ledger, and Readout Owners

### Discrete assignment ledger

`Engine.score_assignment(state, labels)` evaluates a complete discrete tuple.
Each factor contributes once, including separate uses of shared parameters.
Labels must be integers. Python and NumPy booleans are rejected.
The scorer reads only DATA slots for external evidence. Vacuous ports add no cost.
`invalid_data` names ports containing NaN or positive infinity anywhere in the external row.

`DiscreteBinding.assignment(params, cards, labels)` takes one row of integer labels per member in role order and returns one log potential per row. Without it, the ledger indexes the ordinary joint potential. The [D19](../derivations/D19-multiparent-categorical.md) kernels gather the selected column of each parent. `noisy_max` folds the selected causes into the leak, and `additive_logit` sums the same Hölder terms used by the ledger. Both use space linear in parent count at fixed child cardinality.

| Result | Meaning |
|---|---|
| Finite `energy` | Sum of negative live log potentials in nats. No magnitude threshold applies. |
| Positive infinity | `rejected_factors` names failed indicators and exact zeros. `conflicting_data` names violated observations and `conflicting_clamps` names violated decimation choices. A different tuple can still be feasible. |
| NaN | Invalid arithmetic takes precedence over rejection. `factor_energies` retains the individual contributions. |

`Engine.objective(state)` scores the decoded labels through the same contract.
Max-product has no public Bethe free energy. The solver checks empty support
separately from the candidate objective.

`Engine` is a pure wiring facade over leaf value types (`runtime_types.py` owning `State`,
`RunResult`, and `OuterTerminationReason`; `iteration_types.py` owning `IterationOutcome`,
`StepFacts`, and `TerminationFacts`) and modular execution packages:

| Subsystem | Module owners | Architectural responsibility |
|---|---|---|
| Run strategies & finalization | `compiled_iteration.py`, `iteration.py`, `exact_strategy.py`, `outer_strategy.py`, `run_results.py` | Device `lax.while_loop` soft/hard phases (`compiled_iteration.py`), host/functional reference (`iteration.py`), `ExactRunStrategy` (`ExactOutcome`), and `OuterTrustRegionStrategy` (`OuterStructure` $\to$ `OuterOutcome`). `run_results.py` (`finalize_iteration`, `finalize_exact`, `finalize_outer`) constructs `RunResult`, preserving `NOT_RUN` and `LEGACY_PICARD` tags (`tests/test_iteration.py`). |
| Local & synchronous transport | `execution/registered.py`, `kernel_runtime.py`, `cross_domain.py`, `composites.py`, `constraints.py`, `parameters.py`, `functional.py`, `synchronous.py` | Executes local blocks (`execute_discrete`, `execute_gaussian`, `execute_ef`, `execute_recurrence`, `execute_hybrid_gfe`, `execute_constraint`) into `ExecutionDelta` without global regathers. `make_sweep` owns synchronous gather, cross-domain writes, shared-goal pooling, damping, flooring, and `DELTA` hardening; `ConstraintPlan` (`parameter_key`) reads live values from `State.params` (`tests/test_execution.py`, `tests/test_execution_specialized.py`). |
| Failure provenance & checks | `failure_facts.py`, `execution/failures.py`, `execution/support.py`, `outer_evidence.py`, `runtime_checks.py` | Tracks deterministic chronology-then-factor-rank `FailureFact` / `FailureAt` records on device and decodes them once into run-local `RunResult.failure` (`None` on convergence or checkpoint restore; excluded from differentiated coordinates). `StateChecks` and `state_is_finite` own host finiteness and exact `NEG`-sentinel support checks. |
| Schedule programs & scans | `schedule.py`, `schedule_program.py`, `schedule_contracts.py`, `ArenaTables`, `execution/transport.py`, `scans.py`, `hmm_scan.py` | Builds `ScheduleProgram` (`ScheduledExecutors`) over device `ArenaTables`: supports domain-bucket capacity reservation ($\le 16$ states with masked discard rows and last-real-state GFE gauge pinning), `stage_unroll_limit` folding, dynamic equality-hub forest splitting on hard categorical `DATA` bindings, registerized scans, and 1-carry/7-write square `hmm_scan` (`tests/test_schedule_program.py`, `tests/test_schedule.py`). |
| State & `mu3` lifecycles | `lifecycle.py:StateLifecycle`, `mu3_lifecycle.py:Mu3Lifecycle` | `StateLifecycle` handles active-precision `State` init, precomputed-slice atomic `bind_data`, and `with_goal_priors`. `Mu3Lifecycle` owns functional particle defaults, preparation, ESS checks, moment installation, and epoch scoring (`tests/test_lifecycle.py`). |
| Objective ledger | `ledger.py:ObjectiveLedger`, `make_belief_energy`, `ledger_terms.py` | Separates `free_energy` (sum-product BFE/GFE with empty-support $+\infty$ short-circuit; aliased by `engine._make_bfe`) from max-product `assignment_energy`, and traces per-member nats in `Engine.fe_breakdown`. |

### Typed Posterior and Diagnostic Readouts (`src/cffg/readouts/`)

Readout owners consume read-only structural views of `Arena` without per-call copies and
accept optional ordered name subsets on both `Engine` and `Colony`
(`tests/test_readout_owners.py`):

| Readout module | Exposed quantities |
|---|---|
| `readouts/discrete.py` | Categorical edge marginals, BP/VMP node beliefs, and assignment decoding |
| `readouts/sensing.py` | Unique-path log-space predictive mutual information (nats) between a categorical query and missing `DATA` ports, guarded by component-wide support checks |
| `readouts/parameters.py` | Dirichlet parameter/goal concentrations, means, expected logs, and next-trial goal prior updates |
| `readouts/gaussian.py` | Gaussian marginals, node sufficient statistics, and mixture cavity predictives |
| `readouts/recurrence.py` | Normalized recurrence `(source, destination)` pair beliefs and `[R; r]` PG weight statistics |
| `readouts/exponential_family.py` | Scalar exponential-family edge marginals |
| `readouts/hybrid.py` & `registered.py` | D5 hybrid-GFE sandwich diagnostics (`hybrid.py`), custom `FactorKernel` readouts (`registered.py`), and value records (`types.py`) |

## 4. Bounded Factor Extension Matrix

New same-arena factors register a `FactorKernel` in their own module; cross-domain,
composite, and combinatorial semantics use explicit `specialized/` stages
(`tests/test_extension_ownership.py`). Unknown factor types always fail admission.

| Extension class | Structural lowering | Local execution | Ledger & readout owner | Supported semantics & boundaries |
|---|---|---|---|---|
| Ordinary discrete | `registered/capabilities.py` + `registered/lowering.py` (`DiscreteBinding`) | `execute_discrete` $\to$ `kernel_runtime.discrete_message` | `kernel_runtime.discrete_energy` + `ledger`; `readouts/discrete.py`, `registered.py` | Sum/max BP cavities; sum-only VMP on both-sided beliefs; max-product scores assignments without BFE; no automatic P-substitution. |
| Ordinary Gaussian | Same registered pipeline (`GaussianBinding` + `GaussianConditioning`) | `execute_gaussian` $\to$ `kernel_runtime.gaussian_message` | `ledger_terms.gaussian_energy`; `readouts/gaussian.py`, `registered.py` | Sum-mode information BP + single-role `DATA` conditioning; exact first/second moment matching on prior/linear bindings; no registered VMP or P-substitution. |
| Scalar EF | Same registered pipeline (`EFBinding` + family pins) | `execute_ef` | `ledger_terms.ef_energy`; `readouts/exponential_family.py`, `registered.py` | Sum-mode conjugate natural-parameter BP and terminating `DATA` conditioning; capabilities strictly gated by binding declarations. |
| Multi-arena `recurrence_link` | `specialized/discovery.py` + `specialized/mixed.lower_recurrence` | `execute_recurrence` (`cross_domain.py`) | `ledger_terms.recurrence_energy` (D9 pair region); `readouts/recurrence.py` | Sum-mode categorical pair + Gaussian drive; no facing prior/goal absorption or GFE output exclusion (`tests/test_structured_recurrence_engine.py`). |
| Hybrid GFE composite | `specialized/discovery.py` + `specialized/composites.lower_hybrid_gfe` | `execute_hybrid_gfe` (`composites.py`) | `ledger_terms.hybrid_gfe_energy`; `readouts/hybrid.py` | Sum-mode exterior mixture prior/linear + absorbed fixed Gaussian goal; excludes substituted output entropy (`tests/test_hybrid_gfe.py`). |
| Hard constraint (`exactly_k`, etc.) | `specialized/discovery.py` + `specialized/constraints.lower_constraints` | `execute_constraint` (reads `State.params`) | `ledger_terms.add_constraint_terms` & `ledger.constraint_satisfied` | Finite-domain sum/max combinatorial reductions; no VMP/GFE (`tests/test_constraint_data.py`, `tests/test_constraint_reconstruction.py`). |

### Composite and Overlay Ownership Summary

| Plan / overlay | Factor absorption, entropy exclusions, and shared terms | Canonical test authority |
|---|---|---|
| Fixed vs. transition GFE | Observation GFE absorbs its categorical goal and excludes only the substituted output; transition GFE retains facing factors and output edge entropy. | `tests/test_specialized.py`, `tests/test_gfe.py` |
| Dirichlet parameter edge | Absorbs its `dirichlet` prior; carrier slots hold positive concentrations/counts and contribute no categorical edge entropy. | `tests/test_compiler_contracts.py` |
| Shared learned goal | One `GoalParameterPlan` per serialized prior blob name across shape groups (equal arrays under distinct blob names stay independent). | `tests/test_shared_goals.py` (D6c), `tests/test_assembly.py` |
| Functional `mu3` | Non-duplicating overlay on GFE composites; tied future slices pool functional log weights and charge one shared KL term per parameter group. | `tests/test_mu3.py` (D6b), `tests/test_ledger.py` |
