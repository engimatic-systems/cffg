# Capabilities & Public Surface

Legend: `✅ Full` · `〰️ Approximate / Partial` · `🚧 Planned` (tracked in [ROADMAP.md](ROADMAP.md)) · `⛔ N/A` (excluded by math or model scope).

## 1. Support Across Runtime Surfaces

A feature is end-to-end complete when it composes across `Engine`, `RollingAgent`, `Learnables`, `Goals`, `Colony`, and `Studio`:

| Capability / Domain | `Engine` | `RollingAgent` | `Learnables` | `Goals` (BFE / GFE) | `Colony` | `Studio` | Free-Energy Semantics |
|---|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **Discrete tabular & factored** | ✅ [composed forests and trees](../notes/benchmarks/schedules-and-colony.md#4-composed-binary-sensors), shared Dirichlet VMP | ✅ [held decisions](../notes/benchmarks/schedules-and-colony.md#5-held-decisions-across-components), coupled boundaries, independent sensor and preference updates, functional `mu3` failure replay | ✅ Dirichlet, including live reset-prior rewind | ✅ Learned `matrix_cat` under BFE and Fig. 5 GFE, [live preferences](derivations/D05-hybrid-gfe-epistemics.md#d051a-categorical-prediction-with-a-live-preference-parent) | ✅ BP and shared Dirichlet VMP / 〰️ GFE, [active-coordinate stopping and Anderson rank](derivations/D07-mixed-gfe-stationarity.md#d074-route-b-matrix-free-trust-region-solve-and-implicit-derivatives) and atomic retry | ✅ [Bound schedule](guides/01-mental-model.md#explaining-a-decision), Run and Profile share DELTA policy, Trace stays soft | Exact $-\log p(y)$ on trees, Bethe / GFE on loops. Dense and indexed ledgers retain positive categorical tails. Engine and Colony distinguish mean-field collapse and [trace contradictory evidence](LIMITATIONS.md) on tabular forests. Studio exposes the same witness in run details. |
| **Multi-parent discrete (`noisy_max`, `additive_logit`)** | ✅ | ✅ | 🚧 fixed blobs | ✅ BFE / [joint observation GFE](derivations/D05-hybrid-gfe-epistemics.md#joint-categorical-inputs) | ✅ | ✅ | BFE uses exact `noisy_max` and an adaptive local upper bound for `additive_logit` ([D19](derivations/D19-multiparent-categorical.md)) |
| **Discrete CSP & MAP (`semiring="max"`)** | ✅ [Live assignment frontiers](derivations/D21-tree-map.md#3-assignment-messages-across-a-row-cut) | ⛔ | ⛔ | ✅ BFE / MAP | ✅ sum-product | ✅ sum-product | Exact tree $-\log Z$, certified joint max-product forest assignments in Engine, persistent CSP evidence. |
| **Contingent policy trees** | ✅ (`ContingentPlanner`; 🚧 factored `cpi-wew1`) | 〰️ lookup / replan | ⛔ | ✅ expected loss | ⛔ | 🚧 (`cff-1710`) | Exact causal policy-tree preference loss ([D17](derivations/D17-contingent-policy-trees.md)) |
| **[Logical time](architecture/time.md)** | ✅ `run_tick`, guarded boundary | ✅ [revision checks](architecture/time.md#delayed-decisions), [atomic restart and cancellation](architecture/runtime-and-agents.md#receding-horizon-rollingagent-cffgagentsagent), timed feedback and [observed endings](derivations/D26-action-intervals.md) | ✅ staged owner updates | ✅ relative windows | ⛔ caller-owned cursor | ⛔ | One likelihood per owner. Solver attempts never consume time. [Exit traces and measured errors](../notes/benchmarks/schedules-and-colony.md#6-shared-time-exit). |
| **Two-clock discrete** | ✅ native level kernels | ✅ scheduled joint boundary and episode rollover | ✅ D16 bounded credit at fixed or observed boundaries | ✅ [one-step conditional GFE](derivations/D16-two-timescale-filtering.md#7-one-step-conditional-planning) | ⛔ | ⛔ | `Hierarchy` is the frozen [D16 reference](architecture/runtime-and-agents.md#controlled-planning-on-a-scheduled-pair). See the [delayed-credit derivation](derivations/D16-two-timescale-filtering.md#4-bounded-conditional-statistics) |
| **Linear-Gaussian (`gaussian`, `gaussian_linear`, `gaussian_affine`)** | ✅ [tree `eig`](derivations/D20-multiparent-gaussian-affine.md#4-information-from-a-missing-sensor) | ✅ named motor DATA, aligned shared parameters | ✅ NIW / MNIW including affine | ✅ BFE including permuted full command edges (⛔ GFE: [D5](derivations/D05-hybrid-gfe-epistemics.md)) | ✅ | ✅ | Exact Kalman/RTS moments & $-\log p(y)$ on trees |
| **Affine selector effects (`gaussian_affine_mixture`)** | ✅ | ⛔ | ✅ central MNIW / square-root MNIW | 〰️ projected BFE | ✅ BP | 〰️ bundle round trip | Central regression uses [D20](derivations/D20-multiparent-gaussian-affine.md) projected moments |
| **Scalar exponential family (`gamma`, `beta`, Poisson/Bernoulli obs)** | ✅ | ⛔ | ✅ Gamma, Beta and Gamma precision | ⛔ | ✅ | ✅ | Exact conjugate natural-parameter tree BFE ([D2](derivations/D02-exponential-family-contract.md)) |
| **Hybrid mixtures & rSLDS (`gaussian_mixture*`, `gaussian_switched_affine`, `recurrence_link`)** | ✅ [Exact bounded conditioning](derivations/D03-gaussian-mixtures.md#d037-bounded-discrete-conditioning), [binary MI bounds](derivations/D05-hybrid-gfe-epistemics.md#d052b-held-binary-channel-and-selector), [path count and dispatch](guides/01-mental-model.md#explaining-a-decision), shared subspaces, mixture `DATA`, live Gaussian GFE | ✅ [Regime-dependent gains](derivations/D03-gaussian-mixtures.md#d038-two-input-switched-affine-factors), [rolling hybrid GFE](guides/03-continuous-and-hybrid.md#sensing-with-a-rolling-window), [shared context and conditional scores](derivations/D05-hybrid-gfe-epistemics.md#d051c-one-context-across-a-planning-horizon), [slow options with fast controls](guides/03-continuous-and-hybrid.md#holding-a-choice-while-replanning-control), scheduled joint credit and signed IMM or mean-field receipts. [Multiple histories per mode](derivations/D23-mode-banks.md) are research only | ✅ [Joint Dirichlet + centered MNIW](derivations/D03-gaussian-mixtures.md#d039-joint-transition-and-regression-credit) with applied inputs, component NIW, PG, full-row rSLDS masks | 〰️ leaf or [live linear preference](derivations/D05-hybrid-gfe-epistemics.md#d051b-interior-predictions-with-a-live-gaussian-preference) via Template | ✅ BP / 〰️ GFE (compiled chart batches) | ✅ explicit chain planning | Moment-matched mixtures without an evidence bound ([D3](derivations/D03-gaussian-mixtures.md)) + PG/JJ bound ([D8](derivations/D08-polya-gamma-recurrence.md), [D9](derivations/D09-structured-categorical-recurrence.md)) |
| **Nonlinear & neural Gaussian (`gaussian_nonlinear`)** | ✅ | ✅ Taylor and sigma points | 〰️ `MeanTrainer` full-batch and online Adam | 〰️ BFE surrogate | 〰️ serial | ✅ | Local frozen-Gaussian surrogate ([D13](derivations/D13-adaptive-nonlinear-gaussian.md), [D14](derivations/D14-implicit-fixed-point-derivatives.md)) |
| **Gaussian box membership** | ✅ [Binary EP](derivations/D15a-gaussian-interval-ep.md#5-binary-membership-of-a-vector-box) | ⛔ | ⛔ | 〰️ EP score | ✅ per-member controller | 〰️ bundle | Exact scalar truncation, paired quadrature, sequential projection for larger boxes |
| **Bounded Gaussian actions** | ✅ [H15 interval EP](../notes/benchmarks/interval-ep.md) / 〰️ 2D / CPU chain | ✅ checked mean or selector, switching sensor | 〰️ sensors and affine motor | ✅ BFE | 〰️ serial controller | ✅ Run, Trace, Profile and solver dispatch | Truncated-Gaussian moments ([D15](derivations/D15-bounded-actuator-planning.md)), [interval EP](derivations/D15a-gaussian-interval-ep.md) |
| **Exact interval activations (`interval_*`)** | ✅ | ⛔ | ⛔ | ✅ piecewise | ✅ | 🚧 (`cmw34-mxyy`) | Exact sum-product on interval forests ([D13a](derivations/D13a-exact-interval-activations.md)) |
| **Compact plates & `.cffgz` bundles** | ✅ | ✅ [scoped AgentSpec and ClockSpec](architecture/rules-and-learning.md#3-compact-plates-and-scoped-grounding-platespec-plategrid) | ✅ private remap / compact tied | 〰️ expand first | ✅ per member | 🚧 nested (`cff-1710`) | Preserves graph structure + schema-2 priors & posteriors. [Size active and padded State](guides/06-colony-and-extensions.md) including variadic discrete and affine factors. |
| **Structure operators & held-out search** | ✅ | ⛔ | ✅ conjugate migration and bank promotion | ⛔ | ✅ grouped | ✅ preview/apply | Incident edits across tied axes and compact plates, independent Bethe ranking, causal log loss and fixed-count Dirichlet prior replacement |

---

## 2. Built-In Factor Vocabulary (29 Factors)

| Family | Factor Type | Glyph | Roles & Parameters | Notes |
|---|---|:---:|---|---|
| **Discrete** | `categorical` | `Cat` | `out`; `statistic` | Unary discrete prior or preference potential |
| **Discrete** | `matrix_cat` | `T` | `in, out`; `matrix` (edge or blob) | Conditional CPT with Dirichlet VMP, analytic sensor novelty with [learned terminal preferences](derivations/D06c-learned-goal-mu1.md) and factorized preference feedback |
| **Discrete** | `transition_mixture` | `TM` | `in, ctrl, out`; `matrices` | Action-selected state transition; supports `epistemic_b` ([D1](derivations/D01-dynamics-curiosity.md)) |
| **Discrete** | `noisy_max` | `Max` | `out, x0..xn`; `leak, causes` | Independent ordinal causes / Noisy-OR; exact on trees ([D19](derivations/D19-multiparent-categorical.md)) |
| **Discrete** | `additive_logit` | `Σℓ` | `out, x0..xn`; `bias, weights` | Multi-parent softmax with coupled conditional tilts ([D19](derivations/D19-multiparent-categorical.md)) |
| **Discrete** | `dirichlet` | `Dir` | `out`; `counts` | One prior for a tree of compatible mean-field likelihoods, or a direct prior for learned goals ([D6a](derivations/D06a-vmp-dirichlet-edges.md), [D6c](derivations/D06c-learned-goal-mu1.md)) |
| **Any** | `equality` | `=` | `x0, x1, x2` | Copies a discrete, Gaussian, or interval variable across branches |
| **Constraint** | `alldifferent` | `!=` | `x0..` with $n\le K$ | Exact sum and max minors through live cut width 12. Zero-weight entries retain their outgoing cofactors (🚧 approximate permanent `cff-cupz`) |
| **Constraint** | `exactly_k` | `Σk` | `x0..xn`; `k` | Exact cardinality indicator ($k$ active inputs) |
| **Constraint** | `at_most_k` | `≤k` | `x0..xn`; `k` | Exact upper-bound count indicator ($\le k$ active inputs) |
| **Constraint** | `table` | `tab` | `x0..xn`; `tuples` | Allowed-tuple indicator (also masks `gaussian_mixture*` selectors) |
| **Gaussian** | `gaussian` | `𝒩` | `out`; `mean, cov` | Multivariate Gaussian prior/target in information form |
| **Gaussian** | `gaussian_linear` | `𝒩A` | `in, out`; `matrix, offset, cov` | Single-parent affine conditional $y = Ax + b + \epsilon$ |
| **Gaussian** | `gaussian_affine` | `𝒩Σ` | `out, x0..xn`; `matrix, offset, cov` | Multi-parent affine conditional $y = b + \sum_j A_j x_j + \epsilon$ ([D20](derivations/D20-multiparent-gaussian-affine.md)) |
| **Gaussian** | `gaussian_interval` | `𝟙I` | `in`; `bounds` | Scalar coordinate restriction, unit height ([D15a](derivations/D15a-gaussian-interval-ep.md)) |
| **Gaussian** | `gaussian_box` | `𝒰` | `in`; `bounds` | Normalized box preference, including the width term |
| **Gaussian** | `gaussian_range` | `𝟙R` | `in, out` (`DATA`) | Range observation on one coordinate, neutral when missing |
| **Gaussian** | `gaussian_nonlinear` | `𝒩g` | `in, out`; `cov` + `FunctionSpec` | Taylor or sigma-point positive-noise conditional ([D13](derivations/D13-adaptive-nonlinear-gaussian.md)) |
| **Exp. Family** | `gamma` | `Γ` | `out`; `shape, rate` | Scalar positive-rate prior ([D2](derivations/D02-exponential-family-contract.md)) |
| **Exp. Family** | `beta` | `β` | `out`; `alpha, beta` | Scalar $[0, 1]$ probability prior ([D2](derivations/D02-exponential-family-contract.md)) |
| **Exp. Family** | `poisson_obs` | `Poi` | `rate, obs` (`DATA` leaf) | Conjugate Gamma–Poisson observation factor |
| **Exp. Family** | `bernoulli_obs` | `Ber` | `prob, obs` (`DATA` leaf) | Conjugate Beta–Bernoulli observation factor |
| **Hybrid** | `gaussian_mixture` | `𝒩M` | `selector, out`; `means, covs` | Discrete-selected Gaussian emission/prior ([D3](derivations/D03-gaussian-mixtures.md), [D5](derivations/D05-hybrid-gfe-epistemics.md)) |
| **Hybrid** | `gaussian_mixture_linear` | `𝒩MA` | `in, selector, out`; `matrices, offsets, covs` | Switching linear dynamics $x_t \sim \mathcal{N}(A_s x_{t-1} + b_s, Q_s)$ ([D3](derivations/D03-gaussian-mixtures.md)) |
| **Hybrid** | `gaussian_switched_affine` | `𝒩SA` | `out`, `x0`, `x1`, `selector` and `matrix`, `offset`, `cov` | Per-mode matrices $[A_s,B_s]$ over ordered inputs. One Gaussian role may carry `DATA` ([D3](derivations/D03-gaussian-mixtures.md#d038-two-input-switched-affine-factors)). |
| **Hybrid** | `gaussian_affine_mixture` | `𝒩MΣ` | `out, x0.., s0..`; transforms & component moments | Multi-parent affine Gaussian with discrete selector offsets. MNIW owns the central `matrix`, `offset` and `cov` ([D20](derivations/D20-multiparent-gaussian-affine.md)) |
| **Hybrid** | `gaussian_box_event` | `𝟙B` | `in, selector`, `bounds` | Binary outside/inside event with explicit Gaussian moment matching |
| **Hybrid** | `recurrence_link` | `Rσ` | `in, drive, out`; `weights, offsets` (+ `RecurrenceTree`) | Stick-breaking logistic regime transition driven by Gaussian state ([D8](derivations/D08-polya-gamma-recurrence.md), [D9](derivations/D09-structured-categorical-recurrence.md)) |
| **Hybrid** | `gaussian_prec` | `𝒩τ` | `out, prec`; `mean` | Univariate Gaussian with Gamma precision VMP edge ([D4](derivations/D04-gaussian-conjugate-learning.md)) |
| **Interval** | `interval_potential` | `φ` | `out`; `lower, upper, log_height, count, tails` | Piecewise-constant disjoint cell potential ([D13a](derivations/D13a-exact-interval-activations.md)) |
| **Interval** | `interval_activation` | `f` | `in, out`; `knot, offset, left, right` | Exact zero-noise invertible two-slope coordinatewise map ([D13a](derivations/D13a-exact-interval-activations.md)) |

---

## 3. Variational Constraints (`ConstraintKind`)

| Kind | Target | Diagram Bead | Effect |
|---|---|---|---|
| `delta` | Discrete variable | On-wire `δ` | Projects edge marginal to argmax point mass during hardening sweeps (MAP actions) |
| `mean_field` | Factor node | Per-edge circles | Factorizes $q_a$ into product of edge beliefs (selects VMP / Dirichlet-VMP) |
| `p_substitution` | Factor + `substituted_role` | Square bead | Substitutes $p(x \mid \text{rest})$ for $q(x)$ only in the local expectation weight. The entropy numerator retains the predictive $\log q(x)$, giving the epistemic GFE term ([D1](derivations/D01-dynamics-curiosity.md), [D5](derivations/D05-hybrid-gfe-epistemics.md)) |
| `moment_matching` | Factor + `(role, projection)` | `𝔼` + dashed wire | Projects continuous endpoint onto `gaussian_first_second` moments ([D13](derivations/D13-adaptive-nonlinear-gaussian.md)) |

---

## 4. Readouts & Runnable Examples (`examples/`)

| Domain | `Engine` Readouts | Runnable Scripts |
|---|---|---|
| **Discrete & LAIF** | `marginals`, `node_beliefs`, `eig`, `fe_breakdown`, `dirichlet_marginals`, `goal_marginals`, `goal_prior_updates` | [discrete_agent.py](../examples/discrete_agent.py), [discrete_rollout.py](../examples/discrete_rollout.py) |
| **CSP & MAP** | `marginals`, `bfe` (sum); `decode`, `objective`, `score_assignment`, `RunResult.map_certificate` (max) | [hard_constraint.py](../examples/hard_constraint.py) |
| **Linear & Controlled Gaussian** | `gaussian_marginals`, `gaussian_marginal`, `gaussian_node_stats`, `interval_command`, `eig` | [linear_gaussian.py](../examples/linear_gaussian.py), [continuous_control.py](../examples/continuous_control.py), [bounded_coolant.py](../examples/bounded_coolant.py), [kernels/gaussian_interval.py](../examples/gaussian_interval.py), [rolling_interval.py](../examples/rolling_interval.py) |
| **Exponential Family** | `ef_marginals` (check `.proper`), `bfe` | [exponential_family.py](../examples/exponential_family.py) |
| **Hybrid & rSLDS** | `marginals`, `gaussian_marginals`, `separator_cost`, `condition_discrete`, `plan`, `plan_hybrid`, `gaussian_mixture_predictives`, `recurrence_pair_beliefs`, `recurrence_weight_stats`, `hybrid_gfe_diagnostics` | [hybrid_rslds.py](../examples/hybrid_rslds.py), [hybrid_control.py](../examples/hybrid_control.py), [adaptive_robot.py](../examples/adaptive_robot.py) |
| **Nonlinear & Neural** | `gaussian_marginals`, `objective_contract`, `objective_metadata` | [nonlinear_gaussian.py](../examples/nonlinear_gaussian.py), [cstr_planning.py](../examples/cstr_planning.py), [physical_mean_training.py](../examples/physical_mean_training.py) |
| **Learning & Parameter Banks** | `Learnables`, `NIW`/`MNIW.sample`, `FiniteHypotheses`, `StaticParameterParticles` | [learning_bundle.py](../examples/learning_bundle.py), [joint_gaussian_draws.py](../examples/joint_gaussian_draws.py), [kernels/finite_hypotheses.py](../examples/finite_hypotheses.py), [kernels/static_parameter_particles.py](../examples/static_parameter_particles.py) |

---

## 5. Package Facade Exports

Use `cffg.compiler.CapacitySpec` for reservations, `cffg.vm.implicit` for
fixed-point gradients, `cffg.vm.amortization` for recognition training and
`cffg.vm.planning.PlanResult` for plan diagnostics. [Named observation goals](../examples/observation_goal.py)
show how an edge name binds a logical variable to an existing likelihood.

The wheel provides the inference and modeling primitives. In a source checkout,
[AXIOM](../tools/axiom/axiom_models/axiom_agent.py) and [benchmark harnesses](../tools/benchmarks/scheduling.py)
live under `tools/`. The [corridor simulator](../examples/environments/corridor.py) accompanies
the discrete example. [Model fragments](../tests/oracles/structure_fragments.py) and
[independent calculations](../tests/oracles/recurrence_smoothing.py) are test fixtures.

<details>
<summary><code>cffg</code> — everyday modeling and inference (18)</summary>

<!-- facade-cffg:start -->
`Colony`, `Engine`, `FailureDiagnostic`, `FunctionSpec`, `Learnables`, `LoadedBundle`, `MeanTrainer`, `NeuralTrainer`, `RollingAgent`, `RunStatus`, `Template`, `TrainingConfig`, `build_gridworld`, `compile_template`, `load_bundle`, `neural_mean`, `save_bundle`, `set_params`
<!-- facade-cffg:end -->

</details>

<details>
<summary><code>cffg.core</code> — graph IR, plates, edits, and lint (56)</summary>

<!-- facade-core:start -->
`FACTOR_TYPES`, `ClockSpec`, `Component`, `Phases`, `Rate`, `ActionInterval`, `TerminationGate`, `Delivery`, `Event`, `EventId`, `EventSource`, `Execution`, `TickCursor`, `AgentSpec`, `BeliefBinding`, `BlobRef`, `BoundaryFactorization`, `Broadcast`, `Chain`, `ConstraintKind`, `ConstraintSpec`, `Expose`, `FactorAxisMap`, `FactorSpec`, `FactorType`, `FanOut`, `ObserveInterior`, `FunctionSpec`, `GaussianFilterSpec`, `GaussianPlanSpec`, `GoalSpec`, `HybridFilterSpec`, `HybridPlanSpec`, `LearnableSpec`, `LintFinding`, `ModelError`, `MomentMatchingEndpoint`, `MomentProjection`, `PlanOptions`, `PlateSpec`, `RegimeSpec`, `ScopedAddress`, `PortRole`, `PortSpec`, `Template`, `VariableSpec`, `expand_plates`, `fan_out`, `lint`, `observe_interior`, `plate_observations`, `migrate_moment_matching`, `moment_matching`, `moment_matching_endpoint`, `register_factor_type`, `validate`
<!-- facade-core:end -->

</details>

<details>
<summary><code>cffg.goals</code> — goal authoring and lowering (9)</summary>

<!-- facade-goals:start -->
`CategoricalRule`, `NumericRule`, `all_of`, `any_of`, `episode`, `lower`, `next_steps`, `var`, `vector`
<!-- facade-goals:end -->

</details>

<details>
<summary><code>cffg.kernels</code> — extension and parameter contracts (24)</summary>

<!-- facade-kernels:start -->
`BUILTIN_KERNELS`, `DiscreteBinding`, `DiscreteMode`, `EFBinding`, `FactorKernel`, `GaussianBinding`, `GaussianConditioning`, `HostileInputs`, `KERNELS`, `MNIW`, `MeanImplementation`, `NIW`, `ParameterSpec`, `PersistentArray`, `PersistentParameter`, `PersistentStateDescriptor`, `PersistentTarget`, `SquareRootMNIW`, `initialize_neural_parameters`, `kernel_for`, `register_kernel`, `register_mean_function`, `resolve_persistent_state`, `unregister_kernel`
<!-- facade-kernels:end -->

</details>

<details>
<summary><code>cffg.models</code> — model builders and rSLDS fitting (21)</summary>

<!-- facade-models:start -->
`CouplingSpec`, `ObservationSpec`, `PCAARHMMInitializer`, `RSLDSFitPriors`, `RSLDSFitPhase`, `RSLDSFitResult`, `RSLDSInitialization`, `RSLDSInferenceAttempt`, `RSLDSInitializer`, `RSLDSLearning`, `StateBlockSpec`, `build_factored_corridor`, `build_factored_rollout`, `build_gridworld`, `build_rollout`, `build_tmaze`, `fit_rslds`, `lgssm`, `rslds`, `vague_rslds_fit_priors`, `vague_rslds_learning`
<!-- facade-models:end -->

</details>

<details>
<summary><code>cffg.viz</code> — diagram scene and SVG/PNG renderer (26)</summary>

<!-- facade-viz:start -->
`BeadGroup`, `BeadShape`, `CompositeView`, `Diagram`, `FULL_COMPRESSION`, `LayoutStyle`, `MessageArrow`, `MessageEvent`, `NodeEnd`, `NodeView`, `Presentation`, `Scene`, `ScheduleOverlay`, `SvgStyle`, `TerminalEnd`, `TerminalKind`, `WireView`, `build_scene`, `derive`, `derive_schedule_overlay`, `layout`, `present`, `render_svg`, `save_png`, `save_svg`, `to_svg`
<!-- facade-viz:end -->

</details>
