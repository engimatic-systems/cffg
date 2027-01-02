# Capabilities & Public Surface

Legend: `✅ Full` · `🌀 Approximate / Partial` · `🚧 Planned` (tracked in [ROADMAP.md](ROADMAP.md)) · `⛔ N/A` (excluded by math or model scope).
To check whether two modeling families compose cleanly in one graph, see the [Composability Matrix](LIMITATIONS.md#1-composability-matrix).

## 1. Support Across Runtime Surfaces

A feature is end-to-end complete when it composes across `Engine`, `RollingAgent`, `Learnables`, `Goals`, `Colony`, and `Studio`:

| Capability / Domain | `Engine` | `RollingAgent` | `Learnables` | `Goals` (BFE / GFE) | `Colony` | `Studio` | Free-Energy Semantics |
|---|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **Discrete tabular & factored** | ✅ [Composed forests](../notes/benchmarks/schedules-and-colony.md#4-composed-binary-sensors), [factored conditioning](guides/01-mental-model.md#conditioning-a-hybrid-model), Dirichlet VMP | ✅ [Held decisions](../notes/benchmarks/schedules-and-colony.md#5-held-decisions-across-components), coupled boundaries, `mu3` replay | ✅ Dirichlet, live reset-prior rewind | ✅ Learned `matrix_cat` BFE/GFE, [live preferences](derivations/D05-hybrid-gfe-epistemics.md#d051a-categorical-prediction-with-a-live-preference-parent) | ✅ BP & Dirichlet VMP / 🌀 [GFE trust](derivations/D07-mixed-gfe-stationarity.md#d074-route-b-matrix-free-trust-region-solve-and-implicit-derivatives) | ✅ [Bound schedule](guides/01-mental-model.md#explaining-a-decision), DELTA & witnesses | Exact $-\log Z$ on sum-product trees or with budgeted `condition_discrete`. VMP, GFE, and loopy BP are approximate, with collapse detection and forest contradiction traces. |
| **Multi-parent discrete (`noisy_max`, `additive_logit`)** | ✅ | ✅ | 🚧 Fixed blobs | ✅ BFE / [joint obs GFE](derivations/D05-hybrid-gfe-epistemics.md#joint-categorical-inputs) | ✅ | ✅ | Exact `noisy_max` and adaptive local upper bound for `additive_logit` ([D19](derivations/D19-multiparent-categorical.md)). |
| **Discrete CSP & MAP (`semiring="max"`)** | ✅ [Live assignment frontiers](derivations/D21-tree-map.md#3-assignment-messages-across-a-row-cut) | ⛔ | ⛔ | ✅ BFE / MAP | ✅ Sum-product | ✅ Sum-product | Exact sum-product tree $-\log Z$; `max` reports `objective` (no BFE) with certified forest assignments and persistent CSP evidence. |
| **Contingent policy trees** | ✅ `ContingentPlanner` (🚧 `cpi-wew1`) | 🌀 Lookup / replan | ⛔ | ✅ Expected loss | ⛔ | 🚧 (`cff-1710`) | Exact causal policy-tree preference loss ([D17](derivations/D17-contingent-policy-trees.md)). |
| **[Logical time](architecture/time.md)** | ✅ `run_tick`, nested gates, option and start inputs, `CarrySpec`, `carry_budget` | ✅ [`from_engine`](architecture/time.md#rolling-a-composed-graph) N-level categorical commands, [paired windows](architecture/runtime-and-agents.md#receding-horizon-rollingagent-cffgagentsagent), [guarded restart](architecture/time.md#delayed-decisions) | ✅ Staged owners, destination evidence | ✅ Relative windows | ⛔ Caller-owned cursor | ⛔ | Nested gates settle bottom-up and renew top-down from one [graph solve](../notes/benchmarks/schedules-and-colony.md#8-nested-controls). Solver retries never consume time ([exit traces](../notes/benchmarks/schedules-and-colony.md#6-shared-time-exit)). `Template.carries` rolls categorical and Gaussian posteriors across ticks, including projected hybrid marginals. |
| **Two-clock discrete** | ✅ Native level kernels | ✅ Scheduled joint boundary, rollover | ✅ D16 bounded credit | ✅ [Conditional GFE](derivations/D16-two-timescale-filtering.md#7-one-step-conditional-planning) | ⛔ | ⛔ | `Hierarchy` is the frozen [D16 reference](architecture/runtime-and-agents.md#controlled-planning-on-a-scheduled-pair) ([delayed credit](derivations/D16-two-timescale-filtering.md#4-bounded-conditional-statistics)). |
| **Linear-Gaussian (`gaussian`, `gaussian_linear`, `gaussian_affine`)** | ✅ [Tree `eig`](derivations/D20-multiparent-gaussian-affine.md#4-information-from-a-missing-sensor) | ✅ Motor DATA, aligned shared params | ✅ NIW / MNIW (affine) | ✅ BFE (⛔ GFE: [D5](derivations/D05-hybrid-gfe-epistemics.md)) | ✅ | ✅ | Exact Kalman/RTS moments & $-\log p(y)$ on trees. |
| **Affine selector effects (`gaussian_affine_mixture`)** | ✅ | ⛔ | ✅ Central / sqrt MNIW | 🌀 Projected BFE | ✅ BP | 🌀 Bundle round trip | Central regression uses [D20](derivations/D20-multiparent-gaussian-affine.md) projected moments. |
| **Scalar exponential family (`gamma`, `beta`, Poisson/Bernoulli obs)** | ✅ | ⛔ | ✅ Gamma, Beta, precision | ⛔ | ✅ | ✅ | Exact conjugate natural-parameter tree BFE ([D2](derivations/D02-exponential-family-contract.md)). |
| **Hybrid mixtures & rSLDS (`gaussian_mixture*`, `gaussian_switched_affine`, `recurrence_link`)** | ✅ [Factored conditioning](derivations/D03-gaussian-mixtures.md#d037-bounded-discrete-conditioning), [hybrid separators](architecture/arenas-and-hybrid.md#hybrid-separator-kernel), [shared commands](architecture/arenas-and-hybrid.md#planning-a-shared-command), [MI bounds](derivations/D05-hybrid-gfe-epistemics.md#d052b-held-binary-channel-and-selector), [dispatch](guides/01-mental-model.md#explaining-a-decision) | ✅ Plated bundles, [`from_engine`](architecture/time.md#rolling-a-composed-graph) joint carries, [switched gains](derivations/D03-gaussian-mixtures.md#d038-switched-affine-factors), [rolling GFE](guides/03-continuous-and-hybrid.md#sensing-with-a-rolling-window), [holds](guides/03-continuous-and-hybrid.md#holding-a-choice-while-replanning-control) | ✅ Causal [Dir+MNIW](derivations/D03-gaussian-mixtures.md#d039-joint-transition-and-regression-credit) & PG, weighted pooling, rSLDS | 🌀 [Linear preference](derivations/D05-hybrid-gfe-epistemics.md#d051b-interior-predictions-with-a-live-gaussian-preference), recurrent BFE goals (⛔ recurrent GFE) | ✅ BP & conditional `vmap` / 🌀 GFE charts | ✅ Explicit chains | [D3.7](derivations/D03-gaussian-mixtures.md#d037-bounded-discrete-conditioning) is exact on conditional forests. BP projects moments and [D9](derivations/D09-structured-categorical-recurrence.md) uses local PG/JJ bounds. Opt into `hybrid_separator` for joint [D12](derivations/D12-hybrid-separators.md) updates (`approximate=True`, no global evidence bound). |
| **Nonlinear & neural Gaussian (`gaussian_nonlinear`)** | ✅ | ✅ Taylor & sigma points | 🌀 `MeanTrainer` batch/online Adam | 🌀 BFE surrogate | 🌀 Serial | ✅ | Local frozen-Gaussian surrogate ([D13](derivations/D13-adaptive-nonlinear-gaussian.md), [D14](derivations/D14-implicit-fixed-point-derivatives.md)). |
| **Gaussian box membership** | ✅ [Binary EP](derivations/D15a-gaussian-interval-ep.md#5-binary-membership-of-a-vector-box) | ⛔ | ⛔ | 🌀 EP score | ✅ Per-member | 🌀 Bundle | Exact scalar truncation, paired quadrature, sequential projection for larger boxes. |
| **Bounded Gaussian actions** | ✅ [H15 interval EP](../notes/benchmarks/interval-ep.md) / 🌀 2D | ✅ Checked mean, switching sensor | 🌀 Sensors & affine motor | ✅ BFE | 🌀 Serial | ✅ Run, Trace, Profile | Truncated-Gaussian moments ([D15](derivations/D15-bounded-actuator-planning.md)), [interval EP](derivations/D15a-gaussian-interval-ep.md). |
| **Exact interval activations (`interval_*`)** | ✅ | ⛔ | ⛔ | ✅ Piecewise | ✅ | 🚧 (`cmw34-mxyy`) | Exact sum-product on interval forests ([D13a](derivations/D13a-exact-interval-activations.md)). |
| **Compact plates & `.cffgz` bundles** | ✅ | ✅ [Scoped Agent, Clock](architecture/rules-and-learning.md#3-compact-plates-and-scoped-grounding-platespec-plategrid), hybrid bundles & `CarrySpec` | ✅ Private remap / tied | 🌀 Expand first | ✅ Per member | 🚧 Nested (`cff-1710`) | Preserves graph structure + schema-2 priors/posteriors and sizes [active and padded `State`](guides/06-colony-and-extensions.md). |
| **Structure operators & held-out search** | ✅ | ⛔ | ✅ Conjugate migration & BMR | ⛔ | ✅ Grouped | ✅ Preview / apply | Incident edits across tied axes/plates, independent Bethe ranking, pre-update log loss, fixed-count BMR. |

---

## 2. Built-In Factor Vocabulary (31 Factors)

| Family | Factor Type | Glyph | Roles & Parameters | Notes |
|---|---|:---:|---|---|
| **Discrete** | `categorical` | `Cat` | `out`; `statistic` | Unary discrete prior or preference potential |
| **Discrete** | `matrix_cat` | `T` | `out, in`; `matrix` (edge or blob) | Conditional CPT with Dirichlet VMP, analytic sensor novelty with [learned terminal preferences](derivations/D06c-learned-goal-mu1.md) and factorized preference feedback |
| **Discrete** | `transition_mixture` | `TM` | `out, in, selector`; `matrices` | Action-selected state transition; supports `epistemic_b` ([D1](derivations/D01-dynamics-curiosity.md)) |
| **Discrete** | `noisy_max` | `Max` | `out, x0..xn`; `leak, causes` | Independent ordinal causes / Noisy-OR; exact on trees ([D19](derivations/D19-multiparent-categorical.md)) |
| **Discrete** | `additive_logit` | `Σℓ` | `out, x0..xn`; `bias, weights` | Multi-parent softmax with coupled conditional tilts ([D19](derivations/D19-multiparent-categorical.md)) |
| **Discrete** | `dirichlet` | `Dir` | `out`; `counts` | One prior for a tree of compatible mean-field likelihoods, or a direct prior for learned goals ([D6a](derivations/D06a-vmp-dirichlet-edges.md), [D6c](derivations/D06c-learned-goal-mu1.md)) |
| **Any** | `equality` | `=` | `a, b, c` | Copies a discrete, Gaussian, or interval variable across branches |
| **Constraint** | `alldifferent` | `!=` | `x0..` with $n\le K$ | Exact sum and max minors through live cut width 12. Zero-weight entries retain their outgoing cofactors (🚧 approximate permanent `cff-cupz`) |
| **Constraint** | `exactly_k` | `Σk` | `x0..xn`; `k` | Exact cardinality indicator ($k$ active inputs) |
| **Constraint** | `at_most_k` | `≤k` | `x0..xn`; `k` | Exact upper-bound count indicator ($\le k$ active inputs) |
| **Constraint** | `table` | `tab` | `x0..xn`; `table` | Allowed-tuple indicator (also masks `gaussian_mixture*` selectors) |
| **Gaussian** | `gaussian` | `𝒩` | `out`; `mean, cov` | Multivariate Gaussian prior/target in information form |
| **Gaussian** | `gaussian_linear` | `𝒩A` | `out, in`; `matrix, offset, cov` | Single-parent affine conditional $y = Ax + b + \epsilon$ |
| **Gaussian** | `gaussian_affine` | `𝒩Σ` | `out, x0..xn`; `matrix, offset, cov` | Multi-parent affine conditional $y = b + \sum_j A_j x_j + \epsilon$ ([D20](derivations/D20-multiparent-gaussian-affine.md)) |
| **Gaussian** | `gaussian_interval` | `𝟙I` | `in`; `bounds` | Scalar coordinate restriction, unit height ([D15a](derivations/D15a-gaussian-interval-ep.md)) |
| **Gaussian** | `gaussian_box` | `𝒰` | `in`; `bounds` | Normalized box preference, including the width term |
| **Gaussian** | `gaussian_range` | `𝟙R` | `out, in` (`DATA`) | Range observation on one coordinate, neutral when missing |
| **Gaussian** | `gaussian_nonlinear` | `𝒩g` | `out, in`; `parameters, cov` + `FunctionSpec` | Taylor or sigma-point positive-noise conditional ([D13](derivations/D13-adaptive-nonlinear-gaussian.md)) |
| **Exp. Family** | `gamma` | `Γ` | `out`; `shape, rate` | Scalar positive-rate prior ([D2](derivations/D02-exponential-family-contract.md)) |
| **Exp. Family** | `beta` | `β` | `out`; `a, b` | Scalar $[0, 1]$ probability prior ([D2](derivations/D02-exponential-family-contract.md)) |
| **Exp. Family** | `poisson_obs` | `Poi` | `out, rate` (`DATA` leaf) | Conjugate Gamma–Poisson observation factor |
| **Exp. Family** | `bernoulli_obs` | `Ber` | `out, prob` (`DATA` leaf) | Conjugate Beta–Bernoulli observation factor |
| **Hybrid** | `gaussian_mixture` | `𝒩M` | `out, selector`; `mean, cov` | Discrete-selected Gaussian emission/prior ([D3](derivations/D03-gaussian-mixtures.md), [D5](derivations/D05-hybrid-gfe-epistemics.md)) |
| **Hybrid** | `gaussian_mixture_linear` | `𝒩MA` | `out, in, selector`; `matrix, offset, cov` | Switching linear dynamics $x_t \sim \mathcal{N}(A_s x_{t-1} + b_s, Q_s)$ ([D3](derivations/D03-gaussian-mixtures.md)) |
| **Hybrid** | `gaussian_switched_affine` | `𝒩SA` | `out, x0..x{m-1}, selector` with `matrix, offset, cov` | Per-mode blocks $[A_{s,0},\dots,A_{s,m-1}]$ over unequal-width parents ($m \ge 1$, any subset `DATA`), per-edge moment projection and cross-parent MNIW ([D3](derivations/D03-gaussian-mixtures.md#d038-switched-affine-factors), [D20](derivations/D20-multiparent-gaussian-affine.md)). |
| **Hybrid** | `gaussian_affine_mixture` | `𝒩MΣ` | `out, x0.., s0..`; `matrix, offset, cov`, `component_mean{i}`, `component_cov{i}` per `s{i}` | Multi-parent affine Gaussian with discrete selector offsets. MNIW owns central `matrix`, `offset`, and `cov` ([D20](derivations/D20-multiparent-gaussian-affine.md)) |
| **Hybrid** | `gaussian_box_event` | `𝟙B` | `in, selector`; `bounds` | Binary outside/inside event with explicit Gaussian moment matching |
| **Hybrid** | `recurrence_link` | `Rσ` | `out, in, drive`; `weights, offsets` (+ `RecurrenceTree`) | Stick-breaking logistic regime transition driven by Gaussian state ([D8](derivations/D08-polya-gamma-recurrence.md), [D9](derivations/D09-structured-categorical-recurrence.md), [D12](derivations/D12-hybrid-separators.md)) |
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
| `hybrid_separator` | Ordered-stick `recurrence_link` | Default node bead | Compiles coupled destination-selected switching dynamics into a joint `(z, x)` EC region ([D12](derivations/D12-hybrid-separators.md)) while leaving unmarked links on [D9](derivations/D09-structured-categorical-recurrence.md) |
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
<summary><code>cffg.core</code> — graph IR, plates, edits, and lint (58)</summary>

<!-- facade-core:start -->
`FACTOR_TYPES`, `ClockSpec`, `Component`, `EndingOf`, `Phases`, `Rate`, `ActionInterval`, `TerminationGate`, `Delivery`, `Event`, `EventId`, `EventSource`, `Execution`, `TickCursor`, `AgentSpec`, `BeliefBinding`, `CarrySpec`, `BlobRef`, `BoundaryFactorization`, `Broadcast`, `Chain`, `ConstraintKind`, `ConstraintSpec`, `Expose`, `FactorAxisMap`, `FactorSpec`, `FactorType`, `FanOut`, `ObserveInterior`, `FunctionSpec`, `GaussianFilterSpec`, `GaussianPlanSpec`, `GoalSpec`, `HybridFilterSpec`, `HybridPlanSpec`, `LearnableSpec`, `LintFinding`, `ModelError`, `MomentMatchingEndpoint`, `MomentProjection`, `PlanOptions`, `PlateSpec`, `RegimeSpec`, `ScopedAddress`, `PortRole`, `PortSpec`, `Template`, `VariableSpec`, `expand_plates`, `fan_out`, `lint`, `observe_interior`, `plate_observations`, `migrate_moment_matching`, `moment_matching`, `moment_matching_endpoint`, `register_factor_type`, `validate`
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
