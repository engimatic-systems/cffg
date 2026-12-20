# Known Limitations

**Hard** boundaries (`H1–H9`) belong to the mathematics of Bethe free energy and message-passing active inference; no code change removes them. **Soft** boundaries are current approximations or unfinished integrations tracked in [ROADMAP.md](ROADMAP.md). Empirical timing and validation studies live in [notes/benchmarks/README.md](../notes/benchmarks/README.md).

---

## 1. Hard Mathematical Boundaries (`H1–H9`)

| ID | Boundary | Why | Impact | What to Do Instead |
|---|---|---|---|---|
| **H1** | **Loopy Bethe is approximate** | Belief propagation equals exact marginals and $-\log Z$ only on trees. | Loopy graphs can oscillate, miss modes, or settle on approximate marginals; `Engine.eig` accepts trees only. | Use damping (`damp=0.5`), check `fe_breakdown`, or isolate tree subgraphs. |
| **H2** | **Beads bound the posterior family** | `MEAN_FIELD` and single-Gaussian projections drop cross-edge correlations and multimodality. | Explaining-away across factorized edges or symmetric modes collapses into one unimodal belief. | Bundle coupled discrete states into one `JOINT` variable or use structured pairs (`recurrence_link`). |
| **H3** | **Fixed graph per solve** | A compiled `Arena` runs one static graph topology and state size. | Structural edits (adding states, pruning wires) happen *between* solves, not mid-sweep. | Pre-allocate capacity with `Engine.from_template(..., reserve=True)` and edit between trials. |
| **H4** | **Tabular state explosion** | Discrete joint states scale as $\prod K_i$; tabular CPTs cannot ingest raw pixels, audio, or text. | Dense transition and joint-sensor tables blow up on wide feature sets. | Use `build_factored_rollout`, multi-parent `noisy_max`/`additive_logit`, or continuous/neural hybrid features. |
| **H5** | **Finite horizon & open-loop actions** | Standard LAIF factorizes control beliefs per step ($\prod_t q(u_t)$) over horizon $T$. | Rewards past step $T$ have zero pull; action marginals are tendencies, not *"if cue says left, go left"* trees. | Replan each tick with `RollingAgent`, or solve explicit policy trees via `ContingentPlanner` ([D17](derivations/D17-contingent-policy-trees.md)). |
| **H6** | **GFE is non-convex** | Coupled GFE stationarity is a non-convex root problem (Part II §4.5, Fig. 9). | Trust-region globalization finds a local stationary point ([D7](derivations/D07-mixed-gfe-stationarity.md)), not a guaranteed global optimum. | Check initialization sensitivity on multimodal exploration tasks. |
| **H7** | **Conjugate priors assume stationarity** | Standard Dirichlet/NIW/MNIW posteriors accumulate counts forever. | Sudden world changes fight accumulated counts; `change_hazard` ([D1a](derivations/D01-dynamics-curiosity.md)) projects the reset mixture into one Dirichlet per column. Rewind preserves that approximation and its original reset prior. | Enable `change_hazard` on drifting transitions or monitor surprise with `ProposalTrigger`. |
| **H8** | **Factors need tractable expectations** | Every factor must compute local energy and entropy in closed form, quadrature, or low-variance IS. | Arbitrary black-box simulators cannot plug in directly without an explicit surrogate. | Wrap differentiable physics or MLPs in `gaussian_nonlinear`. |
| **H9** | **Latent labels permute freely** | Unanchored latent categories or linear subspaces are identifiable only up to permutation / affine rotation. | Learned `A` columns or `fit_rslds` regimes have arbitrary human ordering. | Anchor semantics with structured priors, fixed emission slices, or post-fit alignment. |

---

## 2. Soft Boundaries & Active Gaps

### Solvers & Numerics

| Area | Current Behavior | Remedy / Active Ticket |
|---|---|---|
| **Float32 precision** | JAX defaults to `float32`; extreme variance ratios or large coordinate offsets lose precision. | Set `JAX_ENABLE_X64=1` before import for tight parity, or use `SquareRootMNIW` on collinear predictors. |
| **Continuous point clamps** | `ConstraintKind.DELTA` is discrete-only (Dirac spikes diverge differential entropy). | Condition continuous values via `PortRole.DATA` or `observe_interior` on affine latents. |
| **Tree MAP & decimation** | Independent maxima can violate a factor even on trees. A $+\infty$ assignment score rejects the tuple alone. Greedy decimation can fail despite a solution. | Enable backtracking and check the search status. Tree traceback is tracked in 🚧 `ctmr-wqr8`. |
| **Long horizons ($H > 20$)** | Messages move ~1 slice per flooding sweep, so fixed 120-sweep budgets stall on deep rollouts. | Scale `n_iters` with horizon depth and always check `result.require_converged()`. |

### Continuous, Hybrid, Nonlinear & Interval Factors

| Area | Current Behavior | Remedy / Active Ticket |
|---|---|---|
| **Gaussian-only curiosity** | **Theorem ([D5](derivations/D05-hybrid-gfe-epistemics.md)):** additive-control linear-Gaussian epistemics are constant across policies. | Channel continuous exploration through discrete regime/mode selectors on `gaussian_mixture*`. |
| **Gaussian mixtures** | `gaussian_mixture*` moment-matches continuous wires ([D3](derivations/D03-gaussian-mixtures.md)), with no general evidence bound. Direct `DATA` conditions the full output vector. | Use `None` or a fully masked row for a missing observation. Batch BFE ranking excludes collapsed mixtures. Compare their causal predictive scores. |
| **Partial-goal rank collapse** | `Engine.run` preserves a common informative subspace. Different live ranges or unresolved rank return `UNSUPPORTED`. A constant state likelihood still preserves selector evidence. | `Engine.plan_hybrid` reads live learned points and normalized Gaussian BFE goals. Rolling selectors check the same limits every tick. Above 64 live paths they use paired inference for shared dynamics or exact enumeration up to the path cap. Learning can exceed that cap and trigger an explicit refusal or marked hold. Opting into `allow_budget_fallback=True` permits unbounded BP with the same observations. |
| **Recurrent regimes (`recurrence_link`)** | Combines pair categorical smoothing ([D9](derivations/D09-structured-categorical-recurrence.md)) with Pólya–Gamma / Jaakkola–Jordan bounds ([D8](derivations/D08-polya-gamma-recurrence.md)), upper-bounding transition VFE. No `P_SUBSTITUTION` or `max` mode. | `fit_rslds` skips fully masked emissions and rejects partial vector masks. |
| **Nonlinear & neural means** | `gaussian_nonlinear` requires positive-definite noise and optimizes a local frozen-Gaussian surrogate ([D13](derivations/D13-adaptive-nonlinear-gaussian.md)). `MeanTrainer` runs full-batch or streaming Adam point updates. | Online continuation requires the same schema and implementation versions. A registered mean can precede the affine input on the state path. |
| **Bounded Gaussian actions** | `BoundedGaussianPlan` handles up to 2 correlated action coordinates; `BoundedChainRegion` requires a CPU Taylor chain ([D15](derivations/D15-bounded-actuator-planning.md)). | [D15a](derivations/D15a-gaussian-interval-ep.md) supports coupled Gaussian sites, nonlinear charts and hybrid selectors with host solver control. Multi-site EP has no evidence bound. CPU verified. Rolling windows accept finite range pairs or missing readings. Studio evaluates one revision at a time. Neither supplies contingent policies or a bounded `plan_hybrid` path. |
| **[Adaptive robot](../examples/adaptive_robot.py)** | One learned affine plant with a switching sensor, partial position evidence and bounded actions. The BFE combines local Gaussian mixture and EP approximations. The command is a checked tilted mean. | An explicit fallback can select the coupled host solver on the same graph. Incompatible alternatives fail before a proposal. Regime-specific plant matrices remain separate work (`cff-831g`). |
| **Exact interval factors** | `interval_potential` and `interval_activation` run on acyclic interval-only forests with positive two-slope maps; no Gaussian bridge or learning rule. | Use `gaussian_nonlinear` when noise, loops, or gradient fitting are needed; Studio support in 🚧 `cmw34-mxyy`. |
| **Multi-parent `additive_logit`** | Static Hölder bound ([D19](derivations/D19-multiparent-categorical.md)) factors across parents once the child is clamped, dropping inter-parent explaining away. | 🚧 `cpi-l6nv` couples parent beliefs; 🚧 `cff-dft8` adds multi-parent observation GFE. |

### Learning, Persistence, Agents, Colony & Studio

| Area | Current Behavior | Remedy / Active Ticket |
|---|---|---|
| **Between-trial EM rollover** | `Learnables` (`NIW`, `MNIW`, `PG`) passes expected point parameters to the next solve rather than full parameter-uncertainty inflation (except in-graph `dirichlet` & `gaussian_prec`). | Port-conditioned `gaussian_affine` uses one deterministic input. Scalar Gamma and Beta priors carry full hyperparameters, including Gamma precision. |
| **Transition curiosity (`epistemic_b`)** | Scores Dirichlet `B` novelty as if latent $z_{t+1}$ were directly observed ([D1](derivations/D01-dynamics-curiosity.md)) — optimistic under heavy sensor noise; $O((KU)^3)$ per node. | Functional `mu3(A)` ([D6b](derivations/D06b-functional-mu3.md)) uses fixed-particle IS and reports `BUDGET_EXHAUSTED` on low ESS. |
| **Interior GFE & goal lowering** | `P_SUBSTITUTION` on `matrix_cat` and `gaussian_mixture*` currently expects a fixed leaf goal; `goals.lower` refuses learnable sensors. | 🚧 `cff-toie` generalizes `P_SUBSTITUTION` onto interior wires (zero new goal types) and learned sensors. |
| **Rolling boundaries** | Coupled discrete blocks lose correlation unless bound to one `JOINT` variable (separate bindings require explicit `MEAN_FIELD` in both windows). A hidden switching sensor can coexist with an applied command. | IMM merges histories into one Gaussian per current regime after every reading. `MEAN_FIELD` also discards state–regime correlation. Both approximate multi-step histories. |
| **Bundles & plate `Learnables`** | Pre-1.0 `.cffgz` loads schema `"2"` only (golden pin in 🚧 `cff-1xig`). Use `RollingAgent.from_bundles` or `Colony.spawn_bundle` for learned state. | Independent tied plates use one representative. Private, nested and wired plates retain concrete validation. Resizing requires explicit retained copy identities. |
| **Structure search** | `SplitState`/`MergeStates` currently rewrite 1-emission stumps without migrating counts; `compare_candidates` resets state per held-out binding. | 🚧 `cff-m3xj` adds full incident-star rewrites, count migration, and sequential prequential scoring. |
| **`Colony` vectorization** | `Colony` `vmap`s ordinary iterative sweeps (`compiled_trust_region` batches matching deterministic GFE charts); exact trees, adaptive nonlinear charts, and `mu3` run per member. | A rejected request changes no members. Mixed GFE disallows damping, adaptive and `mu3` groups disallow compiled trust, and interval forests require undamped `auto`. Full `vmap` coverage is tracked in 🚧 `cff-6lri`. |
| **Custom `FactorKernel`** | Pre-1.0 extension API covers single-arena discrete, Gaussian, and scalar EF rules ([factor-kernels.md](architecture/factor-kernels.md)); multi-arena and GFE rules live in engine modules. | — |

---

## 3. Run Statuses & Failure Codes

Always call `result.require_converged()` or inspect `result.status` and `result.failure` (`FailureDiagnostic(reason, factor, phase, iteration)`):

| `RunStatus` | Meaning | Common `FailureDiagnostic.reason` Codes |
|---|---|---|
| `CONVERGED` | Certificate passed (`failure=None`). | — |
| `UNSUPPORTED` | A stationary mixture approximation cannot certify its backward message. | `dropped_information`, `unresolved_rank` |
| `BUDGET_EXHAUSTED` | Ran out of sweeps or particle ESS before converging. | `iteration_budget`, `local_budget`, `functional_budget` |
| `DIVERGED` | Non-finite value, improper cavity/noise, or failed startup. | `improper_cavity`, `improper_tilt`, `invalid_noise`, `nonfinite_state`, `undefined_objective`, `unrepresentable_sigma_points`, `functional_divergence` |
| `INFEASIBLE` | Observations or hard constraints leave zero valid assignments. | `empty_support`, `interval_capacity` |
