# Known Limitations & Operational Boundaries

**Hard** boundaries (`H1–H9`) are inherent to Bethe free-energy message passing and LAIF; finishing the roadmap will not remove them. **Soft** boundaries are current approximation contracts, scale ceilings, or active gaps tracked in [ROADMAP.md](ROADMAP.md). Historical timing and qualification tables live in `notes/benchmarks/`.

---

## 1. Hard Mathematical Boundaries (`H1–H9`)

| ID | Boundary | Why It Happens | Practical Impact | Workaround / Escape Hatch |
|---|---|---|---|---|
| **H1** | **Loopy Bethe is approximate** | Belief propagation fixed points equal exact marginals and $-\log Z$ only on trees. | Loopy graphs may oscillate, miss modes, or converge to approximate marginals; `Engine.eig` rejects cyclic components. | Use damping (`damp=0.5`), inspect `fe_breakdown` & traces, or use tree subgraphs where possible. |
| **H2** | **Posterior family is bounded by beads** | `MEAN_FIELD` and single-Gaussian projections discard cross-edge correlations and multimodality by construction. | Explaining-away across factorized edges or symmetric modes projects onto one unimodal belief. | Keep tightly coupled discrete blocks in one `JOINT` variable or use structured components (`recurrence_link`). |
| **H3** | **Static topology per compiled solve** | Each compiled `Arena` executes one fixed graph structure and state cardinality. | Graph rewiring or state resizing happens *between* solves, not mid-sweep. | Use `Engine.from_template(..., reserve=True)` and `cffg.structure_operators` between trials. |
| **H4** | **Tabular Kronecker scaling** | Discrete joint states multiply cardinalities ($\prod K_i$); raw pixels/audio/text have no native tabular representation. | Joint CPTs and couplings hit memory walls on high-dimensional raw sensors. | Use `build_factored_rollout`, multi-parent `noisy_max`/`additive_logit`, or continuous/neural hybrid front-ends. |
| **H5** | **Finite horizon & factorized open-loop policies** | Standard LAIF factorizes control beliefs per step $\prod_t q(u_t)$ over horizon $T$. | Payoffs beyond $T$ exert zero pull; open-loop marginals are not "if-cue-left-go-left" policy trees. | Replan every tick via `RollingAgent`, or use `ContingentPlanner` / `ContingentSearch` ([D17](derivations/D17-contingent-policy-trees.md)) for explicit branching commitments. |
| **H6** | **Globalized GFE is non-convex** | Coupled GFE stationarity is a non-convex constrained root problem (Part II §4.5, Fig. 9). | Trust-region certification proves first-order local stationarity ([D7](derivations/D07-mixed-gfe-stationarity.md)), not global optimality. | Test sensitivity to initialization on multimodal epistemic tasks. |
| **H7** | **Conjugate learners assume stationarity** | Standard Dirichlet/NIW/MNIW posteriors accumulate sufficient statistics indefinitely. | Abrupt environment shifts fight accumulated counts; `change_hazard` ([D1a](derivations/D01-dynamics-curiosity.md)) compresses reset history into one Beta mix. | Use `change_hazard` for drifting transitions or trigger model revision via `ProposalTrigger`. |
| **H8** | **Tractable local expectations required** | Node average energies and entropies must be computable in closed form, quadrature, or low-variance IS. | Arbitrary black-box simulators cannot enter without an explicit surrogate (changing the objective contract). | Register differentiable surrogates via `gaussian_nonlinear` (`objective_metadata` marks the surrogate). |
| **H9** | **Latent label non-identifiability** | Learned discrete categories or linear subspaces are identifiable only up to permutation / affine transform. | Fitted `A` matrices or `fit_rslds` regimes need post-hoc alignment before human label interpretation. | Anchor semantics via structured priors, fixed emission slices, or post-fit alignment. |

---

## 2. Soft Boundaries, Approximations & Active Gaps

### Solvers, Convergence & Numerics

| Surface | Current Boundary / Approximation | Active Ticket / Remedy |
|---|---|---|
| **Damped convergence** | High damping (`damp -> 1`) currently shrinks post-damping step norms before reaching a fixed point. | 🚧 `cff-94mg`: gate convergence on undamped residual $\|\mathcal{T}(\mu)-\mu\|_\infty$ with `0 <= damp < 1`. |
| **Float32 vs. Float64** | JAX defaults to `float32`; wide variance ratios or large offsets lose precision relative to `float64`. | Enable `JAX_ENABLE_X64=1` before importing JAX for tight evidence parity, or use `SquareRootMNIW` for ill-conditioned predictors. |
| **Continuous clamps** | `ConstraintKind.DELTA` is rejected on Gaussian/EF wires (infinite differential entropy). | Condition continuous observations through `PortRole.DATA` or `observe_interior` on affine latents. |
| **Tree MAP & decimation** | Tree `semiring="max"` decode lacks joint traceback on ties/zeros; `csp.decimate` overwrites clamps across sweeps. | 🚧 `ctmr-wqr8` (exact tree MAP traceback) & 🚧 `cff-94mg` (persistent `State` clamp masks). |
| **Deep rollout sweep budget** | Messages travel ~1 slice per flooding sweep; fixed 120-sweep budgets under-converge past $H \approx 20$. | Always call `result.require_converged()` and scale `n_iters` with horizon depth. |

### Continuous, Nonlinear, Hybrid & Interval Factors

| Surface | Current Boundary / Approximation | Active Ticket / Remedy |
|---|---|---|
| **Linear-Gaussian GFE** | **No Gaussian-only GFE exists (theorem, not a gap):** additive-control LGSSM epistemics are policy-independent ([D5](derivations/D05-hybrid-gfe-epistemics.md)). | Express curiosity through discrete regime/selector variables in hybrid models (`gaussian_mixture*`). |
| **Hybrid mixture collapse** | `gaussian_mixture(_linear)` moment-matches Gaussian edges ([D3](derivations/D03-gaussian-mixtures.md)); reported BFE *lower-bounds* mixture-Bethe energy. Direct `DATA` on mixture outputs is currently blocked. | Route emissions through `gaussian_linear` today; 🚧 `cff-94mg` lifts direct `DATA` ban on `gaussian_mixture*`. |
| **Partial-goal rank loss** | Rank-deficient backward mixture messages (e.g. position-only goal on `[pos, vel]`) collapse to vacuous in `Engine.run`. | Use `Engine.plan_hybrid` (`exact` $\le 64$ paths, `paired` cliques above); 🚧 `chgr-tnds` composes with learning & rolling agents. |
| **Recurrent transitions (`recurrence_link`)** | Uses structured pair categorical smoothing ([D9](derivations/D09-structured-categorical-recurrence.md)) + Pólya–Gamma / Jaakkola–Jordan bound ([D8](derivations/D08-polya-gamma-recurrence.md)); VFE upper-bounds exact transition VFE. `P_SUBSTITUTION` and `max` mode unsupported. | [D12](derivations/D12-hybrid-separators.md) hybrid separators remain research-only; `fit_rslds` masked-row leak fixed in 🚧 `cff-94mg`. |
| **Nonlinear & neural means** | `gaussian_nonlinear` requires positive-definite noise; frozen-chart energy claims conditional local stationarity only ([D13](derivations/D13-adaptive-nonlinear-gaussian.md)). `MeanTrainer` is full-batch Adam without weight uncertainty. | Streaming `step_online()` tracked in 🚧 `cff-tn98`; rolling nonlinear control tracked in 🚧 `cff-0a1g`. |
| **Bounded Gaussian actions** | Standalone `BoundedGaussianPlan` caps correlated blocks at 2 coordinates; `BoundedChainRegion` requires a certified CPU Taylor chain ([D15](derivations/D15-bounded-actuator-planning.md)). | 🚧 `cgir-zmb5` / `cgir-a7rb`: in-graph serializable 1D Gaussian interval EP across arbitrary horizons & `float32`. |
| **Exact interval factors** | `interval_potential` and `interval_activation` require interval-only acyclic forests and positive two-slope maps; no Gaussian bridge or learning rule. | Use `gaussian_nonlinear` when positive noise, cycles, or gradient training are needed; Studio support in 🚧 `cmw34-mxyy`. |
| **Multi-parent `additive_logit`** | Static Hölder potential ([D19](derivations/D19-multiparent-categorical.md)) upper-bounds tree $-\log p(y)$ and factors across parents when child is clamped (no inter-parent explaining away). | 🚧 `cpi-l6nv` couples parent beliefs; 🚧 `cff-dft8` adds multi-parent observation GFE. |

### Learning, Persistence, Agents, Colony & Studio

| Surface | Current Boundary / Approximation | Active Ticket / Remedy |
|---|---|---|
| **Between-trial EM vs. joint VB** | `Learnables` (`NIW`, `MNIW`, `PG`) rolls expected point parameters into the next solve without inflating state noise for parameter uncertainty (except in-graph `dirichlet` & `gaussian_prec`). | `accumulate` adds independent trials; `replace` runs outer EM on one sequence. Affine port motor learning + EF adapters in 🚧 `cff-tn98`. |
| **Dynamics curiosity (`epistemic_b`)** | Prices Dirichlet transition KL as if latent $z_{t+1}$ were directly observed ([D1](derivations/D01-dynamics-curiosity.md)) — an optimistic upper bound when sensors are noisy; $O((KU)^3)$ per composite. | Tight when sensors resolve states; functional `mu3(A)` ([D6b](derivations/D06b-functional-mu3.md)) uses fixed-particle IS and reports budget exhaustion on low ESS. |
| **Goal lowering & interior GFE** | `P_SUBSTITUTION` on `matrix_cat` and `gaussian_mixture*` currently requires a terminal fixed leaf goal; `goals.lower` rejects learnable sensors. | 🚧 `cff-toie` generalizes `P_SUBSTITUTION` to interior edges (zero new goal types) and learned sensors. |
| **Rolling boundaries** | Coupled discrete blocks split unless bound to one `JOINT` variable (🚧 `cff-czln` enforces explicit `MEAN_FIELD`); `HybridRollingAgent` currently requires an observed `DATA` switch. | 🚧 `cff-0a1g` adds hidden-regime IMM Gaussian mixture carry. |
| **Bundles & plate `Learnables`** | Alpha `.cffgz` accepts schema `"2"` only (pre-1.0 compatibility floor is 🚧 `cff-1xig`). Plate `Learnables` expand per copy and are skipped by `RollingAgent.from_templates` / `Colony.spawn`. | 🚧 `cff-zndo` lands automatic bundle `Learnables` ingestion and $O(1)$ `ScopedAddress` plate manifests. |
| **Structure operators & scoring** | `SplitState`/`MergeStates` currently target 1-emission stumps without carrying `Learnables` counts; `compare_candidates` resets state per held-out binding. | 🚧 `cff-m3xj` adds full incident-star rewrites, count migration, and causal prequential scoring. |
| **`Colony` batching** | `Colony` `vmap`s matching ordinary iterative runs; exact trees, adaptive Gaussian solves, and functional `mu3` execute per instance (`compiled_trust_region` batches matching deterministic GFE charts). | Heterogeneous rejection atomicity in 🚧 `ct1r-9qqy`; full `vmap` vectorization in Wave 3 (🚧 `cff-6lri`). |
| **Custom `FactorKernel` & `viz`** | `FactorKernel` is pre-1.0 unstable and covers single-arena discrete, Gaussian, or scalar EF factors only (no automatic learning or GFE). `cffg.viz` renders declared structure without certifying numerical validity. | See [factor-kernels.md](architecture/factor-kernels.md) for extension ownership boundaries. |

---

## 3. Runtime Status & Failure Diagnostics

Never read beliefs from an unchecked `result.state`. Gate on `result.require_converged()` or inspect `result.status` and `result.failure` (`FailureDiagnostic(reason, factor, phase, iteration)`):

| `RunStatus` | Meaning | Common `FailureDiagnostic.reason` Codes |
|---|---|---|
| `CONVERGED` | Selected fixed-point / exact / outer certificate passed (`failure=None`). | — |
| `BUDGET_EXHAUSTED` | Iteration or ESS budget ran out before passing the certificate. | `iteration_budget`, `local_budget`, `functional_budget` |
| `DIVERGED` | Non-finite values, improper cavity/noise, or unresolved startup invalidated the run. | `improper_cavity`, `improper_tilt`, `invalid_noise`, `nonfinite_state`, `undefined_objective`, `unrepresentable_sigma_points`, `functional_divergence` |
| `INFEASIBLE` | Observations or hard constraints leave zero valid support. | `empty_support`, `interval_capacity` |

> [!NOTE]
> `FailureDiagnostic` records are run-local and are omitted from `RollingAgent` `.npz` checkpoints; after `restore()`, `result.status` remains authoritative even when `failure` is `None`.
