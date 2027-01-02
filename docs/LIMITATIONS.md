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
| **H7** | **Conjugate priors assume stationarity** | Standard Dirichlet/NIW/MNIW posteriors accumulate counts forever. | Sudden world changes fight accumulated counts; `change_hazard` ([D1a](derivations/D01-dynamics-curiosity.md)) projects reset history into one Dirichlet per column (preserved across live rewind when the reset prior matches). | Enable `change_hazard` on drifting transitions or monitor surprise with `ProposalTrigger`. |
| **H8** | **Factors need tractable expectations** | Every factor must compute local energy and entropy in closed form, quadrature, or low-variance IS. | Arbitrary black-box simulators cannot plug in directly without an explicit surrogate. | Wrap differentiable physics or MLPs in `gaussian_nonlinear`. |
| **H9** | **Latent labels permute freely** | Unanchored latent categories or linear subspaces are identifiable only up to permutation / affine rotation. | Learned `A` columns or `fit_rslds` regimes have arbitrary human ordering. | Anchor semantics with structured priors, fixed emission slices, or post-fit alignment. |

---

## 2. Soft Boundaries & Active Gaps

### Solvers & Numerics

| Area | Current Behavior | Remedy / Active Ticket |
|---|---|---|
| **Float32 precision** | JAX defaults to `float32`; extreme variance ratios or large coordinate offsets lose precision. | Set `JAX_ENABLE_X64=1` before import for tight parity, or use `SquareRootMNIW` on collinear predictors. |
| **Continuous point clamps** | `ConstraintKind.DELTA` is discrete-only (Dirac spikes diverge differential entropy). | Condition continuous values via `PortRole.DATA` or `observe_interior` on affine latents. |
| **Tree MAP & decimation** | Max-product forests use joint traceback. Loops and DELTA can retain incompatible local modes. Greedy decimation can fail despite a solution. | Check `result.map_certificate` for global optimality and enable backtracking on loopy constraints. |
| **Mean-field (`VMP`) support** | Fractional log-zero averages can empty all categories on a satisfiable graph. | `Engine.run` rechecks local support with DATA, commitments and live parameters alone. An indirect contradiction may still need propagation or exhaustive search to prove. |
| **Combinatorial `alldifferent` scale** | [Exact minors](derivations/D21-tree-map.md#3-assignment-messages-across-a-row-cut) require at most 12 labels crossing each row cut. Larger feasible frontiers report `UNSUPPORTED` with `assignment_width`. A loopy graph has no general evidence guarantee. | Reorder the rows or narrow actual support. 🚧 `cff-cupz` tracks the separate Bethe permanent approximation. `cdr-filg` and `cdr-or4y` remain parked. |
| **Long horizons ($H > 20$)** | Messages move ~1 slice per flooding sweep, so fixed 120-sweep budgets stall on deep rollouts. | Scale `n_iters` with horizon depth and always check `result.require_converged()`. |

### Continuous, Hybrid, Nonlinear & Interval Factors

| Area | Current Behavior | Remedy / Active Ticket |
|---|---|---|
| **Gaussian sensor information** | `Engine.eig` needs a proper sum-product tree of Gaussian priors, linear or affine factors and copies. A bound interior tap can separate branches. A missing noiseless tap, observed query or candidate, unresolved covariance, cycle, or any nonlinear, interval, mixture, recurrence or precision-learning factor in that component precludes this exact readout. |
| **Gaussian-only curiosity** | **Theorem ([D5](derivations/D05-hybrid-gfe-epistemics.md)):** additive-control linear-Gaussian epistemics are constant across policies. | Channel continuous exploration through discrete regime/mode selectors on `gaussian_mixture*`. |
| **Exact hybrid conditioning** | `Engine.condition_discrete` enumerates the product of categorical equality classes. Each supported assignment must leave a proper Gaussian forest. | Inspect `separator_cost()`. A cap refusal provides no posterior. [D3](derivations/D03-gaussian-mixtures.md#d037-bounded-discrete-conditioning) gives the evidence identity. |
| **Gaussian mixtures** | Ordinary BP on `gaussian_mixture*` moment-matches continuous wires ([D3](derivations/D03-gaussian-mixtures.md)) with no general evidence bound; direct `DATA` conditions the full output vector. [D23](derivations/D23-mode-banks.md) shows a tail loss reversing the preferred action after a merge. | Pass `None` or a fully masked row for missing readings. Use `compare_predictions` to rank collapsed mixtures. Two live modes with equal predictive covariance get local information and [selector bounds](derivations/D05-hybrid-gfe-epistemics.md#d052b-held-binary-channel-and-selector). |
| **Partial-goal rank collapse** | `Engine.run` propagates backward evidence through a shared informative subspace across live regimes, returning `RunStatus.UNSUPPORTED` when live ranges conflict, drop linear tilts, or leave rank unresolved. | Use `Engine.plan` / `Engine.plan_hybrid` (or rolling `planner="auto"`) on switching chains ($\le 64$ paths enumerate; wider chains use paired cliques when $(A, Q)$ are shared or enumerate up to `max_paths`). Post-learning overflows fail closed unless `allow_budget_fallback=True` opts into unbounded BP (research extensions in 🚧 `chgr-jy7r`, `chgr-vm5m`). |
| **Recurrent regimes (`recurrence_link`)** | Combines pair categorical smoothing ([D9](derivations/D09-structured-categorical-recurrence.md)) with Pólya–Gamma / Jaakkola–Jordan bounds ([D8](derivations/D08-polya-gamma-recurrence.md)), upper-bounding transition VFE. No `P_SUBSTITUTION` or `max` mode. | `fit_rslds` skips fully masked emissions and rejects partial vector masks (destination-softmax bounds in `cdr-9z9j`, parked `P3`; `cdr-091t` parked `P3`). |
| **Nonlinear & neural means** | `gaussian_nonlinear` requires positive-definite noise and optimizes a local frozen-Gaussian surrogate ([D13](derivations/D13-adaptive-nonlinear-gaussian.md)); `MeanTrainer` updates point parameters via batch or streaming Adam. | Online continuation checks matching schema and implementation versions; registered means can precede affine control inputs on the state path. |
| **Binary Gaussian box event** | [D15a](derivations/D15a-gaussian-interval-ep.md#5-binary-membership-of-a-vector-box) projects prefixes in coordinate order above two dimensions. Correlated prefixes and coupled sites yield approximate scores without an evidence bound. The outside mean can lie inside the box. No command certificate follows. |
| **Bounded Gaussian actions** | `BoundedGaussianPlan` covers $\le 2$ correlated action coordinates and `BoundedChainRegion` requires a CPU Taylor chain ([D15](derivations/D15-bounded-actuator-planning.md)); multi-site `gaussian_interval` EP ([D15a](derivations/D15a-gaussian-interval-ep.md)) has no global evidence bound. | Use `gaussian_interval` / `gaussian_box` / `gaussian_range` with `Engine.interval_command` for coupled bounds and nonlinear/hybrid charts ([interval-ep.md](../notes/benchmarks/interval-ep.md), [adaptive_robot.py](../examples/adaptive_robot.py)); [Switched gains](derivations/D03-gaussian-mixtures.md#d038-two-input-switched-affine-factors) support interval EP. QMC box moments (`cdr-k4ny`, parked `P3`) and contingent policies remain separate. |
| **Exact interval factors** | `interval_potential` and `interval_activation` run on acyclic interval-only forests with positive two-slope maps; no Gaussian bridge or learning rule. | Use `gaussian_nonlinear` when noise, loops, or gradient fitting are needed; Studio support in 🚧 `cmw34-mxyy`. |
| **Multi-parent `additive_logit`** | Conditional tilts ([D19](derivations/D19-multiparent-categorical.md)) couple parent responses to evidence. Each conditional still omits posterior correlations. | Observation [GFE](derivations/D05-hybrid-gfe-epistemics.md#joint-categorical-inputs) streams exact joint input contractions for both D19 families. Memory is bounded by blocks, while work scales with the product of input cardinalities. |

### Learning, Persistence, Agents, Colony & Studio

| Area | Current Behavior | Remedy / Active Ticket |
|---|---|---|
| **Action durations** | One active applied option per clock. A deterministic expiry has no likelihood. A changed option requires an explicit boundary. Forecasts expand option indices at a common physical horizon. | [D26](derivations/D26-action-intervals.md). Observed endings shipped in `cff-7i74`; latent hazards are tracked by `cwp-7sud`. |
| **Component phases** | One graph-level solve certifies co-firing inputs and readouts. A component deadline does not mask internal solver rows. Only static slices can buffer or hold sensor clamps. Engine command readouts are categorical. | Use separate Engines for physically isolated solves. Rolling filters accept immediate, single-use readings. Hidden Gaussian regimes retain immediate learning. See [time](architecture/time.md#component-phases). |
| **Rolling recovery** | Atomic checkpoints cover agent state. Unknown physical execution blocks new decisions. Unclocked categorical `act()` still samples afresh. | Journal actual inputs and feedback. Use [`propose` and reconciliation](architecture/runtime-and-agents.md#receding-horizon-rollingagent-cffgagentsagent) for cancellable requests. |
| **Timed feedback** | One watermark per source. An expired identity or late first reading is rejected. A delayed copy needs the retained original. | [Clock contract](architecture/time.md#boundary-contract). Historical replay is tracked by `cwp-9w2u`. |
| **Between-trial EM rollover** | `Learnables` (`NIW`, `MNIW`, `PG`) passes expected point parameters to the next solve rather than full parameter-uncertainty inflation (unlike in-graph `dirichlet`, `gamma`/`beta`, and `gaussian_prec`). | Applied-input `gaussian_affine` conditions on one deterministic control vector; draw joint samples via `NIW.sample` / `MNIW.sample` when uncertainty spread matters. |
| **In-graph Dirichlet tying (`D06a`)** | One prior can feed matching `MEAN_FIELD` tables via an acyclic equality tree. Cycles, multiple roots, mixed layouts and exact BP on latent parameters fail compilation. | Share through graph wiring. Reusing a counts blob across independent priors leaves them independent. Learned GFE goals use [D6c](derivations/D06c-learned-goal-mu1.md). |
| **Package Scope Firewall** | AXIOM, test oracles, benchmarks and simulators live outside the wheel. See [source checkout paths](CAPABILITIES.md#5-package-facade-exports). | The [tools index](architecture/tooling-and-studio.md#active-tools) limits new scripts. Use [layered imports](architecture/README.md#architecture-map) and keyword-only builder arguments. The compatibility freeze remains tracked by 🚧 `cff-1xig`. |
| **Transition curiosity (`epistemic_b`)** | Scores Dirichlet `B` novelty as if latent $z_{t+1}$ were directly observed ([D1](derivations/D01-dynamics-curiosity.md)) — optimistic under heavy sensor noise; $O((KU)^3)$ per node. | Functional `mu3(A)` ([D6b](derivations/D06b-functional-mu3.md)) uses fixed-particle IS and reports `BUDGET_EXHAUSTED` on low ESS. |
| **Interior GFE & goal lowering** | `matrix_cat`, `noisy_max` and `additive_logit` admit a live `MEAN_FIELD` preference parent with fixed weights. The local solver certifies a stationary support face. A hybrid sensor admits one fixed leaf or `gaussian_linear` preference. Coupled feedback matches parent moments. | The local entropy bound excludes parent projection error. A learned `matrix_cat` supports a terminal goal. Hard exclusions cause `VARIATIONAL_COLLAPSE` with a full-support analytic Dirichlet sensor. Functional `mu3` requires fixed preferences. |
| **Rolling boundaries** | Coupled discrete blocks lose correlation unless bound to one `JOINT` variable (separate bindings require explicit `MEAN_FIELD` in both windows); hidden switching-sensor `RegimeSpec` histories merge per tick via IMM (`JOINT`) or global moments (`MEAN_FIELD`). | One Gaussian per regime or global moments. [Joint credit](derivations/D03-gaussian-mixtures.md#d039-joint-transition-and-regression-credit) uses fractional counts. Waiting to publish leaves event weights fixed. A dynamic rolling filter rejects late readings. |
| **Bundles & plate `Learnables`** | Pre-1.0 `.cffgz` loads schema `"2"` only (golden pin in 🚧 `cff-1xig`); resizing plated `Learnables` via `LoadedBundle.remap_learning` requires explicit retained copy identities. | Restore learned histories with `RollingAgent.from_bundles` or `Colony.spawn_bundle`; independent tied plates validate one representative while private/wired plates check concrete copies. |
| **Structure search** | State edits pool conditionals and match Gaussian moments at zero input. Keep a common measured alphabet. `compare_candidates` resets per binding. | Split allocations are approximate. Projected hazard updates and pruning occupied states require replay. `compare_predictions` scores each likelihood before learning. Submit co-firing readings together, one transition per step. Delayed copies can follow. Buffered unseen observations and intervals require a separate observation law. |
| **`Colony` vectorization** | `Colony` `vmap`s ordinary iterative sweeps (`compiled_trust_region` batches matching deterministic GFE charts); exact trees, adaptive nonlinear/interval controllers, and `mu3` run per member. | Rejected `Colony.run` options leave all members unchanged (mixed GFE disallows damping; adaptive/`mu3` disallow compiled trust; interval forests require undamped `auto`). Full `vmap` is tracked in 🚧 `cff-6lri`. |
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
| `VARIATIONAL_COLLAPSE` | Empty mean-field support without an independent proof of contradiction. | `empty_variational_support` |
| `INFEASIBLE` | Support is empty in the current run. Check the witness before inferring a model contradiction. | `empty_support`, `interval_capacity` |

On tabular BP forests, inspect the optional run-local `result.support_witness` after `empty_support`.

| Kind | What the evidence establishes |
|---|---|
| `local` | One named factor and its listed DATA bindings have no supported assignment. |
| `joint` | The listed factors and observations conflict together. The subset can be nonminimal. |
| `trajectory` | A fresh support check found a feasible model. Only the run lost support. |
| No witness | Unknown, including structural cycles, commitments, compact kernels, mixed or variational models. |

A disconnected Template has one joint result. Retry from the last valid state or use independent solves for isolation.
