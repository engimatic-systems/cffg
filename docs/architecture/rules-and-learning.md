[← Back to Architecture Index](README.md)

# Message Rules, Learnables, Plates, and Rolling Boundaries

`cffg.kernels.rules` and `cffg.vm.learn` implement the variational message/energy library and
declarative blob-addressed parameter learning across discrete, Gaussian, and hybrid factor
families. Compact plate grounding (`PlateSpec`), logical rolling-window contracts
(`AgentSpec` and `agent.version = 2`), and factored rollout lowering
(`cffg.models.factored`) construct multi-slice temporal and multi-entity models directly
over these primitives.

## 1. Message and Local Free-Energy Rule Library (`cffg.kernels.rules`)

Every message update pairs with a matching node-local energy and entropy function;
`ledger.make_belief_energy` sums those local terms with arena-derived interior
edge-entropy corrections so global BFE/GFE always evaluates the true constrained Bethe
Lagrangian.

| Rule family | Scope & mathematical contract |
|---|---|
| Standard BP & VMP | Sum-product (and discrete max-product) BP plus mean-field VMP for `categorical`, `matrix_cat`, `dirichlet`, `transition_mixture` (Part I App. C), `equality`, `DELTA`, and conjugate scalar EF factors, dispatched via `FactorKernel` bindings. |
| Goal-observation GFE (Part II Fig. 5) | Conjugate Dirichlet message $\mu_1(c)$ to learned goal statistics; gauge-projected globalized Newton solve for the Corollary-1 backward state message $\mu_2(z)$; and explicit-key importance-sampled functional log-message $\mu_3(A)$ (`parameter_message=mu3_is_v1` $\to$ `cffg.mu3_is.v1`). |
| Transition-mixture GFE (`GFE-TM`, D1) | P-substitution on `transition_mixture` yields dynamics curiosity via the Corollary-1 fixed point over the joint `(state, action)` simplex, emitting the predictive cavity on the substituted interior edge and omitting downstream Lagrange coupling in node energy. |
| Hybrid GFE (D5) | P-substitution on `gaussian_mixture(_linear)` facing a fixed or conditional Gaussian goal solves the selector fixed point, holds the incoming continuous state, returns live parent moments and encloses information for two live modes with equal predictive covariance. The general case retains the collapse bound. |
| Structured recurrence (D9) | Source-specific stick-breaking transitions coupled to a Gaussian drive via coordinate-optimal Pólya–Gamma / Jaakkola–Jordan `(source, destination)` pair potentials under flooding or mixed schedules. |

## 2. Declared Learnables and Parameter Addressing (`cffg.vm.learn`)

```mermaid
flowchart LR
    PERC["Perception Engine Readouts (READOUTS)"] -->|"LearnableSpec.sources"| FOLD["Family.stats + Family.fold (Learnables)"]
    FOLD -->|"accumulate / replace"| POST["Validated Posteriors & PersistentStateDescriptor"]
    POST -->|"Learnables.write (Family.rollover / raw)"| TARGETS["Tied MemberAddress Targets (Perception + Planning)"]
```

Parameter learning is declared in `Template.learnables`, resolved by
`compiler/resolution/addresses.py:resolve_learnables` into `LearnTarget` and `LearnPlan` records,
and managed at runtime by `cffg.vm.learn.Learnables` (`tests/test_learnables.py`):

1. **Blob-set unit of learning**: `Arena.member_of[factor_name] -> MemberAddress` maps each
   grounded factor's blob-backed roles to `ParameterAddress(role, blob, key, index, transform)`
   where `transform` is `identity`, `probability_to_log`, or `covariance_to_precision`.
   `cffg.set_params` validates serialized values, fans a blob/role write out to every tied
   runtime row, and updates each stacked array once.
2. **Typed `Family` protocol (`cffg.vm.learn.FAMILIES`)**: Each registered `Family` declares
   nine operations—`check` (compile-time admissibility), `stats` (engine readout $\to$
   statistic), `fold` (statistic $\to$ posterior), `rollover` (posterior $\to$ inference
   parameters), `raw` (posterior $\to$ raw counts target), `mean` (reporting readout),
   `semantic_identity`, `parameter_forms`, and `persistent_parameters`.
3. **Source restrictions (`LearnableSpec.sources`)**: Reading a parameter is not evidence.
   `sources=None` pools every reader; a tuple restricts evidence to named perception/past
   factors; `()` marks a read-only planning target (e.g., habit priors read across future
   slices or planning `A` matrices receiving raw counts $\alpha$ while perception writes
   $\mathbb{E}[\log \theta] = \psi(\alpha) - \psi(\alpha_0)$). Masked conditioned outputs
   and exact-zero mixture components contribute exact zero evidence.
4. **Hazard-discounted transitions (`LearnableSpec.change_hazard`, D1a)**: Compilation and
   `set_params` enforce matching positive-support faces across planning and filtering
   windows. `kernels/changing_learning.py` decays counts toward the immutable reset prior once per
   physical update (including unobserved columns), `kernels/transition_change.py` projects mean and
   total-variance columns on host and JAX, and planning GFE-TM slices read zero-count
   forecast concentrations. A positive subnormal count is allowed on support when even the
   largest subnormal changes each branch concentration by less than one machine epsilon
   divided by the outcome count, in relative terms. A device can flush it within that budget.
   A negative or excluded count still fails. Checkpoints bind the hazard and reset-prior digest.
5. **Atomic cadence & persistence (`Learnables`, `kernels/learning_schema.py`)**: `accumulate` adds
   a distinct trial to current posteriors; `replace` recomputes from immutable priors;
   `write` installs point rollovers atomically (`hyperparameter_snapshot()` provides
   diagnostic views). `Learnables.persistent_descriptors()` emits
   `PersistentStateDescriptor`s recording `semantic_identity` (learning schema `1`,
   included in `structure_hash`), logical targets, canonical `dtype.str`, and SHA-256
   C-order byte digests without arena indices. `state_dict()` / `load_state_dict(exact=...)`
   checks `__cffg_learning_manifest__` (`1.0.0`) and migrates legacy non-recurrence and D9
   manifests (`RollingAgent.checkpoint` namespaces and delegates this manifest); `.cffgz`
   schema `"2"` restores both priors and posteriors via `Learnables.from_persistent_state`.

### Registered Conjugate & Semi-Conjugate Families (`cffg.vm.learn.FAMILIES`)

| Family & `semantic_identity` | Target factors & `READOUTS` | Sufficient statistics & inference rollover |
|---|---|---|
| `dirichlet` (`cffg.learning.dirichlet/1.0.0`) | `categorical` `[K]`, `matrix_cat` `[K_out, K_in]`, `transition_mixture` `[U, K', K]` (`Engine.node_beliefs`) | Accumulates posterior counts (exact on tree BP; factorized on VMP). Rollover writes mean-field-consistent $\mathbb{E}[\log \theta]$, never $\log \mathbb{E}[\theta]$. |
| `gamma`, `beta` | Natural messages entering each prior, excluding the prior itself | Both roles share one packed row. Update the two positive hyperparameters once per source and write the corresponding natural pair. |
| `niw` (`cffg.learning.niw/1.0.0`) & `mniw` (`cffg.learning.mniw/1.0.0`) | `gaussian`, `gaussian_affine` including applied input DATA, `gaussian_linear` including conditioned outputs (`Engine.gaussian_node_stats(centered=True)`) | QR coefficient increment + squared residuals relative to prior (D4.2). Rollover writes inverse expected precision $\Psi / \nu$. Host `cffg.NIW` / `cffg.MNIW` also draw joint parameters via JAX-key-seeded NumPy PCG64. |
| `component_mniw` (`cffg.learning.component-mniw/1.0.0`) & `component_niw` | `gaussian_mixture_linear`, `gaussian_switched_affine`, `gaussian_mixture` (`Engine.gaussian_node_stats`) | Responsibility-weighted conditional/centered moments. Float32 arrays keep float32 iff directional increment rounding error $\le \sqrt{\varepsilon_{\text{f32}}}$ and positive definiteness holds; otherwise promoted to float64. |
| `sqrt_mniw` & `component_sqrt_mniw` | Same Gaussian linear / mixture factors | Stores equilibrated upper QR root `lam_root` (float64 centered fold; correlation-unit Gram/Cholesky check within $\sqrt{\varepsilon}$; root-based joint sampling). |
| `pg_weights` (`cffg.recurrence.d9-structured-pair/1.0.0`) | `recurrence_link` (`Engine.recurrence_weight_stats`) | Pools additive `[R; r]` `linear` and `quadratic` Pólya–Gamma statistics into `conj.PGWeights` and rolls posterior means into point weights and offsets. |

For `gaussian_affine_mixture`, the compiler retains each declared factor name through
plate scoping. Both MNIW variants learn the central regression from the joint
Gaussian moments after [D20](../derivations/D20-multiparent-gaussian-affine.md)
projection. The learning plan and manifest retain the mixture type even though
the runtime reads statistics from the central `gaussian_affine` node.

### Specialized and Non-Conjugate Parameter Learners

| Module | Parameter estimation contract |
|---|---|
| `kernels/mixed_learning.py` | Batched mixed Gaussian + multi-head categorical bank updates (`MixedBank` compensated v3 vs. `RoundedBank` 7-field v2 via `as_rounded()` / `as_compensated()`; component lifecycle v1/v2 envelopes). Supports receiver-centered device merges with `NUMERICAL_RANGE` host rational-arithmetic fallback. |
| `finite_hypotheses.FiniteHypotheses` | Exact log-space Bayes weight updates (`w + l - logsumexp(w + l)`) over fixed candidate parameter vectors scored via normalized Gaussian `DATA` equality-tap densities, with versioned numeric checkpoints. |
| `static_parameter_particles.StaticParameterParticles` | Bounded continuous beta–Gaussian SMC (D6d): vmapped registered mean evaluations, host stratified resampling, and fixed Metropolis kernels replaying chronological history inside geometrically growing buffers. |
| `agents/rollout_planning.py` | `sample_action_sequences` executes immutable parameter snapshots across action sequences with stable per-(policy, sample, step) keys. |
| [AXIOM tools](../../tools/axiom/axiom_models/frame_regression.py) | The source checkout adds frame regression and object-centric learning with `axiom_spatial.py` & `axiom_slots.py` (pixel-slot assignment, Gaussian position updates, worst-pixel birth), `axiom_evidence.release_view` & `axiom_reduction.reduce_interactions` (shared covariance repair and 500-action synthetic merge scoring), `axiom_observation.py` & `axiom_tracking.py` (foreground/visibility-masked updates and read-only `Scene.identity_beliefs()`). |

## 3. Compact Plates and Scoped Grounding (`PlateSpec`, `PlateGrid`)

`PlateGrid` indexes copies in row-major order (last coordinate fastest, bounded to signed
`int64` copy counts; `tests/test_plates.py`). After validating the compact source, the
compiler resolves inner `Chain` connections (`(N // L) * max(L - k, 0)` bonds per axis of
length $L$, offset $k$) and `Broadcast` hubs ($N - 1$ ternary equalities + $N - 1$ edges)
once, laying out concrete addresses in lexical expansion order matching
`resource_analysis.state_storage` and preallocation estimation.

`PlateSpec.shared_scope` bumps Template JSON to schema `1.1` (`expand_plates(model)` emits
flat schema-`1` JSON for older readers). Tied blobs and posteriors resolve under
`shared_scope`, whereas private inner owners carry enclosing plate names and coordinates
(`{index}` on flat disk paths; `{index:0}`, `{index:1}` per level inside `.cffgz` archives).

`ScopedAddress` identifies plated owners via an ordered tuple of `(plate_name, index)`
coordinates plus a local name, persisted in `.cffgz` bundles alongside permanent source
exclusions. A missing reading suppresses only the current update. For a missing
direct `matrix_cat` DATA leaf, `Learnables.write(missing_ports=...)` uses the
posterior predictive $E[A]$ to integrate the outcome. Each column sums to one.
Using $\exp E[\log A]$ here would favor concentrated columns without any data.
The rolling filter and tick executor supply those port names automatically.
Use `ScopedAddress.resolve(model, name, "ports")` or another Template namespace
(`variables`, `factors`, `learnables`, `blobs`) to check surviving endpoints.
A broadcast hub has no index at its own level. `from_record` checks each enclosing
index and the local declaration against the current model. Compact agent validation
visits the referenced copies, then compilation checks the complete connected boundary.

`apply_edits(model, actions, declaration=address)` applies local actions to the selected
fragment declaration. Every copy of that declaration sees the schema change. To update
only one copy, bind its private blob by scoped name. Leave the declaration argument
out for ordinary root edits.

For independent tied plates without window or clock references, validation checks one representative copy while
runtime grounding wires every concrete reader. `LoadedBundle.remap_learning(old_to_new)`
migrates retained copy priors and posteriors across plate resizes, assigning new copies the
common immutable peer prior (or an explicit prior when peers differ) and rejecting duplicate
destinations or split MNIW targets.

## 4. Rolling Window Contracts (`AgentSpec` and v2 Continuous/Hybrid Boundaries)

### Discrete `AgentSpec` and `BeliefBinding`

`RollingAgent` consumes only logical `AgentSpec` bindings—never convention-based variable
names (`RollingAgent.belief` remains an exact alias only for single-block models). Each
`BeliefBinding` declares either:

- **`BoundaryFactorization.JOINT`**: carries one correlated categorical joint over all
  named blocks across filtering, checkpointing, and next-window prior injection.
- **`BoundaryFactorization.MEAN_FIELD`**: carries per-block marginals, requiring the
  template to anchor explicit `MEAN_FIELD` node constraints (such as neutral `[1, K]`
  `matrix_cat` boundary markers facing singleton categoricals that contribute zero net FE).

`tests/test_constraint_flip.py` verifies exact action posteriors, filter posteriors,
carried boundaries, and the derived $-\log p(x_1 \mid u_1, d_0)$ conditioned-past ledger
offset against independent two-step simplex enumeration on fixed-$A$ joint boundaries.

### Continuous and Hybrid v2 Boundaries (`agent.version = 2`)

For continuous and hybrid specs, `RollingAgent.from_bundles` carries **one proper joint Gaussian**
`(mean (d,), cov (d, d))` between a planning `.cffgz` and a one-step perception `.cffgz`,
preserving state/disturbance cross-covariances via `Engine.gaussian_marginal` and validated
member writes:

| Window | Continuous control (`GaussianPlanSpec` / `GaussianFilterSpec`) | Categorical switch control (`HybridPlanSpec` / `HybridFilterSpec`) |
|---|---|---|
| Planning | Reads ordered posterior mean indices from one Gaussian edge (e.g., control coordinates of an augmented state). | Reads the normalized command marginal via MAP tie-breaking or seeded categorical sampling while preserving exact zero support. |
| Perception | `control_port` binds the actual affine input directly for joint MNIW learning. Fixed linear models can still use an external control matrix. | Binds the applied command to `selector_port`. It can select a mode directly or feed the `matrix_cat` that draws a fresh local mode. |

For affine control ports, the planner defines public command order. The filter names
commands in its local DATA order. The agent matches these names when binding the
applied action, keeping proposals, feedback and checkpoints in public order.

When the windows share learned action parameters, the physical command order
must also agree because the planner reads those arrays directly. Apply the
same axis permutation to both windows, including their priors and posteriors.

Continuous action goals require a full command edge. The planner maps the
public target and covariance to physical coordinates using `GaussianPlanSpec.indices`.
For projected goals it reorders the projection columns instead. Equality copies
and tied action axes use the same map. Executed goal scores use the supplied
command in public order.

Planning with preview at tick $t$ stages an idempotent pending proposal (either raising
with diagnostics or holding the last *applied* command on solve failure). Committing
`(t, applied, obs_{t+1})` runs one-step filtering, updates per-transition learnables
(skipping learning on fully missing observations), and advances belief, learning, and tick
together while leaving failed filter/learning attempts retry-safe. Version-2 `.npz`
controller envelopes bind both window structure hashes, fixed priors/`B`, learning state,
RNG, and any pending proposal/feedback before atomic restore (object-centric AXIOM episodes
compose additional slot/reduction snapshots outside `RollingAgent`).

### Rolling Decision Scores and Restart (`RollingDecision`)

| Selected `planner` | `RollingDecision.free_energy` semantics | Primary budget |
|---|---|---|
| `exact` | Exact negative log-evidence $-\log Z$ | `max_paths` (default `4096`) |
| `paired` | Variational free energy of the structured action-clique law | `n_sweeps` |
| `bp` | Ordinary message-passing Bethe free energy | `n_sweeps` |
| `gfe` | Categorical or hybrid generalized free energy | `n_sweeps` |

For a substituted Gaussian mixture, `Engine.plan` and the rolling planner
use message passing with the D05 objective. A request for exact or paired
chain evidence fails before the first proposal. The local entropy bounds
apply at fixed predictive moments and give no global evidence bound.
Only `RegimeSpec` carries dependence on a persistent hidden mode. A
[command-conditioned local mode](../derivations/D05-hybrid-gfe-epistemics.md#d052c-commanded-sensing-through-a-hidden-mode)
leaves a projected Gaussian after filtering. A timed preference can change
the objective when it enters or leaves the horizon. Restore derives that
objective from the saved progress and selected algorithm.

| Damping option | Effective planning path |
|---|---|
| Gaussian window, default | `damp=0`. The engine selects its ordinary schedule or globalized GFE solver. |
| Gaussian window, nonzero | Passed to the planning solve only. GFE requires explicit `outer_solver="picard"`. Exact, paired and adaptive solvers decline damping. |
| Categorical builder | The historical `damp` option applies to ordinary BP only. GFE uses the engine default. |

`act` reuses `propose`. Neither introduces a per-call override. Nondefault
planning damping participates in the checkpoint identity. For a single
message solve `last_plan_result` exposes the actual signed ledger and
diagnostics via `agent.plan`. Reset and restore clear this transient result.

Selector-chain windows default to `planner="auto"`, sharing live chain extraction with
`Engine.plan`: $\le 64$ live paths enumerate exactly, whereas wider horizons run `paired`
inference when live actions share $(A, Q)$ or enumerate up to `max_paths` (topological
ineligibility routes automatically to ordinary `Engine.run` with `evidence_bound=None`,
whereas post-learning path overflows fail closed or hold unless `allow_budget_fallback=True`
explicitly permits unbounded BP). `RollingDecision.planner`, `.objective`, and
`.evidence_bound` tag every proposal; checkpoint v7 persists pending dispatch provenance and
reads earlier v4 chain decisions (pass `planner="bp"` for v2/v3 hybrid checkpoints, while
ordinary v2/v3 affine and interval-EP windows keep their existing formats).

The [shared recovery contract](runtime-and-agents.md#receding-horizon-rollingagent-cffgagentsagent)
applies to both window families. Gaussian readers distinguish compact v2 and extended
v2, named v3, v4 chain decisions, v5 regime state, v6 solver alternatives and v7
dispatch. Missing planner limits mean the historical 64-path automatic threshold
and 4096-path default cap. A different implicit limit requires explicit migration.
Older categorical requests without a score retain only the command and clock.

### Hidden Regimes and Nonlinear Transitions (`RegimeSpec`)

`RegimeSpec(prior, factorization, transition)` carries a discrete regime belief
alongside continuous control windows (`gaussian_mixture` prior carrying $q(s)q(x \mid s)$ in
planning and a square `matrix_cat` transition feeding a switched affine law or Gaussian sensor in filtering,
with optional `gaussian_nonlinear` Taylor/sigma-point state transforms preceding the known
affine control input). For each supported regime pair $(i \to j)$, conditioned filter solves
supply free energy $F_{ji}$ and posterior moments, normalizing $q_i T_{ji} \exp(-F_{ji})$ in
log space ($O(K^2)$ filter solves, $O(K)$ carried belief) and weighting centered MNIW
updates once per observed tick. `JOINT` merges histories ending in regime $j$ via
total-covariance IMM, whereas `MEAN_FIELD` collapses all regime conditionals to global
moments (persisted with log weights and pending proposals in v5 checkpoints).

A filter may declare a dedicated Dirichlet learnable for that `matrix_cat`
matrix with that transition as its sole source. The compiled member rejects
external `set_params` writes. Use `change_hazard=0` to declare stationary
structural zeros with matching zero concentrations. The [joint event](../derivations/D03-gaussian-mixtures.md#d039-joint-transition-and-regression-credit)
uses the normalized predicted column, holds its pre-reading score fixed,
and stages the informative counts and centered plant statistics on one
learner copy. Both must succeed before the carried state advances.
With a parameter clock, use the published bank for each forecast. Fold into
the pending bank and publish each owner only on its learning boundary, even
when the boundary itself has no reading. Each pending owner occupies one
checkpoint slot. A retry after a failed solve or fold needs the same applied feedback.
A missing reading advances the boundary without adding either statistic.
For positive `change_hazard`, each eligible observation advances the
reset clock for all columns, including a reading with zero transition
credit. Dropouts, exclusions and repeated forecasts do not advance it.

Learned transitions normalize path log weights on device and persist them in
the execution dtype (float32 or float64). Frozen transitions retain host
float64 weights for checkpoint compatibility. Finite log weights retain
support even when exponentiation underflows. Mixture moments, centered accumulation and
Dirichlet counts use host float64. Component MNIW means and dense precision
and scale arrays keep their stored dtype when narrowing preserves the
update. Square-root precision updates retain working precision. Gaussian
boundary moments use the execution dtype.

For a `gaussian_switched_affine` planner, the declared regime selects both
the boundary mixture and the gain through equality. The agent conditions the
existing BP solve once per live regime before averaging command means with
the normalized [planning weights](../derivations/D05-hybrid-gfe-epistemics.md#d051c-one-context-across-a-planning-horizon).
The same selector can index any number of subsequent conditional dynamics
and a projected goal parent. A declared interval participates in every solve.
Each `last_conditional_plans` entry links the regime, log prior, log weight,
command and conditional `RunResult`. These transient results take one state
per supported regime. Only the requested command and its decision metadata
persist across restart. A failed solve leaves no partial list.
There is no general evidence bound. Each proposal reports its dispatch.

The filter uses the destination regime for the switched law. `control_port`
supplies `x1` in physical command order. The actual value enters its centered
joint record as a known coordinate with zero variance. Each path contributes
its posterior mass once, and a missing sensor reading contributes no count.
The next plan reads the latest published `component_mniw` parameters.
The last filter receipt retains at most one conditional state per supported
pair until the next tick. Inspection and checkpointing aggregate its signed
owners with the pair KL. Only these totals persist in the receipt. See [D3](../derivations/D03-gaussian-mixtures.md#d038-switched-affine-factors).

### Bounded Adaptive Control and Solver Dispatch

In [examples/adaptive_robot.py](../../examples/adaptive_robot.py), two-step planning couples a
shared learned affine plant with future range constraints, hard actuator boxes on equality
branches, and switching position sensors sending rank-one likelihoods ([D20](../derivations/D20-multiparent-gaussian-affine.md);
observed mixture outputs contribute evidence without latent whitening coordinates, while
missing rows restore predictive coordinates per batch member). Passing explicit
`fallback_solvers=("trust_region",)` to `Engine.run` permits pre-iteration fallback from
`compiled_trust_region` or `picard` onto the coupled host solver while preserving `DATA`,
masks, support, objective, and budget (numerical failures mid-solve never trigger solver
switches). `RunResult.solver_dispatch`, rolling decisions, Studio reports, and v6 checkpoints
record the requested solver, effective solver, approximation contract, and fallback reason
(`tests/test_adaptive_robot.py` also decomposes IMM history-merging error from planning
action-law projection error against full enumeration).

## 5. Factored Rollout Lowering (`cffg.models.factored`)

`build_factored_rollout` lowers multi-block declarations (`StateBlockSpec`, `CouplingSpec`,
`ObservationSpec`) into standard IR with zero compiler special cases:

1. **Cartesian selector products**: C-order products (`[P₁, ..., Pₙ, U, K', K]`, flattening
   `[P₁, ..., Pₙ, U]` into the selector axis) lower into left-deep chains of deterministic,
   exact-zero `transition_mixture` multipliers (`out = left * K_right + right`).
2. **Degree-two FFG wiring**: Every logical net with more than two endpoints lowers into a
   minimum-depth balanced tree of ternary `equality` factors.
3. **Epistemic dynamics tying**: Blocks with `epistemic_b` and `transition_counts` tie raw
   Dirichlet counts on future P-substituted GFE-TM slices with expected-log parameters on
   perception slices under one past-sourced `LearnableSpec`.
