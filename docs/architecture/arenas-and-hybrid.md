[← Back to Architecture Index](README.md)

# Domain Arenas, Hybrid Nodes, and Parameter Edges

`State` partitions message storage into three natural-parameter arenas—discrete, Gaussian
information-form, and scalar exponential-family—indexed by prefix-offset slot tables so
outlier dimensions never pad the entire graph. Cross-arena hybrid factors
(`gaussian_mixture`, `recurrence_link`, `HybridGfePlan`) and specialized Dirichlet/goal
parameter edges bridge these arenas with explicit moment-collapse, pair-region, and
single-owner ledger contracts.

## 1. The Three Natural-Parameter Arenas

Categorical, Dirichlet, Gaussian, and scalar exponential-family distributions share one
exponential-family algebra (`NATURAL_FAMILIES` in NumPy, `JNATURAL_FAMILIES` in JAX, with
`kernels/rules.py`, `vm/learn.py`, and `kernels/gauss.py` acting as adapters): message products add in natural
coordinates, vacuous messages are exact zeros, and moments/entropies derive from
log-partition gradients while preserving shape-specialized storage.

| Arena | `VariableSpec` domain | Flat `State` storage | Group batching & cavity rule |
|---|---|---|---|
| Discrete | `cardinality: K` | `sum_slot K` log-probabilities (plus positive concentration/count pairs for Dirichlet parameter slots) | Factor groups key on full cardinality tuples, gather locally to group max, and scatter exact segments back (`equality` routes polymorphically by family). |
| Gaussian | `dim: d` ($\mathbb{R}^d$) | Information form: `eta` `[sum_slot d]` and flattened `Lambda` `[sum_slot d²]` (`cffg.kernels.gauss`) | Exclusive equality cavities use `_cavities.sum_other_legs` prefix/suffix sums in $O(\text{legs})$ storage, preventing total-minus-self float32 cancellation (`tests/test_equality_cavities.py`, `tests/test_first_order_precision.py`). |
| Exponential Family | `ef: <family>` | `ef_eta` `[n_efslots, 2]` (`cffg/ef.py` NumPy table, `cffg/efrules.py` JAX mirror; D2) | Same exclusive equality cavities; conjugate BP is exact (tree $\text{BFE} = -\log Z$ pinned to $10^{-12}$ in `tests/test_ef_engine.py`). |

### Gaussian Arena Invariants (`cffg.kernels.gauss`, `tests/test_kalman.py`)

- **Never invert an incoming precision alone**: Linear-Gaussian rules invert only
  `noise + incoming` combinations so vacuous and partially informative messages propagate
  losslessly. Proper predictions through square invertible maps use QR of covariance roots;
  partial inputs evaluate the Gaussian likelihood on supported directions.
- **Observations condition rather than δ-clamp**: Continuous δ-clamps have $-\infty$
  differential entropy. Terminating Gaussian `PortRole.DATA` ports lower into conditioned
  likelihood groups taking `(value, missing_mask)` at runtime, keeping the Kalman tree
  identity $\text{BFE} = -\log p(\text{obs})$ exact (missing data contributes $-H[\mu_{\text{in}}]$).
- **Interior Gaussian equality observations**: A `DATA` port on a Gaussian equality hub
  shares one observation row across all incident roles, substituting $x = c$ into adjacent
  priors and affine conditionals ($\mathcal{N}(y; Ac + b, V)$), charging negative log
  density when both endpoints are observed, dropping fixed coordinates from entropy, and
  restoring ordinary messages when unmasked.
- **Cancellation-free affine ledger & uniform damping**: Affine node energy evaluates
  $-H[q(x)] + \mathbb{E}_x \mathrm{KL}(q(y \mid x) \,\|\, p(y \mid x))$ to avoid
  state/process-noise moment cancellation. Linear blending on $(\eta, \Lambda)$ equals
  log-space Gaussian damping.

### Exponential-Family Arena Invariants (`cffg/ef.py`, `cffg/efrules.py`)

- **Message vs. observation families**: Message families (`gamma`, `beta`) carry edge
  beliefs. Observation families (`poisson`, `bernoulli` $\to$ `poisson_obs`, `bernoulli_obs`)
  terminate `DATA` ports only (constant conjugate natural increment + closed-form energy;
  missing data drops the node) because their unobserved predictives leave the exponential
  family.
- **Strict admissibility**: Mean-field and P-substitution beads on EF factors fail
  compilation. Improper beliefs (e.g., vacuous Gamma points) evaluate to $+\infty$ energy
  by construction, never `NaN`.

## 2. Hybrid Discrete-Continuous Nodes

```mermaid
flowchart LR
    Zprev["z[t] (Discrete Arena)"] --> REC["recurrence_link (D9 Pair Region)"]
    Xprev["x[t] (Gaussian Arena)"] --> REC
    REC --> Znext["z[t+1] (Discrete Selector)"]
    Xprev --> MIX["gaussian_mixture_linear (D3 Collapse)"]
    Znext --> MIX
    MIX --> Xnext["x[t+1] (Gaussian Arena)"]
    Xnext --> EM["gaussian_linear / HybridGfePlan (D5)"]
```

### Assumed-Density Gaussian Mixtures (`MixGroupPlan`, `kernels/mixg.py`, [D3](../derivations/D03-gaussian-mixtures.md))

`gaussian_mixture` and `gaussian_mixture_linear` straddle Gaussian `out`/`in` slots and a
discrete selector slot. Direct `DATA` outputs evaluate point observations with absolute
branch densities, while missing rows integrate to one, preserve the forward predictive, and
contribute zero emission counts. Outgoing Gaussian messages collapse mixtures via moment
matching with direction-dependent weights (rebuilding per-component scales on backward
collapse), while selector messages and held-belief node energies are exact; collapsing
outgoing messages before multiplying facing beliefs yields an approximate BFE that can fall
on either side of $-\log p(y)$ (`tests/test_mixg.py`, `tests/test_mixture_rank.py`).

- **Collapse & generator rank guards**: `mixg._collapse` (`CollapseResult`) masks exact-zero
  components before moment arithmetic, limits vacuous fallback to non-normalizable initial
  components, and emits non-finite messages on post-admission failure
  (`tests/test_mixture_collapse.py`). `kernels/gaussian_projection.py` projects out the
  image of the free coordinates before integrating the finite covariance, for both
  ordinary and mixture predictions. `kernels/gaussian_components.py` and `vm/mixture_rank.py`
  test cancellation-aware backward generator rank before forming a rounded Gram matrix,
  using pivoted QR to preserve source rank through process
  noise (missing observations, empty output cavities, and state-independent likelihoods
  remain neutral; `tests/test_mixture_rank.py`).
- **Shared backward subspaces & stationary `UNSUPPORTED` check**: When all live regimes
  inform a common nonzero backward range, `mixture_subspace.common_subspace` scales columns
  across live transitions, normalizes rows, and selects independent input coordinates via
  pivoted QR, weighting components by their scales and projected log-partitions before
  lifting matched moments back (incompatible live ranges cannot share one normalized
  projection). At stationarity, `run_results.check_mixtures` checks final opposing cavities
  using the same noise-adjusted linear term (`dropped_linear_term` when a tilt lies outside
  propagated precision), blocking action with `RunStatus.UNSUPPORTED` (`mixture_backward`
  diagnostic) on unresolved rank or dropped informative directions while preserving the
  trace, selector evidence, and FE.
- **Shared relative evidence**: `kernels/mixture_evidence.py` computes selector scores for message
  updates, node-energy responsibilities, and learning statistics (centered predictive
  integration for proper inputs; integrable-joint with component Jacobians for improper
  inputs; `tests/test_mixture_evidence.py`).
- **Public readouts**: `Engine.gaussian_node_stats` exposes soft responsibilities and
  responsibility-weighted MNIW `(Syy, Syx, Sxx)` statistics (`centered_mixtures=True`
  returns unweighted posterior means and within-component covariances for prior mixtures).
  `Engine.gaussian_mixture_predictives` reads the factor-to-`out` cavity; both return
  `proper=False` with shape-preserving `NaN`s when unnormalized.

### Exact conditional forests

`Engine.separator_cost()` collapses categorical equality legs, identifies each Gaussian
component's selectors and plans min-fill elimination without allocating any joint table.
`Engine.condition_discrete(state, budget=...)` reads current factor parameters, DATA and
clamps through the same discrete input extraction as tree MAP.

| Preflight field | Meaning |
| --- | --- |
| `local_solves` | Sum of component selector products, before hard exclusions |
| `max_clique`, `peak_cells` | Largest bag width and largest discrete table size, including requested discrete output |
| `table_work` | Estimated calibration cell visits including both passes and local projections |
| `peak_bytes` | Estimated numeric payload of tables, labels, Gaussian message buffers and readouts at eight bytes per value, excluding Python objects and XLA workspace |
| `flat_assignments`, `bottleneck` | Global label product for comparison and a limiting clique or continuous component |

An integer budget caps both `local_solves` and `peak_cells` independently.
For separate limits use `cffg.vm.separator.SeparatorBudget(local_solves, table_work, peak_bytes)`.
Budget failure returns `BUDGET_EXHAUSTED` before building the tables or Gaussian program.

`vm/junction.py` calibrates Boolean support first, then log potentials on the same
tree. `vm/separator.py` batches components with equal supported row counts, selecting
each factor's parameters at its own local labels. The derived two-pass arena
preserves Gaussian addresses, tap rows and owners with no serialized state.

`conditional_stats` holds one table per component. Its `variables` name the discrete
classes, `rows` maps supported label tuples to conditional moments, centered node
statistics and ledger, and `log_weights` is the local posterior. A budgeted
`joint_query` adds the requested variables and incident selectors to a fresh bag,
reuses all Gaussian solutions and charges only its own work and output.
Mixed queries condition the Gaussian blocks on each discrete cell in caller order.
See the [joint account](../derivations/D03-gaussian-mixtures.md#d037-bounded-discrete-conditioning).

### Hybrid Chain Goal Planning (`Engine.plan`, `Engine.plan_hybrid`, [D3](../derivations/D03-gaussian-mixtures.md))

`Engine.plan(state, action_edges=...)` and `RollingAgent` selector windows share live
switching-chain extraction over `Engine.plan_hybrid(state)` (`Learnables.write` dynamics
mirrors included), checking live selector support and dynamics afresh on every call without
reading or mutating learner counts. Only topological ineligibility routes `Engine.plan`
automatically to ordinary `Engine.run` (`evidence_bound=None`), whereas post-learning path
budget overflows fail closed unless `allow_budget_fallback=True` explicitly opts into
unbounded BP under the same observations. `hybrid_goal_chain` traces transition outputs
through equality trees to separate a unique state prior from terminal preferences,
integrating serial projection noise into observation-coordinate preferences alongside bound
Gaussian `DATA` (missing readings contribute unit likelihood; ambiguous priors, disconnected
factors, and `P_SUBSTITUTION` are rejected).

- **Automatic path-count dispatch**: Counts live supported selector paths up to the
  enumeration cap. Chains with $\le 64$ paths enumerate exactly; larger chains dispatch to
  the paired variational solver when $(A, Q)$ are shared across live actions within a
  stage, or exact enumeration up to the path budget (default 4,096) for switching $(A, Q)$.
- **Paired vs. exact solvers**: `hybrid_goal_innovations` + `hybrid_goal_paired` (or
  `hybrid_goal_cliques` for clique widths 3–4, sharing separator marginals in $O(T)$ work
  per sweep) minimize the D3 Markov action objective. `hybrid_goal_likelihood` +
  `hybrid_goal_planning` propagate square-root residuals and log scales for exact marginals
  and log evidence.

### Hybrid GFE (`HybridGfePlan`, `cffg.kernels.hybrid_gfe`, D5)

`P_SUBSTITUTION` on a mixture output absorbs its facing `gaussian` or
`gaussian_linear` preference. `HybridGfePlan` holds the output and optional
state, then the live parent if present. Its name distinguishes terminal,
factorized and coupled layouts. A factorized preference reads the previous
output prediction. All layouts store the moment-matched prediction, return
a vacuous state site and charge the prediction entropy once.

`Engine.hybrid_gfe_diagnostics` reports the binary shared-covariance enclosure
or general collapse sandwich, preference risk and conditional parent entropy.
`Engine.fe_breakdown` separates the signed components of the absorbed owner.
The parent edge carries the ordinary entropy correction.
See [D05.1b](../derivations/D05-hybrid-gfe-epistemics.md#d051b-interior-predictions-with-a-live-gaussian-preference)
for signed Gaussian sites and the limits of moment consistency.

### Structured Recurrence Links (`RecurrencePlan`, `cffg.kernels.recurrence`, D9)

`recurrence_link(out, in, drive)` couples source-specific stick-breaking regime transitions
(`weights[K, K-1, d]`, `offsets[K, K-1]`, or tree/owner layouts via `RecurrenceTree` and
`RecurrenceOwners`) to a Gaussian `drive` in $O(P K^2)$ work and transient memory without
allocating a $K^3$ transition tensor.

- **Pólya–Gamma / Jaakkola–Jordan pair region**: Current Gaussian moments define a bounded
  expected-log `(source, destination)` pair potential. Log-space sum-product emits both
  categorical messages and rematerializes the pair belief on demand to supply at-risk and
  signed-success masses for the Gaussian drive message and node energy (exact on acyclic
  categorical components under fixed drive; conservative upper-bound energy under uncertain
  drive).
- **Direct-covariance statistics & EC separator contract**: `Engine.recurrence_pair_beliefs`
  and `Engine.recurrence_weight_stats` expose the normalized pair, direct Gaussian
  covariance (avoiding catastrophic moment subtraction), and predicate-checked `[R; r]`
  statistics for `conj.PGWeights`. [D12](../derivations/D12-hybrid-separators.md) specifies
  the `hybrid-regime-ec-v1` expectation-consistent regime-conditioned separator contract.
  Default rSLDS execution uses D9.

### Hybrid separator kernel

When the continuous state helps determine the next regime, the association between the state and the current regime matters. Use [`HybridChain`](../../src/cffg/kernels/hybrid_chain.py) for this D12 coordinate. The [worked comparisons](../../tests/test_hybrid_chain.py) include a short chain whose stationary solution differs from path enumeration.

| Input | Axes and ownership |
|---|---|
| `sites` | One `Natural(constant, linear, precision)` per time and regime. The log potential is $a+h^T x-x^T Jx/2$. Use literal $-\infty$ to exclude a label. |
| `matrix, bias, covariance` | One affine Gaussian channel per transition and destination. The arriving label selects the dynamics. |
| `log_transition` | Additive pair log potentials in **source, destination** order. For pure recurrent switching supply zeros. |
| `Gate(weights, offsets)` | Optional source-indexed logistic sticks. The final label takes all preceding failures. |
| `active(steps, regimes, width)` | Slice leading live coordinates out of reserved storage before solving. The kernel traces only the active shapes. |

```python
from cffg.kernels.hybrid_chain import Gate, HybridChain
from cffg.vm.separator import solve_hybrid

chain = HybridChain(sites, matrix, bias, noise, log_pairs, Gate(weights, offsets))
result = solve_hybrid(chain)
solution = result.require_converged()
pair = solution.evaluation.regions
```

The [kernel](../../src/cffg/kernels/hybrid_separator.py) carries a full conditional covariance over each pair of consecutive states. `pair.log_mass` preserves finite tails beyond probability underflow. A Gaussian or categorical adapter projects the complete tilt before dividing by the ordinary incoming message. A signed message is legal when all active tilted distributions and separators are proper.

| Diagnostic | Interpretation |
|---|---|
| `jj_bound` | The local logistic term uses a Jaakkola–Jordan bound. Supplying `fixed_xi` holds the squared auxiliary fixed. Its reported residual then measures the discrepancy from refitting. |
| `history_projection` | At internal separators, histories ending in the same label share one moment-matched Gaussian. Even exact local gates cannot undo that loss. |
| `ledger` | At convergence, count each region and site once and add the internal separator entropy. Only the local gate carries a bound direction. The global objective has no evidence bound. |
| `status` | Backtrack on residuals with a separate free-energy stability check. A damped step may use a decaying reference over one chain traversal so backward messages can reach the source. Empty support, improper active combinations and exhausted budgets are distinct failures. Failed solves have no certified ledger. |

See the [cold CPU measurements](../../notes/benchmarks/schedules-and-colony.md#9-hybrid-separators). The same scan runs inside [composed graphs](../../tests/test_recurrent_regions.py).

Use `ConstraintSpec(ConstraintKind.HYBRID, gate_name)` to keep the association between a regime and its continuous state in `Engine.run`. Unmarked links retain D9. Exact `condition_discrete` dispatch is separate.

| Boundary | Contract |
|---|---|
| Transition | Mark each ordered-stick `recurrence_link` on the chain. Its destination selects a unique `gaussian_mixture_linear` or `gaussian_switched_affine` driven by the same latent state through equality. Bind extra inputs through `DATA`. |
| Evidence | Read the opposing categorical message at each boundary. A clamp or DELTA constraint on any equality sibling conditions the same regime. Gaussian equalities sum exterior natural parameters directly to include priors on the first flooding sweep. |
| Neighbors | Ordinary factors may share the continuous state. Each region projects the full tilt before dividing out its incoming cavity. A signed quotient is valid when the active combinations are proper. |
| Rolling | Pair a `gaussian_mixture` prior with its unique categorical source and final state edge via a `JOINT` `CarrySpec`. `run_tick` and `RollingAgent.from_engine` carry log masses and conditional moments together per plate member. Paired bundles resolve their named copies before validating posterior and command bindings. |
| Credit | Use source-conditioned pair moments for PG and destination-conditioned regression moments for MNIW. Trace actual readings back to their generating transitions. Forecast-only branches and retries earn zero new counts. |
| Prediction | `gaussian_mixture_predictives` refits a forward cavity with the selector retained and the continuous output withheld. Later readings in that chain cannot set the local PG bound. |
| Diagnostics | `Engine.objective_contract` discloses `approximate=True` and `evidence_bound=None`. Improper regions expose NaN statistics with literal support masks. The solver rejects ambiguous cuts and joint EC with adaptive or GFE outer solves. |

Matrix-transition filters and switched posterior readouts share the Engine member path with `Colony`. `Learnables` pools weighted records before one commit.

### Planning a shared command

Use `Engine.plan` when a single physical input must work across uncertain regimes. For each row of `candidates` (shape `[choices, coordinates]`), the engine binds that same vector to every named Gaussian `DATA` input edge before inference. The comparison uses the complete converged free energy, including terminal preferences once.

```python
decision = engine.plan(state, action_edges="u", candidates=[[-1.], [0.], [1.]])
decision.result.require_converged()
command, scores = decision.command, decision.scores
```

| Question | Contract |
|---|---|
| What wins? | Lowest score in the supplied grid. Within `64 * eps * max(1, abs(minimum))` of it, choose the lexicographically smallest physical vector. Scores stay in input order. D12 uses approximate inference. There is no claim about controls between rows. |
| What if a solve fails? | A proven impossibility scores `+inf`. A failed live solve or no feasible row yields no command. Check `status` before acting. |
| How do I replan? | Pass the current `cursor`, any scheduled `learner` and keyed `options` to score the next clocked primitive at the declared action port. Trials install the carried prior and consume no tick or reading. Commit the actual execution via `run_tick`. |
| What happens without candidates? | Ordinary Gaussian planning returns posterior moments. Switched paired control preserves its conditional posterior mean, which can differ from the [best common action](../../tests/test_preventive_actions.py). |

## 3. rSLDS Composition and Coordinate Fitting (`cffg.models.rslds`)

`cffg.models.rslds` wires `recurrence_link(z[t+1], z[t], x[t])`, `gaussian_mixture_linear`
dynamics, and a tied `gaussian_linear` emission per slice with four `LearnableSpec`s:
initial-regime Dirichlet, component-MNIW dynamics, PG recurrence weights, and tied emission
MNIW (`tests/test_rslds_topology_workflow.py`). Continuous initial-state moments stay fixed
at the output of `PCAARHMMInitializer`.

| Responsibility | Module owner | Contract |
|---|---|---|
| Topology & tied statistic sources | `cffg.models.rslds` | Declares recurrence, mixture dynamics, shared emissions, and `DATA` ports; learning binds via explicit `sources`/blobs independent of factor naming. |
| Observation-derived initialization | `cffg.models.rslds_init` | `PCAARHMMInitializer` fits PCA and emission variance on observed rows only, interpolating gaps and extending nearest endpoints to seed initial dynamics while keeping every tick in the graph (`g_mask=0` and zero emission counts on missing rows; partial vector masks fail before initialization). |
| Atomic posterior updates & rollover | `cffg.vm.learn.Learnables` | `RSLDSLearning` provides multi-trial online `accumulate` compatibility (fixed emission); `fit_rslds` runs single-sequence `Learnables.replace` from immutable priors. |
| Coordinate residual & certification | `cffg.models.coordinate_fit`, `rslds_coordinate` | Measures scale-normalized runtime-map residuals (plus diagnostic posterior and latent transition-probe views); requires two consecutive maps $\le \text{tol}$ to certify the evaluated coordinate without installing its unchecked proposal. |
| Retry loop, terminal solve & evidence | `cffg.models.rslds_fit` | Doubles convex damping on finite `budget_exhausted` restarts from fresh state, runs a terminal hidden-state solve on exhaustion, rejects stochastic `mu3` engines, and records per-attempt provenance in `RSLDSFitResult.phases`. |

## 4. In-Graph Dirichlet and Shared Goal Parameter Edges

### Dirichlet Parameter Edges (`FactorSpec.param_edges`, `DirichletGroupPlan`, D6a)

`param_edges` executes on `categorical`, `matrix_cat`, and `transition_mixture` likelihoods
under an explicit `MEAN_FIELD` bead facing one `dirichlet` prior (unconstrained BP fails
compilation because the likelihood message is a non-closed mixture). `DirichletGroupPlan`
packs positive prior concentrations and nonnegative fractional counts in two slots—avoiding
$\alpha - 1$ float32 cancellation near 1—excludes parameter slots from categorical
normalization/support/entropy, combines prior + likelihood + edge entropy via D6a's stable
beta-function ratio, and exposes `Engine.dirichlet_marginals`.

A prior may feed a tree of equalities. Every branch must terminate at a parameter
role with the same table shape and output axis. The compiler orients the tree
from the prior factor and records a `ParameterPool` with all carrier slots and
reader rows. Independent prior factors can reuse the same initial counts blob.

Flooding and mixed schedules pool raw statistics from the previous structural
beliefs before updating any reader. One outer count coordinate changes every
alias while the prior remains fixed. The ledger recomputes statistics at the
evaluated state, retaining one combined parameter contribution on the first
reader and the structural entropy of every reader. This also applies to damped
steps and trial coordinates. See [D6a](../derivations/D06a-vmp-dirichlet-edges.md).

### Shared Learned Goal Parameter Edges (`GoalParameterPlan`, `compiler/goal_parameters.py`, D6c)

When a P-substituted goal-observation composite declares `goal_uncertainty=dirichlet` with
a `MEAN_FIELD` goal `statistic` edge, `GfePlan` absorbs the goal locally while an immutable
`GoalParameterPlan` coordinates pooling across all shape groups sharing the same serialized
prior blob name:

- **Synchronous pooling & chart aliasing**: Each sweep computes $n_t = \bar{A}_t \bar{z}_t$
  from pre-sweep counts, pools $\alpha = \alpha_0 + \sum_t n_t$ once per contributor, and
  broadcasts counts to all carrier slots before damping (outer-solver charts map each
  shared side once and broadcast trial coordinates to aliases).
- **Single-owner ledger & trial rollover**: `goal_parameters.shared_goal_energy` charges
  one Dirichlet term per owner, retaining D6c.5's freshly recomputed off-fixed-point
  expected-log correction (`tests/test_shared_goals.py`). `goal_prior_updates` reads
  converged trials and `StateLifecycle.with_goal_priors` installs them on fresh states
  (`RollingAgent` commits pending goal updates at `reset_episode`).
