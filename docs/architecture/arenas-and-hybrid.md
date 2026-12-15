[← Back to Architecture Index](README.md)

# Domain Arenas, Hybrid Nodes, and Parameter Edges

### 2b. Domain families and the Gaussian arena (cff-4e5z)

Variables carry a domain family: discrete (`cardinality: k`, one-hot) or
Gaussian (`dim: d`, a point in R^d). The two families get *separate arenas*
in one State pytree. Persistent storage is shape-segmented: discrete messages
are one flat `sum_slot K` log array, while Gaussian information-form messages
use flat `eta` (`sum_slot d`) and flattened `Lambda` (`sum_slot d²`) arrays.
Compiler prefix-offset tables map logical slots into each array, so one outlier
domain cannot pad every other edge. Products still add and the vacuous
Gaussian message is exactly zeros (half-edges and initialization are free).
Gaussian and scalar exponential-family equality cavities use the shared
`_cavities.sum_other_legs` exclusive prefix/suffix sums. They never add the
recipient's input before excluding it: total-minus-self would erase weak
information next to a strong recipient. Storage grows linearly with the
number of legs, with no regularization or change to the message equations.
Direct exclusion, exact vacuous inputs, float32/float64, 300-leg batching and
analytic Jacobians are checked in `tests/test_equality_cavities.py`.
The retained first-order controller in `tests/test_first_order_precision.py`
also checks exact-pass certification separately from posterior/energy accuracy.
Replacing only exclusive equality sums with total-minus-recipient recreates
the historical float32 failure: reverse-message rounding must not change its
outgoing cavity. Certificate thresholds remain unchanged. Independent dense
conditioning accounts for source covariance inversion before runtime casting;
the retained precision limits are recorded in `LIMITATIONS.md`.
Factor groups key on their full cardinality/dimension signature (`equality` is
polymorphic and routes by family); the VM gathers transient dense blocks only
to that group's local maximum and scatters exact segments back. Thus rule calls
retain static shapes without persistent model-wide padding. Design decisions
worth remembering:

- **Never invert an incoming precision.** All linear-Gaussian rules are
  derived (docstring of `cffg.gauss`) in forms whose only inversions are
  `noise + incoming` combinations — improper/partially-informative messages
  propagate exactly rather than through a lossy moment conversion.
- **Observations condition, they don't clamp.** A continuous δ-clamp has
  −∞ differential entropy and diverges the Bethe ledger, so a Gaussian DATA
  port compiles the likelihood node into an *observed* group taking the
  value (and a missing-mask) as runtime inputs. This keeps the continuous
  tree identity exact: BFE = −log p(bound observations), the Kalman tier's
  pinned test. Missing data contributes −H[mu_in], mirroring the discrete
  missing-data cancellation.
- **Interior Gaussian observations.** A DATA port on a Gaussian equality
  identifies one observed vector across the connected equality factors.
  Each adjacent built-in prior or affine conditional substitutes that value.
  Given `x=c`, the affine factor on `y` becomes `N(y; A c + b, V)`.
  Given both endpoints, its ledger contribution is the negative log density
  of `y` under that Gaussian. Priors retain the density of an observed point.
  Fixed coordinates drop out of local and edge entropy. The compiler shares
  one observation row among all incident roles. Clearing its mask restores
  ordinary messages. Flooding and the scheduled executors use the same local
  substitution, and the host marginal returns the point on every captured leg.
- **One damp knob.** Linear damping on (eta, Lambda) *is* log-space damping
  for Gaussians, so the engine's damp parameter acts uniformly across
  families.
- For resolved proper inputs, square invertible affine maps use QR of
  covariance roots for prediction. Partial inputs use the Gaussian likelihood
  on its supported directions. The affine node ledger evaluates
  `−H[q(x)] + E_x KL(q(y|x) || p(y|x))`, which gives the same local Bethe
  term while avoiding cancellation between state and process-noise moments.
- The Kalman test tier (`tests/test_kalman.py`) mirrors the HMM tier
  exactly: smoother parity, tree-identity FE, missing data, vmap batching.

### 2c. The exponential-family arena (cff-8s6a)

The third domain family (`ef: <family name>`) generalizes the pattern:
scalar EF edges carry natural-parameter messages in `ef_eta [n_efslots, 2]`,
where — as in the other two arenas — products add and vacuous is zeros.
DERIVATIONS.md D2 states the contract; `cffg/ef.py` is the NumPy table
(compile time, tests), `cffg/efrules.py` the jnp mirror (jitted step/BFE).
Adding a distribution is a table entry, not an engine change. Family names
come in two kinds: *message* families (gamma, beta) whose edges carry
beliefs, and *observation* families (poisson, bernoulli) whose edges are
conditioned DATA ports only — their unobserved predictives leave the
exponential family, so `poisson_obs`/`bernoulli_obs` compile exactly like
observed Gaussian nodes (constant conjugate increment + closed-form energy;
missing data drops the node). Conjugate BP is exact on EF subgraphs, so
beads (mean-field, P-substitution) on EF nodes are compile errors, and the
tree identity BFE = −log evidence is pinned to 1e-12 in
`tests/test_ef_engine.py`. Improper beliefs (e.g. the vacuous Gamma point)
make every ledger term +inf — loud by construction, never NaN.

Categorical, Dirichlet, and Gaussian now share this algebra through
`NATURAL_FAMILIES` / `JNATURAL_FAMILIES`: products route through natural
addition, moments come from log-partition gradients, and family methods own
the corresponding entropy/energy algebra. Their shape-specialized storage is
deliberately unchanged: categorical log vectors and Dirichlet
concentration/count segments remain in the discrete arena, while Gaussian
`(eta, Lambda)` pairs remain in the Gaussian arena. `rules.py`, `learn.py`,
and `gauss.py` are adapters onto the family entries, so structure hashes,
schedules, and serialized layouts do not move.

### 2d. Hybrid discrete-continuous nodes (cff-pksr)

`gaussian_mixture(_linear)` factors straddle two arenas: Gaussian out/in
edges, a discrete selector edge (`MixGroupPlan` carries slot tables into
both). Inference is assumed-density: mixture messages on Gaussian edges are
collapsed by moment matching with the direction-dependent weights derived
in DERIVATIONS.md D3 (backward collapse must rebuild the per-component
scales the scale-free message convention drops); selector messages and node
energies are exact for the held beliefs. The reported BFE is a documented
lower bound (LIMITATIONS S1d). The switching-KF test tier holds the engine
to an *independent* numpy implementation of the same rules (tight) and to
exhaustive regime-sequence enumeration (measured gap with headroom — never
pretending assumed-density equals exact). Observed mixture outputs are a
compile error in v1; emissions route through plain `gaussian_linear` nodes.

`Engine.plan_hybrid(state)` reads one supported chain from live parameters
and bound Gaussian DATA via `hybrid_goal_chain`. Both ordinary Engine
schedules use this host planning API. The serialized template supplies the
factors, selectors and observation roles. The automatic dispatcher counts supported paths from the live
selector priors and stops counting once the enumeration cap is exceeded.
It enumerates up to 64 paths when they fit the budget. Above this threshold
it uses the paired solver for shared dynamics and exact enumeration for
switching dynamics within the path budget (default 4,096). Dispatch and
paired admission use the same live-label comparison of A and Q.

For shared per-stage transition matrices and covariances, `hybrid_goal_innovations`
prepares Gaussian innovation terms and `hybrid_goal_paired` minimizes the
D3.6 variational objective with a first-order Markov distribution over actions
by default. For clique widths three and four, `hybrid_goal_cliques` conditions
the innovation moments and backward costs on the suffix of live action labels.
Successive cliques share their separator marginal.
It returns named marginals, adjacent pairs, an absolute variational score and
a convergence status. Work per sweep is linear in horizon at fixed dimensions.
Paired admission rejects action-dependent A or Q within a stage. The exact
method also handles those dynamics. `hybrid_goal_likelihood` carries square-root
residuals and their log scales through normalized transitions. `hybrid_goal_planning` sums supported
path weights under an explicit cap and returns exact marginals and log evidence.
Both methods produce detached host readouts. Engine state and its iterative
message ledger are separate from these planning results.
[Paired derivation](../derivations/D03-gaussian-mixtures.md#d36-adjacent-action-pairs-for-shared-affine-dynamics)
and [exact derivation](../derivations/D03-gaussian-mixtures.md#d34-exact-backward-likelihoods-for-switching-affine-chains).

`mixg._collapse` owns an internal `CollapseResult` with numerical validity.
It checks supported weights, actual computed component moments, the collapsed
covariance and the final information-form output. Exact-zero components are
masked before moment arithmetic, not after a potentially overflowing product.
All three mixture-message directions consume checked outputs. Known
non-normalizable components retain the vacuous initialization fallback;
arithmetic failure after admission emits nonfinite messages so ordinary
execution diagnostics identify the factor. Safe inverse placeholders inside
moment collapse are never accepted messages. `gaussian_components.py` owns
linear-mixture component admission: retained Schur eigenvalues certify forward
rank, a cancellation-aware generating-factor test certifies backward rank
before Gram reconstruction, and actual computed covariance/precision
intermediates carry separate validity. It does not tighten the shared Gaussian
propriety predicate or regularize the model. Independent moment, rank and
derivative anchors are in `tests/test_mixture_collapse.py` and
`tests/test_mixture_rank.py`.

`mixture_evidence.py` owns relative component scores shared by both Gaussian
mixture selector updates, node-energy responsibilities and learning statistics.
Proper inputs use centered predictive integration; improper inputs retain the
integrable-joint formula, including its component-dependent Jacobians. Absolute
partitions remain separate for backward mass reconstruction. D3 derives the
centering and its nondifferentiated common anchor; `tests/test_mixture_evidence.py`
checks overlap oracles and gradients. This does not change forward/predictive
weights or the normalized-component envelope of backward collapse.

The public learning boundary reads the same D3 local belief, not separately
reported endpoint marginals. `Engine.gaussian_node_stats` exposes each soft
selector responsibility and responsibility-weighted component moments; for a
linear mixture these are augmented `(Syy, Syx, Sxx)` statistics ready for one
MNIW update. Exact selector zeros therefore produce exact zero weighted
statistics. For a prior mixture, `centered_mixtures=True` selects the
responsibility, unweighted posterior mean and within-component covariance.
It has the same output shapes and byte count as the raw representation.
This choice is local to the readout. Both use the same cavities and selector
evidence. A zero-weight component with valid Gaussian parameters retains its
conditional moments and contributes zero evidence to learning.
The separate `Engine.gaussian_mixture_predictives` boundary reads
the factor-to-`out` cavity: selector plus Gaussian input for a linear mixture,
but never the message facing `out`. It reports component moments and their
moment-matched collapse. Both boundaries are derived reads of `State`, store
nothing in the arena, and return `proper=False` with shape-preserving NaNs when
the required local Gaussian belief is not normalized.

A P-substitution bead on the hybrid node's `out` role changes that boundary:
when the output faces a fixed Gaussian goal, the compiler absorbs both factors
into `HybridGfePlan`. `cffg.hybrid_gfe` solves the D5 fixed point over the
selector with the shared gauge-reduced/backtracked simplex Newton core, writes
the moment-matched predictive on the substituted Gaussian edge, and leaves the
Gaussian state edge on the existing D3 BP/collapse rule. Its direct `G-hat`
ledger term lower-bounds the exact substituted objective. The O(K²)
Hershey–Olsen sandwich and H(rho) cap are computed only by
`Engine.hybrid_gfe_diagnostics`, not during ordinary inference or scoring.

`recurrence_link(out, in, drive)` is the recurrent hybrid primitive used on
the rSLDS path. For each previous regime it stores `K - 1` source-specific
stick logits, with `weights[K,K-1,d]` and `offsets[K,K-1]`, rather than a
dense transition tensor over a discretized continuous state. A dedicated
`RecurrencePlan` carries the two categorical slot tables and Gaussian slot
table into both arenas. The compiler also derives connected ordinary
categorical components around recurrence factors and records whether each is
acyclic. This metadata authorizes an exact structured-chain claim only for an
acyclic component; a loop retains ordinary local Bethe semantics.

`cffg.recurrence` applies D9's hybrid rule. The current Gaussian moments give
one bounded expected-log pair potential through the coordinate-optimal
Pólya–Gamma/Jaakkola–Jordan auxiliary. Log-space sum-product sends messages
through both categorical roles and owns one source/destination pair belief.
That same pair supplies the at-risk and signed-success masses for the Gaussian
drive message. The recurrence node energy uses the pair entropy, the expected
bounded potential, and the Gaussian entropy; ordinary categorical and
Gaussian edge corrections retain their existing ledger ownership. With a
fixed drive, the categorical result is exact on an acyclic component. With an
uncertain drive, the JJ potential remains a lower bound and the node energy
remains a conservative upper bound. Exact categorical zeros remain exact,
improper Gaussian beliefs are loud, and one unfused categorical pass costs
`O(P K²)` work and transient pair memory for `P` factors without allocating a
`K³` transition tensor. Flooding batches that pass synchronously. The mixed
schedule runs the same recurrence coordinate before conditionally refreshing
ordinary BP islands; recurrence fusion is an optional execution optimization,
not a second pair or energy owner. The sweep, BFE, and public readout
deterministically rematerialize the pair from current cavities and drive
moments; no pair array is independently persisted.

`Engine.recurrence_pair_beliefs` exposes the normalized factor-local pair with
source rows and destination columns, both marginals, literal support, direct
Gaussian drive moments, and propriety. `gaussian_node_stats` includes the same
record. The direct covariance prevents recurrence learning from recovering a
small covariance by subtracting two large, nearly equal moments.
`Engine.recurrence_weight_stats` derives its at-risk, signed-success, linear,
and quadratic rows from that pair: it checks factor-local probability,
covariance, parameter, logit-second, and finite-output predicates and emits
additive Gaussian natural statistics for augmented `[R; r]`. The Gaussian
message and coefficient learning therefore share D9.12's masses without a
singleton-product fallback. Its diagnostic scalars identify the failed
predicate and its dtype-scaled bound. The generic
`pg_weights/recurrence_link` learning pairing pools those statistics into
`conj.PGWeights` outside JIT and rolls its posterior mean into the next trial.
The default coefficient arrays have source, gate and augmented drive-coordinate
axes. A shared or permuted owner layout stores one vector per owner. The
serialized mapping assigns each source and gate to its coefficient vector.
Role-bearing addresses write separate weights and offsets.

The public `rslds` builder passes its declared `RecurrenceTree` and
`RecurrenceOwners` to the recurrence factors. `fit_rslds` checks this layout
against the initializer and prior. JSON preserves signed branch roles and leaf
labels, and the learned bundle restores the same parameter owners and state.
`test_rslds_topology_workflow.py` exercises the public fixed model, serialized
models and observation-only fit. The independent benchmark scorer replays
training observations with the fitted point parameters in a particle filter,
then scores each new observation before conditioning on it.

`cffg.models.rslds` is the end-to-end composition boundary. Its serialized
template uses one `recurrence_link(z[t+1], z[t], x[t])`, a
`gaussian_mixture_linear` dynamics node selected by `z[t+1]`, and a shared
`gaussian_linear` emission per slice. Four serialized `LearnableSpec`s own the
initial-regime Dirichlet, component-MNIW dynamics, PG recurrence block, and
tied emission MNIW. Their statistic suppliers come from explicit `sources` or
shared blob references. Factor spelling and sorted factor order have no
learning meaning; the factor-renaming regression changes every name and
retains all four posterior values. The continuous initial-state mean and
covariance are deliberately not learnable: they remain fixed outputs of the
initializer.

Two host cadences deliberately share that assembly through `Learnables`.
`RSLDSLearning` remains a compatibility facade for the historical
initial-regime, dynamics, and recurrence boundary; its distinct-trial
`update`, checkpoint, and installation operations delegate to a restricted
runtime and leave the historical fixed emission unchanged. A freshly
constructed facade labels its recurrence block as an unlearned prior;
`update`, fitted posteriors, and checkpoint restore carry the current D9
structured-pair statistic identity. `fit_rslds` owns a
single observed sequence: `PCAARHMMInitializer` fixes an observation-derived
PCA coordinate system and an initial regime order; each outer coordinate
constructs all four posteriors from immutable priors, calls
`Learnables.replace`, and writes them atomically. Thus an outer iteration
cannot count the same sequence as a new trial or expose a partly replaced
coordinate.

Both cadences install point rollovers through role-bearing addresses into a
fresh observation-bound state. The compiled engine and every runtime shape
stay fixed. A finite inner `budget_exhausted` result may trigger a bounded
restart from that same fresh state. Each retry doubles the update fraction
while it remains a convex natural-parameter blend; this changes the route but
not the fixed point, support, schedule, tolerance, or FE certificate. A
non-finite, infeasible, or diverged attempt never retries. After the last
parameter write on an exhausted cadence, the same bounded schedule runs a
terminal hidden-state solve, so the returned state and point parameters agree.
On convergence, the second qualifying map instead returns the coordinate it
just evaluated: its hidden-state beliefs, installed runtime parameters, and
learned posteriors already agree, and the map's unchecked proposal is not
installed. The cadence rejects an engine with functional `mu3` groups before
running: it has no explicit key and particle-reuse contract with which to make
two stochastic attempts comparable.

`RSLDSFitResult.phases` is the evidence boundary for this host schedule. It
records each attempt's damping, public and recurrence status, iteration count,
FE and message-delta tails, Gaussian-belief propriety, finite-state check, and
parameter scales before and after replacement. Every phase explicitly names
its evaluated, proposed, installed, certified, and returned coordinates; it
also retains proposed scales when a converged phase discards an unchecked
proposal. Inner Bethe free energy remains the engine convergence signal. The
outer loop's status authority is the maximum scale-normalized residual over the
normalized initial-regime potential and the dynamics, recurrence, and emission
values proposed by one complete runtime map. It requires two consecutive maps
at or below the configured tolerance for `converged`. The first installs its
proposal; the second certifies and returns its evaluated coordinate. A rebound
resets the consecutive-hit count. Exhaustion terminal-solves the last installed
coordinate, while inner and non-finite failures propagate their status without
installing a malformed proposal. Each map also retains the historical mixed
posterior/reporting residual and a transition-probability residual on fixed
latent probes derived from the observations and their initializer. Those two
views diagnose representation or functional disagreement but do not select
status. None of the three views makes a scalar outer-objective claim.

The fit boundary remains deliberately small and model-owned:

| Responsibility | Owner | Classification and evidence |
| --- | --- | --- |
| Serialized topology, tied blobs, statistic sources | `cffg.models.rslds` | rSLDS-specific: it names recurrence, mixture dynamics, emissions, and data ports. |
| PCA/ARHMM initialization and continuous initial-state prior | `cffg.models.rslds_init` | rSLDS-specific: it fixes latent coordinates and regime labels from observation pairs. |
| Posterior accumulation/replacement, rollover, atomic writes, checkpoints | `cffg.learn.Learnables` | Reusable: ordinary Gaussian declared-learning fixtures and rSLDS exercise the same public operations. |
| Observation-port binding and result construction | `cffg.models.rslds_fit` | rSLDS-specific: the public result separates recurrence status, inner FE, and outer residual. |
| Attempt evidence | `cffg.models.rslds_fit` | rSLDS-specific: it inspects recurrence status and Gaussian/mixture belief propriety through an explicit wrapper. |
| Named coordinate residual and certification decision | `cffg.models.coordinate_fit` | Reusable evidence and identity primitives: they compare model-owned named blocks, apply the consecutive-hit rule, and keep an unchecked proposal distinct from its evaluated parent. |
| Runtime and transition-function coordinate views | `cffg.models.rslds_coordinate` | rSLDS-specific: it projects learned values into installed semantics and evaluates a truth-free observation-derived transition probe. |
| Status-gated run, identical-state retry, runtime-map certificate, terminal solve | `cffg.models.rslds_fit` | The model-owned loop supplies rSLDS parameter views and returns the coordinate selected by the shared decision primitive. The remaining retry and terminal-solve policy stays here until a non-switching production fitter proves the same interface and parity. |

No shared fitting framework is introduced on that last row merely from one
client. Ordinary non-switching Gaussian models already prove the shared
declared-learning operations directly; they do not yet prove rSLDS phase or
retry policy as a reusable abstraction.

D11's singleton-boundary candidate fails to convey externally inferred
regime/state association. D12 accepts the explicitly approximate
`hybrid-regime-ec-v1` mathematical contract: alternating recurrence/dynamics
regions share hybrid regime-conditioned moments, with an equivalent grouped
Gaussian evaluator and explicit identity adapters for ordinary ports. Each
region owns its labeled entropy and factor energies; hybrid and ordinary
separator corrections follow actual declared incidences. Signed quotient
messages require proper aggregate and tilted beliefs. The temporal
counterexample in D12.7 limits the exactness claim even at zero EC residual.

Production remains D9. `experiments/hybrid_separator.py` is an unbound NumPy
derivation anchor, not a second runtime route. The Derived component coordinate
row inventories the implementation: cff-k6g5 owns serialized declarations and
identity; cff-ffsg owns local JAX mathematics; cff-7sw5 owns bounded compiler
plans; cff-f3jz owns execution, joint solver status, and the ledger; cff-czdq owns
learning/readout/persistence semantics; cff-kul2 owns public composition and
execution parity. cff-ulbz supplies the explicitly selected D11.14 EC binding
where exterior mixture ports remain; internal affine switching dynamics uses
D12.3's elimination and does not need a D3 port. Existing D3 collapse-first
messages are not assumed stationary for EC. No production selection, API,
learned-statistic meaning, or checkpoint version changed in this derivation.

### 2f. In-graph Dirichlet parameter edges (cff-fr5c)

`FactorSpec.param_edges` is executable for `categorical`, `matrix_cat`, and
`transition_mixture` likelihoods under an explicit mean-field constraint.
The parameter edge faces one `dirichlet` prior factor; its schema-1
`VariableSpec.cardinality` is the flattened table size, while the likelihood's
structural cardinalities recover the canonical concentration shape `[K]`,
`[K_out,K_in]`, or `[U,K_out,K_in]`. A missing/improper prior, a shape mismatch,
or an unconstrained latent use is a compile error. Exact BP is intentionally
not approximated: its likelihood-to-table message is a mixture, not
Dirichlet-closed (DERIVATIONS D6a).

The derived `DirichletGroupPlan` reuses flat message storage but keeps
parameter slots out of categorical normalization, support, decoding, and the
ordinary edge-entropy ledger. The two parameter slots pack positive prior
concentrations and nonnegative fractional counts, not `alpha-1`; summing them
recovers the posterior without losing sparse float32 concentrations to
cancellation at one. Structural messages consume `E[log theta]`. Runtime
counts remain derived state, so JSON and `.cffgz` reconstruct the arena solely
from template constraints, `param_edges`, and prior blobs.
`Engine.dirichlet_marginals` exposes concentrations, means, expected logs, and
propriety.

The VFE implementation combines the prior node, likelihood node, and
parameter-edge entropy correction algebraically before evaluating hostile
sparse inputs. At the coordinate update this is the stable beta-function
ratio from D6a; a literal decomposition remains tested on small models. This
conjugate path is the proper base posterior for `mu3(A)`, not a representation
of `mu3` itself.

### 2g. Learned goal parameter edges (cff-gjjk)

A P-substituted goal-observation composite may replace its fixed categorical
goal blob with a `statistic` parameter edge facing a proper Dirichlet prior.
The mean-field bead on the goal and
`goal_uncertainty=dirichlet` on the P-substitution make that coordinate
explicit in serialized structure. `GfePlan` owns each local predictive update
because the categorical goal node and substituted observation edge are absorbed
into one composite; it is not also compiled as an ordinary
`DirichletGroupPlan`. An immutable `GoalParameterPlan` owns the shared goal
coordinate independently of those shape-batched composites.

Each future member emits `n_t=Abar_t zbar_t`. Members whose priors read the
same blob name form one owner across all compatible shape groups and use
`alpha=alpha0+sum_t n_t`; their state message consumes `E[log c]`. Equal numeric
priors with different blob names remain independent. The owner records original
group rows, carrier edges, and prior/count slots; existing `GfePlan.goal_*`
metadata remains a per-group compatibility view, not the pooling authority.
`goal_parameters.py` derives these owners without moving addresses or adding
runtime state. The sweep computes all predictions from pre-sweep counts, pools
each original member once, and copies the result to all carrier slots before
damping. The outer solver charts each shared message side once and broadcasts
trial coordinates to its aliases; aliases are included in the chart cache key.

The complete stable ledger charges the shared parameter term once, not once
per member or shape group. Away from a fixed point it retains the D6c.5
expected-log correction using freshly recomputed predictions, not stored
predictive messages. Global owners enter the schedule fingerprint. No template,
bundle, or checkpoint schema changes are needed: recompilation reconstructs the
owners from existing references. Runtime rollover is
explicit: `goal_prior_updates` reads a converged trial, and
`with_goal_priors` accepts it only on a fresh state. `RollingAgent` stages
planning output and commits it once at `reset_episode`, with current/pending
hyperparameters checkpointed separately.
