[← Back to Architecture Index](README.md)

# Executable Factor Registration (`cffg.kernels`)

### 2e. Executable factor registration (`cffg.kernels`)

A `FactorKernel` declares everything the compiler, VM, ledger, and
serialization need to run one factor type: the structural `FactorType`,
per-role edge-family pins, parameter schema and packing, message update,
node energy, observation conditioning (tag plus validator), applicable
constraint modes, and optional readouts. The compiler and engine dispatch
from the registry — a kernel-backed factor type has no type-string branch in
either module, and `tests/test_kernels.py` proves it by registering a new
conjugate observation factor (exponential draws of a gamma rate) from test
code, running it against a hand-computed evidence oracle, and asserting the
central sources never name the type.

Registration is loud and demanding by design. `register_kernel` refuses a
kernel without a `HostileInputs` declaration (the numerical-robustness
checklist: sparse support, improper messages, float32, uncomfortable scale),
a namespaced impl id, or a MAJOR.MINOR.PATCH version. Serialized templates
record `(impl, version)` for external kernels, so loading a template whose
implementation is absent fails at load time and names what to install;
a registered kernel with the wrong identity or MAJOR version is refused too.

Each kernel contains exactly one typed arena binding in `kernel_bindings.py`.
`EFBinding` preserves the original scalar natural-parameter contract and its
legacy constructor. `DiscreteBinding` owns ordinary `categorical`,
`matrix_cat`, and `transition_mixture` execution, including mean-field rules.
Its ordered roles get cardinalities from the template. BP consumes padded
opposite-side cavities; VMP consumes normalized `(q, log_q)` per role from
both facing messages. Mode-specific message, node-energy and optional
readout callbacks use the same inputs and named parameter snapshot.

`GaussianBinding` owns Gaussian priors and ordinary/conditioned linear
factors. Callbacks receive local information-form blocks, named parameters,
ordered dimensions, and the optional observed-role index/value/mask. Every
structural role is retained, including the cavity predictive on a DATA
role. `GaussianConditioning` declares the legal role and its host validator;
the internal `gaussian_linear_obs` label is only a lowering of the serialized
`gaussian_linear` identity. External conditioning may use any declared role,
not necessarily the first. For missing data, callbacks marginalize that role:
the linear likelihood retains its negative input-belief entropy term, while
a joint Gaussian can retain a nonconstant marginal factor.

Gaussian `statistics` callbacks feed `gaussian_node_stats`; optional `readout`
callbacks feed `kernel_readouts`. Host sufficient-statistic evaluation keeps
its existing operation order and learning schemas, including cross-covariance,
propriety and missing-row masks. It is separate from JAX message/energy
callbacks; registration does not imply a new conjugate-learning family.

`FactorSpec.function` is an optional, immutable `FunctionSpec`: a namespaced
mean implementation, required semantic version, JSON configuration, and
`linearization` or `sigma_point` method. It contains no arrays or executable
objects. Core validation, editing, JSON, hashing, scoping, and plates preserve
it without importing JAX. `mean_functions.py` resolves its host registration;
the installed version must share its major version and meet its minimum
version. Missing implementations fail on loading. Numeric parameters and
positive noise covariance retain ordinary blob ownership and bundle storage.

`GaussianBinding.configure` specializes a binding from this declaration and
incident dimensions before source-shape inference. Registry snapshots retain
the resulting binding by factor name. Grouping includes the canonical function
declaration; members with equal configuration share a group while their
`theta` and noise precision `W` retain separate leading rows. Configuration
changes therefore cannot alias parameter addresses. Named writes use existing
parameter ownership and covariance validation. `nonlinear.py` owns both local
approximations, tilted moments, replacement sites, and normalized node energy
(DERIVATIONS D13); `nonlinear_kernels.py` owns configured shape/packing and
batched callbacks. The nonlinear factor's structural roles are `out,in` and
its numeric parameter roles are `parameters,cov`. No conjugate-learning family
is implied by the statistic callback.

`neural_schema.py` declares `cffg.mean.mlp` through the same mean registry.
Layer widths include input and output; hidden activation is `tanh` or
`identity`, and the output is affine. Every layer packs its row-major matrix
then bias. The architecture validator and shape/work declarations import no
JAX. `neural.py` evaluates dynamic flat weights and initializes them from an
explicit JAX key. No Equinox module or Python callable is serialized.
The compiled nonlinear binding therefore retains ordinary `member_of` blob
tying, covariance guards, objective labels and both scheduling routes.
`Estimate.declared_work` carries per-member network counts plus member count,
separately from exact persistent bytes and backend cost analysis.

An iterative Gaussian binding is excluded from directed exact nodes in
`schedule.py`. Its neighbors may still form exact batch/scan islands; the
mixed synchronous phase executes the adaptive group through the same
`execute_gaussian` callback used by flooding. `ExecutionDelta` carries local
residual/status facts through that route. `Engine.run` and `Colony.run` select
the existing matrix-free outer trust solver for any such binding. Approximation
coefficients are rebuilt inside its complete residual map, including JVP/VJP
derivatives.
`fixed_point.RootProgram` owns the shared chart decoding, forest
reconstruction, complete update, residual and raw energy composition. Its
typed `RootContext` keeps parameters, observations, masks and hard values
dynamic. `OuterKernelProvider` builds its cached trust and diagnostic kernels
from this program, so training uses the same equations.
`implicit.py` differentiates the complete root and raw energy with a matrix-free
transposed solve (DERIVATIONS D14). Its result exposes a gradient only after
fresh root and original-adjoint residual certificates. A `MeanImplementation`
advertises differentiable point parameters with `point_trainable=True`. The
configured Gaussian binding carries this declaration into factor selection.
`trainable.py` owns one coordinate per parameter blob element and differentiable
injection into all tied readers. Each packed parameter group receives its tied
rows in one operation. The forward solver builds the current Gaussian chart
metrics in equal-dimension batches, preserving the edge and slot order.
`MeanTrainer` and its compatible
`NeuralTrainer` name share the version 1 optimizer checkpoint.
`FixedPointDifferentiator` reuses a fixed coordinate metric across training
updates while passing all numerical context dynamically. `training.py` owns
full-batch Adam state and applies only certified gradients. Its versioned
`neural_artifacts.py` checkpoint binds the original model/initialization, data,
settings, dtype, target layout, moments and step count before publishing a
restored immutable state. It has no owned stochastic/data-position state.
Point exports use the ordinary bundle owner; conjugate learning is separate.
`amortization.py` learns an affine map of declared polynomial observation
features into selected Gaussian coordinates. One certified reference fixes
the chart for every target and proposal. It preserves all other message
arenas, parameters, observations and masks, checks proper candidate beliefs
and local updates, and delegates final root certification to `Engine.run`.
Its versioned artifact contains the feature and coordinate schemas,
normalizers, trained output layer and numeric reference. Host proposal
admission wraps a JAX/vmap-compatible recognition map. No particles or
importance-weight semantics are implied.
The dimensionless Gaussian chart uses unit residual weights;
initially satisfied equations do not acquire artificially large weights.
Failed auxiliary proposals clear their acceleration history before any
least-squares solve. The solver certifies finite surrogate change and full
fixed-point residual, and reports rejected trials and exhausted budgets.

`ObjectiveLedger.metadata`, exposed through `Engine.objective_metadata`, labels
each Gaussian node's energy convention; `Engine.objective_contract` labels
the whole energy as approximate when adaptive terms are present. These terms claim only
frozen-coefficient stationarity and no established nonlinear evidence bound.
Node readouts carry `proper`, method-independent moment fields, and local
failure codes. The estimator counts persistent `theta` and `W` alongside all
Gaussian arena arrays; coefficients and solver workspace are temporary.
Persistent storage is linear in factor count and quadratic in incident
Gaussian dimension, plus the declared mean parameter vectors. Existing XLA
cost-analysis/calibration limitations remain separate from exact byte counts.
`test_nonlinear_rules`, `test_nonlinear_schema`, and `test_nonlinear_engine`
cover the local, transport, and solver contracts. See DERIVATIONS D13.

`examples/cstr_planning.py` owns the shared reconstructed reactor mean and
source-model builder; the investigation wrapper keeps the original wide-prior
inputs. The builder returns a `Template`, external arrays and separate DATA
bindings. Its `FunctionSpec` names a locally installed trusted implementation;
`install_mean()` must precede `load_bundle()`, which resolves and compiles it.
No callback or compiled arena is serialized. The explicitly declared narrow
prior, current observations and two-step topology are a new finite-physics
candidate, not a reconstruction of missing incident settings. Integration
tests use the solver's frozen chart and actual reconstructed update/energy,
independent dense affine conditioning and DOP853 integration of solved cavity
point clouds. `test_cstr_envelope.py` carries the declared dtype/schedule/noise
checks; long grids and warm-start solves are opt-in slow tests. Approximation,
clipping and tested inputs belong to the nonlinear scope entry in LIMITATIONS.

`ParameterSpec` supplies serialized shape inference and optional writable
packed-row metadata. The packer declares every output key; the compiler
checks keys, shapes and member axes. Existing built-ins keep their bare
group-name parameter addresses and transition-table axis order. External
keys normally occupy `group:key` addresses. Nonlinear/joint packs can omit
direct-write addresses and reconstruct through compilation. Internal plan
aliases and duplicate parameter addresses are rejected before runtime values
can be overwritten. Declared covariance parameters use the named-write
validator in their source dtype before the compiler widens them for packing.
The declared
log-potential accessor owns ordinary discrete support checks, BP joint
beliefs and decoded assignment scoring. Max-product does not report BFE.

`runtime_types.py` owns pure State, result and termination-code declarations.
`engine.py` preserves its existing public type exports, and `outer.py`
re-exports the same `OuterTerminationReason` enum. This leaf imports no engine
or numerical solver. Field schemas, enum values and the top-level facade's
export list are unchanged; checkpoint data remains arrays and explicit metadata,
not serialized Python classes.

`iteration_types.py` defines the internal `IterationOutcome`, a typed reason
and fixed-shape `StepFacts`/`TerminationFacts` array records. An unchecked
finite/support predicate is distinct from a false predicate. Outcome traces
are immutable host arrays that retain Python-float precision even when JAX
x64 is disabled; the public boundary converts them to Python tuples.

`compiled_iteration.py` runs deterministic flooding, colored and mixed
schedules on device. Engine supplies the scheduled sweep, optional forest
prime and belief-energy kernel. Each soft or hard phase uses a `lax.while_loop`.
Its carry records the current messages, performed count, last defined energy,
residual, local failure and bounded delta/energy traces. The initial finite
and exact-support checks precede priming. Hardening begins with a fresh energy
comparison. At max-product stationarity, the public decoded-assignment objective
certifies each stationary phase on the host. This preserves NumPy's tie handling
when a rounded probability decides feasibility. `iteration.py` handles functional
updates and supplies the host reference used in parity tests.

`run_results.py` is the public status/result authority for all three run
strategies. Its `finalize_iteration`, `finalize_exact` and `finalize_outer`
functions validate their distinct terminal evidence and construct `RunResult`.
Ordinary initial rejection retains `NOT_RUN`, including in explicit
legacy-Picard GFE calls; valid zero-budget and later Picard results retain
their `LEGACY_PICARD` tag.
`test_iteration.py` protects the owner boundary, immutable/precision-preserving
traces, transformable facts and shared finalization; existing family and
failure tests remain the numerical authorities.

`exact_strategy.py:ExactRunStrategy` consumes only the fused exact schedule
unit, objective mode, finite-state predicate and objective callback. It returns
`ExactOutcome`: a logical execution count, immutable host traces and certificate
facts. Exact support rejection after propagation counts one execution even
though its delta trace is empty. A structural certificate can prove convergence
with `tol=None`; outer control intentionally retains its different meaning.

`outer_strategy.py:OuterTrustRegionStrategy` owns soft/hard phase budgets,
functional-coordinate cadence and accumulated solve diagnostics. It receives
`OuterStructure` (edges, shared-goal plans and segment offsets, without arena
parameters), hardening rows, eliminated slots, current schedule handles and
check/ledger/functional callbacks. It returns `OuterOutcome`, not a public
status. `outer.py` owns host trust-region control; `outer_chart.py` owns chart
geometry, `outer_coordinates.py` owns grouped compiled coordinate conversion,
and `outer_trust.py` owns compiled trust steps and root diagnostics.
For sum-product graphs with fixed categorical sensors, registered BP bindings
provide fixed-support sensitivity bounds. Exact Gaussian forest bindings can
participate when their slots have been eliminated. The certificate checks sensor parameters,
support and numerical bounds described in D7.6. Both controllers can then
return a candidate root without requesting an outer derivative kernel.
Other charts continue through the matrix-free root diagnostic.

The optional `compiled_trust_region` controller yields at fixed-chart phase
boundaries. `outer_batch.py` groups requests for the same kernel and returns
each reply to its originating solve. `outer_candidate.py` advances bounded
damped candidates. `outer_fixed.py` carries each member's accepted point,
radius, six-point acceleration history and work counters through a device
loop using the same matrix-free trust steps. Feasibility is invariant while
all reconstructed discrete supports and parameters stay fixed. A change
hands control back to the existing host policy, along with the last accepted
state and history. Support discovery, hardening and terminal certification
stay with that policy. The host rechecks the undamped map and ledger before
reporting a root. Group width and trace-buffer shape specialize JAX compilation.

`outer_kernels.py:OuterKernelProvider` owns a per-engine lazy derivative cache.
Its keys retain chart support, dtype, coordinate layout/aliases, hard-message
index dtypes/shapes/bytes, and numerical callback identity. Reference metrics
are dynamic `RootContext` leaves, fixed throughout one solve but replaceable
between solves without rebuilding a structural kernel. Chart bases,
observations, masks, current parameters and hard values are also passed afresh.
Coordinate programs group compatible vector/precision transforms and retain
only host NumPy metrics on charts, so first-use JIT cannot cache a tracer. The provider
does not capture an Engine; its schedule handles are refreshed through the
facade's existing instrumentation aliases. Cache creation timing and reported
compilation counts measure provider misses, not every JAX executable variant;
the runtime benchmark records both. These trusted process-local callables are
derived runtime artifacts, never serialized model or checkpoint data.

For default `Engine.run`, `directed_chain_plan.py` follows compiled Gaussian
role addresses from the prior to the terminal linear DATA emission. Each
intermediate equality must join exactly one prediction, one linear emission
and one outgoing Taylor transition. Positive noise, a proper prior and finite
local evaluations are runtime conditions. A registered mean supplies the
Jacobian and value at each current filtered input. `directed_chain.py` writes
forward predictions, backward likelihoods, equality cavities and predictive
DATA slots into the ordinary state. A partially observed state can carry
singular likelihood information on the backward pass.

`directed_chain_certificate.py` recomputes a synchronous map from the
candidate's actual slots, checks local joint propriety, and assembles all
node energies and interior-edge entropies at both the candidate and its raw
successor. It also checks the independent sequential Gaussian innovation
cost. Before reporting convergence the engine applies its compiled public
step to the same candidate, measures the scaled natural-coordinate residual,
and evaluates the production ledger on the candidate and that successor.
Both ledger values must agree with the innovation cost within tolerance and
with each other. The reported residual and energy come from this execution
check. A rejected numerical certificate costs one iteration. With budget
remaining, the coupled solver starts from the caller's original state.
`RunResult.directed_attempts` counts the attempt even after fallback.
`Engine.step`, explicit schedules and the fixed-point derivative use their
existing JAX programs. Colony applies the public host run separately to
each adaptive instance. No derived schedule data enters model serialization.

After budgeted startup on the coupled route, `adaptive_proposals.py` compiles bounded
Anderson proposals for Gaussian-only adaptive plans without functional updates.
Every map refreshes nonlinear coefficients in one fixed chart. Least-squares
rank guards affect proposal directions only, never message precisions. Invalid
trials backtrack toward a retained admissible point and never enter history.
Both raw and canonical successor energies must pass the full certificate;
`adaptive_runtime.py` repeats the original host residual/energy/domain checks
before acceptance. Otherwise the retained point enters trust inference with
the remaining budget. Proposal rounds, rejections, traces and map evaluations
are accounted for; at least eight budget units (or one eighth of the budget)
are reserved. Startup failures cannot enter this phase. This is an acceleration
heuristic, not a global convergence or same-basin guarantee.

Trust derivatives reuse the transpose of the linearized residual map. Collinear
candidate families share Jacobian products, and certified roots use diagnostic
gradients without an unnecessary Krylov solve. The objective, stopping criteria
and Gaussian factor formulas are unchanged. Training uses the same dynamic
metric `RootProgram`; its certificate retains canonical successor decoding.

`Engine.fe_breakdown(state)` traces the belief ledger with collection of
per-member terms enabled. Each row carries the owner kind, the compiled
factor/edge name or shared parameter identity, and its contribution in nats.
Rows follow ledger traversal and compiled member order. Scalar scoring and
the readout call the same mathematical kernels. The ordinary scalar route
keeps the original group reduction order. The optional readout compiles on
first use and returns immutable host records for one instance. Goal
Dirichlet parameters and prepared importance-sampled parameters contribute
once per shared owner. Discrete VMP combines the local Dirichlet parameter,
likelihood and parameter-edge terms in one stable region. A proven empty
support short-circuits both routes and appears as a single infinite support
row. Other nonfinite contributions retain their owner. The diagnostic
explains the existing objective. Predicting the value of a new observation
would require a separate calculation for each candidate DATA port.

`ledger.py:ObjectiveLedger` owns the two distinct objective operations.
`free_energy` retains the host checks in their original order: reject
max-product mode, require prepared functional state, reject proven empty
support with infinite FE, then evaluate the raw belief kernel. Engine supplies
its current check/readiness/evaluator handles, preserving instrumentation.
`assignment_energy` receives an already decoded discrete assignment and current
parameters; it neither decodes beliefs nor performs message updates.

`ledger.py:make_belief_energy` supplies the same raw BFE/GFE computation to
fused exact schedules, ordinary and outer convergence checks, and direct JAX
evaluation. `engine._make_bfe` remains a compatibility alias. The raw kernel
does not replace the host support/readiness checks; exact schedules retain
their fused support classification. `ledger_terms.py` gives each existing
specialized local-energy family an explicit adapter. Registered same-arena
terms still use their declared energy callbacks; legacy EF callback lookup
retains its trace-time behavior.

Local additions retain their order. The local GFE adapter recomputes predictive
statistics at the evaluated state, adds one term per shared learned-goal owner,
and adds one KL contribution per fixed functional parameter group. Interior
entropy corrections and P-substituted exclusions keep their compiled ownership
and multiplicity. Discrete delta hardening changes those beliefs; this move
does not add a separate delta energy. Mixture and recurrence approximation
labels, current-instance parameter/observation inputs, and objective formulas
are unchanged. Neither ledger module imports run-control or public agent code.

`readouts/` owns posterior and statistic adapters over current State and typed
read-only structural views. These protocols expose only the needed compiled
plans and addressing methods; Arena implements them without per-call copies.
The shared transport helpers accept the same message, Gaussian and observation
layout protocols, so readouts do not duplicate segment-index arithmetic.

| Readout surface | Owner |
| --- | --- |
| Categorical edge marginals, BP/VMP node beliefs and decoding | `readouts/discrete.py` |
| Predictive information between a categorical query and missing DATA ports | `readouts/sensing.py` |
| Dirichlet parameter/goal beliefs and next-trial prior readout | `readouts/parameters.py` |
| Gaussian marginals, node statistics and mixture predictives | `readouts/gaussian.py` |
| Recurrence pair beliefs and coefficient-learning statistics | `readouts/recurrence.py`, using the existing `cffg.recurrence` algebra |
| Exponential-family edge marginals | `readouts/exponential_family.py` |
| Hybrid GFE diagnostic channels | `readouts/hybrid.py`, using the existing D5 diagnostic rules |
| Optional declared kernel readouts | `readouts/registered.py` |
| Public readout value records and named readout dependencies | `readouts/types.py` |

The sensing readout uses the compiled incidence and port maps to find each
unique path from the query to a sensor. Each factor contributes its potential
and incoming messages from side branches. The two end messages complete the
joint. Summing over the internal categories in log space counts each factor
once. An equality factor carries one shared category across the path. A
component-wide support check accounts for conflicting observations on side
branches even when a failed solver has returned locally uniform messages.
The normalized joint gives the expected reduction in query entropy in nats.

Engine retains its public signatures, docstrings and value-type import aliases.
Its readout methods are delegates, with current public readout callbacks passed
where one readout depends on another. Goal readouts still use
`dirichlet_marginals`; Gaussian/recurrence learning statistics still use
`recurrence_pair_beliefs`; decoding still uses `marginals`. This preserves call
order and instrumentation without capturing an Engine inside a readout owner.
Categorical and Gaussian readout owners accept an ordered subset of names.
They validate the selection before reading numerical state and group work
by cardinality or dimension. Engine and Colony expose the same selection.
The full readout remains the default. Runtime DATA binding precomputes
observation slices per compiled structure, checks the partial input mapping
on the host and batches its updates to the immutable numerical state.

`with_goal_priors` is a state replacement, not a readout. Its implementation now
lives in `StateLifecycle`, retaining the fresh-trial count guard, prior-shape
and positivity checks, dtype conversion and atomic parameter replacement.
Functional diagnostics and epoch coordination remain in `Mu3Lifecycle`; they
are not duplicated by the readout extraction. Engine now only constructs and
connects owners, validates public controls, selects a run strategy and forwards
results. It implements no family rule, schedule algorithm, solver loop or
local objective/readout calculation. Compatibility exports for existing
transport helpers remain available alongside `_make_bfe`.

`lifecycle.py:StateLifecycle` owns initial array construction and DATA-port
binding over the immutable arena. It converts defaults at each call, so the
active JAX precision setting still determines newly initialized dtypes.
Binding returns a replacement State only after every observation succeeds;
`None` keeps the existing categorical-uniform or continuous-mask behavior.
Gaussian validators come from compiled bindings, while EF validator lookup
retains its existing bind-time behavior.

`mu3_lifecycle.py:Mu3Lifecycle` separately owns functional parameter defaults,
particle preparation, readiness checks, moment installation and diagnostics.
It receives immutable functional plans and latent-message indices, not the
arena. Its numerical State view contains only messages and parameters, and
current particle-budget/ESS settings are supplied at each call. Ordinary
models have no functional lifecycle instance. Epoch scoring carries complete
States opaquely through supplied preparation and run callbacks; the run
controller remains the authority for convergence. `Engine` preserves the
public methods as delegates. PRNG split order, parameter keys, observation
masks and checkpoint schemas are unchanged. `test_lifecycle.py` protects these
boundaries, precision/settings timing, atomic binding and epoch failure forwarding.

`execution/registered.py` owns the typed local-update boundary for registered
discrete, Gaussian and exponential-family plans. Flooding, batch stages,
generic registerized scans and fallback scans use these owners, including the
exponential-family equality and observed-message calls. Inputs are local
blocks and selected numeric parameters/observations, never a whole arena or
Engine. Transport retains its existing gather, prefetched carry and scatter.
`ExecutionDelta` is a JAX-compatible immutable record of outgoing blocks and
optional numerical solver facts; absent facts are not a convergence claim.
Exact support stays encoded in the outgoing blocks for downstream checks.
Nonlinear Gaussian updates additionally retain a per-member structured
`failure_reason` beside their existing residual/status. `failure_facts.py`
owns the run-local integer reason/phase record and deterministic reduction
helpers: chronology wins between updates, and stable model-local factor rank
breaks simultaneous failures. Structured reasons require a failed status;
vacuous successful updates are not failures. Non-finite output checks allow
categorical negative infinity as exact zero support, but not as a Gaussian
information coordinate. These auxiliary facts do not change convergence or
derivative calculations.

`gaussian_readiness.py` owns internal, nondifferentiated input-admission metadata:
existing proper Gaussian information, numerically compatible partial information,
or invalid/unresolved information. It never creates moments, changes messages,
or admits an invalid physical function. D13 defines its coordinate scaling,
range checks and numerical-resolution limit; `test_gaussian_readiness.py` checks
the contract. `execution/startup.py` consumes this metadata only through a
binding's optional `admission` capability. It freezes eligibility from every
outgoing site coordinate, carries run-local admission latches and guards each
member's callback with scalar control flow. Sequential batching of the complete
startup step keeps those guards effective under an outer vmap. Ordinary sweep,
energy and differentiated residual semantics stay strict.

`ScheduleProgram.startup` composes this guarded sweep with the ordinary flood
transport or mixed phase/island order. `outer_startup.py` controls one bounded
phase before `OuterTrustRegionStrategy`'s hard/soft trust solves. Every startup
sweep consumes the requested budget; no ledger evaluation or convergence claim
is made while an adaptive input or chart reference is pending. Startup never
reopens in ordinary trust maps or support restarts. Eligibility/latches are not
State fields or checkpoint data: a new run uses the explicit neutral-at-entry
convention, and established outgoing sites cannot be silently replaced.

`execution/failures.py` assigns ranks from all executing plans' serialized
member/prior names, not just parameter-bearing factors. Sweeps, propagation
and exact units append one `FailureFact` to their numerical outputs. Checks
inspect actual outgoing blocks in their destination dtype before scatter,
ignore categorical padding
and distinguish natural-parameter counts from log support. Separately owned
prior blocks retain their own factor names; a non-finite pooled shared-goal
count reports unknown ownership rather than inventing one contributor.
Flooding reduces simultaneous failures by rank, while ordered stages and
scan steps retain their first cause. Exact units distinguish propagation
from certification. Root/adjoint programs exclude these auxiliary facts from
differentiated message coordinates.

Ordinary iteration and Colony retain the first cause plus its logical
iteration in a fixed-shape `FailureAt`, without reading factor-level facts
back to the host each sweep. Exact control retains propagation/certification
facts. Public finalization decodes the record against the Engine's cached
name table once, producing an immutable `RunResult.failure` diagnostic.
Successful results omit it; unsuccessful global checks use explicit generic
reason codes and unknown factor ownership. Initialization and priming use
iteration zero; soft/hard message attempts share one-based numbering, and
functional failure can precede its numbered message attempt. Exact propagation
and certification both belong to iteration one.

Adaptive outer maps return auxiliary facts alongside numerical arrays, residual
and status. `outer_evidence.py` supports legacy numerical triples and translates
terminal attempt numbers through recursive support restarts and phase budgets.
Only terminal host decisions retain a map's evidence. Discovery advancement
expires priming evidence even when it consumes no logical iteration. A failed
current-map evaluation belongs to the next logical attempt; map-call counts
include derivative probes and are never diagnostic iteration numbers.
Reconstruction precedes soft/hard updates and retains its own phase. A failed
shadow or rejected trial cannot contaminate a recovered solve or an ordinary
iteration-budget result. Trust-region collapse retains the selected trial's
fact only if every trial at that step was invalid; otherwise ownership remains
unknown. Controller retries replace the preceding solve's evidence, and public
converged results always omit it. Derivative programs still consume only the
numerical message coordinates, with no provenance latch in traced functions.

Diagnostics are run-local rather than persisted inference state. Functional
agent checkpoint field whitelists and current/legacy versions are unchanged;
restored cached results have `failure=None`, including unsuccessful results.
Their statuses and saved numerical diagnostics remain authoritative. Fresh
runs regain provenance; restore never recomputes it or forces a cached rerun.

`execution/synchronous.py:make_sweep` owns the global synchronous transport.
It gathers every local input from the pre-sweep arrays, collects cross-domain
writes, pools shared-goal predictions once, and applies the existing damping,
log-zero flooring and delta hardening. The full and restricted mixed-phase
sweeps use the same constructor. Local factor calculations and parameter
selection remain with their existing execution owners; current constraint
values still come from `State.params`. `Engine` injects this factory into the
schedule program and contains no synchronous transport implementation.

`schedule.py` derives the deterministic declarative schedule. The independent
`schedule_program.py` owner validates the selected schedule and builds a
frozen `ScheduleProgram` record: flooding/iterative updates, optional priming and
forest reconstruction, directed propagation, and exact certification. The
program consumes the typed `ScheduledExecutors` collection plus the existing
`execution.synchronous.make_sweep` factory and free-energy callback. It owns ordering, damping
composition and transport, not parameter meanings, factor rules, ledger
formulas, outer elimination policy or public termination decisions.
`schedule_contracts.py` names those callable inputs and outputs. They are
trusted host handles, never serialized model or runtime-State data.

For an auto-colored graph, a hard categorical DATA binding can separate a tree
of structural equality nodes from the remaining factors. If removing the
observed hubs leaves a forest, the exact schedule sends evidence outward,
solves that forest, then returns likelihoods to each hub. Each run selects its
schedule from the external slots in the supplied state. Clearing a binding
restores the ordinary schedule. The full sweep still certifies the result.

The host arena owns variable names, member names and readout addresses.
`ArenaTables` packs numerical addresses and failure ranks into a device buffer.
The tight executor uses physical offsets for discrete messages. Its stage
operand contains the selected rows for each batch and the initial register
slots for chain scans. Array shapes, rule bindings and stage widths select
the scheduled program. Flooding and the scalar ledger each use their own
schedule-independent entry point. Scalar and batched iteration pass the same
tables through the loop. The outer solver also receives the chart indices,
support face, hardening indices and current metrics as operands.

With capacity reservation, assembly retains the host's original domains and
member addresses for learning, readout, and serialization. It groups compatible
dense log potentials and fixed GFE channels in domain buckets up to 16 states.
The parameter mapping presents active slices and passes capacity-sized banks
to JAX. Padded factor rows read valid parameters and carry negative failure
ranks. Their writes use discard addresses and the ledger masks their energies.
The GFE simplex solver excludes padded states from its normalization and pins
the gauge on the last real state in both the Newton solve and its derivative.
The outer chart masks unused coordinates and uses the active dimension for
numerical stopping scales.

Reserved directed schedules store a bounded stream of group selectors and
row indices. An instruction fires part of an independent depth or color
class. Tile width accounts for the size of the local dense potential.
`stage_unroll_limit` controls folding of consecutive equal-width batches
in tight execution. Numeric source selectors route chain inputs to a
prefetched message or the appropriate current or previous register.

`execution/transport.py` supplies shared shape-local gathers and scatters.
`execution/scans.py` owns registerized and flat scan execution.
`execution/hmm_scan.py` specializes sum-product stages with one shipped square
matrix group (transition plus DATA emission) and one ternary equality per slice.
It verifies both stage order and the source, role, column and delay of every
input. The recurrence calls the same role-wise matrix reductions and categorical
normalization as ordinary BP. It carries one state vector and writes seven
directed vectors per slice. Failures retain the first step, then the first
element and its lowest failing factor rank. Explicitly supplied executors,
replacement kernels and unsupported wiring use the generic scans.
Registerized scans still prefetch inputs, carry only cross-step local blocks
plus three scalar integer failure fields,
and scatter once after the scan; flat scans remain the fallback. EF parameter
prefetch uses the same selector as flooding. The execution support owner
evaluates factor support from local inputs; the schedule support check combines
it with edge support. Exact certification calls the supplied objective only
where the ledger is defined and returns residual/support facts for run control
to classify. Schedule kinds, fingerprints, numerical formulas and checkpoint
representations are unchanged. The boundary is exercised in
`test_schedule_program.py`; existing chain oracles, trace-reuse and local-carry
checks remain in `test_schedule.py` and the registered-kernel schedule tests.

`execution/cross_domain.py` owns mixture, structured-recurrence and precision
updates; `execution/composites.py` owns Dirichlet parameter edges and fixed,
transition and hybrid GFE composites. Named output records distinguish
categorical, Gaussian, parameter-count and predictive blocks. Parameter
selection lives in `execution/parameters.py`; categorical cavities remain
cavities, while recurrence-drive and precision VMP beliefs are assembled by
their local owners from the supplied edge sides.

The constraint owner accepts explicit numerical threshold/table arguments
selected from `State.params`. Family validation publishes their initial integer
arrays in `Arena.log_params`; `ConstraintPlan` retains only structural metadata
and a family-prefixed `parameter_key`. Updates, free energy, host feasibility
and decoded-assignment scoring all read the current instance's values. No
runtime consumer falls back to another instance's compiled defaults.

`execution/functional.py` separates the existing stationary and fixed-particle
importance calculations. Readiness, base-posterior checks, low-ESS policy and
moment installation belong to `Mu3Lifecycle`; `Engine` installs the returned
parameters in the complete State. Shared-goal contributors are
still pooled once after all local GFE updates and before damping. Objective
terms and their once-only parameter accounting are unchanged. The exact JAX
log-zero predicate lives in `execution/support.py`. Host finiteness and exact
edge/factor support checks live in `runtime_checks.py:StateChecks` and
`state_is_finite`. The checker keeps immutable edge-cardinality buckets and
reads each instance's current parameters; it never uses compiled constraint
defaults in place of runtime values. Public termination classification remains
outside these numerical checks.

`test_execution.py` checks registered local outputs with distinct runtime
inputs under jitted batching and the synchronous owner's dependency boundary.
`test_execution_specialized.py` checks the
explicit owners, preservation of numerical failure facts, and runtime
threshold/table arguments. Existing family tests remain the mathematical
authorities; these tests protect the execution boundary, not a new inference
approximation.

The owners delegate existing discrete/Gaussian mathematics to
`kernel_runtime.py`, which also retains the node-ledger/readout calls. It never
regathers the global arena; scan carry and persistent flat layout remain unchanged.
Outgoing-message, node-energy and potential shapes are checked by abstract
JAX evaluation during `compile_template`, after host grouping and packing;
no callback receives concrete values in this check. Structural registration
and serialization do not import numerical rules. External implementation
fixtures and independent enumeration live in `test_discrete_kernels.py`.
The Gaussian extension fixture uses three unequal roles and a conditioned
middle role; covariance-conditioning/KL oracles and custom conditioned scan
tests live in `test_gaussian_kernels.py` and `test_gaussian_kernel_schedules.py`.

Structural equality, Dirichlet parameter-edge plans, hard constraints and
GFE composites retain their separate plans. Multi-arena hybrid registration
remains outside the registration foundation, as do new nonlinear Gaussian
rules. The compiler and execution extractions preserve those explicit owners.

Compatibility policy (AC6, pre-1.0): the Python registration API
(`register_kernel`, the `FactorKernel` field set) is internal-unstable and
may change in minor releases while built-ins migrate. The serialized surface
— factor type names, the `kernels` manifest keys, and the loud-failure
guarantee — is stable from the first release that writes it. External
kernels must use their own impl-id namespace (`cffg.` is reserved) and bump
MAJOR whenever message/energy semantics or the parameter schema change.

#### Bounded factor extension paths

The public compiler and Engine are orchestration boundaries, not places to add
factor-type branches. A new ordinary factor using an existing discrete, Gaussian
or EF representation registers its declaration and callbacks in its own module.
Registration is a supported extension *path*, not a stable pre-1.0 Python API and
not permission to substitute a different variational rule for the same storage.

The matrix below names semantic owners. Shared source loading, assembly and
transport consume their declarations; those consumers do not rediscover which
factor a plan represents. A specialized plan is an explicit representation of
cross-domain, composite or structural semantics, never a fallback for an unknown
type. Unknown types fail admission.

| Extension class | Classification and structural lowering | Local execution | Objective and public readout |
| --- | --- | --- | --- |
| Ordinary discrete | `registered/capabilities.py` admits the declared modes; `registered/lowering.py` builds groups from `DiscreteBinding` | `execution/registered.execute_discrete` → `kernel_runtime.discrete_message` → selected BP/VMP callback | `kernel_runtime.discrete_energy` and the declared potential, assembled by `ledger`; `readouts/discrete.py` and `readouts/registered.py` |
| Ordinary Gaussian | Same registered owners, using `GaussianBinding` and its declared conditioned role | `execution/registered.execute_gaussian` → `kernel_runtime.gaussian_message` → binding callback | `kernel_runtime.gaussian_energy`, assembled by `ledger_terms.gaussian_energy`; binding statistics/readout through `readouts/gaussian.py` and `readouts/registered.py` |
| Scalar EF | Same registered owners, using `EFBinding` and edge-family pins | `execution/registered.execute_ef` → registered message callback; the legacy EF lookup timing is retained | Registered energy through `ledger_terms.ef_energy`; `readouts/exponential_family.py` and `readouts/registered.py` |
| Multi-arena `recurrence_link` | `specialized/discovery.py` claims the factor; `specialized/mixed.lower_recurrence` completes it with ordinary BP membership | `execution/cross_domain.execute_recurrence` → existing structured-recurrence rule | `ledger_terms.recurrence_energy`; `readouts/recurrence.py` uses the existing pair/statistic mathematics |
| Hybrid P-substitution composite | `specialized/discovery.py` claims mixture + facing goal; `specialized/composites.lower_hybrid_gfe` builds the composite | `execution/composites.execute_hybrid_gfe` → existing prior/linear hybrid-GFE rule | `ledger_terms.hybrid_gfe_energy`; `readouts/hybrid.py` reports the existing diagnostics |
| Hard constraint (`exactly_k` representative) | `specialized/discovery.py` admits the structural family; `specialized/constraints.lower_constraints` owns its draft and `resolve_constraint` validates its payload | `execution/constraints.execute_constraint` selects the existing combinatorial message rule | `ledger_terms.add_constraint_terms` selects the BFE term; `ledger.constraint_satisfied` scores a decoded assignment. Ordinary discrete posterior/decode needs no separate constraint readout. |

For specialized rows, classification and lowering are two explicit stages with
one owner each. `specialized/__init__.py` joins them into `CompositeOwnership`;
`assembly_checks.py` verifies this declaration instead of repeating classification.
Runtime parameter selection belongs to `execution/parameters.py`; flat and mixed
sweeps transport its values through `execution/synchronous.py`. Registered
directed schedules use the same local executors through `ScheduledExecutors`.

| Extension class | Accepted inference meaning; what the representation does **not** enable |
| --- | --- |
| Discrete | BP cavities with declared sum/max semirings; optional mean-field VMP consumes both-sided beliefs and supports sum mode only. Max uses the declared potential for assignment scoring, not BFE. No automatic P-substitution or moment matching. |
| Gaussian | Ordinary information-form BP, optionally conditioning one declared DATA role; sum mode. Declared Gaussian first/second-moment endpoints are exact for prior/linear bindings. No Gaussian mean-field, arbitrary nonlinear projection, or P-substitution supplied by registration. |
| EF | Declared conjugate natural-parameter messages and observation contract; shipped adapters use sum-mode BP. Capability admission uses the binding's declared constraints; adding a declaration alone cannot supply a missing rule or projection. |
| Recurrence | Existing categorical source/destination pair region and Gaussian drive belief, in sum mode; the D9 structured recurrence approximation and supported topology boundaries remain in force. No P-substitution on the recurrence factor. |
| Hybrid P-substitution | Existing fixed-goal exterior mixture prior/linear composite with an explicitly substituted output, in sum mode. Interior, arbitrary nonlinear and Gaussian-only variants are unsupported. |
| Hard constraint | Existing finite-domain support factor with sum/max reductions; no registered VMP/GFE callback is inferred. Delta hardening is a separate form-constraint mechanism, not this factor's energy. |

The following are review surfaces, not a demand to edit every listed consumer.
For an extension staying within an existing contract, verify the consumer and
reuse it. Change it only when the new declaration actually requires new behavior.

| Surface | Same-arena registration | Recurrence / hybrid composite / hard constraint |
| --- | --- | --- |
| Declarations and validation | External `FactorType` + binding; registry capability/role validation. No new entry in central type-name maps. | Explicit specialized discovery/lowering; change core declarations only for genuinely new serialized structure. |
| Initializer shape | `ParameterSpec` receives role sizes; `registered/requirements.py` declares source shapes. EF retains its existing scalar-prior fallback. | Family-owned shape intent in `specialized/discovery.py`; payload recipes in the lowerer. Hard-constraint threshold/table validation remains with `specialized/constraints.py`. |
| Arrays, files and precedence | `resolution/sources.py`: explicit array override → existing file → initializer; registered packer sees the complete resolved mapping. | Same source owner and precedence; `specialized/packing.py` or constraint validator interprets the family payload. No resolver factor-name branch. |
| Named parameter writes | `ParameterSpec` key/transform declarations → `registered/requirements.py` → `resolution/addresses.py` → `params.py`. A nonlinear pack without a direct-write declaration must recompile raw blobs. | Family declarations supply the same address resolver. Constraint numerical payloads live in each `State.params`; specialized learning-only carriers are not ordinary writable factor rows. |
| Learning addresses and statistics | Existing learning-family compatibility still applies; binding statistics do not create a new learning family. EF conjugate adapters are distinct from declared `LearnableSpec` families. | Recurrence uses its existing Pólya–Gamma weight statistics/addresses. The fixed-goal hybrid representative and hard-constraint representative have no learned parameter owner; new learning behavior needs its own derivation and address contract. |
| Objectives and ownership | One registered factor term, plus existing edge-entropy correction. Assignment potential is a distinct max capability. | Recurrence owns its pair-region term; hybrid absorbs its goal and excludes the substituted output entropy; constraint contributes once. The ownership map below identifies shared-parameter overlays. |
| Flooding and scheduling | Shared registered executors; `schedule.py` classifies topology and `schedule_program.py` transports local blocks. Keep direct/flat/registerized paths on one callback. | Explicit synchronous owners also serve the iterative phase of mixed schedules. These representatives are not automatically directed BP scan nodes. |
| Colony | Deterministic distinct-input instances share compiled structure; current arrays and active masks remain per instance. Exercise invalid/stopped-neighbor isolation. | The same deterministic batching contract applies. Functional mu3 uses an explicit key and fixed particles per instance; the host runs each stochastic solve and records its own status. |
| Persistent bytes and traces | Exact flat slots and declared parameter arrays; estimator counts State leaves. Existing discrete/Gaussian scan tests check bounded local carry, one final scatter and unchanged-shape trace reuse. | Multi-arena shapes remain explicit; constraint values are dynamic State leaves. No speedup or corrected XLA cost-analysis claim follows from this matrix; resource-estimator work remains separate. |
| Manifest and reconstruction | `kernels.manifest` stores external `(impl, version)` identities; trusted Python callbacks are installed locally, never serialized. JSON/CFFGZ reconstruct through sources and packers. | Shipped specialized plans reconstruct from the template and data, not a serialized callback or arena. A new serialized feature requires the IR/codec change path; there is no general multi-arena plugin ABI. |
| Checkpoint consumers | Existing runtime-State schemas and `_agent_checkpoint.py` remain the boundary. No schema change is required just for an additional factor under an existing binding; new state/learning fields do require one. | Existing recurrence/hybrid/constraint restoration and supported legacy decoders remain required evidence. `_constraint_checkpoint.py` owns the narrow legacy constraint-data reconstruction; general learning-resume support remains a separate roadmap. |
| Hostile inputs | Required declaration and executable sparse-support, improper-input, float32 and uncomfortable-scale cases. Representation alone never establishes robustness. | Preserve the existing family tests and loud failure statuses. Source ownership checks are numerical N/A: they add no message rule, solver, floor or inference loop. |

Composite ownership remains tied to original graph identities, not equal numeric
values or group names. These are the preservation authorities, not new scientific
validation:

| Plan/overlay | Original factors, exclusions and shared terms | Existing executable authority |
| --- | --- | --- |
| Recurrence | Executes the recurrence factor once; no facing prior/goal absorption and no GFE output exclusion. The pair-region objective remains D9. | `test_structured_recurrence_engine.py`, including fixed-drive chain, schedule parity, support and topology boundaries |
| Hybrid GFE | Executes the emission composite, absorbs its facing Gaussian goal, and excludes the substituted output from ordinary edge entropy. No second mixture plan is published. | `test_specialized.test_hybrid_and_dirichlet_exclusions_keep_their_distinct_meaning`; existing `test_hybrid_gfe.py` rule/engine authorities (D5) |
| Fixed categorical GFE | Absorbs the categorical goal and excludes only the substituted output; transition GFE instead keeps its facing factor and output entropy. | `test_specialized.test_fixed_goals_and_mu3_overlays_have_distinct_ownership` and `test_transition_gfe_retains_facing_factors_and_output_entropy` |
| Dirichlet parameter edge | Absorbs its prior; the carrier is a parameter edge, not a categorical entropy contribution. | `test_compiler_contracts.test_parameter_edges_have_count_slots_not_categorical_entropy` and parameter-edge analytic tests |
| Shared learned goal | One owner per serialized prior blob across shape groups; every contributor appears once. Equal arrays under different blob names stay independent. | `test_shared_goals.py` (D6c), `test_assembly.py` negative ownership cases |
| Functional mu3 | Overlay on GFE factors, not another factor execution. Tied future slices pool functional weights and contribute one shared KL term per parameter group. | `test_mu3.test_multiple_slices_add_functional_weights_and_parameter_ledger_once` (D6b); `test_ledger.py` off-coordinate KL case |
| Hard constraint | One execution and one local constraint energy; current threshold/table values feed updates, feasibility and assignment scoring. | `test_constraint_data.py`, `test_constraint_reconstruction.py`, existing combinatorial enumeration tests |

`test_extension_ownership.py` protects the cross-module boundaries: external
fixture names never appear in production sources, ordinary built-ins do not gain
a second type-selected numerical adapter, specialized rule/energy calls keep their
declared owners, and extracted owners neither import the facades nor form a cycle.
These are targeted regression checks, not a proof against every possible future
implementation. Existing external factor oracles, compiler/engine characterization,
Colony failure-isolation tests, and current/legacy reconstruction tests remain the
behavioral authority. The gate adds no new factor family, inference method,
performance threshold, paper-faithfulness claim or release-readiness promise.
