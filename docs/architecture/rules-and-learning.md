[← Back to Architecture Index](README.md)

# Message Rules, Learnables, and Rolling Boundaries

### 3. Message rule library (`cffg.rules`)

Discrete BP/VMP and EF factors use `FactorKernel` bindings. The discrete
built-in adapters reuse the numerical update and energy functions in this
module; the engine does not dispatch their type-name tables. Specialized
GFE composites have explicit update and ledger functions. The compiled plan
selects among these surfaces:

- **Standard rules**: sum-product (BP) and VMP for `Cat`, `Dir`, `TransitionMixture`
  (the TM node from Part I Appendix C), equality nodes, δ.
- **GFE rules** for the P-substituted goal-observation composite (Part II Fig. 5):
  conjugate Dirichlet message to learned goal statistics,
  softmax/Newton backward state message
  (Corollary 1 form, with a gauge-projected globalized Newton solve), and the
  optional importance-sampled functional log-message to A. The serialized
  `parameter_message=mu3_is_v1` constraint compiles to evaluator identity
  `cffg.mu3_is.v1`; the proper Dirichlet base posterior comes from the
  perception/VMP path. All weights are evaluated in log-space and sampling
  takes an explicit PRNG key.
- **GFE-TM rules** (cff-fk2u, beyond the papers): P-substitution on the
  transition node gives dynamics curiosity — the same Corollary-1 fixed point
  over the joint (state, action) simplex, with the downstream message in the
  goal prior's role. Its substituted interior edge emits the predictive
  cavity (so the two facing messages reconstruct q_w), while its ledger uses
  the node-local objective without the downstream Lagrange coupling. Formal
  derivation + plain-English companion in docs/DERIVATIONS.md D1.
- **Hybrid GFE rules** (D5): P-substitution on a
  `gaussian_mixture(_linear)` output facing a Gaussian goal solves the
  regime-selector fixed point, preserves D3 continuous messages, and reports
  the collapse-entropy optimistic bound plus its exact-channel sandwich.
- **Recurrent hybrid rules** (D9): source-specific stick-breaking transitions
  couple a structured source/destination pair to a Gaussian drive.
  Pólya–Gamma/JJ potentials feed log-space sum-product and pair-derived
  Gaussian information messages under flooding or the mixed schedule. The
  matching pair-region ledger records its conservative VFE bound direction;
  compiler component metadata limits exact-chain claims to acyclic ordinary
  categorical components.
- Every update path has a matching **local free-energy contribution** (average
  energy plus the appropriate entropy terms). `ledger.make_belief_energy` adds those node terms
  and the arena-derived edge-entropy corrections, so the global BFE/GFE follows
  the constrained Bethe ledger rather than a scoring shortcut.

#### 3b. Declared learnables and parameter addresses (`cffg.learn`, cff-x0sv, cff-6tek)

Parameter learning is a declaration, not agent code. A model names its
conjugate posteriors in `Template.learnables`; the compiler resolves each one
against the arena; `cffg.learn.Learnables` holds the hyperparameters and moves
them. Four rules define the contract:

1. **The unit of learning is a blob set, not a factor.** Blobs are how the IR
   already ties parameters — `build_rollout` names one `Bs` on every slice's
   transition, plates name one blob across every copy — so counts from every
   instance sharing a blob accumulate into one posterior. Parameter tying is
   what makes learning transfer across states, so the learnable has to be
   addressed at the thing that is tied. A learnable spans several blobs when
   one parameter is read in several forms (`A`/`Ac`) or when the family is
   joint over several (MNIW over a `gaussian_linear`'s matrix, offset, and
   covariance).

   The compiled form is `Arena.member_of[factor_name] -> MemberAddress`.
   Each frozen member address carries the serialized factor type and one
   frozen `ParameterAddress` per blob-backed role: `(role, blob, key, index,
   transform)`. The transform is `identity`, `probability_to_log`, or
   `covariance_to_precision`. This is a derived runtime index, never serialized.
   It covers the discrete factors, Gaussian priors and linear conditionals,
   Gaussian mixtures, recurrence links, and `gaussian_prec`. Plate expansion
   needs no special case because every grounded factor receives an address.
   `cffg.set_params` validates values in serialized form, fans one blob/role
   write out to every tied runtime row, and updates each stacked array once.
   Synthetic GFE members retain internal learning targets but are not public
   named-write entry points.

2. **Factor type fixes the sufficient statistic; family fixes the update.**
   The registry `cffg.learn.FAMILIES` maps a family name to a `Family`:
   `check` (compile-time admissibility), `stats` (engine readout → statistic),
   `fold` (statistic into hyperparameters), `rollover` (hyperparameters →
   what the rules consume), `raw` (→ what a counts target consumes), `mean`
   (→ the reporting readout), `semantic_identity`, `parameter_forms`, and
   `persistent_parameters` (checked target-role shapes → named persistent
   array schemas). `Dirichlet` serves the discrete vocabulary:
   `categorical` over `[K]`, `matrix_cat` over `[K_out, K_in]`,
   `transition_mixture` over `[U, K', K]`. `NIW` serves only
   `niw/gaussian`; ordinary `MNIW` serves `mniw/gaussian_linear`, including the
   conditioned runtime group used by observed outputs. The rSLDS declares its
   shared emission this way and pools every tied time slice.
   The public `cffg.NIW` and `cffg.MNIW` value objects can also draw joint
   parameters on the host. Each call uses its explicit JAX key to seed a local
   NumPy PCG64 generator and uses the same sampled covariance factor to
   generate its paired conditional mean or regression coefficients. The caller
   owns the keys and the sampled values. D4.2 gives the factorization.
   `component_mniw/gaussian_mixture_linear` adds one MNIW posterior per
   selector state, and `pg_weights/recurrence_link` adds one Gaussian natural-
   parameter posterior per source regime and stick. Precision and EF factors
   have named addresses but no generic conjugate adapter yet.

   Hyperparameters, statistics and rollover outputs are keyed dicts, and a
   family names which engine readout it draws from (`cffg.learn.READOUTS`),
   because a conjugate posterior is not always one array read off one
   readout. An MNIW over a `gaussian_linear` carries four hyperparameters,
   reads conditional means and covariances from `Engine.gaussian_node_stats`,
   and rolls over into three blobs at different shapes. Component MNIW
   receives the same conditional statistics with leading selector axes.
   Each component contributes its soft responsibility exactly once. PG weights instead draw additive `linear` and
   `quadratic` records from `Engine.recurrence_weight_stats`. A `LearnTarget`
   names both the blob it writes and the parameter role that blob fills, which
   routes every multi-parameter write. `Dirichlet` is the degenerate case of
   that contract: one hyperparameter, one statistic, one role.

3. **Sources are perception, targets are everywhere.** Statistics come from
   the readout named by the family: discrete families use
   `Engine.node_beliefs`, while NIW/MNIW and component MNIW use
   `Engine.gaussian_node_stats`; PG weights use
   `Engine.recurrence_weight_stats`. Every eligible tied factor contributes
   one local record; the family pools those records and performs one posterior
   update. A masked conditioned Gaussian-linear output contributes zero
   evidence. An exactly unsupported mixture component likewise contributes
   exact zeros and retains its prior coordinate. GFE composites are write
   targets but never sources: a planning
   graph with parameter uncertainty therefore has zero sources for `A` and
   writes the raw counts α that its novelty term differentiates; the perception
   graph supplies the statistics and writes
   `E[log θ] = ψ(α) − ψ(α₀)`.

   Declared Gaussian NIW updates request the mean and covariance directly with
   `Engine.gaussian_node_stats(state, centered=True)`. The prior binding computes
   these moments before any raw second moment is formed. The default readout
   still supplies raw statistics to callers that request that representation.
   Declared MNIW uses the joint (output, input) mean and the three distinct
   covariance blocks. Conditioned outputs supply only the input covariance.
   The host solves for a coefficient increment relative to the stored prior
   using QR and accumulates squared residuals as derived in D4.2.

   For component MNIW, a float32 coefficient, column-precision or noise-scale
   array keeps its dtype when rounding changes each evidence increment by at
   most √ε relative to that increment (ε is float32 machine epsilon).
   Matrix increments must satisfy the bound in every direction, and the
   stored matrix must remain resolvably positive definite. If the check
   fails, the affected array keeps the float64 result. Counts stay in the
   host update precision. Saving and loading preserve each stored dtype
   and value exactly.

   The `component_niw` family reads centered per-component moments from
   `gaussian_mixture`. It shares the existing declared-learning transaction,
   rollover and bundle machinery. The batched mixed-data API in
   `mixed_learning.py` performs a caller-driven update between observations.
   Its Gaussian block and categorical heads share one responsibility matrix.
   A component with zero mass keeps its parameters. The update returns the
   input bank on numerical failure. Versioned host snapshots preserve the
   component axis, categorical head order, precision and occupancy mask.
   These arrays describe a finite bank whose semantic fields and category
   order are supplied by the model. Compact mixed snapshots save the rounded
   parameters; exact snapshots also save the corrections carried into the
   next update. Public mixed scoring and updating select arithmetic from the
   bank pytree's type at trace time. `MixedBank.as_rounded()` projects to the
   seven primary fields of `RoundedBank`. Its update follows the single-word
   weighted NIW and categorical operations, with the same masking and validity
   checks on those fields. `RoundedBank.as_compensated()` allocates zero
   residuals. The v2 snapshot represents every bit of a rounded bank, and
   the caller selects the arithmetic by choosing the bank class at restore.
   The component lifecycle v2 envelope holds compact v2 mixed
   records for its reset prior and posterior. The optional exact lifecycle v1
   envelope retains the original pair of v3 mixed records. Both codecs validate
   identity metadata and require dormant parameters to match the reset prior.
   Device-to-host conversion uses the exact codec. Compiled component merges
   subtract the donor's reset statistics in receiver-centered coordinates.
   When both donor mean words equal their prior words, the shared Gaussian
   moments use the excess count directly. A host-boundary retry on
   `NUMERICAL_RANGE` transfers three selected rows for rational arithmetic,
   validates the rounded posterior, and updates the two slots on device.
   The caller scores the resulting candidate before adopting it.

   `finite_hypotheses.FiniteHypotheses` updates a categorical distribution
   over fixed parameter vectors. Its conditional template attaches a DATA
   equality tap to a Gaussian prediction. Given a reading, only the
   normalized Gaussian point density contributes to that template's ledger.
   The facade evaluates that same node energy across candidates and readings.
   With previous normalized log weights `w` and a row of log likelihoods
   `l`, the increment is `z = logsumexp(w + l)` and the new log weights are
   `w + l - z`. Removing common offsets before addition preserves prior odds.
   A missing row contributes zero log evidence. The host commits the whole
   batch after validation. A versioned numeric checkpoint binds the conditional
   template, candidate order, covariance, reset prior, posterior, support,
   number of observed readings and accumulated log evidence.

   `static_parameter_particles.StaticParameterParticles` owns the bounded
   continuous beta–Gaussian target in D6d. A compiled vectorized call
   evaluates the registered mean with each physical parameter and uses the
   same observed Gaussian density as the finite bank. The host owns the
   normalized log weights, evidence, stratified ancestry, and transaction.
   The fixed Metropolis kernel runs on both ESS branches and replays applied
   inputs and readings in chronological order. The replay uses dynamic length
   inside a geometrically growing history buffer so each new reading can
   reuse the compiled kernel. The versioned numeric checkpoint binds the
   registered implementation and exact version, prior, covariance, precision,
   policy, history, and transformed carry. The callback and compiled kernel
   are reconstructed locally.

   Frame-local appearance regression is owned by `frame_regression.py`.
   `score_pixels` evaluates the expected log likelihood for each pixel
   under each occupied slot. `fit_frame` takes one immutable regression prior,
   one Gaussian design belief per slot and fractional pixel assignments.
   The caller owns slot growth, coordinate iteration and reuse of the prior.

   The spatial experiment in `experiments/axiom_spatial.py` alternates a
   per-pixel assignment with the Gaussian position update from all pixels
   assigned to a slot. The motion prediction can initialize the iterate;
   its separately supplied Gaussian prior appears once per coordinate fit.
   Absolute likelihood and assignment probability have distinct outputs.
   `experiments/axiom_slots.py` owns the raw-frame encoding, seeded
   appearance and position initialization, and worst-pixel growth. On each
   attempted birth it records the forced pixel and previously unoccupied
   slot. Accepted frames return their assignments and inferred positions.
   The tracker reads the appearance transform at the position mean and the
   inverse expected observation precision for each output channel.

   In the AXIOM experiment, `axiom_evidence.release_view` derives the
   scale used by the release to score Gaussian evidence. Its explicit
   normalized diagonal and off-diagonal cutoffs can change a birth decision.
   Updates and resets use the original sufficient statistics. Unmasked
   reduction queries may separately expose seeded virgin components. Scoring
   uses a shared covariance repair across the full bank. Synthetic observation
   draws use the unshifted projection and repair their sampled covariance.

   Every 500 real actions, the experiment can call
   `experiments.axiom_reduction.reduce_interactions` to draw synthetic
   records and append them to its retained sample. It evaluates proposed
   merges sequentially on that same sample. Context selects a component
   across the whole bank. Exposure determines whether its predicted reward
   and motion switch contribute to the score. A change in the shared
   covariance repair triggers rescoring of the untouched components too.
   Restarting reduction requires its retained sample, random key and action
   count alongside the learned bank.

   `experiments/axiom_observation.py` consumes an RGB frame, the action
   actually applied and its reward. Identity updates receive previous
   appearance from eligible foreground slots. The interaction learner sees
   that previous scene with its freshly inferred identities and the motion
   switch observed in the transition. A reset frame can update perception
   while retaining learned dynamics and the real action count. An invalid
   observation keeps the previous scene and clears the learning receipts.

   `rollout_planning.sample_action_sequences` executes an immutable parameter
   snapshot on action sequences. Each policy, sample and time index gets a
   stable random key. The AXIOM experiment owns its independent object
   prediction kernel, proposal refit and scoring function. Its reward and
   count-based novelty are reported separately. This path advances imagined
   states and leaves the learned posterior available for real observations.

   The AXIOM experiment uses `experiments/axiom_tracking.py` to carry observed
   slot descriptors and their covariances between frames. Pixel winners determine
   visibility. Summed soft assignments determine foreground. The identity write
   mask selects previously visible slots using the current foreground mask.
   Motion and interaction writes use the current tracking mask. An observation
   with learning disabled advances the carry and closes both write masks. The
   scene integrator owns the learned banks and checkpoint envelope.
   `Scene.identity_beliefs()` recomputes a probability for each observed
   slot and type from the carried appearance and identity bank. Hidden slots
   use their last stored appearance. All unused types share equal probability
   when the bank is empty. Invalid evidence yields zero rows and a false
   validity flag. Reading the probabilities takes no learning step.

   Reading is not evidence, so a learnable may restrict which instances
   supply statistics: `LearnableSpec.sources` is `None` for every reader, a
   tuple for exactly those, and an empty tuple for none. Habits are the case
   that needs all three. The prior applies at every step of the horizon, so
   every planning slice reads it, and none of them is evidence — the planning
   window declares an empty restriction and learns nothing from what it
   merely considered. The perception slice branches its control edge through
   an equality node so the habit prior sits beside the clamped action, which
   makes the node belief there a one-hot on the executed control.

4. **Exactness is documented per family, because the FE ledger depends on it.**
   Dirichlet on a BP group is exact conjugacy: the node belief at a discrete
   factor on a tree is the exact posterior over that factor's variables. On a
   VMP (mean-field) group it is the standard mean-field conjugate update, not
   an exact one — the belief is a product of edge marginals, so the update
   integrates against a factorized measure. Rollover always writes
   E[log θ], the mean-field-consistent point (Part II §5), never log E[θ].

   NIW/MNIW and component MNIW integrate the converged Gaussian node belief
   against the conjugate sufficient statistics in DERIVATIONS D4. Their
   inference rollover writes inverse expected precision, `Psi / nu`, not the
   posterior-mean covariance used by the reporting API. PG weights integrate
   the factor-local D9 pair's Pólya–Gamma statistics and roll their Gaussian
   posterior mean into point weights and offsets. Every posterior remains
   outside JIT; inference in the next run consumes point parameters rather
   than joint parameter uncertainty.

   Declared `sqrt_mniw` and `component_sqrt_mniw` use the same centered
   Gaussian readouts and point rollovers. Each has its own family identity
   and stores the canonical upper QR root under `lam_root` with the same
   square shape as a dense column precision. Root validation equilibrates
   the columns and checks numerical rank at the root's stored dtype. The
   centered fold fits in float64 and retains a float64 root. Dense readout
   checks the rounded Gram in correlation units and tests its Cholesky
   factor against the original root. The relative quadratic-form error
   budget is the square root of the stored dtype epsilon. Joint sampling
   solves with that root. The standard rSLDS model uses its original dense
   families.

Cadence is deliberately not part of `LearnableSpec`. `Learnables` keeps a
read-only validated copy of every initial prior. `accumulate(engine, result)`
starts from the current posterior and adds a distinct trial;
`replace(engine, result)` starts from that immutable prior and recomputes one
sequence coordinate. Both require a status-bearing, converged `RunResult`,
accept an `only` name filter, pool tied sources, validate all selected
posteriors in temporary storage, and commit atomically. `write` is likewise
atomic across selected role-bearing targets.

`LearnableSpec.semantic_identity` is serialized under learning schema `1`
and participates in the structure hash. It identifies both the posterior
update and sufficient-statistic meaning. Built-in identities are
`cffg.learning.dirichlet/1.0.0`, `cffg.learning.niw/1.0.0`,
`cffg.learning.mniw/1.0.0`, `cffg.learning.component-mniw/1.0.0`, and
`cffg.recurrence.d9-structured-pair/1.0.0`. New Python declarations select
these defaults. An unknown identity is rejected on JSON loading, validation,
or compilation; numeric prior, posterior, and point values remain outside
the structure hash. Scoping transports the identity unchanged, and compiling
reconstructs its resolved descriptor from the scoped declarations.
Plate expansion uses row-major copy numbers, with the last coordinate varying
fastest. `PlateGrid` computes a coordinate, copy number or chain neighbor
from the dimensions and integer strides. Expansion and per-copy parameter
binding stream coordinates in that same order. The shape must fit a signed
64-bit copy count before expansion or compilation begins.

The serialized `PlateSpec` declares the dimensions, fragment and wiring.
After validating that source, the compiler resolves the inner fragment’s
Chain aliases and Broadcast equality addresses once, then binds them in each
enclosing copy. It lays out slots in the same lexical order as the public
expansion and checks the generated addresses against the slot tables before
packing numerical parameters and assembling the arena. Loading the model
rebuilds these tables from its declarations. Copies share their fragment's
domain and constraint declarations until the compiler assigns concrete
addresses. Priming, energy accounting, status and learning use the existing
compiled factor groups. A cached Colony spawn reuses these addresses and
resolves the caller's current blob values and paths. A registered third-party
packer or configuration callback can inspect concrete `Template` and
`FactorSpec` objects. The compiler reconstructs those callback arguments
when the model uses such an extension.

Within a nested plate, an inner tied blob and its posterior belong to
the enclosing copy. A direct declaration of that blob on the enclosing
fragment applies the enclosing plate's tying rule. A private inner owner
has all enclosing plate names and coordinates in its identity. On disk,
`{index}` addresses the full numeric coordinate of a private source file.
A nested bundle records `{index:0}`, `{index:1}`, and subsequent levels
separately so that plate names can appear between coordinates.

The preallocation estimator counts the host once and each fragment by its grid
multiplicity. On an axis of length L and offset k, a Chain makes
`(N // L) * max(L - k, 0)` connections, each consuming two ports and one edge.
Broadcast ties N copies to a hub with N−1 ternary equality factors and N−1
additional edges, replacing N exposed ports with one. N=1 is a rename.
Enclosing copy counts multiply these topology changes. An outer bond to a
generated child port resolves through its explicit coordinates to the leaf's
domain. If it consumes a Gaussian DATA port, only the affected members move
from the conditioned parameter group to the ordinary group.

Logical source shapes and ownership determine the source inventory.
Each source name moves outward through its enclosing plate scopes. Private
owners use the indexed namespace and multiply the owner count. A source
introduced by a child also becomes private to each enclosing copy unless it
matches a direct enclosing declaration. Shared sources are deduplicated
after scoping. The
compiled parameter inventory uses the native packer's per-member row shape
and its actual group address. Its keys and arena names match
`resource_analysis.state_storage`. The estimator refuses a replacement
registration even if it reuses a native factor name. Size-dependent packers
can legally change trailing dimensions after reading the numerical sources.

Scoping prefixes the plate key and records the enclosing `PlateSpec.shared_scope`.
Fragment names, wiring rules, initializer specs, file paths and per-copy source
restrictions stay local. Grounding puts tied blobs and their posterior owners
under the shared scope, private owners under the plate key and copy index, and
Broadcast hubs under the plate key. A disjoint merge preserves each declaration.
When another operand declares names under a plate prefix, merge checks generated
names by grounding the union before returning the compact result.

Template JSON uses version `1.1` when a plate carries a nonempty shared scope.
Schema-1 readers reject that version before loading it. Unscoped declarations
retain their schema-1 bytes and hashes. Serialize `expand_plates(model)` to
give an older reader the equivalent flat model. Bundle schema 2 includes the
compact template and encodes each expanded owner in its own archive path.

`cffg.learning_schema.PersistentStateDescriptor`, returned by
`Learnables.persistent_descriptors()`, binds each learnable's name, family,
factor type, semantic identity, statistic sources, and logical parameter
targets (factor, blob, role, consumption form, layout, transform). Each named
immutable-prior and current-posterior array has a hyperparameter key, shape,
canonical NumPy dtype spelling (`dtype.str`), and SHA-256 of C-order bytes.
Array names encode each scoped owner and key independently; empty, dot,
parent, backslash, and control-character scopes are rejected. Group keys and
arena indices are derived addresses and never enter this descriptor.
The family owns required keys and shapes; generic validation checks complete
schemas, duplicate keys, compatible roles/forms, and floating dtypes without
casting. All five registered families implement the contract.
`resolution/addresses.py:resolve_learnables` checks this schema after parameter
addresses are resolved and before arena assembly. It retains the logical reader
name and semantic identity in `LearnTarget` and `LearnPlan`; the compiler facade
does not duplicate learning resolution.

`state_dict()` keeps the independently encoded `v2:` posterior keys and adds
`__cffg_learning_manifest__`, a scalar Unicode JSON inventory with schema
`1.0.0`. Restoration checks semantic identity, ownership, completeness, exact
dtype/value digests, and family admissibility before mutation. The manifest
describes priors, but this flat checkpoint API still restores only posteriors;
immutable priors remain those supplied by the destination caller. Schema-2
CFFGZ archives instead store and restore both complete states through
`Learnables.from_persistent_state`, preserving source dtypes without coercion.
With `load_state_dict(exact=False)`, the manifest may name a subset of the
destination owners; every supplied descriptor and posterior must still be
complete. `exact=True` additionally requires all destination owners. Arrays
without a supplied descriptor are rejected, and untouched owners retain their
current posteriors. Both modes stage validation before committing any changes.

Unversioned declarations and bare/slash/v2 checkpoints for the four unchanged
nonrecurrence families migrate deterministically. Complete multi-array state
is required. Historical agent structure hashes are accepted only for those
unchanged identities. Alpha CFFGZ loading accepts only the current bundle
schema, including its complete learning descriptors and arrays. Older bundle
versions are rejected; checkpoint migration has its own version contract.
Standalone unversioned recurrence JSON remains rejected. Legacy recurrence-only
checkpoint manifests retain their D9 identity/ownership/digest checks; D8 and
unidentified recurrence posteriors cannot migrate. `hyperparameter_snapshot()`
is numeric diagnostic output, not a recurrence checkpoint. The
model/runtime interface still declares which boundary learnable is
episode-scale because that choice determines rollover semantics, not merely
update frequency.

`RollingAgent.checkpoint` namespaces every entry from `Learnables.state_dict`,
including the generic manifest. Its inventory decoder also accepts historical
envelopes without that field, then delegates learning migration and complete
state validation to `Learnables` before committing any agent state.

#### 3c. Rolling boundary contract (`AgentSpec`, cff-nhxf)

`RollingAgent` consumes only the serialized interface; graph-local conventions
such as `prior`, `u1`, `act1`, `obs1`, `zm1`, `d`, and `e` have no runtime
meaning. Planning and perception templates may use different local names as
long as their bindings agree on logical belief names, state blocks, domains,
factorization, and episode learnables. Core validation resolves every named
variable, factor, port, constraint, blob owner, and learnable before
compilation. Cross-window validation then checks action and rollover domains.

A `BeliefBinding` carries either:

- one categorical joint over all of its named blocks, preserving correlations
  through filtering, checkpointing, and next-window prior injection; or
- one marginal under `factorization=mean_field`, with the binding naming the
  actual `MEAN_FIELD` node constraints in that Template.

This makes boundary approximation part of the CFFG variational family. A
runtime cannot silently replace a correlated `q(z₁,…,zₙ)` by a product of
marginals. Independent blocks may remain separate joint bindings; coupled
blocks use one joint binding or explicit mean-field bindings. Multi-boundary
checkpoints store every belief by its binding name. The legacy `belief` key and
`RollingAgent.belief` view remain exact only for a one-block model.

For the fixed-A binary discrete reference in `test_constraint_flip.py`, replacing
the first slice's planning/P-substitution declaration with action and
observation DATA bindings leaves the named trial variables and generative
factors unchanged. Independent simplex enumeration gives the first action
posterior, exact filtering posterior, carried boundary, and second action
posterior. For each rolled one-step plan, the ordinary tree ledger outside the
goal-observation composite reduces to `-Σ_z q(z) log d_pred(z)`; adding the
local GFE term gives the enumerated planning objective. The paper-shaped mixed
history retains the conditioned past slice, so its whole-graph free energy
exceeds the rolled plan by exactly `-log p(x₁ | u₁, d₀)`. The test checks
that derived offset rather than asserting raw scalar equality. This establishes
the window transformation for that registered matrix-categorical,
joint-boundary case. It does not turn the two immutable templates into a
literal mutable graph or establish the transformation for mean-field,
continuous, hybrid, or hierarchical boundaries.

##### Continuous and hybrid rolling boundaries

`RollingAgent.from_gaussian_bundles` carries **one joint Gaussian** between
a planning template and a one-transition perception template.
`GaussianPlanSpec` and `GaussianFilterSpec` declare affine vector commands
with deterministic mean selection. `HybridPlanSpec` and `HybridFilterSpec`
declare a categorical command that selects a Gaussian transition. The
controller owns its selection RNG and the configured failure policy.

**Model declaration.** Opt in with `agent.version = 2`. Both templates name
the same logical state coordinates in the same order and units. Each binds
them to a single vector-valued `gaussian` prior with named mean and covariance
roles. Perception also names the posterior edge. A committed belief is its
finite mean `(d,)` and full, proper covariance `(d,d)` at the execution
precision. Read the joint with `Engine.gaussian_marginal` and inject both
moments with validated member writes. A state and an inferred disturbance in
the same vector retain their cross-covariance. Reject an improper readout,
overlapping parameter owners or a proposed joint assembled from separate
edges. A missing observation masks the likelihood and carries the proper
prediction. A singular prior or a partly missing vector needs a different
declaration.

| Window | Continuous action | Categorical action selecting Gaussian dynamics |
|---|---|---|
| Plan | Read the posterior mean at declared, ordered indices of one Gaussian edge. The indices can select the current control from an augmented state. Return the raw vector in the declared action coordinates. | Read the normalized first-selector marginal. Use the existing MAP tie rule or seeded categorical sampling. Preserve zero support. |
| Perceive | Declare a controlled affine transition with offset `b + B @ applied`. Name the transition, its fixed base offset and control-matrix blob. Check dimensions and write the effective offset for that transition from the base on every tick. | Bind the executed index to the selector DATA port in the one-step filter. The selected transition acts on the carried Gaussian. The plan's action preferences belong only to the plan. |

The hybrid case models a **known executed switch**. Competing actions in the
plan use the declared Gaussian-mixture moment approximation. A persistent
*hidden* regime would also need its probabilities and conditional state
moments, or a declared approximation across the boundary. For example, two
equiprobable regimes with opposite state means can have the same marginal
Gaussian after interchanging their labels and yield different next
predictions. The first extension rejects such a boundary. Gaussian sampling,
an integrated box-constrained action solve and arbitrary nonlinear command
transforms are outside its scope. A caller can bound or replace the proposal
and pass the physical command back in the model's units.

**One transition.** The v2 public operations are a planning call with a
preview and a separate observation call with the decision tick and applied
command. Start tick `t` with a filtered boundary, including any initial
observation the caller used to construct it. Plan from a copy, with
the declared goal DATA ports bound only to the preview available at `t`.
On success, return a proposal tagged with the tick, inference status and
objective. The caller selects a failure policy. A failed solve or invalid
readout raises with the diagnostic or returns a marked hold of the last
*applied* command. Holding requires an initial command for the first tick.
Planning can advance a selection key and stage a pending decision. Repeating
the call with the same tick and preview returns that decision. A different preview
for an outstanding decision is an error.

Commit `(t, applied, observation_at_t_plus_1)` once. Bind the actual command
and new sensor value, check convergence and the complete boundary, and stage
the declared per-transition learning from that filter result. Planning goals
and model-generated observations supply no learning statistics. A fully
missing sensor tick advances the prediction and skips the learning update.
The filter's bundle supplies the starting learner. A shared planning
declaration must have the same immutable prior and compatible learned parameter
roles and shapes. Affine command injection owns the effective transition offset.
A sensor with independent parameters can learn from the filtered state. In the
hybrid case the transition itself can teach component MNIW because its actual
selector is bound before filtering.
Advance belief, learning, last applied command and tick together. Reject
duplicate or out-of-order feedback. A filter or learning failure leaves the
transition pending for retry with the same evidence. Reset an episode after
resolving any outstanding decision. Reset restores the initial belief and
clears the previous command while retaining the learning history. The legacy categorical episode and learned-goal cadence
continue to use their existing rules.

**Reconstruction and restart.** Store each template and its numeric blobs in
its own `.cffgz`. Each bundle uses that window's learning descriptors, which
can name different sources. Bind the controller checkpoint to both structure
hashes, fixed numeric inputs (including `B`, base and reset priors), immutable
learning priors and execution settings. Use a version-2 controller envelope
with a checked inventory of typed arrays. It stores the joint moments,
current learning state, global and episode ticks, last applied command and
owned RNG state. Between proposal and feedback it also stores the pending
tick, preview identity, proposed command, status and objective/diagnostic.
If the filter or learner failed after valid feedback arrived, the pending
record also binds that feedback to the same tick. The base fixed-affine v2
inventory remains readable and is used for default fixed-affine checkpoints
unless a submitted feedback needs to be saved. The extended v2 inventory
contains a controller mode, typed action and belief arrays, selection RNG,
and versioned learner state.
Resuming this phase returns the recorded decision without drawing again or
repeating an external action. The caller owns the plant, observation stream
and the record of whether a physical command actually ran. Restore validates
the complete record before replacing live state. Compiled arenas and messages
are reconstructed. Unversioned categorical declarations retain their current
encoding and structure hashes, and use the existing checkpoint decoder.
Reading an old checkpoint as a continuous boundary is an error.

**Qualification boundary.** Compare the facade to manually driven Engines
on the same rolled windows, including each window's free energy, and to a
Kalman calculation on the linear case. Use a two-state correlated Gaussian,
a sensor observing only the first coordinate, and an overridden command.
In the hybrid case use two different affine branches, an exact-zero planning
weight and feedback selecting a different branch. Restart in a fresh process
from both windows and the controller checkpoint before and after feedback.
Check the next action, filter, objective, learning update and key progression.
The detailed acceptance cases are in `cff-wdhj`.

An AXIOM agent also needs object identities, visibility and motion history,
generation-tagged component banks, model-reduction samples, and a planning
proposal and previous best action sequence. These affect future decisions
even when the Gaussian moments agree. Their owners need typed, exact
snapshots at the same committed tick, including their own random streams.
An AXIOM episode can compose these records in its own checkpoint. A generic
custom-state extension to `RollingAgent` would need a separate API decision.

#### 3d. Factored rollout lowering (`cffg.models.factored`, cff-b47g)

`build_factored_rollout` is a topology-generic front end over the existing IR,
not a new graph vocabulary. `StateBlockSpec` declares each categorical prior,
transition table, selector coupling, and optional initial/transition
learnable. `CouplingSpec` declares an ordered Cartesian product of block
names; `ObservationSpec` reads one block or one such product. Product
coordinates follow NumPy/C order, with the rightmost declared component
fastest. A product-selected transition's public tensor shape is
`[P₁,...,Pₙ,U,K′,K]`; its stored derived blob flattens only
`[P₁,...,Pₙ,U]` into the ordinary selector axis.

Lowering uses no `FactorType` or compiler special case:

1. each binary product is a deterministic, exact-zero
   `transition_mixture` implementing `out = left * K_right + right`;
2. products of more components form a left-deep chain of those nodes; and
3. every logical net with more than two endpoints becomes the minimum
   balanced tree of ternary equality factors, keeping every materialized
   FFG edge at degree two.

Each block shares its transition parameters across time. For a block selected by
`epistemic_b` and `transition_counts`, future slices read raw Dirichlet counts
via the existing P-substituted transition composite. Perception slices read the
expected-parameter form. Both blobs belong to one declared learnable, and `LearnableSpec.sources` names only past/data-bearing
members. A filter statistic can therefore update the posterior once and the
next planning window writes that update to every tied slice without manual
accumulation.

With a declared `LearnableSpec.change_hazard`, compilation checks the positive
support of every consumed raw-count and probability blob. The two windows
must agree on that face and the hazard. Named parameter writes preserve
the declared face. D1a's bounded carry holds one
concentration per allowed outcome, plus the immutable reset prior.
`changing_learning.py` applies the hazard once per physical update of the
block, including columns with no observed mass. `transition_change.py`
implements the same mean and total-variance projection on host arrays and on
JAX columns. A planning window reads the zero-count forecast from committed
carry. Hypothetical actions supply no statistics. The learned GFE-TM rule and
its node-local energy consume those forecast concentrations through the
existing raw-count address. Checkpoints bind the hazard and immutable reset
prior digest to the owner. Resuming a changing posterior requires that metadata.

The complete host Template, never a fragment or plate, owns `AgentSpec`.
Several block marginals are an explicit mean-field rolling boundary. Each
binding cites a neutral boundary marker: a normalized `matrix_cat` of shape
`[1,K]` facing a singleton categorical. That two-node branch integrates to
one, contributes zero net FE, and changes no marginal; its degenerate VMP bead
is the concrete Template anchor for the serialized boundary projection. It
does not factorize extra within-window beliefs. At rollover, the runtime
therefore carries the declared product of block marginals rather than silently
discarding a joint correlation. Exact joint rollover remains the separate
`BoundaryFactorization.JOINT` representation from §3c.
