[← Back to Architecture Index](README.md)

# Core IR, Serialization, and Compiler

### 1. Core IR and serialization (`cffg.core`)

A pure-Python (dataclass) representation, independent of JAX:

- `VariableSpec` supports discrete cardinalities, Gaussian dimensions, and
  scalar exponential-family tags. `FactorSpec` holds a type plus parameter
  references. Default normalization and marginalization are implicit;
  `ConstraintSpec` holds discrete δ, naive mean-field, endpoint moment-matching,
  and P-substitution beads. GFE composites are derived
  compiler plans detected from factors and constraints; they are not a separate
  serialized IR node. `moment_matching(factor, role, projection)` identifies
  one structural endpoint; Gaussian projection selects first and second
  moments. Role names remain local when templates are scoped, composed or
  expanded into plates. `migrate_moment_matching` requires the caller to
  supply the missing role and projection for a legacy factor-only payload;
  compilation and diagram generation continue to reject that legacy syntax.
  Gaussian bindings declare their supported `moment_projections`. For the
  analytic Gaussian prior and linear conditional, first/second-moment
  consistency is equivalent to full Gaussian density consistency, so their
  existing messages and node energies remain exact. Nonlinear projected
  messages and their objective still require their own numerical contract.
- **P-substitution declaration consistency.** `core/constraint_details.py`
  checks every declaration and every raw detail key before dictionary conversion
  can discard a conflicting value. Core validation preserves existing target/
  role diagnostics and then appends one sorted conflict report per target as
  `ModelError`. Serialization uses the same targeted check and raises
  `ValueError` before detail conversion or sorting; it does not perform general
  model validation. Bundle structure-hash checks also reach that guard.
  Identical repeated declarations and detail keys remain accepted and are not
  removed from the template. Equality means identical canonical JSON metadata,
  ignoring mapping-key order but preserving numeric representations such as
  `1` versus `1.0`; a missing key differs from an explicit value. Unknown fields
  participate so another declaration cannot silently discard future meaning.
  The schema and valid-model hashes are unchanged. Tests live in
  `tests/test_constraint_details.py`, alongside core/serialization/compiler and
  current bundle and current/legacy agent checks. This does not change other constraint families
  or the JSON parser's general duplicate-object-key behavior.
- **Templates with ports.** A template is a CFFG fragment whose boundary edges are
  declared **ports** with roles: `data` (sensor clamp), `goal` (goal prior),
  `prior` (parameter prior), `glue` (connects to the next unrolled slice). A model
  is valid iff every port is terminated by data, a prior/goal, or a glue bond.
  This is the single mechanism behind unrolling, rollouts, "no dangling edges,"
  and composing templates — one invariant instead of four features.
- **Serialized agent bindings (cff-nhxf).** A complete rolling model may carry
  one `AgentSpec`: the planning action readout, perception action/observation
  DATA ports, and one or more persistent `BeliefBinding`s. Each belief names
  its stable state blocks, categorical prior factor, filtering posterior
  variable, boundary factorization, and optional episode-scale learnable.
  These names are model structure, round-trip through JSON/`.cffgz`, and
  participate in the structure hash; the compiled arena remains derived.
- **Structure proposal replay.** `cffg.structure_proposals` verifies the
  retained source and fragment models, applies ordered edit bundles and
  typed-port compositions on host copies, and scopes the arrays with their
  owning factors. Its versioned JSON record identifies the parent candidate,
  proposal producer, model artifacts, input blobs and result. The candidate
  ID hashes the whole recipe, including the order of operations. Each model
  has a structure hash and a separate digest over its named blob shapes,
  dtypes and exact C-order bytes. This permits relocating saved bundles.
  Added and rebound blobs require explicit values, so replay never depends
  on a file that happens to exist at execution time. Numerical admission
  and scoring use the resulting Template and arrays through the usual
  compiler and inference APIs.
  The local operators in `structure_operators.py` identify the owner of a
  hidden selector, resize its categorical or Gaussian emission parameters
  alongside the selector, and compile both sides of the edit. Deleting a
  Gaussian predictor removes its input prior and retires unreferenced blobs.
  A rejected edit returns its reason before the incumbent model changes.
  Fitting and held-out evaluation consume independent replayed models.
- **Fragment archives.** `cffg.structure_fragments` stores the canonical
  Template document alongside source, declared observation meanings, typed
  ports and a numeric content digest in a versioned NPZ. Numbered array
  members address sorted logical blob names. The fragment ID covers the
  manifest, including category order. The loader re-derives the port
  inventory and verifies exact array contents. A fragment attaches through
  the existing proposal composition step, preserving all DATA ports.
  Contact and agency inputs are recorded external conditions. Their
  exogenous frequencies are supplied by the application.
- **Serialization**: versioned JSON is the canonical structure and constraint
  schema. Array data (A matrices, Dirichlet counts, goal statistics) stays
  outside JSON and is referenced by relative `.npy` or `.safetensors` paths.
  `.npz` is a ZIP container and cannot memory-map its individual arrays through
  ordinary `np.load`, so it is reserved for `RollingAgent` runtime checkpoints,
  whose many small state arrays benefit from one container but do not need
  memory mapping. The agent envelope records its version, exact field manifest,
  planning/filtering structure and static-parameter hashes, runtime
  planning/action configuration and construction-time JAX execution precision,
  named belief shapes, cadence, NumPy RNG, learnables, and learned-goal state.
  Restore rejects duplicate physical members and validates all fields into
  temporary values before committing; legacy unversioned analytic checkpoints
  retain an explicit migration path.
  The structural content hash ignores blob paths and groups compatible Colony
  instances.
- **Init templates (cff-wx28)**: a `BlobRef` may carry a canonical-initializer
  spec (`cffg.inits`: uniform/one-hot/sticky/banded/shift/seeded-random plus
  Gaussian eye/SPD), so warm-start parameters need no external file; any
  probability template takes a `strength` knob that turns it into Dirichlet
  counts (confidence-weighted priors for learn_a/learn_b). Resolution order:
  explicit arrays > existing blob file > init spec — a persisted blob overrides
  its warm start on reload. Init specs, like paths, are erased from the
  structure hash (parameter data, not structure).
- **Portable bundle**: schema `"2"` is a ZIP (`.cffgz`) containing `model.json`,
  `blobs/`, `learning/`, and `manifest.json`. Template JSON keeps its independent
  schema version. The manifest owns the complete point inventory, NPY hashes,
  exact array shape/dtype/value digests, and the family-independent learning
  inventory. Each learning member uses
  `learning/<percent-encoded-owner>/<prior|posterior>/<percent-encoded-key>.npy`;
  owner and key are encoded independently, including scoped slash characters.
  Blob members use reversible per-segment encoding under `blobs/`, a separate
  namespace. Plate fragments stay compact in `model.json`; grounding resolves
  per-level index markers in nested bundle paths and enumerates every concrete
  learnable and point array. Compiler plans reconstruct logical ownership;
  no arena address or executable callback is serialized.
  `load_bundle` returns a `LoadedBundle` with template, point arrays, manifest,
  and reconstructed `Learnables`. The learner owns read-only immutable priors
  and current posteriors; the caller owns the supplied point arrays. An empty
  declared-learning inventory is explicit. Loading verifies unique safe ZIP
  members, exhaustive inventories, all hashes, compiler shapes and both family
  states before returning. Saving copies state under the learner's update lock,
  validates the exact archive bytes, then fsyncs a sibling and replaces the
  destination atomically. Direct edits to caller-owned mappings require caller
  synchronization. This is a committed learning boundary, not executing state.
  A fit result retains the original template and an independent complete
  `Learnables` snapshot of its returned coordinate. Its `save_bundle` method
  combines fixed initialization arrays with fitted point arrays. On resume,
  `Learnables.write` installs the posterior's inference parameters in a fresh
  State; these packed parameters remain derived values, not ZIP blob keys.
  Reporting arrays and inference rollover values have distinct owners in the
  family API. `test_bundle_resume.py` compares both plus the next posterior
  and installed state against uninterrupted learning for all registered
  families, accumulation/replacement, float32, tied sources, sparse statistics,
  and 64 scoped plate owners. `test_bundle.py` regenerates the representative
  rSLDS archive with the complete 22-array learning inventory.
  The supported inference path remains `load_bundle` → `compile_template` →
  `Engine`; extracted point blobs also work with `root=extracted_directory`.
  During alpha only the current bundle schema is accepted. Older versions
  fail explicitly; no point estimate supplies missing posterior provenance.
  The first stable bundle writer establishes the compatibility floor. Its
  release identifies the producer and pins representative archives from that
  writer. Subsequent stable readers load those models directly or through a
  versioned migration in the bundle loader. Public-loader checks compare
  model structure, named point arrays, learning identities and owners,
  immutable priors and posterior values with their original shapes and
  dtypes. Alpha imports are best effort. Agent checkpoint versioning is
  governed by its own loader.
- **Edit actions**: `check_edits` validates a sequence of typed actions and
  `apply_edits` commits it atomically to a copy. `AddVariable`, `AddFactor`,
  `RemoveFactor`, `RemoveVariable`, `ReplaceFactor`, `AddConstraint`,
  `RemoveConstraint`, `DeclarePort`, `RemovePort`, `AddBlob`,
  `RebindBlobPath`, and `SetPlateDims` are the executable action vocabulary;
  `bundle_to_json` / `bundle_from_json` serialize the sequence. `compose`
  remains the separate complete-template composition operation. No public
  `add_slice` or template-level `bind_data` function is advertised.
- **Supported facade**: top-level `cffg` re-exports only `CorridorEnv`, `Engine`,
  `RollingAgent`, `RunStatus`, `build_gridworld`, `compile_template`,
  `load_bundle`, `save_bundle`, and the existing `set_params` compatibility
  helper. Their focused modules remain canonical owners. Before 1.0, rule
  tables, compiled arenas/group plans, kernel registration objects, and private
  helpers are internal-unstable; serialized schemas retain their explicit
  version contracts. The facade resolves exports on first access, so importing
  `cffg.core` does not import JAX or Equinox. Fresh-process tests forbid those
  runtime imports while validating and round-tripping a template.

**Exact interval forests.** the bounded interval operations in `cffg.intervals` use disjoint half-open
cells on each independent coordinate. Each live cell carries its absolute
log height. The unit likelihood has one whole-line cell, and zero support
has none. Every operation retains all supported cells or returns an
explicit failure for the whole message. Structural zeros live between
cells. A pushforward across a bend can add one cell; pulling back a
constant-height likelihood moves only its endpoints. Multiplication of
two nonempty lists of lengths $n,m$ yields at most $n+m-1$ intersections.
Infinite normalizers, zero-volume evidence, transformed-endpoint collapse
and exhausted storage have distinct results. See D13a for the unit-mass
conditional and its graph measure.

`IntervalForest` is the compiled owner for a declared interval-only model.
Its directed message dependencies determine admissible forests and a
topological two-pass order. Its immutable source geometry and parameters
remain separate from per-instance state. `Engine` selects the interval
execution owner at construction, and `Colony` stacks states of a matching
structure and numerical layout. The ordinary discrete, Gaussian and EF
arenas keep their existing state layout. Each DATA boundary owns the unary
term for its likelihood. Each edge owns one positive entropy correction,
and each deterministic activation owns minus its input entropy in the
graph chart. Complete propagation checks these signed terms against one
normalizer per connected component.

### 2. Compiler (`cffg.compiler`)

`cffg.compiled` owns compiled plan/address records, `Arena`, and the unchanged
log-space sentinel. Compiler orchestration constructs these values; runtime,
scheduling, learning, and parameter consumers import them from that lower-level
owner. The old `cffg.compiler` imports remain compatibility re-exports. The
compiled-value owner imports neither compiler orchestration nor runtime code;
its dependencies are NumPy and the host-side kernel declarations.

Published arenas and plans are immutable shared blueprints. Their constructors
snapshot mutable input arrays, mappings, and sequences without changing the
caller's objects. Stored mappings are read-only, sequences are tuples, and
numeric fields use the internal `FrozenArray` value. Field names, numeric
dtypes, shapes, element order, and serialized identities are unchanged; the
container representation intentionally differs from the characterization
baseline. Kernel binding declarations follow the same publication policy.

`FrozenArray` owns private numeric storage. Its shape and dtype cannot be
reassigned, and its NumPy conversions return detached working arrays; requesting
a zero-copy NumPy export is rejected. This separation is necessary because
NumPy's `ufunc.at` can bypass the read-only flag, including through NumPy views
of CPU JAX arrays. JAX conversion explicitly copies as well. Reusing a published
value in another plan, arena, or `dataclasses.replace` reuses its stored payload;
it does not republish a copy. Indexing selects from private storage before any
conversion, so reading a slot does not copy the complete graph's prefix table.
The value owner does not import JAX at module load; conversion imports it lazily.

Runtime consumers explicitly convert index values at the JAX boundary. Numerical
message updates and free-energy evaluation remain JAX computations; compiler
construction and host address calculations remain NumPy operations. There is no
per-iteration arena freezing. Host array exports have a copy cost, and initial
publication adds allocation and construction work; immutability itself is not an
inference speedup. The benefit is that captured JIT metadata, schedules,
readouts, and parallel instances cannot accidentally observe different versions
of a shared plan.

Mutable compiler builders remain private. Structure changes require a new
template/compilation; observations, messages, and learned parameters still update
through per-instance `State`. `Arena.log_params` contains initial parameter
values, not a prohibition on learning. Kernel handles preserve registered
identity, including when copied; arbitrary callback closure state is trusted,
not recursively frozen. This ownership contract is not a security sandbox.
`dataclasses.asdict` supports inspection but retains read-only mapping/array
leaves; it is not a model or checkpoint serializer. Templates plus data remain
the reconstruction authority. `tests/test_compiled.py` covers publication,
alias isolation, copy behavior, import direction, and distinct vmapped states.

`cffg.topology.build_topology` accepts the expanded, core-validated template
and returns one immutable `TopologyLayout`. It snapshots variable, factor-role,
constraint, and port declarations; records ordered endpoints, degrees,
ports-by-variable, raw edges, own/opposite slots and DATA candidates; and
records discrete/Gaussian segment lengths. Factor role mappings use the
read-only `FactorDeclaration` snapshot, not mutable core `FactorSpec` mappings.
The three logical slot domains
retain independent numbering. Endpoint order sorts factor/role names, while
declared message-role order and numeric hard-constraint role order remain
separate conventions in lowering.

Topology does not classify registered or specialized factors, infer a parameter
edge's table shape/axis, decide legal observation conditioning, or assign
observation rows. Parameter carriers already declare their flat cardinality;
semantic discovery produces new tagged edge records without changing topology.
Observation rows follow lowered group/member order, not DATA-candidate order.
Resolution converts these lengths into int64 prefixes at the existing late gate,
after array validation and before learning validation, so out-of-range declarations
retain their original error precedence. It also resolves observation prefixes;
assembly consumes the prefixes and specialized entropy exclusions. The
module's `prefix_offsets` helper calculates offsets from supplied segment lengths;
it does not choose observation assignments or interpret factors.

`compile_template` still owns semiring argument checking, plate expansion, and
core `validate`. Core malformed-incidence failures remain `ModelError`.
Topology returns executable-port diagnostics in declaration order, and compiler
orchestration appends them after factor-admission errors at the existing
`CompileError` gate. Conditioning errors retain their later gate after array
resolution and Dirichlet discovery. Moving structural work does not change the
error owner or precedence. `tests/test_topology.py` directly protects these
boundaries and the immutable declaration snapshot.

#### Specialized structural lowering

`src/cffg/specialized/` owns factor semantics that do not fit the ordinary
same-arena registered-kernel contract. It is an explicit set of lowerers, not a
fallback for unrecognized factor types. Its two operations are:

1. `discover_specialized(Template, TopologyLayout, semiring, RegistrySnapshot)` returns immutable
   `SpecializedClaims`: parameter-edge shape/axis tags, composite membership,
   absorbed factors, equality routes, specialized conditioning restrictions,
   and deferred diagnostics. It never reads a blob. Raw constraint details are
   used transiently for the existing diagnostic text; mutable template objects
   are not retained.
2. `complete_specialized(claims, OrdinaryMembership)` returns immutable
   `SpecializedPlanDrafts`. Ordinary categorical BP membership, including
   structural equalities, completes recurrence components without classifying
   their factors again. Registered lowering supplies this membership after
   consuming the specialized claims.

The specialized owners are:

| Responsibility | Owner |
| --- | --- |
| Admission traversal, parameter-edge tags, composite claims, domain routing, specialized initializer shapes | `specialized/discovery.py`; registered capability checks delegate to `registered/capabilities.py` at their original per-factor positions |
| Dirichlet parameter paths, categorical and transition GFE, hybrid GFE, functional μ3 metadata | Named `lower_*` functions in `specialized/composites.py` |
| Mixture, recurrence, and Gaussian precision plans | Named `lower_*` functions in `specialized/mixed.py`; recurrence incidence classification consumes immutable variable/endpoint mappings in `recurrence_topology.py` |
| Hard-constraint drafts and family-owned k/table validation | `specialized/constraints.py` |
| Equality plans, edge DELTA meaning, final semiring restrictions | `specialized/structural.py` |
| Global learned-goal parameter plan | Completion delegates to `goal_parameters.build_goal_parameter_plans`; runtime count pooling and energy remain in `goal_parameters.py` |
| Family array validation and representation changes | Named packers in `specialized/packing.py`; hard-constraint payloads remain in `specialized/constraints.py` |
| Cross-family completion and original-factor/objective ownership map | `specialized/__init__.py`; value contracts in `specialized/contracts.py` |

Drafts reuse existing immutable compiled records when every field is structural.
They are the same objects passed into `Arena`, without republishing their array
payloads. `ArrayRequirement` declares ordered factor/role/blob inputs, initializer
shapes, a named family recipe, and parameter-key or constraint-payload
destinations. Recipes are identifiers, not serialized callables. Compatibility
packers consume these declared inputs and destinations. A `ConstraintDraft`
deliberately has no k/table value until its family validator resolves the payload.
Generic array resolution does not choose a factor's mathematical meaning.
Specialized composite shapes come from their family declarations, not an ordinary
kernel's shape callback. Replacing a built-in kernel must not cause its callback
to run earlier; registered shape providers retain their initializer/packing gates.

`CompositeOwnership` connects original factors and constraints to their plan,
absorbed members, ordinary-entropy exclusions, parameter edges, and shared
parameter/objective owners. Fixed categorical goals remain explicit in this map
even though the existing `GfePlan.goal_members` compatibility field is empty.
μ3 and global learned-goal owners are overlays, not duplicate factor execution.
Transition GFE absorbs no facing factor and retains its output edge entropy;
categorical/hybrid observation GFE excludes only the substituted output.
Dirichlet carriers are excluded through their parameter tags, separately from
GFE output exclusions. Specialized claimed factors and ordinary registered
factors form a disjoint, exhaustive partition.

Discovery/completion happen before blob resolution, but error publication keeps
the existing checkpoints: admission, parameter layout, conditioning and prior
arrays, composite declarations/arrays, remaining-factor grouping, family arrays,
hard constraints, semiring, DELTA, and assembly. Invalid concentrations still
produce the original orphan-prior diagnostic. Explicit constraint diagnostics
become `CompileError`; incidental array-library exceptions retain their original
class. Numerical packer mathematics now lives beside its family owners;
`resolution/` sequences source loading, validation, observation/member addresses,
and learning. Final assembly lives in `assembly.py`. No numerical update, approximation,
saved-model schema, supported combination, or public compiled-plan field changes.

`tests/test_specialized.py` protects these boundaries, ownership distinctions,
immutable snapshots, unresolved constraint payloads, registered `any`-domain
routing, diagnostic timing, and 32 specialized shape groups under float32 and
serialized reconstruction. Existing family tests remain the mathematical
authorities. The explicit corrected behavior baseline is `ad028f0`, following
the global learned-goal and conflicting-declaration fixes.

#### Registered structural lowering

`registered/lowering.py:lower_registered` accepts the expanded `Template`,
`TopologyLayout`, `SpecializedClaims`, semiring, and a `RegistrySnapshot`.
It returns immutable `RegisteredPlanDrafts`: ordered discrete, Gaussian, and
EF group drafts, ordinary BP membership, discrete DATA slot intent, and deferred
conditioning/grouping diagnostics. This stage reads declarations, never blobs.
`registered/capabilities.py` captures the binding map once per compilation and
owns registered constraint-mode and conditioned-output admission checks. Discovery
and registered lowering share that snapshot; trusted callbacks retain identity,
not frozen closure state, and are not serialized into templates.

Discrete drafts reuse complete `GroupPlan` records. Gaussian and EF drafts carry
roles, dimensions/family, member order, gather/scatter arrays, and the frozen
kernel handle containing message/energy/readout and implementation identity.
Observation intent records an observed role and member-ordered source references,
not row IDs. Unobserved is distinct from observed-but-unresolved; an invalid
conditioning source retains a missing port until its existing diagnostic or
row-resolution gate. It cannot publish a row under a missing port key.
`resolution/observations.py` assigns the independent Gaussian and EF row counters and
publishes final plans without copying already immutable address arrays.

Specialized claims are authoritative exclusions. Equality is not reinterpreted:
opaque equality references stay interleaved in original group-key order, and
specialized completion supplies the plans. Discrete equality members contribute
to BP membership for recurrence completion. Numeric shape keys, not displayed
group-name strings, determine ordering. Existing `family="any"` declared-domain
routing is retained for non-equality registered extensions.

`array_requirements.py` is the shared declaration contract. Registered inputs
record factor/parameter-role/blob identity and an unevaluated `ShapeRequirement`
(trusted `ParameterSpec` plus shared immutable role sizes); destinations record
the existing packed parameter paths. `SourceRequirement` records source roles
for every referenced factor, including absorbed members, in original traversal
order; covariance checks and historical initializer fallbacks remain distinct
from canonical packing shapes. `MemberRequirement` and `ParameterRuntime`
declare row/write eligibility, transforms, and learning form/layout without
interpreting runtime key suffixes in the learning resolver. Specialized drafts
also retain prior claims, deferred diagnostics, edge tags and initializer fallback
facts needed after discovery. `resolution/addresses.py` materializes the declared
addresses and binds learning sources/targets; `resolution/resolve.py` owns
the integrated numeric/address checkpoints. `compiler_errors.py` supplies their
shared `CompileError`, reexported by the public compiler facade.

External shape callbacks still execute only
at initializer or packing checkpoints. Registered packers retain their complete
resolved-blob mapping and original callback/key-validation behavior, including
the legacy EF adapter. Requirements do not narrow this callback input contract.
`registered/packing.py` owns the adapters that invoke these callbacks and the
existing abstract-shape checks in `kernel_runtime.py`.

`tests/test_registered.py` checks draft reuse, opaque equality routes, observation
intent, snapshot isolation, shared registry input, callback timing/input mappings,
ordered admission and late conditioning errors, and 32 ordered groups with
float32 source arrays and JSON reconstruction. Existing registered-factor
enumeration and Gaussian covariance oracles remain the mathematical authorities.

#### Array and learning resolution

`resolution/resolve.py:resolve_compile_data` accepts the expanded `Template`,
array overrides/root, `TopologyLayout`, and complete registered/specialized
drafts. It returns one immutable `ResolvedCompileData`, not an `Arena` or a
schedule. This value contains parameter arrays, final ordinary plans,
observation/member addresses, writable-member facts, validated hard constraints,
prefix arrays, learning plans, and the unchanged functional μ3/global-goal plans.
The compiler facade reuses its published maps, arrays, and plans by identity.

`resolution/sources.py` owns override → existing file → initializer precedence.
It consumes the ordered source catalog, invokes declared shape providers only
when an initializer needs them, and checks covariance in the source dtype before
float64 host packing. Canonical composite packing shapes do not replace the
historical first-role initializer fallback. Registered packers see every resolved
model blob; specialized packers consume their declared inputs. Family owners
retain probability-to-log conversion, concentration interpretation, covariance
inversion, and constraint-payload meaning; the resolver chooses none of these
from factor names or runtime key suffixes.

Private builders remain mutable through the ordered validation pass. Existing
checkpoints run from source loading through conditioning/prior checks, composite
packing, registered and mixed-domain groups, constraints, semiring/DELTA checks,
observation lengths, and global-goal validation. Prefix conversion precedes
learning validation; immutable numeric publication follows it. This preserves
both overflow-versus-learning failures and the legacy EF callback's late
object-array rejection. `resolution/addresses.py` consumes declared write and
statistic-source eligibility plus parameter transforms and learning layouts.
No learning cadence, inference rule, or serialized schema changes here.

Final edge tagging, interior entropy-ledger tables, and arena construction
live in `assembly.py`. Assembly consumes the resolved prefixes without
calculating them again. `tests/test_resolution.py` checks complete data/address
parity across the compiler characterization models, failure ordering, and reuse
without mutable aliases; existing family and learning tests remain the numerical
authorities.

#### Final arena assembly

`assembly.py:assemble_arena` accepts topology, registered and specialized drafts,
resolved compile data, and the chosen semiring. It joins the declared parameter
edge tags with raw topology, groups Gaussian/EF interior-edge pairs for the
entropy ledger, and constructs the immutable `Arena`. It needs no `Template`,
source files, initializer, numerical packer, or registry lookup. Published
parameters, prefixes, and plans are reused, not copied. Discrete interior groups
and schedule fingerprints remain derived by their existing consumers.

`assembly_checks.py` checks the cross-stage joins before publication. Every
original factor must have exactly one execution owner, either ordinary or
specialized, including absorbed goals and priors. Equality references bind to
specialized plans without counting those factors twice. Ownership is joined by
original member identity, not a globally unique plan name. Declared entropy
exclusions, parameter-edge tags, and attached constraints must agree with their
owners. Resolved plan addresses and functional/shared-goal owners must retain
their published references; prefix lengths must match their logical slot counts.

Parameter-message/objective owners are separate from factor execution. Shared
goal contributor rows and carrier slots must agree with the completed GFE plans,
and each original contribution appears once; several groups may reference the
same shared owner. Functional μ3 rows must match their declared members. These
checks inspect completed declarations, never choose a factor's rule, rederive
its energy, or compare numeric parameter values to infer sharing. Mismatches
raise `CompileError`. Indexes are built once per assembly; no whole-template
scan is repeated for each plan or member.

The JAX-free `core/goals.py` translates outcome utilities into ordinary fixed
categorical parameter blobs. Lint in `core/model_lint.py` reads validated factor
roles, parameter edges, DATA ports and constraints. With numeric sources it
also audits the scale and support of fixed categorical preferences on
P-substituted channels. Compilation can emit findings after assembly.
The disabled-DELTA-hardening warning belongs to `Engine.run`, which knows the resolved sweep count.

`compiler.py:compile_template` checks its public semiring argument, expands
plates, runs core validation, captures one registry, and sequences topology,
specialized discovery/admission, registered lowering, specialized completion,
data resolution, and assembly. `specialized.validate_admission` publishes the
existing admission/layout errors at their original checkpoint. Lower-level
owners import compiled values and `CompileError` directly; none imports this
public facade. Its compiled-value exports and used private compatibility
helpers remain available.

`tests/test_assembly.py` checks direct assembly after caller templates/arrays are
discarded, rejects accidental source/packing/prefix callbacks, verifies storage
reuse, and confirms the facade delegates final construction once. Plan names may
repeat across execution-family namespaces; they are not globally unique IDs.
Negative cases remove or duplicate owners and corrupt exclusions, parameter
references, shared-goal carriers, μ3 rows, prefixes, and resolved group membership.

The compiler characterization baseline is `bf6bbe9527b5e1eea9172a30b8c7c214a08ed9ee`,
the completed discrete/Gaussian registration foundation. Compiler extraction
preserves its public plans, parameter addresses, slot order, diagnostics, and
serialized identities. The baseline's ownership is concentrated in these blocks
of `src/cffg/compiler.py` (line numbers refer to that commit):

| Responsibility | Baseline owner | Interpretation to consolidate during extraction |
| --- | --- | --- |
| Public entry | `compile_template`, 646–665 | Semiring argument, plate expansion, and core validation stay at the public boundary. |
| Topology and slot layout | `compile_template`, 666–681, 801–886, 1898–1936 | Degree, incidence, endpoint order, and prefix offsets describe declared structure; conditioning and parameter-edge semantic tags currently enter the same pass. |
| Registered lowering | Remaining-factor classification, 1417–1547 and 1703–1778; `_stack_params`, `_stack_gauss_params` | Registry roles, shapes, conditioning, packing, and same-arena classification recur in admission checks, grouping, and array-shape inference. |
| Specialized lowering | Constraint admission and parameter tags, 677–799; composite discovery/construction, 894–1415; mixed/recurrence/precision plans, 1548–1701; hard constraints, 1780–1854 | Composite claims must precede ordinary grouping. Goal and prior absorption, inferred parameter-edge meaning, and objective ownership cannot be independently rediscovered by each stage. |
| Learning addresses | `_set_member_address`, `_resolve_learnables` | Group construction records parameter roles and transforms; learning resolution interprets those addresses and rejects unsupported source/target pairings. |
| Array resolution | `_resolve_arrays`, `_blob_shape`, `_load_blob`, `_stack_*` | Override/file/init precedence belongs to resolution. Registered shape declarations and specialized shape rules must agree with their lowering owners. |
| Final assembly | `compile_template`, 1856–1972 | Semiring restrictions, delta checks, entropy-edge membership, and array offsets currently finish beside `Arena` construction; assembly must eventually consume validated results, not repeat semantic decisions. |

Schedule construction is a consumer in `cffg.schedule`, not another compiler.
Flooding, scheduled stages, and batched execution use the same arena addresses.
Model JSON and bundles reconstruct the declared template before compilation.
Current and supported legacy agent checkpoints restore runtime data against an
already compiled, builder-defined model. There is no separate host/JIT compiler
pair.
`tests/test_compiler_contracts.py` pins these addresses and identities with
small existing model builders, exact diagnostics at their owning boundary,
float32/float64 source comparisons, and 32 distinct shape groups. The existing
schedule, kernel, learning, AgentSpec, and checkpoint tests retain the runtime
and compatibility proofs; characterization does not replace them.

Compilation has two phases, mirroring PGMax:

1. **Grounding and validation**: plate fragments expand, the complete Template
   validates, arrays resolve, and edges and constraints are classified. Template
   composition, horizon construction, and past/future constraint selection have
   already happened in model builders; observations remain runtime inputs.
2. **Arena layout**: group factors and edges by (type, shape) into dense arrays;
   messages live in one flat log-space tensor per direction with gather/scatter
   index maps. One synchronous sweep and the BFE ledger are jitted. Exact
   two-pass schedules fuse propagation, certification, support checks, and the
   ledger. Periodic scheduled stages use `jax.lax.scan`. Ordinary iterative
   runs use a compiled convergence loop. Structure edits rebuild the host
   arena and its numeric addressing tables. Matching table layouts reuse
   compiled executables.

Grounding derives variable degree and port incidence in linear passes over the
factor endpoints and ports. Validation owns the port invariant; arena layout
derives the same transient indexes for conditioned-output checks and dangling
edge binding. Neither pass serializes those indexes or rescans the complete
template for each variable. The incidence work is therefore `O(V + I + P)` in
variables, factor endpoints, and ports.

The generative destination tree lives on `FactorSpec.recurrence_tree` and the
source-regime by preorder-gate map on `FactorSpec.recurrence_owners`. Schema
1.3 stores each gate's identity and ordered children, every destination label,
and every owner index. Schema 1.2 restores its declared tree with independent
source-specific coefficients. Earlier recurrence documents restore an ordered
decision list with the same independent owners. The bundle verifies its stored
source document hash before migration. Topology- and owner-aware edit tags
preserve both declarations through scoping, plate grounding and edits.

Each recurrence parameter bank resolves a role and point shape to a stack of
distinct named blobs. Two readers of a shared blob address the same stack row.
A factor gathers the coefficient row for each use from its ordered map.
Numerical equality never establishes parameter sharing. Learning reduces
signed gate counts and curvature by owner before forming outer products.
The generic learner adds factor contributions in float64 and installs each
owner's posterior mean. The learning descriptor binds the tree and ordered
owner map to the named readers and stored prior/posterior arrays.
Recurrence groups share their ordered child indices across factors with the
same regime size, drive dimension and branch map. A preorder pass accumulates
bounded log scores at each leaf. A reverse pass sums the joint regime mass in
each subtree to recover gate exposure and signed success. Both passes use
quadratic scratch in the number of regimes. The table adds two 32-bit node
indices per gate to the compiled plan. Decision lists use the original prefix
sums. Internal gates add no message slots, parameters beyond the supplied
coefficients, or Bethe edge entropies. The resource estimator counts the
resulting state and parameter buffers. The child table is static plan data.
The categorical component classification around a recurrence is separate
from this within-factor tree.

The repeated rSLDS slice has no private IR or rule path. Ordinary arena grouping
lowers its `recurrence_link`, `gaussian_mixture_linear`, `gaussian_linear`, and
equality members into a constant number of shape-batched operation bodies as
the horizon grows. The historical cold-cost defect was quadratic host incidence
lookup before that lowering, not one JAX operation body per slice. Removing the
rescans leaves the grouped plans, schedule, message rules, ledger, and runtime
statuses unchanged.

Executable reuse stops at the structural boundary. Template structure selects
the arena and auto schedule; schedule content is fingerprinted against that
arena. Horizon, factor dimensions/cardinalities, and schedule therefore select
different static programs, while JAX specializes those programs by input shape
and dtype. Observations and every named parameter family live in `State` and
remain dynamic executable inputs, so same-shape values reuse the engine without
changing serialized model meaning. The rSLDS cold benchmark compares the
pre-index and indexed commits in fresh processes and requires exact equality of
support and statuses plus dtype-scaled parity of messages, marginals, Gaussian
moments, and Bethe free energy.
