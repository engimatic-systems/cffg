[← Back to Architecture Index](README.md)

# Core IR, Serialization, and Compiler

`cffg.core` defines the pure-Python, JAX-free intermediate representation, atomic graph
edit vocabulary, and portable `.cffgz` archive format. The multi-stage compiler lowers
validated templates through topology layout, specialized and registered structural
lowering, data/learning resolution, and cross-checked assembly into immutable `Arena`
blueprints (or `IntervalForest` plans for interval-only graphs).

## 1. JAX-Free Core IR (`src/cffg/core/`)

Importing `cffg.core` never imports JAX or Equinox. The top-level `cffg` facade
uses `__getattr__` to resolve `_EXPORTS` from their owning module on first access
and loads `_SUBPACKAGES` lazily. The [checked facade inventory](../CAPABILITIES.md#5-package-facade-exports)
lists the supported names and their extension namespaces.
`core/metadata.py` supplies built-in identities during cold loads. Kernel and
mean registries provide live lookups once loaded, including removals and version changes.
Host array checks for goals and compilation live in `core/numeric.py` and `core/intervals.py`.

| IR component / module | Architectural contract |
|---|---|
| `VariableSpec`, `FactorSpec`, `ConstraintSpec` (`core/ir.py`) | `VariableSpec` declares discrete `cardinality`, Gaussian `dim`, or scalar `ef` family tags. `FactorSpec` binds a factor `type` to variable roles, `param_blobs`, `param_edges`, optional nonlinear `function`, and optional `recurrence_tree` / `recurrence_owners`. `ConstraintSpec` carries `DELTA`, `MEAN_FIELD`, `MOMENT_MATCHING`, and `P_SUBSTITUTION` beads; normalization, marginalization, and derived GFE composites are not separate IR nodes. |
| `Template.clock` (`core/clock.py`) | A [host clock](time.md#boundary-contract) names action and observation DATA ports. Scope port paths with the graph. Keep source identities stable. A plate declares sources on its host. Merge graphs before declaring a joint clock. Compilation and bundle rewrites carry the same schema. |
| `Template` ports (`PortRole`) | Boundary edges declare `data`, `goal`, `prior`, or `glue` ports. A complete model is valid iff every port terminates at bound data, a prior/goal, or a glue bond—one invariant governing rollouts, unrolling, `compose`, and dangling-edge detection (`tests/test_ir.py`). |
| Endpoint moment matching (`core/moment_matching.py`) | `moment_matching(factor, role, projection="gaussian_first_second")` targets one factor endpoint ($\mathbb{E}[X], \mathbb{E}[XX^\top]$); roles stay local across scoping, composition, and plates. Gaussian bindings advertise supported `moment_projections` (exact for Gaussian prior/linear; D13 surrogate for nonlinear). `migrate_moment_matching` upgrades legacy factor-only payloads, which compilation and viz reject. |
| P-substitution detail guard (`core/constraint_details.py`) | Detects conflicting duplicate `P_SUBSTITUTION` declarations or raw detail keys before dictionary conversion in `validate.py` (`ModelError`), `serialize.py` (`ValueError`), and bundle hashing. Canonical JSON equality ignores key order while preserving numeric forms (`1` vs `1.0`), missing vs. explicit keys, and unknown fields (`tests/test_constraint_details.py`). |
| Rolling agent bindings (`AgentSpec`, `BeliefBinding`) | Serializes planning action readout, perception action/observation `DATA` ports, and persistent `BeliefBinding`s (state blocks, prior factor, filter variable, `BoundaryFactorization`, optional episode learnable). Participates directly in `structure_hash`. |
| Recurrence destination trees (`FactorSpec.recurrence_tree`, `recurrence_owners`) | Schema `1.3` serializes gate IDs, ordered children, destination leaf labels, and a source-by-preorder-gate owner index map (migrating `1.2` trees and earlier decision lists after hash verification). Preorder log-score accumulation and reverse subtree-mass passes use $O(K^2)$ scratch and two `int32` child indices per gate with zero extra message slots or Bethe edge entropies. Parameter banks deduplicate shared named blobs (never by numeric equality) and pool float64 gate statistics by owner. |
| Goal utilities & model lint (`core/goals.py`, `core/model_lint.py`) | `core/goals.py` translates outcome utilities into fixed categorical parameter blobs without JAX. `core/model_lint.py` audits factor roles, parameter edges, `DATA` ports, and fixed categorical preference scale/support on P-substituted channels (`Engine.run` emits the disabled-`DELTA`-hardening warning once sweep count is resolved). |
| Atomic graph edits (`core/edits.py`) | `check_edits` validates and `apply_edits` atomically commits typed action sequences (`AddVariable`, `ReplaceVariable`, `AddFactor`, `RemoveFactor`, `RemoveVariable`, `ReplaceFactor`, `AddConstraint`, `RemoveConstraint`, `DeclarePort`, `RemovePort`, `AddBlob`, `RebindBlobPath`, `SetPlateDims`), serialized via `bundle_to_json` / `bundle_from_json` alongside template-level `compose`. |
| Structure proposals (`cffg.agents.structure_proposals`, `agents/structure_operators.py`) | Replays ordered edit bundles and typed-port compositions with scoped factor arrays. Candidate IDs hash the full recipe; relocatable blob digests cover named shapes, dtypes, and exact C-order bytes (requiring explicit values for added/rebound blobs). Operators resize all incident axes, including self-transitions, and remove obsolete affine input blocks. The [test fragments](../../tests/oracles/structure_fragments.py) illustrate how `.npz` archives bundle a `Template`, observation meanings, re-verified ports, sorted numbered blobs, and exogenous contact/agency metadata. |

## 2. Serialization, Initializers, and Portable Bundles

Model structure lives in JSON while numerical arrays remain out-of-line, guaranteeing that
any compiled arena is reconstructible from its template plus array data
(`tests/test_serialize.py`, `tests/test_bundle.py`, `tests/test_bundle_resume.py`).

| Format / mechanism | Contents & invariants |
|---|---|
| Template JSON (`model.json`) | Versioned structural schema (`1`, `1.1` for scoped plates, `1.3` for recurrence trees). References external `.npy` or `.safetensors` files by relative path. `structure_hash` hashes topology, constraints, `AgentSpec`, and learning identities while ignoring blob paths and initializer specs. |
| Initializer specs (`BlobRef` + `cffg.compiler.inits`) | Canonical warm-start specs (`uniform`, `one-hot`, `sticky`, `banded`, `shift`, `seeded-random`, Gaussian `eye`/`SPD`, plus a `strength` multiplier turning probability templates into Dirichlet counts). Resolution order: **explicit array override > existing blob file > init spec**. |
| Portable bundle (`.cffgz`, schema `"2"`) | Atomic ZIP containing `model.json` (plates kept compact), `blobs/` (reversible per-segment encoding), `learning/<%owner>/<prior\|posterior>/<%key>.npy` (independently percent-encoded), and `manifest.json` (complete point/learning inventories, NPY hashes, exact shape/dtype/byte digests; e.g., the 22-array rSLDS learning archive). |
| Agent runtime checkpoint (`.npz`) | Reserved for `RollingAgent` runtime state (many small arrays not needing `np.load` memory mapping): versioned manifest, window structure and static-parameter hashes, solver/action/precision settings, named belief shapes, cadence, NumPy RNG, `Learnables`, and learned-goal state. Stages validation before committing and supports explicit legacy analytic migration. |

`load_bundle` verifies unique safe ZIP members, exhaustive inventories, hashes, compiler
shapes, and family states before returning a `LoadedBundle` (template, caller-owned point
arrays, manifest, and `Learnables` holding immutable priors and current posteriors). On
resume, `Learnables.write` installs posterior inference parameters into a fresh `State`.
`save_bundle` snapshots state under the learner's update lock, verifies exact archive
bytes, and atomically `fsync`s and replaces the destination (`tests/test_bundle_resume.py`
verifies parity across all families, float32, tied sources, sparse statistics, and 64
scoped plate owners). Older alpha bundle schemas fail explicitly without synthesizing
missing posterior provenance.

## 3. Exact Interval Forests (`cffg.kernels.intervals`)

Models declared exclusively over bounded interval domains compile to `IntervalForest`,
selected by `Engine` at construction and stackable in `Colony` across matching numerical
layouts.

Each coordinate maintains sorted disjoint half-open cells `[low, high)` carrying absolute
log heights (unit likelihood = one whole-line cell; zero support = empty list; structural
zeros sit between cells). Pushforwards across bends add at most one cell, pulling back a
constant-height likelihood moves only endpoints, and multiplying cell lists of lengths
$n, m$ yields at most $n + m - 1$ intersections. Infinite normalizers, zero-volume
evidence, transformed-endpoint collapse, and storage exhaustion return distinct failure
codes (see D13a for the unit-mass conditional and graph-chart measure).

Directed message dependencies determine admissible forests and a topological two-pass
order. Complete propagation checks `DATA` unary likelihood terms plus one positive entropy
correction per edge minus each deterministic activation's graph-chart input entropy against
one normalizer per connected component.

## 4. Immutable Compiled Blueprints (`cffg.compiler.compiled`)

`cffg.compiler.compiled` is the leaf owner of `Arena`, compiled plan/address records, `FrozenArray`,
and the `NEG` log-space zero sentinel (`cffg.compiler` re-exports them for compatibility).
It depends only on NumPy and host kernel declarations, importing neither compiler
orchestration, runtime code, nor JAX at module load (`tests/test_compiled.py`).

Constructors snapshot caller mappings (read-only), sequences (tuples), and numeric arrays
(`FrozenArray`). `FrozenArray` rejects zero-copy NumPy exports (preventing read-only bypass
via `np.ufunc.at` on CPU views), copies lazily at JAX boundaries, indexes private storage
before conversion, and shares immutable payloads across `dataclasses.replace`.

`FactorAxisMap` reconciles tied parameter blocks before a structure proposal changes
any arrays. `apply_scoped_edits` validates the parent and modified plate declarations
as one transaction. `ReplaceVariable` preserves each port and `RemoveBlob` drops an
obsolete private binding from its plate. A changed source, scope or numeric input
invalidates the proposal identity.

`propose_operator(..., reserve=spec)` compiles both endpoints against the requested
capacity. Explicit limits reject overflow. Geometric buckets can change and kernels
without a domain embedding keep their exact shape. Structural edits rebuild a fresh `Arena`. Observations, messages, hard-constraint payloads,
and learned parameters update dynamically inside per-instance `State` (`Arena.log_params`
stores initial default values only).

## 5. Multi-Stage Compiler Pipeline (`cffg.compiler`)

```mermaid
flowchart LR
    T["Template + Blobs"] --> V["Plate Expansion & core.validate"]
    V --> TOP["topology.build_topology (TopologyLayout)"]
    TOP --> SD["specialized.discover_specialized (SpecializedClaims)"]
    SD --> RL["registered.lower_registered (RegisteredPlanDrafts)"]
    RL --> SC["specialized.complete_specialized (SpecializedPlanDrafts)"]
    SC --> RES["resolution.resolve_compile_data (ResolvedCompileData)"]
    RES --> ASM["assembly.assemble_arena + assembly_checks"]
    ASM --> A["Immutable Arena"]
```

`compiler/compile.py:compile_template` checks the semiring argument, grounds plates, runs
`core.validate` (`ModelError`), captures a single `RegistrySnapshot`, and sequences five
lowering stages. `CompileError` (defined in `kernels/packing.py`) and
`specialized.validate_admission` preserve exact diagnostic precedence across admission,
parameter layout, conditioning, composite/registered packing, constraints, semiring/DELTA,
and learning checkpoints.

| Stage | Module owner | Input → Output | Core responsibility & test authority |
|---|---|---|---|
| 1. Topology | `cffg.compiler.topology` | Expanded `Template` → `TopologyLayout` | Linear $O(V + I + P)$ pass snapshotting read-only `FactorDeclaration`s, degrees, sorted endpoints, ports, own/opposite slots across the 3 independent slot domains (discrete, Gaussian, EF), segment lengths, and `DATA` candidates without reading blobs (`tests/test_topology.py`). |
| 2. Specialized discovery & completion | `src/cffg/compiler/specialized/` | `TopologyLayout` → `SpecializedClaims` → `SpecializedPlanDrafts` | `discover_specialized` claims multi-arena, composite, parameter-edge, equality, and hard-constraint factors before ordinary grouping; `complete_specialized(claims, OrdinaryMembership)` completes recurrence components using ordinary BP membership (`tests/test_specialized.py`). |
| 3. Registered lowering | `src/cffg/compiler/registered/` | `TopologyLayout` + `SpecializedClaims` → `RegisteredPlanDrafts` | `lower_registered` groups remaining discrete (`GroupPlan`), Gaussian, and EF factors by numeric shape key and frozen kernel handle; records `ArrayRequirement`s and unresolved observation intent without reading blobs (`tests/test_registered.py`). |
| 4. Data & learning resolution | `src/cffg/compiler/resolution/` | Drafts + array sources → `ResolvedCompileData` | `resolve_compile_data` resolves override → file → init sources (`sources.py`), checks source-dtype covariances before float64 packing, assigns Gaussian/EF observation rows (`observations.py`), computes `int64` slot prefixes (`prefix_offsets`), and resolves `MemberAddress`es and `LearnPlan`s (`addresses.py`; `tests/test_resolution.py`). |
| 5. Arena assembly | `compiler/assembly.py`, `compiler/assembly_checks.py` | Drafts + `ResolvedCompileData` → `Arena` | `assemble_arena` verifies cross-stage joins in one indexed pass, merges parameter-edge tags with topology, groups Gaussian/EF interior-edge entropy pairs, and publishes `Arena` with zero file, packer, or registry access (`tests/test_assembly.py`, `tests/test_compiler_contracts.py`). |

### Specialized Submodule Owners (`src/cffg/compiler/specialized/`)

Specialized claimed factors and ordinary registered factors form a **disjoint, exhaustive
partition** of every factor in the grounded `Template`:

| Submodule | Lowering responsibility |
|---|---|
| `compiler/specialized/discovery.py` | Admission traversal, parameter-edge shape/axis tags, composite claims, domain routing, and specialized initializer shapes (delegating registered capability checks to `compiler/registered/capabilities.py`). |
| `compiler/specialized/composites.py` | Named `lower_*` builders for Dirichlet parameter paths, categorical/transition GFE, hybrid GFE, and functional `mu3` metadata. |
| `compiler/specialized/mixed.py` & `compiler/recurrence_topology.py` | Named `lower_*` builders for Gaussian mixtures, structured recurrence, and `gaussian_prec` plans. |
| `compiler/specialized/constraints.py` & `structural.py` | Hard-constraint `ConstraintDraft`s (deferring `k`/table resolution to family validators), equality plans, edge `DELTA` bindings, and semiring gates. |
| `compiler/goal_parameters.py` & `compiler/specialized/packing.py` | `build_goal_parameter_plans` global goal pooling and family-owned array packers using named `ArrayRequirement` recipe IDs. |
| `compiler/specialized/__init__.py` & `contracts.py` | `CompositeOwnership` map linking every original factor/constraint to its execution owner, absorbed priors/goals (explicit even when `GfePlan.goal_members` is empty for fixed goals), entropy exclusions, and `mu3` / shared-goal overlays. |

Transition GFE absorbs no facing factor and retains output edge entropy, whereas
categorical and hybrid observation GFE exclude only the substituted output; Dirichlet
parameter carriers are excluded separately via their parameter tags.

### Registered Requirements, Scaling, and XLA Executable Reuse

`compiler/array_requirements.py` defines `ShapeRequirement` (wrapping `ParameterSpec`),
`SourceRequirement`, `MemberRequirement`, and `ParameterRuntime` so `compiler/resolution/addresses.py`
binds transforms and learning layouts declaratively without parsing runtime key suffixes.
External shape callbacks run strictly at initializer or packing checkpoints via
`compiler/registered/packing.py`, followed by abstract JAX shape checks in `kernels/runtime.py`.

Because topology indexing runs in $O(V + I + P)$ without rescanning the template per
variable, repeated temporal slices (such as rSLDS horizons) lower `recurrence_link`,
`gaussian_mixture_linear`, `gaussian_linear`, and `equality` factors into a constant number
of shape-batched JAX operation bodies. `cffg.vm.schedule` consumes `Arena` addresses directly;
static XLA executables specialize on template topology, schedule fingerprint, factor
shapes, and dtype, while observations and all `State.params` remain dynamic runtime inputs.
