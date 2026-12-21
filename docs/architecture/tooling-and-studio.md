[← Back to Architecture Index](README.md)

# Testing Tiers, Resource Estimator, Studio, and Visualization

This document covers the engine's three-tier verification suite, static and empirical
memory/cost analysis (`cffg.resource_analysis`), the Git-backed CFFG Studio model
workstation (`cffg.studio`), paper-notation diagram rendering (`cffg.viz`), and the runtime
dependency policy.

## Three-Tier Verification Suite

Every rule family and solver ships against both analytical/reference goldens and the
numerical robustness contract—exercising sparse/exact-zero support, improper or vacuous
incoming messages, float32 precision, and $10\text{–}100\times$ fixture domain scale:

| Verification tier | Canonical fixtures & independent oracles |
|---|---|
| 1. Undirected & CSP | Ising/Potts grids and mini-Sudoku: checks BP marginals, hard constraints, and Bethe free energy against exhaustive enumeration and PGMax parity (`tests/test_engine_tree.py`). |
| 2. Sequential prediction | Discrete HMMs (`tests/test_engine_hmm.py`), linear-Gaussian Kalman chains (`tests/test_kalman.py`), scalar EF trees (`tests/test_ef_engine.py`), and switching Kalman/rSLDS chains (`tests/test_mixg.py`, `tests/test_rslds_topology_workflow.py`) against exact forward-backward smoothers, $-\log Z$ tree identities, and Dirichlet/MNIW parameter recovery. |
| 3. Epistemic active inference | T-maze benchmarks cross-checked against `biaslab/LAIF`: (a) known-$A$ policy posteriors reproducing Part I Fig. 28 ($\approx [.20, .30, .30, .20]$ then $[.25, .13, .35, .26]$ and cue-first foraging), (b) multi-trial $A$-learning win-rate curves where GFE outperforms single-bead BFE ablations (Part II Fig. 9), and (c) `DELTA`-constrained MAP policies; plus `tests/test_behavioral_epistemics.py` verifying costly-cue Bayes relevance against distractors, post-observation satiation, sensor-quality/cost monotonicity, realized information gain, regret, and convergence honesty. |

Property invariants apply across all tiers: interior edge entropies are never
double-counted, log-space messages remain normalized, tree BP is exact, and tree VMP
decreases BFE monotonically.

## Dashboard compilation cache

`uv run python tools/dashboard.py --run-suite` caches compiled JAX programs
that take at least 10 ms to compile. All tests still run on each invocation.
Direct pytest runs, imported JUnit reports and library consumers keep their
existing settings. The runner leaves device selection and worker counts alone.

| Setting | Behavior |
|---|---|
| macOS | Workers share `~/Library/Caches/cffg/jax-tests`. |
| Linux, including NVIDIA hosts | Use `$XDG_CACHE_HOME/cffg/jax-tests` with an absolute cache root, otherwise `~/.cache/cffg/jax-tests`. |
| Override | Set `JAX_COMPILATION_CACHE_DIR` to a private absolute local path. Keep it stable across worktrees. An unsafe or inaccessible location warns and disables persistence. |
| Uncached | Pass `--no-jax-cache` or set `JAX_ENABLE_COMPILATION_CACHE=false`. Use a trusted runner and isolated environment for untrusted changes. |

[JAX treats cache writers as trusted](https://docs.jax.dev/en/latest/persistent_compilation_cache.html).
Only share a directory across trusted runs. The dashboard passes the override
to pytest and its workers through `CFFG_SUITE_CACHE_DIR` so JAX in ordinary
child processes does not automatically use that directory.

Workers share one `executables.sqlite3` file, capped at 2 GiB including
indexes and free pages.
SQLite uses temporary rollback journals during writes. Independent XLA
autotuning and kernel files are disabled for the managed cache.

The test-only adapter in `tools/suite_cache.py` replaces the pinned JAX
file store during pytest. JAX retains executable keys, verification and
serialization. An indexed access time enables least-recently-used eviction
without scanning all entries for each insert. If a timestamp update needs
an extra page at capacity, the hit keeps its previous timestamp.
Check the fresh-process reuse and invalidation test when upgrading JAX,
which has no public store hook.
See the [timing study](../../notes/benchmarks/jax-persistent-cache.md).

## Resource Estimator (`cffg.resource_analysis`)

`resource_analysis` separates exact persistent `State` byte accounting from XLA compiler
buffer plans and empirical wall-clock profiles (`tests/test_estimate.py`):

- **Persistent state bytes (`state_storage`)**: Counts every named arena and parameter leaf
  of the initialized `State` pytree in its active dtype, scaling requested batch sizes with
  integer overflow guards before allocation.
- **Planned XLA buffers (`executable_reports`)**: Lowers full argument signatures for
  flooding sweeps, active `two_pass` / `colored` / `mixed` units, and priming executables
  to extract backend FLOP/cost units and peak planned device/host memory
  (`arguments + outputs - aliases + temporaries`).
- **Synchronized empirical timings (`estimate`)**: Times completed, device-synchronized
  warm calls while distinguishing single-pass exact executions from iterative solver loops.

## Studio model workstation

`cffg.studio` pairs a Git-versioned model library with an interactive browser canvas,
experiment runner, and revision-checked command interface shared identically by browsers
and autonomous CLI agents (`tests/test_studio.py`, `tests/test_edit_codec.py`).

### Coordinate permutations

A same-size bijection in Studio's map policy uses `cffg.core.FactorAxisMap.permute`.
The list gives the old index at each new position. Tied arrays, equality legs and
rolling prior/posterior pairs use one ordering. Parent slices move independently
inside concatenated affine, noisy-max and additive-logit parameters.
Covariances move on both axes, and categorical DATA values use the inverse map.
An ordinal noisy-max output has a fixed order. Unsupported factors fail before publication.
Changing dimension or splitting states follows the separate resize path.

A Gaussian coordinate map moves each interval restriction and planned action
index with its input component, including when the vector grows. Remove or
retarget a restriction before dropping its component. A bounds array and a
range DATA port always keep their lower and upper endpoints in that order.

For compact plates, the editor uses the expanded wiring to find every consumer
and returns the original compact structure. A scoped variable selects the same
coordinate order in every copy. The edit moves each shared parameter once,
reorders each private array independently, and carries the order through host
and sibling factors tied to those parameters. Bound observations use the
concrete port name (for example, `pix/0/read`). Labels may name the variable
or its port. Studio stages these changes together with priors and posteriors
before publishing a plate edit or accepting a proposal.

### Git-Backed Library, Sidecars, and Camera Tours (`cffg.studio.library.Library`)

- **Atomic model revisions**: Publishes fully staged Git trees via conditional updates to a
  central bare repository's `main` ref under `models/<id>/` (hydrating large arrays via Git
  LFS on export). Metadata edits preserve accepted model bytes; structural edits serialize,
  reload, and pass compiler admission before publication.
- **Digest-bound Studio sidecar**: Workspace archives pair native `.cffgz` bundles with a
  sidecar storing stable selection anchors, annotations, review threads, recipe hints, grid
  offsets, and guided tours.
- **Guided camera playback**: Tour stops frame a whole scope, a single anchor, or an
  ordered anchor group across parent and plate coordinate boxes. Animated playback
  pull-backs to encompass departure and destination SVG geometry (including offscreen
  labels), pans, and zooms in while respecting browser motion preferences and canceling
  in-flight loads on page changes.

### Loopback Server, Interactive Canvas, and Sandboxed Experiments

- **Server & search**: Tailscale Serve supplies owner identity to a loopback listener with
  role-based local tokens and a rebuildable SQLite FTS5 file projection, decoupling host
  search and subprocess solver jobs from browser rendering.
- **Scene layout & Option-hover help**: The viewport-culled canvas renders domain-colored
  `cffg.viz` items (shared with the outline and inspector), places unrolled recurrences in
  chronological columns with spring-relaxed vertical lanes and orthogonal wire corridors,
  and highlights topological equality/blob neighbors on hover. Controls reference stable
  IDs in content-versioned `static/tooltips.json` (storing factual drafts, reviewed
  wording, and approval state, displayed via Option-hover or the footer help toggle).
- **Append-only experiments & OCI containers**: Experiment directories pin a bundle, input
  contract, and observations across browser disconnects. Fresh workers report JAX compile
  times, exact schedule status, planned buffers vs. peak process RSS, warm timing samples,
  and multi-budget replay traces. Generated simulators execute in network-free, read-only,
  resource-limited OCI containers validated against declared `DATA` ports.

### Studio hybrid planning

A `plan_hybrid` experiment pins the selected revision, bundle digest, live learner
points and observation tape. It calls the chain solver directly.

Exact plans report path count and log evidence. Paired plans retain their
variational energy trace and clique width. An incomplete solve withholds the
command.

## Diagram Rendering Pipeline (`cffg.viz`)

```mermaid
flowchart LR
    D["1. diagram.derive — Explicit CFFG Semantic Model"] --> C["2. compress.present — Levels 0-4 Presentation Directives"]
    C --> L["3. layout.layout — Chronological Rectilinear Grid & Corridors"]
    L --> S["4. scene / svg.to_svg — Hit-Testable Scene Graph & SVG/PNG"]
```

Templates render in the visual algebra of Part I §5 through four standalone, individually
importable stages (`tests/test_viz_layout.py`):

1. **`diagram.derive`**: Makes default variational beads explicit (joint node beads,
   internal edge normalization beads) and applies constraints, ports, blobs, distinct `ℝᵈ`
   Gaussian `VariableSpec.dim` tags, and compiler-mirrored GFE composite boxes.
2. **`compress.present`**: Applies Part I p. 19's four visual compression levels (`0` =
   Fig. 14 through `4` = Fig. 19) purely as presentation directives while retaining beads
   on nodes incident to point-mass edges (the $f_d$ case).
3. **`layout.layout`**: Places glue-anchored temporal rails left-to-right, selector
   branches above, observation/goal stacks below, and indexed recurrence chains in
   chronological columns. Routes wires perpendicularly along clear grid lanes, stacks
   disconnected components by framed extent, and sizes collision-free terminal caption
   extensions exposed via `Scene.labels()`.
4. **`scene` / `svg.to_svg`**: Emits a typed scene graph carrying `factor:`, `var:`,
   `port:`, `blob:`, and `gfe:` hit-test references (with outer rings on continuous
   `DATA`/`OPEN` terminals), serializing dependency-free SVG (or PNG via optional
   `cairosvg`) pinned by golden SVGs.
5. **Schedule overlays (`derive_schedule_overlay`)**: Validates compiled scatter slots
   against template incidence, expanding priming, scans, batches, and flooding/mixed writes
   into ordered `MessageEvent`s and coalesced `MessageArrow`s inspectable per step via
   `select_step(i)` (reproducing Part I Figs. 23, 24, and 27 message-flow views).

## Dependency and Interchange Policy

| Category | Packages & architectural rationale |
|---|---|
| Direct runtime dependencies | `numpy` (host compilation, serialization, readouts), `jax` (numerical rules, JIT/vmap, `jax.scipy.special`), `equinox` (`State` pytrees, filtered JIT/vmap), `safetensors` (external parameter-blob loading; `.cffgz` bundles store `.npy` members). |
| Dev & optional groups | `pytest`, `scipy` (independent distribution/ODE oracle), optional `cairosvg` (`viz` extra), and benchmark-isolated `dynamax` / `simglucose`. |
| Deliberately excluded | Flax/NNX, NumPyro, BlackJAX, Distrax/TFP, PGMax, `inferactively-pymdp`, Optax, JAXopt, `jaxtyping`, Chex, Hypothesis, and ONNX. |

Three long-term structural positions anchor the stack:

- **JAX-free core IR**: `cffg.core` imports neither JAX nor Equinox so templates load,
  validate, and edit cleanly without an accelerator stack.
- **Native `.cffgz` interchange (no ONNX)**: ONNX encodes directed operator DAGs and cannot
  represent symmetric factor-graph ports, variational constraint beads, or P-substitution.
- **Native Bethe ledger**: Third-party probabilistic libraries (Distrax, TFP, PGMax, pymdp)
  serve only as conceptual or test-oracle references because none expose the node/edge
  free-energy decomposition that defines the CFFG convergence and policy-scoring contract.
