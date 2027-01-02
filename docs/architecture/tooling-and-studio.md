[← Back to Architecture Index](README.md)

# Testing Tiers, Resource Estimator, Studio, and Visualization

This document covers the engine's three-tier verification suite, static and empirical
memory/cost analysis (`cffg.vm.resource_analysis`), the Git-backed CFFG Studio model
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

## Active tools

Each row lists exact filenames relative to `tools/`. Add a tool here with its live
consumer or verification purpose. Keep one-off measurements in the corresponding
study checkout. The AXIOM sources stay together for archive and replay compatibility
until a pinned external replay can replace them.

| Consumer or purpose | Directory | Files |
|---|---|---|
| Test runner and history | `.` | `dashboard.py`, `suite_cache.py`, `suite_selection.py`, `test-suite-runtimes.json` |
| Private wheel release workflow | `.` | `build_release_wheel.py`, `publish_release_wheel.py` |
| Documentation and diagrams | `.` | `check_docs.py`, `render_doc_diagrams.py` |
| Studio installation and checks | `.` | `install_studio.py`, `check_studio_help.py`, `check_studio_tour_motion.py` |
| Studio container build | `studio-simulator` | `Dockerfile`, `requirements.txt` |
| Runtime scheduling and sparse transitions | `.` | `benchmark_ordinary_iteration.py`, `probe_sparse_transition.py` |
| Regression scoring | `.` | `changing_corridor_score.py`, `rslds_topology_scores.py` |
| D03 goal comparisons | `.` | `compact_goal_score.py`, `paired_goal_score.py`, `paired_goal_score_check.py`, `partial_goal_comparison.py`, `partial_goal_comparison_check.py` |
| D13 reactor fixtures and archived window replay | `.` | `benchmark_cstr_chain.py`, `cstr_runtime_fixture.py`, `pcgym_followup.py` |
| D15 bounded action oracles | `.` | `cstr_bounded_comparison.py`, `cstr_box_moments.py`, `cstr_box_oracle.py` |
| D17 contingent planning | `hierarchy` | `benchmark_contingent.py`, `compare_contingent_search.py` |
| Glucose and scheduling tests | `benchmarks` | `__init__.py`, `glucose.py`, `glucose_scoring.py`, `scheduling.py` |
| AXIOM actor and archive compatibility | `axiom/axiom_models` | `__init__.py`, `axiom_agent.py`, `axiom_checkpoint.py`, `axiom_cached_plan.py`, `axiom_planning.py`, `axiom_rollout.py` |
| AXIOM observation and motion | `axiom/axiom_models` | `axiom_observation.py`, `axiom_motion.py`, `axiom_slots.py`, `axiom_spatial.py`, `axiom_tracking.py`, `axiom_prediction.py`, `frame_regression.py` |
| AXIOM mixture and reduction | `axiom/axiom_models` | `axiom_banks.py`, `axiom_evidence.py`, `axiom_interaction.py`, `axiom_mixture.py`, `axiom_reduction.py`, `axiom_reduction_schedule.py`, `_axiom_reduction_scores.py` |
| AXIOM archive and campaign | `axiom` | `checkpoint_cost.py`, `evaluation_actor.py`, `evaluation_checkpoint.py`, `evaluation_campaign.py`, `evaluation_campaign_check.py`, `evaluation_episode.py`, `evaluation_game.py`, `evaluation_game_check.py` |
| AXIOM planning and reporting | `axiom` | `evaluation_planning.py`, `evaluation_planning_check.py`, `evaluation_reduction.py`, `evaluation_reduction_check.py`, `evaluation_report.py`, `explode_report.py`, `explode_report_check.py` |
| AXIOM reference inputs and checks | `axiom` | `reference_cases.json`, `reference_intermediates.py`, `reference_protocol.json`, `reference_protocol.py`, `reference_protocol_check.py` |
| AXIOM perception and replay | `axiom` | `acted_smoke.py`, `frame_continuation.py`, `frame_regression_probe.py`, `gameworld_replay.py`, `gameworld_replay_check.py`, `scene_replay.py`, `slot_replay.py` |
| AXIOM numerical probes | `axiom` | `mixed_learning_speed.py`, `mixed_probe.py`, `mixed_streaming_probe.py`, `moment_probe.py`, `moment_timing.py`, `online_precision_probe.py`, `online_precision_scale.py`, `online_precision_timing.py`, `precision_report.py` |

## Dashboard compilation cache

`uv run python tools/dashboard.py --run-suite` caches compiled JAX programs
that take at least 10 ms to compile. All tests still run on each invocation.
Direct pytest runs, imported JUnit reports and library consumers keep their
existing settings. The runner leaves device selection and worker counts alone.

By default, the parallel dashboard groups whole files by a stable
hash of their repository paths modulo the worker count. This keeps preceding
traces similar across runs so JAX can reuse nested programs. Each worker
still attests the entire collection. The controller verifies exactly one
result for every selected test. A very slow file can limit throughput.
Passing `--no-jax-cache` restores dynamic whole-file scheduling.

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

## Resource Estimator (`cffg.vm.resource_analysis`)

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

## Studio Model Workstation

`cffg.studio` pairs a Git-versioned model library with an interactive browser canvas,
experiment runner, and revision-checked command interface shared identically by browsers
and autonomous CLI agents (`tests/test_studio.py`, `tests/test_edit_codec.py`).

### Coordinate Permutations (`FactorAxisMap.permute`)

Same-size bijections in Studio's map policy delegate to `cffg.core.FactorAxisMap.permute`
(listing the old coordinate index at each new position): tied blobs, equality branches, and
rolling prior/posterior pairs permute under one shared ordering, while parent slices reorder
independently inside concatenated `gaussian_affine`, `noisy_max`, and `additive_logit`
parameters (covariances permute on both axes, categorical `DATA` bindings apply the inverse
map, ordinal `noisy_max` outputs remain fixed, unsupported factors fail closed before
publication, and dimension changes use the dedicated resize path).

Gaussian coordinate maps carry each interval restriction and planned action index along with
its input component (including across vector growth; restrictions must be removed or
retargeted before dropping a component, and bounds/range `DATA` endpoints always stay ordered
`[low, high]`). For compact plates, Studio traces expanded wiring to locate every consumer
while returning the compact `Template`: scoped variables apply a uniform coordinate order
across copies, shared parameters permute once, private arrays permute per copy, concrete port
names (e.g., `pix/0/read`) and priors/posteriors stage atomically before publication.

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
- **Pinned hybrid chain planning (`plan_hybrid`)**: Studio `plan_hybrid` jobs pin the
  selected model revision, bundle digest, live learner points, and observation tape,
  invoking the hybrid chain solver directly (reporting path count and exact $-\log Z$ for
  `exact` plans, variational energy traces and clique width for `paired` plans, and
  withholding action recommendations on incomplete solves).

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
