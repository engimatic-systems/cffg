[← Back to Architecture Index](README.md)

# Testing Tiers, Resource Estimator, Studio, and Visualization

## Test suite (three tiers, per the brief)

1. **Undirected / CSP**: small Ising or Potts grids and a mini-Sudoku; check BP
   marginals against exhaustive enumeration, and PGMax parity where applicable.
2. **Sequential prediction**: HMM with known parameters; engine's smoothed
   marginals must match exact forward-backward to numerical tolerance; then
   Dirichlet learning of the transition matrix converging to the true one.
3. **Epistemic action**: the T-maze, three variants from the papers —
   (a) known A, direct policy inference: reproduce Part I Fig. 28 posteriors
   (≈[.20 .30 .30 .20] then [.25 .13 .35 .26]) and the cue-first behavior;
   (b) learning A over trials: win-rate curve shape vs Part II Fig. 9, GFE agent
   beats BFE-ablation agent (flip one constraint bead — great ablation test);
   (c) δ-constrained MAP policy variant.
   Golden numbers cross-checked against biaslab/LAIF via a sub-agent.
   The adversarial costly-cue tier then leaves the paper fixture: a binary
   Bayes decision independently checks relevance against a random distractor,
   post-observation satiation, sensor-quality and sensing-cost monotonicity,
   preference calibration, realized information gain, return/regret, and
   truthful convergence status (`tests/test_behavioral_epistemics.py`).

Property tests throughout: FE never counted twice (edge entropy correction),
messages normalized, VMP monotonically decreases BFE on tree graphs, BP exact on
trees.

## Resource estimator

The initialized State pytree owns persistent storage. `resource_analysis.state_storage`
counts each named arena and parameter leaf in its actual dtype. A requested
batch size scales integer byte counts with overflow checks before allocation.
`executable_reports` lowers the full arguments for the flooding step, active
two-pass/colored/mixed units and any priming executable. Backend cost and memory
reports identify their units and availability. Planned device and host peak
buffers use argument + output − alias + temporary bytes. `estimate` times
completed, synchronized calls and distinguishes exact runs from iterative work.
Empirical profiles and planned buffers answer separate resource questions.

## Studio model workstation

`cffg.studio.library.Library` publishes a fully staged Git tree using a
conditional update of the central bare repository's main ref. Models occupy
`models/<id>/`. A revision is the latest commit touching that model. Source
JSON, array and learner members reconstruct a current-format bundle. Persistent
identity covers model data and learning. The Studio sidecar owns stable
selection anchors, annotations, review threads, recipe hints, guided tours and
grid offsets. A tour stop can frame its whole scope, a single anchor, or an
ordered group of anchors from one model or plate fragment. The browser measures
the surviving targets' SVG geometry, including offscreen marks and labels,
then fits and highlights them together. During animated playback the camera
sizes the pullback to include the departure and destination, pans at that scale
and zooms into the destination. A plate box connects the parent and fragment
coordinate systems. Motion is a viewer preference stored in the browser.
Paging cancels pending camera movement and plate loads from the previous stop.
Native bundles retain the numerical model while Studio project
exchange and revision history carry its tours.
Agents and the browser issue the same revision-checked commands. Metadata edits
retain the accepted model bytes. Model edits serialize, reload and pass compiler
admission before publication. Workspace archives contain the native bundle and a
digest-bound sidecar. Git LFS hydrates large arrays on export.

The server owns model snapshots, revision events and role-based local tokens.
Tailscale Serve supplies the owner identity to a loopback listener. The file
index is a rebuildable SQLite FTS5 projection of explicitly selected roots.
Host search, subprocess jobs and solver execution run independently of browser
drawing. The browser renders domain-colored `cffg.viz` scene items, culls large
viewports, and uses the same element references in its outline and inspector.
The scene places identifiable unrolled recurrences in chronological columns.
Spring forces relax vertical lanes, then orthogonal corridors keep wires clear
of unrelated boxes. Existing hand-positioned diagrams keep their offsets on the chronological
grid, with the original grid available when those positions would collide. Hover uses the topology of equality factors and shared blobs
to find related marks in the visible scope.

Outside the canvas, controls and measurement readouts reference stable help IDs
in `static/tooltips.json`. Each entry keeps its factual draft, Gemini Carbon's
wording and its review decision. The browser loads the catalog once and displays
approved entries on Option-hover or keyboard focus with Option held. The
controller also reads Option from pointer events when the page missed the
initial key press. The footer toggle keeps help available across controls and
dialogs. Studio gives the shell's asset URLs a content-derived version and
revalidates them on navigation. Model names, values and observations stay
out of tooltip authoring.

Each experiment directory pins a bundle, input contract and observations.
Append-only events and job results survive browser disconnections. Fresh workers
report JAX compilation durations, exact schedule status, backend-planned buffers,
process peak RSS and synchronized warm samples. Budget traces replay the same
input for each budget, keeping the engine's normal solver boundary. Generated
simulators execute in a separate network-free, read-only, resource-limited OCI
container. Their outputs must match declared DATA ports and pass engine binding.

## Diagram rendering (`cffg.viz`)

Templates render in the papers' own visual algebra (Part I §5) through a
four-stage pipeline, each stage importable on its own:

1. **`diagram.derive`** — semantic model: the default variational spec made
   explicit (joint bead per node, normalisation bead per internal edge), then
   perturbed by constraints/ports/blobs exactly as the notation prescribes
   (mean-field splits, P-substitution squares, δ symbols, pointmass
   terminals, glue-port ellipses, GFE composite boxes mirroring the
   compiler's detection).
2. **`compress.present`** — Part I p.19's four compression passes as
   *presentation directives* (level 0 = Fig 14, level 4 = Fig 19); passes
   change what is drawn, never what the diagram means. A node with a
   pointmass edge keeps its beads at every level (the f_d case).
3. **`layout.layout`** — deterministic rectilinear grid: glue-anchored rail
   left→right (time), selector branches above, obs/goal stacks below,
   with chronological columns for indexed recurrence chains. Factor-to-factor
   wires claim facing sides along the dominant grid axis (horizontal on a tie).
   Ports take free sides next, then blob terminals. Shared sides space their
   anchors evenly in far-end coordinate order, with natural wire names breaking
   ties. External wires leave each anchor perpendicularly and follow clear grid
   lanes around factor interiors. The renderer limits bend rounding to the lane
   clearance. Internal bead and dome leaders meet the same boundary anchors.
   Disconnected components use the same independent rail layout, ordered by
   natural factor name and stacked using their framed scene extents (including
   terminals and composite boxes). Component growth can move later components
   down; it does not change their internal layout. Empty diagrams produce an
   empty margin-sized scene.
4. **`scene` / `svg`** — the layout emits a typed scene graph whose
   primitives carry template refs (`factor:`/`var:`/`port:`/`blob:`/`gfe:`)
   for GUI hit-testing; `svg.to_svg` serialises it dependency-free. PNG goes
   through the optional `viz` extra (cairosvg). Golden SVGs pin the pipeline
   for the canonical models. Each variable wire owns its name and each
   point-mass terminal owns its parameter name. The layout reserves structural
   captions first. Terminals on one side receive successive extensions sized
   from their caption widths and clearance. Where a box blocks an extension,
   the terminal wire follows an open grid corridor. Captions move across the
   wire direction to resolve collisions while retaining their position along
   the extension. `Scene.labels()` exposes the same baseline, anchor, font
   role and conservative text extent used to place and frame the captions.

`VariableSpec.dim` supplies Gaussian wire dimensions. The semantic diagram
keeps the variable name and dimension distinct. Layout places a second
`ℝᵈ` caption outside the wire stroke and factor boxes, and forwards the
dimension to DATA and OPEN terminals. SVG and the Studio scene show an outer
ring around these terminals. The dimension caption describes the variable's
domain. Part I's Gaussian form-constraint bead describes a constraint on
its marginal distribution.

An optional `derive_schedule_overlay(template, engine)` bridges the sealed
arena and schedule to the diagram. It checks each compiled scatter slot
against the template incidence in its own arena. Ordered `MessageEvent`s
expand staged batches and scans, identify one-time priming, and include the
simultaneous writes of a flooding sweep or a mixed iteration before its island
refresh. A DATA binding or hardening step supplies no factor-owned write.
The full scene coalesces repeated writes into one `MessageArrow` per
direction, retaining their step numbers. `select_step(i)` restricts the scene
to one batch. GFE color and titles follow the compiled composite that writes
the slot. The Figure 23 companion selects actual forward prediction writes with a
fixed control prior. Figure 24 shows the synchronous GFE step with one past
and one future slice. Figure 27 shows the full T-maze plan. EFE policy
comparison, convergence and alternative solver dispatch require separate
runtime evidence.

## Dependency policy

The library's direct runtime dependencies are:

- **`numpy`** for host-side compilation, serialization, and readouts;
- **`jax`** for numerical rules and compiled execution;
- **`equinox`** for State pytrees plus filtered JIT and `vmap`; and
- **`safetensors`** for safe external parameter-blob loading.

Pytest and SciPy are development dependencies; SciPy is an independent
distribution/property oracle. CairoSVG is an optional visualization dependency.
Dynamax and simglucose are isolated to benchmark/development groups. Portable
`.cffgz` bundles use `.npy` members even though the compiler also accepts
external safetensors.

The engine does not directly depend on Flax/NNX, NumPyro, BlackJAX,
Distrax/TFP, PGMax, inferactively-pymdp, Optax, or JAXopt. In particular,
Distrax/TFP remain deliberately unadopted: the EF implementation needs only
`jax.scipy.special` primitives, and third-party log-probability APIs do not
provide the node/edge decomposition required by the Bethe ledger. PGMax and
pymdp are reference material only; no source package is imported or vendored.
`jaxtyping`, Chex, and Hypothesis are likewise not direct project dependencies.

One structural rule: **`cffg.core` (IR + serialization) imports neither JAX nor
Equinox.** Templates must be loadable, validatable, and editable on a machine
with no accelerator stack; JAX enters at the compiler boundary.

### Long-term positions from the brief

- **Interchange format (brief item 8)**: decided — no ONNX. ONNX encodes directed
  computational graphs of NN operators and cannot represent factor-graph
  structure, variational constraints, or P-substitution. The canonical format is
  our own schema, and the deployable model is the self-contained `.cffgz` ZIP
  bundle described above.
- **Existing probabilistic libraries**: borrow layout and oracle ideas without
  adding PGMax, Distrax, or TFP as engine dependencies. FE accounting and message
  rules remain native because the node/edge ledger decomposition is the engine's
  defining contract.
- **Scheduling**: preserve the current schedule abstraction while removing host
  dispatch from general iteration and fusing common chain slices. Hybrid GFE
  selector messages use the existing mixed schedule; arbitrary
  Gaussian-only/nonlinear GFE messages remain research rather than scheduling
  work.
