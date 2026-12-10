# CFFG

CFFG is a JAX library for building and running constrained Forney-style factor
graphs and Lagrangian active-inference models. It is useful when an experiment
has an explicit state ontology and auditable local factors: tabular agents,
linear or nonlinear state-space models, conjugate exponential-family models,
hard discrete constraints, and declared hybrid approximations.

It is not a general probabilistic-programming system, a structure learner, or a
raw-sensor representation learner. Exactness depends on the graph, factor
family, constraint, and objective; convergence never turns an approximate
model into an exact one. Start with the [capability map](#capability-map), and
use [Known Limitations](docs/LIMITATIONS.md) to qualify experiment claims.

CFFG is currently version 0.1 and requires Python 3.12 or newer.

## CFFG Studio

Open the **CFFG Studio** launcher in agent-share from a computer signed into the
owner’s Tailscale account. Start with **Switching dynamics** to inspect an rSLDS,
**Linear Gaussian tracker** for a Kalman model, or **New model → Blank graph**.
Factors are boxes and variables are wires. Mint terminals mark observations,
constraint beads carry their mathematical symbols, and selection has a separate
outline. The inspector lists the roles and dimensions behind each mark.
Hover a wire to highlight all occurrences of that quantity, including equality
branches. Unrolled recurrences with identifiable time steps read left to right.
Choose **Open selected plate** to enter a repeated fragment. Edits there apply
to every copy, and annotations follow their variables through renames.

Press **⌘K** on macOS or **Ctrl+K** elsewhere to find any command. **F6** moves
between panels. From the outline, press **F2** to rename a variable or **Shift+R**
to resize it. The preview lists affected arrays, shapes, learning owners and
the factors sharing them. **Commit change** publishes a revision. Shift-drag a
factor or use **Position selected factor** to change its grid offset. **Keyboard
shortcuts** edits bindings, checks conflicts, supports chords, and imports or
exports a profile. Panel sizes persist in the browser.

Hold **Option** (**Alt** on other keyboards) and hover over a control or value
outside the canvas to read its explanation. Try the number beside **Persistent
state** in **Profile**. You can also Tab to a control and hold Option.
Click **Hover help** in the bottom bar to keep explanations on as you move
or Tab between controls. Click it again or press **Esc** to turn it off.

**Open** searches saved models and indexed directories on the host. The same
dialog accepts file uploads and changes search roots. **Hide incompatible files**
remembers your preference; turn it off to inspect schema diagnostics. **Export** writes a portable
`.cffgz` with graph data and learning state. **Export graph with Studio annotations**
writes a `.cffgstudio` project including layout, notes and review threads.
**Save as a new model** forks a named revision. Use **History** to inspect changes
or restore an earlier graph as a new revision.

**Run** binds seeded observations or a saved tape. **Step through inference**
plays progressively larger solver budgets from the same initial state and can
pause after each sample. **Resource profile** distinguishes initialized-state
storage from measured peak RSS, first execution and synchronized warm latency.
Experiment history retains solver statuses and inputs by revision. **Simulator**
can generate editable Python/NumPy source from a prompt or run supplied source.
The isolated process returns one observation per named DATA port and optionally
its hidden ground truth. Reuse the resulting tape to compare model revisions.

### Guided tours

To have a coding agent guide you through a model, open the model, choose
**Tours → Copy agent prompt**, and paste it into the agent. Add what you want
explained, such as “trace one observation back to the hidden state.” The prompt
includes the model ID, its link, and instructions for publishing. A remote
agent needs the Studio endpoint and its own edit token (see **Coding agents**
below). Open the playback link the agent returns, or select its tour under
**Tours**.

Use **←** and **→** to page through stops and **Escape** to leave. With
**Animations** on, the camera pulls back to show both stops, pans across the
graph, then zooms in on the next highlighted group. Crossing into or out of a
plate takes you through its box on the parent graph. Turn **Animations** off to
jump directly to each stop. Studio remembers your choice in this browser.
Animations start on unless your system requests reduced motion.
**Copy link** shares the tour. For a walkthrough
of the editor itself, choose **Tours → Getting started with CFFG Studio**.

For example, an agent can save this command array as `tour.json` for the
canonical rSLDS.

```json
[{
  "action": "set_tour",
  "id": "switching-dynamics",
  "title": "Follow one switching transition",
  "steps": [
    {"title": "The switching model", "text": "Follow how a discrete regime changes the continuous state and its next observation."},
    {"title": "Initial regime", "ref": "factor:z0_prior", "text": "This categorical prior supplies the starting regime."},
    {"title": "One transition", "refs": ["factor:dynamics1", "var:x0_dynamics", "factor:switch1"], "text": "Trace the previous state and the new regime into the first continuous transition."},
    {"title": "Next observation", "ref": "factor:emission1", "text": "The emission factor maps x1 to observation y1."}
  ]
}]
```

Run `uv run --extra studio cffg-studio show MODEL_ID` to get the current
`revision` and valid reference names under `metadata.anchors`.
Run `uv run --extra studio cffg-studio preview MODEL_ID --base REVISION --commands tour.json`,
then substitute `apply` for `preview` with the same base revision to publish. Reuse the tour ID to revise
its steps or send `{"action":"remove_tour","id":"switching-dynamics"}` in a
command array to remove it. For an overview, omit both `ref` and `refs`.
A group accepts up to 64 distinct references. The inspector opens on the first
surviving member. Set `"plate":"name"` to frame that plate's contents and use
reference keys from `GET /v1/models/MODEL_ID?plate=name`. Published stops follow
renamed elements. If a member disappears, playback identifies it and still
frames the surviving marks. Studio
project exports include tours, and `/v1/capabilities` exposes the authoring schema.

### Coding agents

The application exposes OpenAPI at `/openapi.json`. The CLI reads the local owner
credential on the Studio host. Issue a separate token for each remote agent and
supply its private HTTPS endpoint in `CFFG_STUDIO_URL` and its token in
`CFFG_STUDIO_TOKEN`. Treat issued token output as a secret.

```sh
uv run --extra studio cffg-studio models
uv run --extra studio cffg-studio capabilities
uv run --extra studio cffg-studio show MODEL_ID
uv run --extra studio cffg-studio preview MODEL_ID --base REVISION --commands edits.json
uv run --extra studio cffg-studio apply MODEL_ID --base REVISION --commands edits.json
uv run --extra studio cffg-studio critique MODEL_ID --base REVISION --ref var:x1 --text "Check process noise against the observed trajectory."
uv run --extra studio cffg-studio events MODEL_ID
```

`edits.json` contains an ordered array such as
`[{"action":"rename_variable","name":"x1","to":"position_1"}]`.
Reuse a transaction's `--request-id` when retrying. A concurrent edit returns
HTTP 409 with the current revision. `propose` accepts a comment and a command
file for human review. `token issue NAME --scope read`, `token list`, and
`token revoke ID` manage access on the host.

### Host installation

`uv run --extra studio python tools/install_studio.py --login OWNER_LOGIN`
installs a wheel into a private release environment, starts a launchd agent,
routes private Tailscale HTTPS to its loopback listener, and writes
`~/agent-share/cffg-studio/index.html`. The launcher opens HTTPS port **8098**,
within this host’s 8080–8100 Tailscale access rule for the owner's devices.
On a different host, use `--https-port` to select a free port that its
Tailscale policy permits from the intended clients. The central model repository is
`~/projects/cffg-models`. Clone it to inspect ordinary Git history.
Studio uses Git LFS when a model contains an array at least 1 MiB in size.
Back up the repository including its LFS object store and the experiment data in
`~/.local/share/cffg-studio/runs`. Publishing an edit goes through the Studio API.

The simulator uses a configured OpenAI API key or the signed-in host Codex CLI.
Executing generated source requires Docker with the `colima` context and the
Studio NumPy image. The pinned arm64 image can be built from the repository root:

```sh
cd tools/studio-simulator
uv pip install --target packages --python-version 3.12 --python-platform aarch64-manylinux_2_28 --only-binary :all: --no-deps --require-hashes --link-mode copy -r requirements.txt
docker --context colima build --network=none -t cffg-studio-simulator:py312-numpy2.5.1-arm64 .
```

## Install from a sibling experiment

The repository is not published as a package yet. From an experiment project
next to a checkout named `cffg`, add the complete editable dependency with uv:

```sh
mkdir my-cffg-experiment
cd my-cffg-experiment
uv init --python 3.12
uv add --editable ../cffg
uv run python -c 'import cffg; print(cffg.Engine, len(cffg.__all__))'
```

That command records both the `cffg` dependency and its local source in the
experiment's `pyproject.toml`; no hand-written `[tool.uv.sources]` fragment is
needed.

JAX uses its normal platform defaults. Ordinary use does not require x64. When
an experiment needs 64-bit numerical comparisons, configure it before Python
imports JAX:

```sh
JAX_ENABLE_X64=1 uv run python experiment.py
```

Or call `jax.config.update("jax_enable_x64", True)` before constructing arrays,
compiling a template or initializing a state. Enabling x64 later cannot recover
precision already lost in float32 inputs or messages.

## Five-minute workflow

Every workflow has the same spine: build a serializable `Template`, compile its
static structure, initialize and bind a runtime state, run inference, reject an
unfinished status, then use the readout whose semantics match the model.

<!-- executable-quickstart:start -->
```python
from cffg import Engine, build_gridworld, compile_template

template, arrays = build_gridworld(past=1, steps=1, k=2, acc=1.0)
engine = Engine(compile_template(template, arrays=arrays))
state = engine.bind_data(engine.init_state(), {"act1": 1, "obs1": 0})

result = engine.run(state, 20, tol=1e-6)
state = result.require_converged()

posterior = engine.marginals(state)["zm1"]
energy = engine.bfe(state)
print(posterior, energy, engine.objective_contract)
```
<!-- executable-quickstart:end -->

The complete version also saves a bundle, runs a rolling agent, and proves
checkpoint continuation: [examples/discrete_agent.py](examples/discrete_agent.py).

## Capability map

“Ready” means the row is usable inside its stated envelope, not that every
graph assembled from those parts is exact. “Bounded” means the approximation
or fit claim is part of the API contract. “Pre-1.0” marks an intentionally
unstable extension surface. Every row links to its explanation or a runnable
example.

| Task | Import or entry point | Model and mode | Primary result | Objective or approximation | Runnable example | Main limit |
|---|---|---|---|---|---|---|
| [Build the graph IR, compose, plate, and edit](#build-and-compose-models) | `cffg.core`; `cffg.core.compose`; `cffg.core.edits` | Typed variables, factors, ports, constraints, compact plates, transactions | Validated `Template` plus external arrays | Declaration only; compilation selects executable rules | [discrete_agent.py](examples/discrete_agent.py) | **Ready:** compact plates support scoping and merging. Expand to bond a generated copy or hub port. |
| [Build a corridor agent](#discrete-planning-and-rolling-agents) | `cffg.build_gridworld`; `CorridorEnv` | Tabular discrete BP/GFE | State/action marginals, BFE/GFE, actions | Exact on eligible ordinary trees; declared GFE for P-substituted planning | [discrete_agent.py](examples/discrete_agent.py) | **Ready:** finite horizon, designed state space, fixed factorization |
| [Build a general discrete rollout](#discrete-planning-and-rolling-agents) | `cffg.models.build_rollout`; `build_tmaze` | Finite-horizon POMDP/LAIF, fixed or learned A/C/B | `marginals`, `node_beliefs`, goal/parameter readouts | Bethe or declared GFE by construction | [discrete_rollout.py](examples/discrete_rollout.py) | **Ready/bounded:** functional mu3 and transition novelty require their diagnostics |
| [Build a factored rollout](#discrete-planning-and-rolling-agents) | `build_factored_rollout`; `StateBlockSpec`; `CouplingSpec` | Mean-field state blocks with declared couplings | Per-block and joint-boundary marginals | Same BP/GFE contracts as the selected rollout | [discrete_rollout.py](examples/discrete_rollout.py) | **Ready:** couplings and joint sensors can still scale as Cartesian products |
| [Compile, run, and swap parameters](#compile-run-and-read-results) | `compile_template`; `Engine`; `set_params`; `RunStatus` | Exact two-pass trees or iterative scheduled graphs | Status, traces, family readouts, energy | Depends on the objective contract below | [discrete_agent.py](examples/discrete_agent.py) | **Ready:** static shapes compile separately; loopy convergence is not an accuracy certificate |
| [Use GFE and parameter epistemics](#discrete-planning-and-rolling-agents) | `ConstraintKind.P_SUBSTITUTION`; `prepare_mu3`; `score_mu3_epochs`; builder flags | Observation epistemics, learned goals, finite-sample mu3(A), transition novelty | Policy posterior, ESS/support facts, specialized diagnostics | GFE; transition novelty is an optimistic bound | [discrete_rollout.py](examples/discrete_rollout.py) | **Bounded:** explicit PRNG keys; open validation defects are listed in `LIMITATIONS.md` |
| [Run a receding-horizon agent](#discrete-planning-and-rolling-agents) | `RollingAgent` | Plan, act, observe, learn, roll a fixed-memory boundary | Action, beliefs, learning state, checkpoint | Replans a finite-horizon factorized policy each tick | [discrete_agent.py](examples/discrete_agent.py) | **Ready:** environment state is external; deep plans need status/trace checks |
| [Run the costly-cue behavioral oracle](#discrete-planning-and-rolling-agents) | `cffg.experiments.behavioral_epistemics.run_benchmark` | Fixed active-inference versus BFE-ablation task | `BehavioralReport` | Bounded scientific regression, not a general inference objective | [API pattern](#discrete-planning-and-rolling-agents) | **Research-only:** fixed task and no supported package facade or reuse guarantee |
| [Learn declared parameters](#learn-and-swap-parameters) | `cffg.learn.Learnables`; `cffg.conj`; `LearnableSpec` | Dirichlet, NIW, MNIW, component-NIW, component-MNIW, Pólya–Gamma | `expected`, `rollover`, persistent posterior state | Between-trial conjugate or empirical-Bayes updates | [Bundle](examples/learning_bundle.py), [tied affine](examples/continuous_control.py), [per-arm](examples/hybrid_control.py) | **Ready:** `accumulate` and `replace` have different trial semantics; not full joint VB |
| [Update a finite parameter bank](#finite-parameter-hypotheses) | `cffg.finite_hypotheses.FiniteHypotheses` | Fixed candidate rows and observed Gaussian factors | Posterior log weights and cumulative log evidence | Exact sum over the declared candidates | [finite_hypotheses.py](examples/finite_hypotheses.py) | **Ready:** requires a conditional likelihood for each candidate |
| [Persist and continue](#persist-and-resume) | `save_bundle`; `load_bundle`; agent checkpoints | Template, arrays, declared learning, or rolling-agent runtime | `LoadedBundle`, restored agent | Serialization preserves declared identity; no inference objective | [learning_bundle.py](examples/learning_bundle.py) | **Ready/current schema:** a bundle is not a mid-run snapshot; stable historical migration is open |
| [Run linear-Gaussian inference](#continuous-exponential-family-and-hybrid-models) | `cffg.models.lgssm` | Gaussian and linear-Gaussian BP with missing observations | `gaussian_marginals`, node statistics, BFE | Exact Kalman/RTS marginals and evidence identity on a tree | [Kalman/RTS](examples/linear_gaussian.py), [continuous control](examples/continuous_control.py) | **Ready:** positive-definite covariance contract; scaled readout is still host-loop bound |
| [Run scalar exponential-family inference](#continuous-exponential-family-and-hybrid-models) | `gamma`, `beta`, `poisson_obs`, `bernoulli_obs`; `ef_marginals` | Conjugate Gamma–Poisson and Beta–Bernoulli BP | Standard parameters, mean, `proper`, BFE | Exact registered tree messages and ledger | [exponential_family.py](examples/exponential_family.py) | **Ready:** conditioned observations only; predictive outputs leave the shipped family |
| [Run hybrid mixture and recurrence inference](#continuous-exponential-family-and-hybrid-models) | `gaussian_mixture(_linear)`; `recurrence_link`; `gaussian_prec` | Assumed-density mixtures, structured recurrence, Gamma precision | Mixture predictives, pair beliefs, sufficient statistics | Mixture moment collapse and recurrence JJ bound are explicit approximations | [rSLDS](examples/hybrid_rslds.py), [hybrid control](examples/hybrid_control.py) | **Bounded:** `Engine.plan_hybrid` carries partial goals backward on supported switching affine chains |
| [Build or fit an rSLDS](#continuous-exponential-family-and-hybrid-models) | `rslds`; `fit_rslds`; `PCAARHMMInitializer`; rSLDS learning classes | Recurrent switching LDS inference, learning, observed-only fitting | Fit status, attempts, marginals, FE/residual traces | Empirical-Bayes variational fit with declared hybrid/JJ approximations | [hybrid_rslds.py](examples/hybrid_rslds.py) | **Bounded:** budget exhaustion is preserved; no broad recovery-superiority claim |
| [Use nonlinear Gaussian factors](#nonlinear-and-neural-gaussian-models) | `FunctionSpec`; `register_mean_function`; `moment_matching` | Taylor or fixed sigma-point positive-noise Gaussian factors | Gaussian marginals, `objective_metadata`, `objective_contract` | Frozen-Gaussian surrogate; adaptive consistency is not an evidence bound | [Sensor](examples/nonlinear_gaussian.py), [reactor planning](examples/cstr_planning.py) | **Bounded:** declared reactor inputs; zero noise, nonlinear GFE, and continuous-to-discrete means are unsupported |
| [Use neural means and fixed-point gradients](#nonlinear-and-neural-gaussian-models) | `neural_mean`; `initialize_neural_parameters`; `FixedPointDifferentiator`; `fixed_point_gradient` | Dense MLP mean inside a positive-noise nonlinear Gaussian factor | Gradient status, adjoint/root residuals, parameter gradient | Local derivative of the certified adaptive root and surrogate ledger | [API pattern](#nonlinear-and-neural-gaussian-models) | **Bounded:** local isolated-root assumption; no weight uncertainty or stochastic mu3 |
| [Train physical or neural means and amortize inference](#nonlinear-and-neural-gaussian-models) | `MeanTrainer`, `NeuralTrainer`, `TrainingConfig`, `GaussianAmortizer`, `PolynomialFeatures` | Full-batch Adam point training and Gaussian recognition initialization | Fitted values, optimizer state and proposed Gaussian messages | Differentiates the certified adaptive objective | [Cooling rate](examples/physical_mean_training.py) | **Bounded:** deterministic point estimates and local gradient certificates |
| [Use hard constraints or MAP](#hard-constraints-and-map) | Constraint factors; `compile_template(..., semiring="max")`; `cffg.csp` | Sum-product CSP marginals or discrete max-product | Marginals/BFE, or `decode` and `objective` | Exact tree partition/MAP identities; loopy max-product is bounded | [hard_constraint.py](examples/hard_constraint.py) | **Ready:** max mode is discrete-only; `alldifferent` is capped at `n, K <= 10` |
| [Batch matching structures](#batch-extend-render-and-estimate) | `cffg.colony.Colony` | Vmapped iterative states; per-instance exact schedules | One `RunResult` per instance | Each instance keeps its normal engine objective/status | [API pattern](#batch-extend-render-and-estimate) | **Ready/partial:** explicit-key functional mu3 and exact schedules run per member; deterministic mixed GFE offers compiled batching |
| [Register an ordinary custom factor](#batch-extend-render-and-estimate) | `FactorKernel`; binding classes; `register_kernel` | Single-arena discrete BP/VMP, Gaussian, or scalar EF | Generic marginals, energy, optional `kernel_readouts` | Extension author supplies mathematically valid messages and ledger | [API pattern](#batch-extend-render-and-estimate) | **Pre-1.0 unstable:** specialized/multi-arena variational objects need dedicated engine paths |
| [Render a model](#batch-extend-render-and-estimate) | `cffg.viz` | Deterministic scene, SVG, or PNG from a template | `Scene`, SVG text, image file | Visualization only; no compile or inference certificate | [API pattern](#batch-extend-render-and-estimate) | **Ready:** PNG needs the `viz` extra; legacy moment syntax is rejected |
| [Estimate resources](#batch-extend-render-and-estimate) | `cffg.estimate.estimate` | Named state bytes, optional cost analysis and calibration | `Estimate`, summary, predicted seconds | Measurement/planning aid, not a probabilistic objective | [API pattern](#batch-extend-render-and-estimate) | Exact persistent bytes, backend-reported executable costs, and empirical schedule timing |

## The mental model

A CFFG experiment has four layers:

1. `Template` is the serialized source of truth. It names variables, factors,
   external array references, ports, constraints, plates, learnables, and
   optional agent boundaries.
2. `compile_template(template, arrays=...)` validates that declaration and
   lowers its fixed shapes into JAX arenas, schedules, message rules, parameter
   addresses, and ledger terms.
3. `Engine.init_state()` creates dynamic messages, parameters, observations,
   masks, and specialized solver state. Bind observations and update named
   parameters here; do not rewrite the template for each same-shaped trial.
4. `Engine.run(...)` returns a `RunResult`. Its status and diagnostics decide
   whether the state is usable; the engine's readout and objective contract
   decide what the numbers mean.

Variables are edges in the factor graph. Factors own local probability or
energy terms. Ports identify runtime data, goals, priors, and graph boundaries.
Constraints select a variational interpretation such as mean field,
P-substitution, or endpoint moment matching. Array blobs stay outside the
template so the same serialized structure can be reconstructed with its data.

## Supported facades

These four package facades are the current newcomer import surfaces and are
checked against the implementation. The project is still pre-1.0, so they are
not yet a permanent cross-version compatibility promise. Focused modules such
as `cffg.learn`, `cffg.conj`, `cffg.colony`, `cffg.csp`, and `cffg.estimate`
expose the specialized workflows named in the capability map.

<details>
<summary><code>cffg</code> — daily workflow and extension primitives (41)</summary>

<!-- facade-cffg:start -->
`CorridorEnv`, `DiscreteBinding`, `DiscreteMode`, `EFBinding`, `Engine`,
`FactorKernel`, `FailureDiagnostic`, `FixedPointDifferentiator`, `FixedPointGradient`, `FunctionSpec`,
`GaussianAmortizer`, `GaussianBinding`, `GaussianConditioning`, `GradientStatus`,
`HostileInputs`, `LoadedBundle`, `MNIW`, `SquareRootMNIW`, `MeanImplementation`, `MeanTrainer`, `NIW`, `NeuralTrainer`,
`ParameterSpec`, `PersistentArray`, `PersistentParameter`,
`PersistentStateDescriptor`, `PersistentTarget`, `PolynomialFeatures`,
`RollingAgent`, `RunStatus`, `TrainingConfig`, `build_gridworld`,
`compile_template`, `fixed_point_gradient`, `initialize_neural_parameters`,
`load_bundle`, `neural_mean`, `save_bundle`, `register_kernel`,
`register_mean_function`, `resolve_persistent_state`, `set_params`
<!-- facade-cffg:end -->

</details>

<details>
<summary><code>cffg.core</code> — serialized graph language and diagnostics (40)</summary>

<!-- facade-core:start -->
`FACTOR_TYPES`, `AgentSpec`, `BeliefBinding`, `BlobRef`, `BoundaryFactorization`,
`Broadcast`, `Chain`, `ConstraintKind`, `ConstraintSpec`, `Expose`, `FactorSpec`,
`FactorType`, `FanOut`, `ObserveInterior`, `FunctionSpec`, `GaussianFilterSpec`,
`GaussianPlanSpec`, `GoalSpec`, `HybridFilterSpec`, `HybridPlanSpec`, `LearnableSpec`, `LintFinding`, `ModelError`,
`MomentMatchingEndpoint`, `MomentProjection`, `PlateSpec`, `PortRole`, `PortSpec`,
`Template`, `VariableSpec`, `expand_plates`, `fan_out`, `lint`, `observe_interior`, `plate_observations`,
`migrate_moment_matching`, `moment_matching`, `moment_matching_endpoint`,
`register_factor_type`, `validate`
<!-- facade-core:end -->

</details>

<details>
<summary><code>cffg.models</code> — supported model catalogue (22)</summary>

<!-- facade-models:start -->
`CorridorEnv`, `CouplingSpec`, `ObservationSpec`, `PCAARHMMInitializer`,
`RSLDSFitPriors`, `RSLDSFitPhase`, `RSLDSFitResult`, `RSLDSInitialization`,
`RSLDSInferenceAttempt`, `RSLDSInitializer`, `RSLDSLearning`, `StateBlockSpec`,
`build_factored_corridor`, `build_factored_rollout`, `build_gridworld`,
`build_rollout`, `build_tmaze`, `fit_rslds`, `lgssm`, `rslds`,
`vague_rslds_fit_priors`, `vague_rslds_learning`
<!-- facade-models:end -->

</details>

<details>
<summary><code>cffg.viz</code> — diagram scene and rendering API (22)</summary>

<!-- facade-viz:start -->
`BeadGroup`, `BeadShape`, `CompositeView`, `Diagram`, `FULL_COMPRESSION`,
`LayoutStyle`, `MessageArrow`, `MessageEvent`, `NodeEnd`, `NodeView`, `Presentation`, `Scene`, `ScheduleOverlay`, `SvgStyle`,
`TerminalEnd`, `TerminalKind`, `WireView`, `build_scene`, `derive`, `derive_schedule_overlay`, `layout`,
`present`, `render_svg`, `save_png`, `save_svg`, `to_svg`
<!-- facade-viz:end -->

</details>

## Build and compose models

Use `cffg.models` when a supported builder matches the experiment. Use
`cffg.core` when the graph itself is the experiment. Builders return
`(template, arrays)`; they do not hide a compiled engine or mutable global
state.

The shipped factor vocabulary is:

| Family | Built-in factors | What is represented |
|---|---|---|
| Discrete | `categorical`, `matrix_cat`, `transition_mixture`, `noisy_max`, `additive_logit`, `dirichlet`, `equality` | Priors, transitions, multi-parent conditionals, parameter edges, copies |
| Hard constraint | `alldifferent`, `exactly_k`, `at_most_k`, `table` | Exact indicator potentials with combinatorial message rules |
| Gaussian | `gaussian`, `gaussian_linear`, `gaussian_affine`, `gaussian_nonlinear` | Priors, affine conditionals, registered nonlinear means |
| Scalar exponential family | `gamma`, `beta`, `poisson_obs`, `bernoulli_obs` | Conjugate positive-rate and probability models with conditioned observations |
| Hybrid | `gaussian_mixture`, `gaussian_mixture_linear`, `gaussian_affine_mixture`, `recurrence_link`, `gaussian_prec` | Switching Gaussian factors, recurrent logits, uncertain precision |

The four serialized constraint kinds are `delta`, `mean_field`,
`p_substitution`, and `moment_matching`. Endpoint moment matching must name the
factor role and `MomentProjection.GAUSSIAN`; factor-only legacy payloads can be
loaded for explicit migration but cannot compile or render.

For reusable structure:

- `cffg.core.compose` scopes, merges, and chains templates.
- `PlateSpec`, `expand_plates`, and `plate_observations` declare repeated
  fragments. Scoping and merging retain the compact declaration. For example,
  scoping plate `cell` under `left` gives its tied blob `A` the name `left/A`
  and its private blob `B` in copy zero the name `left/cell/0/B`.
  Compose through declared host ports directly. Call `expand_plates` on the
  relevant operand first to bond a generated port such as `cell/0/head`
  or a Broadcast hub. A plate may contain another plate. For example,
  `room/2/sensor/4/x` is the reading from sensor 4 in room 2. Sensors
  in room 2 can share one calibration (`room/2/A`) and each have a
  private prior (`room/2/sensor/4/d`). A calibration declared on the
  room fragment itself follows the room plate’s tying rule.
  Each level accepts a tuple of positive dimensions. Its `Chain` axis
  refers to that tuple, and its `Broadcast` hub can feed an outer bond.
  For a hub shared by 49 copies, the outer
  `Broadcast` has at most six equality factors from hub to copy and at most
  twelve between copies. Factors inside each copy add to the distance that
  evidence must travel under synchronous flooding. On an Apple M2 Max CPU,
  the full 784-pixel classifier converged in 43–44 sweeps and processed
  36.2 images/s singly or 47.7 images/s in batches of 128. For an acyclic
  ordinary BP model, the exact two-pass schedule is also available. It
  processed 263.9 and 273.1 images/s on this classifier.

  You can pass a plate directly to `compile_template`. A 64-by-64 grid with
  one latent variable and one observed variable per pixel compiled in
  **0.737 seconds** on an Apple M2 Max CPU with JAX x64 enabled. This was
  the median of five calls after the first, with a range of 0.732–0.742
  seconds. The earlier expansion-based compiler took 1.479 seconds on the
  same fixture. It constructed 8,192 variable records, 8,192 factor records
  and 4,096 port records. Direct compilation built the 4,096 named DATA
  ports and 16,384 message slots from the shared pixel declaration, with
  zero copies of those records.
- A hard categorical DATA reading can make a cyclic BP graph into a forest.
  `engine.schedule_for(state)` shows the schedule for that state's readings.
  Clearing a reading with `bind_data(state, {"port": None})` restores the
  schedule appropriate to the remaining observations. Use
  `Engine(arena, cut_observed_data=False)` to keep the original schedule.
- For repeated solves on a fixed graph, the default `bucket_policy="auto"`
  uses the native unrolled batch stages. For structural editing, select
  `Engine(arena, bucket_policy="bucketed")` or `Colony(bucket_policy="bucketed")`.
  This groups scheduled discrete, Gaussian, and exponential-family updates by
  registered rule and capacity. Indices and active rows are device operands.
  A new rule, shape, or enclosing program layout can require compilation.
  `bucket_policy="none"` requests unpadded stages and keeps the original
  colored schedule if DATA conditioning would expand a plan beyond
  `stage_unroll_limit` (default 4). The default policy also avoids expanding
  an unrolled colored schedule that already exceeds that limit.
- The exact schedule recognizes repeated discrete HMM slices with square transition
  and emission matrices, ternary state equalities, and DATA emission ports. Its
  forward and backward scans return every directed message for the usual
  marginal readout, support checks, fixed-point certificate, and Bethe energy.
- `cffg.core.fan_out(template, edge, branch_count)` returns a validated
  template and ordered GLUE ports for attaching new factors. Its endpoints
  keep their roles. `observe_interior(template, edge)` returns a template and
  a DATA port for conditioning a supported latent. For a Gaussian latent
  shared by ordinary priors and affine Gaussian factors, bind a vector to
  this port to observe the latent exactly. Its posterior mean equals the
  vector and its covariance is zero. Bind `None` to clear the observation.
  An ordinary emission DATA edge continues to report its cavity prediction.
- `cffg.core.edits` applies validated all-or-nothing graph edits rather than
  leaving a half-mutated template after a failure.
- `validate(template)` reports structural problems before compilation, while
  compilation additionally checks executable factor/constraint ownership and
  numeric arrays.

### Replay a proposed graph change

Save the source and fragment models with their numeric arrays. Give each a
stable artifact ID. An external proposer and a built-in operator can both
emit the same JSON record. For example, given two loaded model bundles with
compatible ports:

```python
from cffg.structure_proposals import compose_step, record_proposal, replay_proposal

models = {"base": (base.template, base.arrays), "sensor": (sensor.template, sensor.arrays)}
step = compose_step("sensor", {"attach": "state"}, name="with_sensor")
record = record_proposal(source_id="base", parent_id=None, proposal_source="sensor-library",
                         steps=[step], models=models)
template, arrays = replay_proposal(record, models)
```

Keep the record as JSON and its `candidate_id` with the score. On reload, pass
that ID as `expected_id` to verify the record and the retained inputs.
`edit_step(actions, parameters={"A": "trained-A"})` refers to ordinary
serialized edit actions and an externally stored replacement array. Pass
`inputs={"trained-A": matrix}` when recording and replaying that step.
Every declared blob needs an explicit value, including initializer-backed
blobs. Replay returns independent arrays for fitting.

### Propose an edit to a hidden state

Suppose two hidden room types produce the same signs. You can try merging them,
run the resulting model on the same recorded signs, and compare its predictions.
The sign alphabet stays fixed. The edit changes the hidden states and their
connections to those observations.

```python
from cffg.structure_operators import MergeStates, RejectedEdit, propose_operator
from cffg.structure_proposals import replay_proposal

models = {"training-fit": (template, fitted_arrays)}
edit = MergeStates(selector="place", recipient=0, donor=2)
proposal = propose_operator("training-fit", models, edit)
if isinstance(proposal, RejectedEdit):
    print(proposal.code, proposal.detail)
else:
    candidate, arrays = replay_proposal(proposal.record, models, inputs=proposal.inputs)
```

For this operator, the hidden state has a categorical prior and one fixed
categorical emission table. The prior may instead receive its mixing weights
from an in-graph Dirichlet. A merge adds the two masses and averages the
emission columns in proportion to those masses. Identical columns preserve
the observable law. Distinct columns can preserve the prediction for a single
draw while changing the probability of repeated observations with common
uncertain weights. Compare both models on held-out observations after the edit.

`SplitState` divides the chosen mass and accepts two optional emission
columns. `PruneState` removes a state and its emission, including a component
of a Gaussian mixture. Fixed probabilities are renormalized. A Dirichlet
keeps the surviving concentrations. `AddRegime` tests a training observation
against the occupied fixed Gaussian components. When their best log density
falls strictly below the supplied log base density plus log concentration, it
appends a Gaussian centered at the observation with the supplied covariance.
An optional capacity bounds the number of components. The concentration gives the new component's mass relative to the previous
mixing masses (total one for a fixed probability vector).

`PruneGaussianInput` removes an affine factor's input and its independent
Gaussian prior. The output keeps its offset and noise covariance. This is the
graph for a zero slope. A finite shrinkage of a regression prior leaves the
original edge in place and answers a different evidence question. The
operators consume fixed parameter arrays or the explicit Dirichlet mixing
prior. An affected external learner requires an explicit fitted point-model
snapshot before editing. Save the returned record together with its numeric
inputs to replay the candidate.

### Reuse a typed fragment

`cffg.structure_fragments` supplies three binary conditional models. Each
has `previous` and `current` GLUE ports for its latent state.

| Builder | Observed DATA | Assumption |
| --- | --- | --- |
| `object_persistence()` | `detection` (miss, hit) | An object can persist through a detector miss. A missing reading supplies no detection evidence. |
| `contact_causality()` | `contact` (absent, present), `motion` (still, moving) | Recorded contact selects a motion transition. Motion is observed with sensor error. |
| `agency()` | `applied_action` (left, right), `position_reading` (left, right) | The executed command selects a stochastic position transition. The position sensor can be wrong. |

```python
from cffg.structure_fragments import load_fragment, object_persistence, save_fragment

key = save_fragment("persistence.npz", object_persistence())
fragment = load_fragment("persistence.npz", expected_id=key)
models = {"base": (base.template, base.arrays), key: (fragment.template, fragment.arrays)}
step = fragment.compose_step(base.template, {"latent": "previous"}, name="with_detection")
record = record_proposal(source_id="base", parent_id=None, proposal_source="fragment-library",
                         steps=[step], models=models)
```

Here `base` supplies a binary `latent` GLUE port ordered absent, present.
Check `fragment.ports` for the role, domain and ordered labels of every port.
The fragment helper checks label order when both operands carry fragment
metadata. A plain Template supplies the role and domain. Standard composition
scopes existing host readings as `a/<name>` and fragment readings as
`b/<name>`. Compare candidates using identical physical readings under
the same scoped names and category order.

## Filter a slow regime and a fast state

Use `cffg.hierarchy.Hierarchy` when a hidden regime selects the fast dynamics
for a known number of observations. For example, the regime below determines
whether the fast state tends to stay put or switch. The sensor sometimes
misreads the fast state.

```python
from cffg.hierarchy import Hierarchy

model = Hierarchy.from_tables(
    parent_prior=[0.5, 0.5],
    parent_transition=[[0.9, 0.1], [0.1, 0.9]],
    child_prior=[0.7, 0.3],
    child_transition=[
        [[0.95, 0.05], [0.05, 0.95]],  # persistent regime
        [[0.10, 0.90], [0.90, 0.10]],  # switching regime
    ],
    emission=[[0.85, 0.15], [0.15, 0.85]],
    thickness=3,
)
for reading in [0, None, 1]:
    result = model.step(reading).require_converged()
    print(result.parent, result.child, result.free_energy)
```

Columns of each transition table index the previous state. Each call advances
one fast transition. A missing reading (`None`) still advances time. On the
third call, `result.joint` holds the posterior just before the slow transition.
`model.current_joint` holds the prediction for the next period and retains
regime–state correlations. `preview(reading)` computes a candidate update
without advancing either clock. Free energy is in nats and covers all the
observations since the start of the current period. Use the last value from
each completed period when summing evidence across periods.

To resume between fast ticks, use `model.save_bundle(path)` and
`Hierarchy.load_bundle(path)`. The hierarchy archive contains both model
templates, their parameter arrays, and the checkpoint for both clocks. With a
learned-goal child planning window, `plan_goals(...)` stages its inferred
Dirichlet counts. Call `finish_episode()` at the real episode boundary to
apply them once. Staged counts survive a save and reload.

To reproduce the registered cue-and-commit comparison, run
`JAX_ENABLE_X64=1 uv run --frozen python tools/hierarchy/drift.py --output drift.json`.
The JSON includes the cue, true regime, posterior and action for each trial.

## Compile, run, and read results

`cffg.core.lint(template)` checks a valid template using only its structure.
It returns findings in factor-name order with a stable `code`, the `owner`
factor name and a `message`. Names include expanded plate scopes.
`missing_p_substitution` identifies an unclamped observation likelihood
facing a categorical goal with the ordinary KL-control objective.
`unary_mean_field` identifies a split of a single variable with fixed parameters.

Pass `arrays=arrays` to also [audit categorical preferences](#categorical-goals-in-nats).
Use `compile_template(template, arrays=arrays, lint=True)` to receive findings
as Python warnings after successful compilation. Separately,
`engine.run(state, n_iters, lint=True)` warns when the run has DELTA
constraints and zero hardening sweeps. Both options default to quiet.

Compile once for a fixed template shape. Observations and same-shaped parameter
values are runtime inputs; a changed horizon, cardinality, dimension, dtype, or
schedule selects another JAX executable. `set_params` performs validated named
writes into `state.params` and preserves serialized parameter tying.

For a tick with many new readings, pass a dictionary to one
`engine.bind_data(state, observations)` call. Omitted ports retain their
bindings. An explicit `None` removes that port's evidence. The engine checks the
supplied readings before writing their values and masks together.
After a solve, request the variables your controller actually consumes with
`engine.marginals(state, edges=["action"])` or
`engine.gaussian_marginals(state, edges=["position"])`, using edge names from
your template. Omitting `edges` returns all variables of that family. The
same selection works on a Colony instance.

Never consume `result.state` as if the iteration budget implied success. Use
`result.require_converged()` or branch explicitly on `result.status`:

| Status | Meaning |
|---|---|
| `CONVERGED` | The selected engine certificate passed for the returned state |
| `BUDGET_EXHAUSTED` | The state may be useful diagnostically, but the requested certificate did not pass |
| `DIVERGED` | A non-finite or failed numerical path invalidated the solve |
| `INFEASIBLE` | The declared support or constraints admit no valid solution under the solver contract |

On an unsuccessful run, inspect `result.failure`: an immutable
`FailureDiagnostic(reason, factor, phase, iteration)`. For example,
`reason="improper_cavity"` identifies an invalid local Gaussian input;
`factor` is its serialized model-local name, not a compiled group name.
If only a global check found the problem, `factor=None`: reasons include
`nonfinite_state`, `empty_support`, `nonfinite_objective`,
`undefined_objective`, `iteration_budget`, and `exact_certificate`.
Local codes also distinguish `local_budget`, `local_divergence`,
`nonfinite_output`, `invalid_noise`, `nonfinite_function`, `improper_tilt`,
`unrepresentable_sigma_points`, and `nonfinite_shared_goal`.
Functional parameter updates use `functional_budget` or `functional_divergence`.

Ordinary sum-mode Gaussian/hybrid initialization can need several sweeps before every belief
has a finite energy. Those sweeps consume the same budget; exhausting it before
any finite energy returns `DIVERGED` with `undefined_objective`, never success.
Ordinary iteration does not silently restart or choose damping. `damp=.5` is
an explicit experiment setting, not a general convergence guarantee.

The first failing update wins; simultaneous failures choose the
alphabetically first factor name. Initialization and priming are iteration
0; message-update attempts start at 1 across soft/hard phases. Exact
propagation and certification both belong to iteration 1. A functional
parameter failure can precede its numbered message-update attempt.
`phase` distinguishes these stages from the `ledger` check.
Adaptive outer solves retain the terminal map's local cause, or a generic
`outer_*` reason when none is known. A local attempt is numbered after completed
controller updates, not by map calls (which also include derivative probes).
Reconstruction has its own `reconstruction` phase. Rejected trials and shadow
proposals that recover do not become run failures; a collapsed trust region
names a failed trial only when every trial at that step was invalid.

On a certified categorical candidate root, the outer solver reports the
forward `outer_residual` and `outer_merit` and sets `outer_gradient_norm=None`.
Use `engine.run(..., compute_root_gradient=True)` to request the exact
merit-gradient norm.

Converged results have `failure=None`. Diagnostics are run-local and are not
saved in agent checkpoints: a restored cached unsuccessful result can also
have `failure=None`. Always use `status` to decide whether inference succeeded.

Readouts are family-specific on purpose:

| Model family | Readouts to inspect |
|---|---|
| Discrete | `marginals`, `node_beliefs`, `eig`, `dirichlet_marginals`, `goal_marginals`, `goal_prior_updates` |
| Gaussian | `gaussian_marginals`, `gaussian_node_stats` |
| Exponential family | `ef_marginals`; check every marginal's `proper` field before using its mean |
| Hybrid recurrence/mixture | `recurrence_pair_beliefs`, `recurrence_weight_stats`, `gaussian_mixture_predictives`, `hybrid_gfe_diagnostics` |
| Registered extension | `kernel_readouts` when the binding declares one |
| Discrete max-product | `decode` plus `objective`; BFE is deliberately undefined |

### Which sensor would tell me the most?

Suppose a hidden variable is the room you are in. Two sensors can tell you the
wall color and whether a door is open. For each sensor, `Engine.eig` asks how
much uncertainty about the room you would expect to resolve by reading it.
A sensor that gives the same reading in every room scores zero. A sensor that
distinguishes two equally likely rooms perfectly scores `log(2)`, about 0.693 nats.

With a model whose query edge is named `room` and whose missing DATA ports are
`color` and `door`, the call is

```python
state = engine.run(state, 80).require_converged()
information = engine.eig(state, "room", ["color", "door"])
```

The result maps each port name, in request order, to its mutual information
with the query in nats. Re-run inference after changing the evidence so the
messages include that evidence. Each sensor is scored separately. The caller
chooses how to account for the cost of reading it.

This readout supports missing discrete DATA ports in acyclic sum-product
components. It rejects continuous variables, parameter carriers, loopy
components, max-product inference, and paths through VMP factors, GFE
composites or unsupported constraints. For the epistemic term already charged
to a planning objective, use `engine.fe_breakdown(state)`.

For a `gaussian_mixture` learner, call
`engine.gaussian_node_stats(state, centered_mixtures=True)`. Each component
has a `responsibility`, `component_mean` and `component_covariance`. The mean
and covariance are conditional on that component. Apply its responsibility
once when updating the learner. This preserves small variances even when the
feature coordinates have a large offset.

Declared NIW and MNIW learners request centered moments automatically.
For your own regression update, `engine.gaussian_node_stats(state, centered=True)`
returns the joint (output, input) mean and the distinct covariance blocks
`cov_yy`, `cov_yx` and `cov_xx`. A fixed observed output needs only `cov_xx`.
A switching linear factor also returns each component's responsibility.

The common `engine.bfe(state)` accessor reports the graph's declared variational
ledger; the name does not make every value an exact Bethe evidence identity.
Interpret it with `engine.objective_contract` and per-factor
`engine.objective_metadata`:

| Situation | Meaning of the reported objective |
|---|---|
| Ordinary registered sum-product tree | Exact BFE and `-log p(observed data)` |
| Loopy ordinary graph | Bethe free energy at a BP fixed point; marginals and evidence are approximate |
| P-substituted discrete graph | GFE for the supported LAIF composite; no generic evidence identity |
| Gaussian mixture | Assumed-density collapse; the reported BFE lower-bounds the mixture-Bethe value at the held moments |
| `recurrence_link` | Variational objective containing the Jaakkola–Jordan transition bound |
| Nonlinear/neural Gaussian | Frozen-Gaussian surrogate with conditional stationarity metadata; no proven original-model evidence bound |
| Discrete max-product | `objective(state)` is decoded assignment energy; `bfe(state)` raises |

Also inspect `proper` flags, support diagnostics, effective sample size, and
specialized residuals when those fields exist. A finite scalar energy cannot
override a failed status or improper readout.

To see which model terms drove a decision, inspect the objective on its
actual planning state. Values are signed contributions in nats.

```python
report = engine.fe_breakdown(state)
for row in report.entries:
    print(row.owner_kind, row.owner_name, row.total, dict(row.components))
```

The row totals add to `report.total`. For a fixed observation channel,
`extrinsic` measures disagreement with the preferred outcome and `epistemic`
is negative mutual information under the model’s current belief. The
`state_negative_entropy` component completes that row. A learned channel
uses the label `parameter_aware_epistemic`. The components explain their
row and enter the total once. Max-product exposes its decoded assignment
cost through `engine.objective(state)`.

### Categorical conditionals with several parents

Declare a child role `out` and consecutive parent roles `x0`, `x1`, … .
For example, three independent causes of an ordinal severity can be declared
as a single factor with separate parent edges.

```python
FactorSpec("severity", "noisy_max",
           edges={"out": "severity_level", "x0": "heat", "x1": "load", "x2": "wear"},
           param_blobs={"leak": "background_pmf", "causes": "cause_pmfs"})
```

For a child with $C$ levels, store `leak` as a length-$C$ probability
vector. Store `causes` as a $C$-row column-stochastic table, concatenating
the parent columns in numeric role order. Binary child levels give a
Noisy-OR. For additive categorical logits, use `type="additive_logit"`,
with a length-$C$ `bias` and a `weights` table of the same layout.
Inference uses the Hölder lower potential specified in D19. Its tree free
energy upper bounds the physical negative log evidence. Both types support
sum-product and external parameter blobs. The static Hölder potential factors across
parents once the child is clamped. Evidence for one parent therefore cannot
explain away another parent through this factor.

## Categorical goals in nats

Use `cffg.goals` to name a categorical action, state, or predicted observation.
Give the labels utilities in **nats**. A utility difference of one gives preference
odds of $e$ to one. Here a three-cell agent starts in the middle. Choosing the
right end as its destination makes moving right its most probable first action.

```python
from cffg import Engine, compile_template, goals as g
from cffg.models import build_gridworld

world, points = build_gridworld(k=3, start=1, steps=1, acc=1.0, utility=0)
position = g.var("position", labels={"left": 0, "middle": 1, "right": 2})
destination = position.prefer_values({"right": 3}, otherwise=0)
plan, arrays = g.lower(
    world, points,
    bindings={"position": {"role": "predicted_observation", "edge": "x1",
                            "generator": ("obs1", "out")}},
    goals={"destination": destination},
)
engine = Engine(compile_template(plan, arrays=arrays))
state = engine.run(engine.init_state(), 100, tol=1e-5).require_converged()
print(engine.marginals(state)["u1"])  # left, stay, right ≈ [0.154, 0.155, 0.691]
```

`destination.probabilities(dtype="float32")` gives **normalized preference
weights** in label order. For example, this rule charges a missed outcome:

```python
import math

outcome = g.var("outcome", labels={"miss": 0, "success": 1})
miss_cost = outcome.one_of(["miss"]).penalize(nats=math.log(99))
print(miss_cost.probabilities())  # preference weights: [0.01, 0.99]
```

Inference computes action beliefs from the goal, the action prior and the model.
For a deterministic choice, read the success probability of the action that
will run. For a randomized choice, average the actions’ success probabilities
using their execution probabilities. A minimum required success rate needs a
separate check on that forecast.

`position.allow()` assigns equal weights. `position.one_of(["left", "right"]).allow()`
excludes the middle cell exactly. `position.one_of(["middle"]).penalize(nats=2)`
charges two nats in the middle. A fixed-miss preference charges outside its region.
`g.var("level").prefer_bands([0, 5, 10], cuts=[5, 10], utilities=[-2, 0, 1])`
assigns points on a cut to the upper band. Finite supported probabilities that
would become zero or subnormal at the requested precision raise an error.

`g.lower` returns a new single-slice model and arrays. It groups named rules by
physical categorical edge, multiplies their weights with any existing fixed prior and
normalizes once. The model above starts with a uniform goal (`utility=0`).
An observation defaults to GFE on a fixed `matrix_cat` output. Its generator
can be inferred on an open output; supply the factor and role on an interior
edge. Use `objective="bfe"` on the scoring rule for ordinary conditioning.
A state or action uses an ordinary categorical prior. Attach to an open
planning edge or an existing fixed prior. Compact plate templates require
explicit expansion with matching point arrays before lowering. Priors owned
by a learner or rolling belief carry keep their existing owner and reject a
conflicting binding.

On a substituted categorical observation, numeric lint compares preference
differences with an upper bound on the information available from one
observation, in nats. For example, an informative binary channel can supply
at most $\log 2$ nats (about 0.69). A preference spread of 0.2 nats can
trigger `goal_epistemic_crossover`. For masked goals, `goal_hard_zero`
reports reachability from the supplied channel. A zero in `c` excludes an
outcome from the goal distribution. The dynamics can still reach it.

## Continuous goals and penalties

Choose a value, a region, then a scoring rule. A rule's `log_weight` gives its
relative score in nats on a supplied reading. A zero penalty contributes a
weight of one. A hard exclusion has log weight `-math.inf`.

```python
from cffg import goals as g

temp = g.var("temperature")
comfort = temp.between(18, 22).prefer(sd=2)
assert comfort.log_weight({"temperature": 24}) == -0.5
cap = temp.at_most(22).prefer(loss="linear", nats_per_unit=2)
assert cap.log_weight({"temperature": 25}) == -6
outside_fee = temp.between(18, 22).prefer(miss_cost=3)
inside_fee = temp.between(18, 22).penalize(nats=3)
```

`near(target).prefer(sd=s)` gives a quadratic point preference. Use
`sd=(below, above)` for different falloff scales or `cov=R` for a vector
point with a positive-definite covariance. `between(lo, hi)` includes the
lower endpoint by default. `closed=` also accepts `"right"`, `"both"`, or
`"neither"`. Endpoints affect hard and fixed-miss scores. A distance cost is
zero at either endpoint. `minimize(nats_per_unit=...)` and `maximize(...)`
apply a constant utility change per unit throughout a signed domain.

Use indexing, affine arithmetic and `g.vector` to score a projection.
Use `g.any_of` and `g.all_of` to score one joint event. Which scores can
influence a plan depends on the bound factor family:

| Family | Native planning example |
|---|---|
| Gaussian | `g.var("pose")[0].near(4).prefer(sd=1, objective="bfe")` supplies a normalized Gaussian likelihood on the first coordinate. With an independent standard normal prior on each coordinate, the first posterior is `N(2, 0.5)` (mean, variance); the other coordinates retain their prior. |
| Interval | `g.var("position").between(4, 6).allow()` admits the half-open interval [4, 6). A fixed miss cost retains finite weight outside it. The interval engine integrates the resulting piecewise-constant weight. |
| Finite categorical | A named rule can score a label or a joint event on declared finite variables. The graph carries the joint event through its native factors. |

Pass a native sample rule in the same `g.lower(model, arrays, bindings=...,
goals=...)` call as a categorical rule. Use an affine expression on a
single bound joint Gaussian edge for a projected Gaussian goal. For ordinary
Gaussian conditioning of a predicted observation, select `objective="bfe"`.
The built-in Gaussian mixture and mixture-linear outputs admit a fixed,
full-output Gaussian preference under GFE. A soft band,
a hard continuous point, or a linear tilt needs a family capable of carrying
that shape. A host monitor can still score a measured value.

## Goals on a rolling agent

Give each observation a logical name, the planning edge at each future step,
and its optional filter DATA port. Supply the model’s decision readout and
belief carry through its agent declarations. `plan` and `perception` below
are each a `(template, arrays)` pair. The example assumes the named edges,
ports and ordered binary domains exist in those templates.

```python
from cffg import RollingAgent, goals as g

episode = g.episode()
docked = g.var("dock").one_of([1])
bindings = {
    "dock": {"role": "predicted_observation", "edges": ["dock1", "dock2"],
             "data": "dock_reading"},
    "beacon": {"role": "predicted_observation", "edges": ["beacon1", "beacon2"],
               "data": "beacon_reading"},
}
agent = RollingAgent.from_templates(
    plan=plan, filter=perception, bindings=bindings,
    goals={"destination": docked.prefer(miss_cost=3).each_step(over=episode)},
    monitors={"arrival": docked.allow().eventually(over=g.next_steps(4))},
)
action = agent.act()
agent.observe(action, {"dock": 1})  # beacon supplies no evidence on this tick
arrival = agent.goal_records["arrival"]
```

A goal contributes to planning and has an execution record. A monitor reads
only committed feedback. Use the action actually applied and pass all available
readings together. An empty mapping advances one tick. Replanning advances
none. `RollingAgent(builder, horizon=..., bindings=..., goals=..., monitors=...)`
also accepts generated windows. Gaussian and known-selector hybrid agents use
`RollingAgent.from_gaussian_bundles(...)` and keep their pending-decision
protocol, including `observe(applied, readings, tick=tick)`.

| Timing | What gets scored |
|---|---|
| `.each_step(over=w)`, `.at_step(3, over=w)` | Every committed sample, or only the third one. Use `x.delta()` for change from the previous reading. |
| `.always(over=w)`, `.eventually(over=w)` | A single Boolean verdict for the window. Use a hard rule, a fixed miss cost, or a fixed event penalty. |
| `.enter_and_hold(by_step=3, over=w)` | Enter by the third tick and stay through the end of the window. |
| `docked.count(by="entry").at_least(2).allow().per_window(over=w)` | At least two false-to-true transitions. Use `by="sample"` for occupied ticks instead. |

`g.next_steps(n)` anchors a deadline at activation. `g.episode()` ends at
episode close. Missing feedback preserves uncertainty: false, missing, true
establishes an entry somewhere in the span. Checkpoints retain that evidence
across restart. Discrete path goals use finite progress variables when their
joint forecast can be represented. Inspect `agent.forecast_cutoffs` when
the planning horizon ends before the obligation. A categorical forecast with
ambiguous past progress that needs a joint state boundary raises a named
error. Continuous path conditions can be monitored on real readings.
Unresolved coupled numeric evidence can leave a verdict unknown. Calendar time
and required probabilities of success are outside this step-window interface.
PR #279 preserves the original examples and deferred use cases. To read the
proposal locally, run `git show 204d406:docs/todo-notes/goal-language.md`.

## Discrete planning and rolling agents

`build_rollout` and `build_tmaze` expose the general tabular path;
`build_gridworld` is the compact supported corridor path. Their switches select
fixed or learned likelihoods and goals, functional mu3(A), and transition
epistemics. These are different declared objectives, not interchangeable tuning
flags. `build_factored_rollout` keeps named hidden-state blocks separate until a
declared coupling or observation needs their product.

`RollingAgent` reconstructs finite planning and filtering windows around a
fixed-size boundary. With `select="map"` it draws uniformly among exactly
tied maxima of the first action posterior using the agent's seeded generator.
A unique winner consumes no random draw. Earlier versions always executed
the first maximizing index, so a trajectory can change at its first exact tie.
Checkpoints include the generator state. Legacy MAP checkpoints without it use
the receiving agent's generator state, initialized from its seed on a fresh
agent. `select="sample"` samples the normalized posterior.

The usual loop is `act`, environment transition,
`observe`, and optional declared learning; `step` combines those operations for
a callback-style environment. `checkpoint` and `restore` preserve agent
beliefs, learning state, cadence, RNG, and functional-mu3 state when configured.
They intentionally do not serialize the environment.

To value information about an uncertain transition in a factored model,
give its block a `transition_learnable` name. Include that name in `learn`
and pass the builder `transition_counts={name: alpha}`. Enable
`epistemic_b=True` on the planning window or `RollingAgent`. For example,
a valve with two commands and three states takes counts of shape
`(2, 3, 3)` in command, next-state, previous-state order. A coupling's
parent axes precede those three. For the default stationary learner, every
entry in a selected table and its prior counts must be positive. Future
slices use the prior and each committed observation updates the same
owner for the next plan. Other
blocks keep their declared transitions, including any exact zeros.

For a block whose dynamics may change, also pass the builder
`transition_hazards={name: 0.02}`. Each physically committed update gives
each column a 2% chance of resetting to its initial concentrations before
the event. A zero count in the reset prior must agree with a zero in the
authored transition table. This fixes the column’s allowed outcomes for
the run. `agent.learnables.params[name]["alpha"]` holds the committed
posterior. `agent.learnables.predicted_transition_counts(name)` gives
the concentrations supplied to the next planning window. Calling it or
planning repeatedly consumes no observations. A saved changing posterior
requires its original hazard and reset prior on restore. See D1a in
`docs/DERIVATIONS.md` for the approximation and its measured novelty error.

Functional mu3 uses explicit JAX keys and fixed particles within one inference
attempt. Record ESS and support facts, and use `score_mu3_epochs` only when the
experiment deliberately averages refreshed particle epochs. Transition
epistemics price latent next-state information optimistically; consult
[Known Limitations](docs/LIMITATIONS.md#soft-limitations) before interpreting
it as realizable information gain.

The compiler checks that fixed GFE likelihoods and goals are finite,
nonnegative, and normalized along their documented probability axes.
For fixed mu3 particles, the importance rule checks each probability table.
One nonfinite entry, negative entry, or column sum outside the dtype tolerance
makes that update diverge. Exact zero probabilities are supported.

`cffg.experiments.behavioral_epistemics.run_benchmark` is the bounded costly-cue
scientific oracle used to compare epistemic planning with a BFE ablation.
Its report displays the first maximizing index of each plan. During episodes,
the simulator samples exact ties and looks up the second plan by executed
first action and reading in `conditional_by_history`. It is
a fixed research workload, not a general environment API. Other modules under
`cffg.experiments` and `cffg.benchmarks` are derivation, diagnostic, or
performance artifacts rather than supported newcomer facades.

### Commit to an action after each possible reading

For one or two future categorical readings, solve a policy once and execute its
branches by lookup. This example has a 90%-accurate cue costing one utility
unit and a correct/incorrect guess worth +4/−4.

```python
from cffg.contingent import ContingentPlanner
from cffg.experiments import behavioral_epistemics as cue
from cffg.models.contingent import build_contingent_rollout

task = cue.CueTask(cue_quality=.9, cue_cost=1., reward_utility=4.)
template, arrays = build_contingent_rollout(
    "paid cue", depth=1, d=cue.initial_state(), Bs=cue.transition_stack(),
    A=cue.observation_matrix(task), c=cue.goal_statistic(task),
)
policy = ContingentPlanner(template, arrays).solve()
policy.action()                  # 2: buy the cue
policy.action([cue.CUE_LEFT])    # 0: choose left
policy.action([cue.CUE_RIGHT])   # 1: choose right
```

The commitment earns 2.2 expected utility. Passing `open_loop=True` ties
both responses to the same action and gives an optimum of zero. Each reachable
history has its physical probability and conditional action distribution in
`policy.branches`. `policy.free_energy` scores the whole policy distribution
and `policy.committed_free_energy` scores the selected commitment. Both are
native tree Bethe energies in nats. `policy.expected_loss` sums its observed
negative log preferences. For direct history tables use `build_contingent`;
both builders produce a template and arrays suitable for `save_bundle`.

For deeper commitments, pass the same causal model to the host policy search.
It accepts up to six future readings before the final action.

```python
from cffg.contingent_search import ContingentSearch, SearchStatus

search = ContingentSearch(depth=4, d=cue.initial_state(), Bs=cue.transition_stack(),
                          A=cue.observation_matrix(task), c=cue.goal_statistic(task))
plan = search.solve(prune_prob_tol=0.0, max_nodes=100_000)
if plan.status is SearchStatus.OPTIMAL:
    action = plan.action()
    loss = plan.expected_loss
```

With a positive probability threshold, a partial plan reports loss bounds.
Reading an omitted positive-mass branch raises `BranchLookupError` with
status `UNEXPANDED`. Call `plan.replan_from(history)` at the first such branch
to solve from the observed belief. Check the returned status before taking
an action. An impossible reading has status `UNREACHABLE`. The action budget
counts evaluations across all candidate policies and yields `BUDGET_EXHAUSTED`
when the search cannot certify a commitment within that budget.

This planner is opt-in. Existing agents retain their priors and default
horizons. In the example above, increasing to depth two generated 57 histories
and 73,392 CPT entries across factor instances. Shared tables occupied 95,424
uncompressed source bytes and the saved bundle occupied 37,907 bytes. On an
Apple M2 Max CPU in float32, the first depth-two solve took **24.4 s** including
JAX compilation and process peak memory was **1.64 GB**. Native preparation
took another 0.29 s. Once warm, solving again took a median of 14.57 ms.
Executing an already chosen branch is a lookup. See D17 in
[the derivations](docs/DERIVATIONS.md#d17-committing-to-a-categorical-action-after-each-reading).

### Plan with sampled action sequences

For explicit stochastic action sequences, `cffg.rollout_planning.sample_action_sequences`
takes a pure transition function, a read-only parameter snapshot, the current
belief, a policy batch and a random key. The AXIOM experiment builds candidate
action sequences with `cffg.experiments.axiom_planning.plan`. Its refit ranks
sequences by discounted reward and novelty. The agent executes the first action
of the best undiscounted sequence. `SearchSettings(novelty_weight=0.)` runs
the same search without the count bonus. The reference-budget test uses a
supplied two-object world model.

The experimental Gameworld loop starts with `initialize_scene` and feeds
`observe_scene` each new RGB frame, the action actually applied and its
reward. The agent tracks objects and learns their identities, motions and
interactions. Read `weights, valid = scene.identity_beliefs()` for the
probability of each learned type per slot. A hidden slot uses its last
observed appearance. The planner queries a read-only snapshot of the learned
rules. The [fixed-action replay](tools/axiom/scene_replay.py) checks learning
and restart on shared pixels. The [closed-loop smoke test](tools/axiom/acted_smoke.py)
lets the model select the actions. Its 24-step Explode run used a reduced
search budget and received zero reward. A separate [10,000-step Explode
evaluation](tools/axiom/explode_report.py) scored +157 on one seed. The full
ten-game, ten-seed comparison remains open.

## Continuous, exponential-family, and hybrid models

`lgssm` constructs a linear-Gaussian state-space model with DATA ports for
conditioning and missing observations. On its tree, Gaussian marginals match
Kalman/RTS inference and the ledger has the exact negative-log-evidence
identity. See [examples/linear_gaussian.py](examples/linear_gaussian.py).

For fixed affine control, save a planning template with a
`cffg.core.GaussianPlanSpec` and a one-transition filter with a
`cffg.core.GaussianFilterSpec` using `save_bundle`. The two declarations
name the same ordered state and command coordinates. The filter applies
`b + B @ applied` and carries the full filtered covariance to the next plan.
With those two bundles, the same public interface handles a control step and restart.

```python
from cffg import RollingAgent

agent = RollingAgent.from_gaussian_bundles("plan.cffgz", "filter.cffgz")
decision = agent.propose({"target": [2.0]})
applied = [-0.5]  # the command the actuator actually executed
agent.observe(applied, [0.5], tick=decision.tick)
agent.checkpoint("controller.npz")

resumed = RollingAgent.from_gaussian_bundles("plan.cffgz", "filter.cffgz")
resumed.restore("controller.npz")
```

The sensor argument can be `None` for a missing reading. A failed solve
raises before advancing the tick. A checkpoint taken after `propose` also
retains the outstanding decision. The numerical fixture includes both bundle
declarations. [Gaussian agent fixture](tests/test_gaussian_agent.py)

A manual one-step planner puts the uncertain current state and free command
in one Gaussian vector. Binding a future target to an affine goal emission
changes the command marginal. Read it only after convergence. After acting,
build the learning record from the measured state, **applied** command and
measured successor. The recipe binds both endpoints of an ordinary affine
transition and pools the executed occurrences into one tied matrix-normal
inverse-Wishart (MNIW) posterior.
Use `expected(name, role)` to report a posterior mean and `rollover(name, role)`
to construct the next plan's parameters. [Continuous control recipe](examples/continuous_control.py)

With an executed categorical command and a continuous state, use the same
factory with `cffg.core.HybridPlanSpec` and `cffg.core.HybridFilterSpec`.
The plan names a categorical action edge. The filter puts the applied selector
on a categorical DATA port of one switching Gaussian transition. Its sensor
uses a separate affine DATA emission.

```python
from cffg import RollingAgent

agent = RollingAgent.from_gaussian_bundles(
    "hybrid-plan.cffgz", "hybrid-filter.cffgz", select="sample", seed=17,
    on_failure="hold", initial_command=0,
)
decision = agent.propose({"goal": [0.4]})
# Send the proposed command to the plant and read back what it actually applied.
applied, reading = plant_step(decision.command)
agent.observe(applied, reading, tick=decision.tick)
agent.checkpoint("hybrid-controller.npz")
```

A held decision carries its failure status and diagnostic in `decision.failure`
and uses the last applied command. The default failure policy raises. A
repeated proposal with the same preview returns the outstanding decision.
Restore on a controller opened with the same bundles and settings, then
resume the pending action or continue the committed tick. The caller tracks
physical execution. A retry after a failed filter or learning step uses the
same applied command and reading. [Hybrid agent fixture](tests/test_hybrid_rolling_agent.py)

The filter bundle owns the starting learning posterior. Its observed sources
update once per committed transition. A missing reading advances the state
prediction and skips learning. Compatible declarations in the planning bundle
use the current learning posterior. The hybrid filter carries one joint
Gaussian after the executed selector is observed. A hidden regime coupled to
the state across ticks requires a different boundary.

An exact-tree certificate checks message consistency, not posterior accuracy.
Choose float64 for tight moment or evidence comparisons, especially with widely
different variances. The retained PCGym first-order controller certifies in both
precisions. Its conditioned and fully unobserved tests independently bound
posterior-scaled moment errors and relative evidence-weight error by the
square root of machine epsilon. [Gaussian numerics](docs/LIMITATIONS.md#soft-limitations)

Gamma–Poisson and Beta–Bernoulli graphs use scalar natural-parameter messages.
Observation factors are conditioned leaves; unobserved Poisson or Bernoulli
predictives leave the shipped conjugate family and are rejected. See
[examples/exponential_family.py](examples/exponential_family.py).

Hybrid mixture factors collapse Gaussian mixtures by moments so inference stays
tractable. `recurrence_link` uses a structured source/destination categorical
belief and a Pólya–Gamma/Jaakkola–Jordan coordinate. `rslds` assembles this
production path; `fit_rslds` adds an observed-only empirical-Bayes fitting loop
with truthful inner and outer statuses. These are named approximations, not
exact switching-trajectory inference. The deferred D12 research path described
in `DERIVATIONS.md` is not a production capability. See
[examples/hybrid_rslds.py](examples/hybrid_rslds.py).

A finite menu of in-range commands gives a bounded alternative. Bind each
command's categorical selector, leave the sensor reading missing, and score
the target under the resulting predictive Gaussian. For learning, bind only
the applied selector and the new reading at a plain affine DATA emission
downstream of the mixture. Supply one MNIW prior per component. Exact-zero
responsibility leaves the unused priors unchanged. The recipe varies the
positive input-prior variance and checks how the posterior regressor and
learned slope change. [Hybrid control recipe](examples/hybrid_control.py)

In `Engine.run`, rank-deficient backward mixture messages become vacuous. A
goal on position alone in a position/velocity model can therefore produce a
converged result whose first action ignores later goals. See LIMITATIONS S1d.

For a switching affine chain with independent categorical action priors, use
`Engine.plan_hybrid` to plan from goals bound to Gaussian DATA ports. The default
`mode="auto"` counts the supported action sequences by multiplying the
number of positive-prior choices at each step.

| Live action paths | A and Q shared across live actions at each step | Action-specific A or Q |
| --- | --- | --- |
| Up to 64 | Exact | Exact |
| 65 to 4,096 | Paired variational | Exact |
| Above 4,096 | Paired variational | Raises a path-budget error |

These are the default budgets. With three live actions per step, a shared
chain uses exact inference at three steps (27 paths) and paired inference at
four (81 paths). With shared dynamics, each action can have a different push.
Matrices, covariances and action sets may vary between steps.
The host planner reads the supplied state's parameters and observations.
Binding a goal to `None` removes that reading.

```python
state = engine.bind_data(engine.init_state(), {"g1": [0.0], "g2": [2.0]})
plan = engine.plan_hybrid(state, mode="paired", max_sweeps=128)
if plan.converged:
    first_push = plan.action_probabilities["z0"]
    first_two = plan.pair_probabilities["z0", "z1"]  # rows z0, columns z1
    score = plan.free_energy
```

On the two-step position/velocity example, a final target of 0 favors action
0 with probability 98.87%. A final target of 2 favors action 2 with probability
97.02%. The paired planner returns a distribution over adjacent actions, its
variational free energy in nats, and the sweep count and status. A sweep costs
O(T K²) for T steps and up to K live actions at fixed continuous dimensions.
Paired mode has a sweep budget (default 128) and no path-count limit. On
budget exhaustion the result describes the last scored distribution.
`plan.log_evidence` is `None` for paired inference.

For delayed coordination, pass `clique_width=3` or `4` to paired mode.
`plan.clique_probabilities["z0", "z1", "z2"]` gives the joint over three
successive selectors in a width-three plan. Summing its middle axis gives
the endpoint joint. On the three-step swap, the probability of opposite
endpoint pushes is 0.83704 at width three and 0.5 at the default width two.
A sweep costs O(T Kʷ) at fixed continuous dimensions, with width w and up
to K live actions per step. Exact enumeration in auto mode still follows
the path-count rule below.

Use `mode="exact"` for reference evidence, with an explicit `max_paths` if
the model exceeds the default enumeration budget of 4,096. Set
`mode="paired"` to request paired inference even on a small shared chain.
In auto, `max_paths` caps exact enumeration and `max_sweeps` limits the
paired solver. Lowering `max_paths` below 64 also lowers the exact-first
cutoff. Increasing it lets auto enumerate larger switching models.
`Engine.run` uses its ordinary factor messages and ledger.
[Approximation and scope](docs/DERIVATIONS.md#d36-adjacent-action-pairs-for-shared-affine-dynamics)

#### Choosing a recurrence tree

A `recurrence_link` chooses a destination by following binary logistic gates.
Each gate has a name, an accepted child and a rejected child. An integer child
selects a destination label. A string child points to another gate. Coefficient
rows follow the root first, then its accepted subtree, then its rejected subtree.

```python
from cffg.core.recurrence_tree import Gate, RecurrenceTree

# Accept label 0 at the first gate, label 1 at the second, and so on.
decision_list = RecurrenceTree.decision_list(4)
balanced = RecurrenceTree.balanced(4)
custom = RecurrenceTree((Gate("choice", 2, "rest"), Gate("rest", 0, 1)))
```

Supply the tree as the `recurrence_tree` argument to `FactorSpec`, or set it
with `dataclasses.replace` when editing a factor. Fixed ordered trees support
ordinary sum-product, including categorical pair smoothing and the Gaussian
drive update. For each source regime, supply one coefficient vector and
offset per gate in preorder. The reported Bethe ledger uses the PG/JJ bound
for uncertain drives. JSON and CFFGZ preserve the topology. When loading
an older model, the codec reconstructs its decision list from the regime count.
Schema 1.3 records the gate tree and an integer coefficient owner for each
(source regime, gate) use. Earlier schemas reconstruct independent owners in
source-major order. External checkpoints keyed to a previous model hash
retain their own compatibility requirements.

`rslds` and `fit_rslds` accept `recurrence_tree` and `recurrence_owners`.
For example, to share each of three gate coefficients across four regimes:

```python
from cffg import conj
from cffg.core.recurrence_tree import RecurrenceOwners, RecurrenceTree

tree = RecurrenceTree.balanced(4)
owners = RecurrenceOwners.source_tied(4)
prior = conj.vague_pg_weights(4, 2, owners=owners)
```

The point weights here have shape `(3, 2)` and offsets have shape `(3,)`.
Use `RecurrenceOwners(indices)` for a partial map. Each integer from zero to
the largest owner must occur. The default source-specific map retains
`(K, K-1, d)` weights and `(K, K-1)` offsets. The coefficient posterior
stores one Gaussian over the augmented slope and intercept per owner.
`Learnables.accumulate(engine, result)` adds the converged trial's statistics
to the current posterior. `Learnables.replace` starts from the immutable
prior. Use `state_dict` and `load_state_dict` to carry a learned posterior into
a compatible graph. The next inference run uses its installed mean coefficients.

Choose a balanced tree when its branch groups express the transitions you want
to model. In a two-seed CPU comparison, balancing 32 regimes shortened the
longest path from 31 to 5 gates. Mean cold fit time increased from 17.98 to
19.98 seconds and aligned regime accuracy fell from 14.1% to 3.1%. Both arms
learned 31 gate vectors and exhausted the same four-update budget. Held-out
log likelihood rose by 0.013 nats per observation vector at this size.
[All sizes, both generators and calibration limits](docs/LIMITATIONS.md#measured-recurrence-topology-tradeoffs).

### Several Gaussian parents and selector effects

Use `gaussian_affine` for $y=b+\sum_j A_j x_j+e$, with $e$ Gaussian.
Declare the child as `out` and parents as `x0`, `x1`, … . Bind `matrix`
to the horizontal concatenation of the parent transforms. Bind `offset`
and `cov` to the child offset and positive-definite innovation covariance.
The child can be a DATA port. Binding a value conditions the parents,
and clearing it restores their prediction.

For independent selector effects, use `gaussian_affine_mixture`. In this
example a continuous load and two discrete operating modes affect a sensor.

```python
FactorSpec("sensor", "gaussian_affine_mixture",
           edges={"out": "reading", "x0": "load", "s0": "driver", "s1": "mode"},
           param_blobs={"matrix": "sensor_transforms", "offset": "sensor_offset",
                        "cov": "sensor_noise", "component_mean0": "driver_means",
                        "component_cov0": "driver_covs", "component_mean1": "mode_means",
                        "component_cov1": "mode_covs"})
```

Every selector effect has child dimension $d$. Its blob shapes are
`(K, d)` and `(K, d, d)`. Put the continuous parent transforms first in
`matrix`, followed by a $d$-column transform per selector in numeric order.
D3 projects each effect onto a Gaussian. D20 gives the messages, the
reported energy and their relation to the physical mixture. Both declarations
round-trip through JSON, plates and bundles and support Colony runs.

## Nonlinear and neural Gaussian models

A `gaussian_nonlinear` factor references a serialized `FunctionSpec`.
`register_mean_function` binds a trusted local implementation by name and
version; choose Taylor linearization or fixed sigma points and declare endpoint
moment matching. Noise covariance must be positive definite. The runtime checks
the complete adaptive residual and energy change, while
`objective_metadata` labels the surrogate's narrower meaning. See
[examples/nonlinear_gaussian.py](examples/nonlinear_gaussian.py).

To fit physical constants, register a mean with
`MeanImplementation(id, version, parameter_shape, evaluate, point_trainable=True)`.
`parameter_shape(input_dim, output_dim, config)` declares a nonempty flat
parameter vector. `evaluate(x, parameters, config)` must support JAX
differentiation in both array arguments. Pass `point_trainable=False` to
exclude a mean from training-target selection. Existing mean registrations that omit
the flag retain their legacy `network_parameters` work declaration behavior.

`MeanTrainer(template, arrays, observations)` fits one point value per
selected parameter coordinate. Repeated factors reading the same blob share
one update. Call `trainer.step(state).require_applied()` to advance only
after inference and its derivative certify. The step reports the objective
at the input parameters. Evaluate the updated state with `trainer.infer(state)`.
`save_checkpoint` and `load_checkpoint` resume deterministic Adam from
the original model, initial arrays, data, and configuration. The checkpoint
moments summarize gradients. For posterior probabilities over a declared
set of candidate constants, see [finite parameter hypotheses](#finite-parameter-hypotheses).

For a CPU Taylor chain with a Gaussian prior and a linear DATA emission at
each time, the default engine can solve both message directions in one pass
each. Pass a positive iteration budget and a tolerance. Inspect the method
that actually certified the result before comparing timings.

```python
result = engine.run(bound_state, n_iters=100, tol=1e-6)
state = result.require_converged()
mean, covariance = engine.gaussian_marginal(state, action_edge)
method = result.termination_reason.value  # "directed_chain_certified" on this route
```

The directed solver checks every message against an ordinary engine step
and evaluates the frozen Bethe objective before and after that step. The first
solve compiles the step and objective. Later solves with the same shapes
reuse those compiled functions. Missing observations and partial goals are
supported. For a matched coupled-solver reference on the same graph, pass
`outer_solver="trust_region"`. The single-edge readout also works with that
reference. It reads the named edge in the model's own units.

Fresh neutral adaptive sites can wait for partial input information during
bounded startup; those sweeps count toward `n_iters`. Invalid models and
established sites remain strict. Unresolved startup reports budget exhaustion
with the pending factor, not convergence or a fabricated Gaussian belief.

Gaussian-only adaptive plans use compiled, fully adaptive proposals before
trust inference. Each proposal refreshes the nonlinear factors; only the full
root, energy and domain certificate can accept it. Unsuccessful proposals use
the remaining budget for trust inference. Same-shape observations reuse kernels
with fresh, solve-fixed chart metrics. This is not a universal convergence or
speed guarantee; discrete/EF/functional plans retain the trust route.

To reproduce the recent wide-prior P4/H15 CSTR runtime workload, run
`uv run python tools/benchmark_adaptive_runtime.py --output /tmp/cstr-runtime.json`.
It checks the full objective and all state marginals, reports cold/repeated-base/
changed-observation timings and executable counts, and never warm-starts a plan.
Use independent worktrees with `uv sync --frozen` for comparisons. This workload
is distinct from the smaller example below; sigma-point startup still fails.
On the matched Apple M2 Max/locked-JAX fixture, repeated-base plans fell from
36.93 s to 0.106 s (349×), and changed-observation plans from 120.68 s to
0.108 s (1122×), with unchanged 1e-6 certificates and no warm recompilation.
Cold first-plan time was 130.72 s versus 26.48 s; see `LIMITATIONS.md` for scope.

For physical-model planning, run
`uv run python examples/cstr_planning.py --method sigma_point --dtype float32`.
The registered RK4 reactor mean is evaluated by CFFG; no caller-side
linearization is needed. This declared two-step example starts from a narrow
prior and observes the current concentration/temperature. It reports status,
adaptive residual, approximate energy, failure attribution and planned coolant
moments. Both methods, precisions and schedules have cold/warm-start checks;
the temperature-goal noise grid is specified in `LIMITATIONS.md`. Other
priors/horizons need validation. Evaluation clipping is not a hard actuator
constraint. Use `--save model.cffgz` to save sources and arrays, then install the
trusted callback with `install_mean()` before `load_bundle()`; supply DATA
bindings separately.

For a **directed CFFG reactor plan with actuator limits**, declare the constrained
coordinates on the source template. In a four-history, two-command window the
coolant is coordinate 3 of each transition input. Bounds use the graph's
normalized units, where −1 and +1 correspond to 295 and 302 K.

```python
from cffg.bounded_chain import BoundedChainRegion, BoundedCoordinate
from cffg.bounded_actions import BoundStatus

region = BoundedChainRegion(template, (
    BoundedCoordinate("s4c", 3, -1., 1.),
    BoundedCoordinate("s5c", 3, -1., 1.),
))
engine = region.compile(arrays=arrays)
# Bind the usual window DATA to this engine's state before running it.
result = engine.run(bound_state, 100, tol=1e-6)
decision = region.evaluate(engine, result)
if decision.bounded.status == BoundStatus.SUCCESS:
    coolant_kelvin = 298.5 + 3.5 * float(decision.bounded.command)
```

The evaluator derives the trajectory covariance and normalized objective from
the certified directed result's live parameters, observations and transition
cavities. It raises on an unsupported declaration, foreign or uncertified
result, or failed certificate check. The declaration travels as a JSON-compatible
`region.to_dict()` document containing the source template, variable names,
coordinates and bounds. Restore it with `BoundedChainRegion.from_dict`;
`region.scoped(prefix)` renames the whole model and its selected edges together.
Supply the referenced blob arrays or root at compilation, and install the
registered mean implementation before loading the declaration.

Run `uv run python tools/cstr_bounded_comparison.py` for the actual P4/H2
four-substep RK4 reactor comparison. Both readouts share the same directed
solve and available observations, including the missing history. The example
reports each command, normalized objective and physical one-step tracking error.
Each arm times its first and repeated decision readouts after the common solve.
The clipped arm reads only the two selected edges. Both clocks stop after the
proposals, command and objective are available on the host.
A connected chain can constrain one or two action coordinates.

For a separately supplied **frozen Gaussian plan with actuator limits**, declare the hard box and
supply the joint Gaussian in action-then-state order. The first action is the
conditional mean under the entire box. For example, a two-command horizon is

```python
from cffg.bounded_actions import BoundedGaussianPlan, BoundStatus

box = BoundedGaussianPlan((2,), (-1., -1.), (1., 1.))
result = box.solve_joint(mean, covariance, gaussian_free_energy)
if result.status == BoundStatus.SUCCESS:
    command = result.command
```

Supply the complete free energy of the unbounded frozen region in nats.
`result.free_energy` includes its box correction once. When the model provides
structurally independent Gaussian action marginals, use `box.solve` with
one covariance matrix per declared width and optional affine conditional
state parameters. Multiple independent blocks can share a downstream state.
The declaration round-trips through `to_dict` and `from_dict`. Run
`uv run python examples/bounded_coolant.py` for a matched two-command
surrogate in 295–302 K coolant units.

`neural_mean` creates a portable dense MLP specification and
`initialize_neural_parameters` creates its arrays. `FixedPointDifferentiator`
or `fixed_point_gradient` differentiates the certified adaptive root and
reported approximate ledger; check `GradientStatus` and both root and adjoint
residuals. `NeuralTrainer` with `TrainingConfig` provides deterministic
full-batch Adam continuation. `GaussianAmortizer` learns a Gaussian message
initializer over declared `PolynomialFeatures`; the normal engine still makes
the final convergence and properness decision.

These neural APIs do not provide zero-noise equality factors, minibatching,
weight uncertainty, stochastic mu3 differentiation, or discrete point-decision
gradients.

### Exact interval activations

For an invertible coordinatewise two-slope map, declare interval edges with
`VariableSpec("x", interval_dim=d, interval_capacity=C)`. The factor
`interval_activation` binds edges `in,out` and four real vectors of length
$d$: `knot,offset,left,right`. Both slopes are positive. Each output equals
`offset + slope * (x - knot)` on the corresponding side of the input knot.

Declare an `interval_potential` unary on its `out` edge to supply a prior or
likelihood. Its five blobs encode independent coordinates:

| Blob | Shape | Meaning |
|---|---|---|
| `lower`, `upper` | $(d,C)$ | Ordered bounds of disjoint half-open cells |
| `log_height` | $(d,C)$ | Absolute finite log potential inside each cell; omitted gaps have zero density |
| `count` | $(d,)$ | Integer number of live cells at the front of each row |
| `tails` | $(d,2)$ | Boolean flags for an unbounded left or right outer endpoint; place a finite zero in the flagged source slot |

The usual template parser, array overrides, bundle reconstruction and
`Engine(compile_template(template, arrays=arrays))` construct the plan.
For example, for the activation with slopes 0.5 and 2, knots at zero, and a
uniform input prior on $[-2,2)$, bind the output DATA likelihood on
$[-0.5,1)$ using the declared capacity of three:

```python
import numpy as np
from cffg.intervals import IntervalMessage

window = IntervalMessage(np.array([[-0.5, 0, 0]]), np.array([[1., 0, 0]]),
                         np.zeros((1, 3)), np.array([1], np.int32))
state = engine.bind_data(engine.init_state(), {"read": window})
result = engine.run(state, 4, tol=1e-6)
posterior = result.require_converged()
out = engine.interval_marginals(posterior, ["y"])["y"]
ledger = engine.interval_ledger(posterior)  # total = -log(3/8)
```

Binding `None` supplies the whole-line unit likelihood. DATA interval messages
may use infinite outer endpoints. `interval_ledger` reports signed node,
boundary and separator terms. A proper `interval_marginals` readout returns
normalized log heights and the complete supported cells in each coordinate.
`Colony.spawn/bind/run/interval_marginals` accepts the same models and DATA bindings.

The supported graphs are interval-only sum-product forests of these factors
and three-way equality nodes. `auto` and `two_pass` execute the directional
tree updates. `flood` uses simultaneous snapshots and can require as many
sweeps as the longest message dependency. Choose capacity for every emitted
message and posterior, including intermediate flooding updates. Insufficient
capacity reports `interval_capacity`. Empty support reports `infeasible` with
infinite free energy. An improper belief or unresolved geometry reports a
diagnostic and leaves the finite energy trace empty.

## Learn and swap parameters

`LearnableSpec` declares which serialized factors own persistent posterior
state. Construct `cffg.learn.Learnables` with immutable priors, write its current
expected parameters into a fresh engine state, run and status-gate inference,
then choose the cadence deliberately:

- `accumulate(engine, result)` adds statistics from a new independent trial to
  the current posterior.
- `replace(engine, result)` recomputes one sequence coordinate from the
  immutable initial prior; repeated use is an outer variational/EM coordinate,
  not another independent trial.
- `expected(name)` returns point parameters for the next solve.
- `rollover(name)` returns the family-specific state carried across a declared
  trial boundary.

Dirichlet, NIW, MNIW, component-NIW, component-MNIW, and recurrence Pólya–Gamma families have
versioned persistent descriptors. Their expected point parameters feed the next
state; parameter uncertainty generally does not enter all state messages, so
the continuous/hybrid cadence is empirical Bayes rather than full joint
variational Bayes. See
[examples/learning_bundle.py](examples/learning_bundle.py).

For highly correlated or translated predictors, opt in to square-root
regression. The upper triangular root represents the physical column
precision as `R.T @ R`. Learn, draw, and evaluate contrasts directly
from this root.

```python
import numpy as np
from cffg import SquareRootMNIW
from cffg.conj import vague_mniw

prior = SquareRootMNIW.from_dense(vague_mniw(dy=1, dx=2))
means = np.array([[0., 2.**27, 2.**27]])  # output followed by its predictors
post = prior.update_centered(means, np.eye(3)[None, :, :], [1.])
precision = post.precision_quadratic([1., -1., 0.])
```

For a declared linear factor use `family="sqrt_mniw"` and supply a
`SquareRootMNIW` prior. For a linear mixture use
`family="component_sqrt_mniw"` and supply one such prior per component.
These families persist `m, lam_root, psi, nu`. Their `rollover` and
`sample` methods use the usual physical matrix, offset, and noise units.
`solve_precision(rhs)` solves a column-precision system without forming
the dense Gram matrix. Reading `post.lam` raises `ValueError` when
forming a dense array loses a resolved direction. Use centered observations
for this case. A nonempty raw-moment `update` requires both prior and
updated dense precisions to be representable.

Existing `mniw` and `component_mniw` declarations continue to store
`lam`. To migrate an existing run, load the original checkpoint under its
original declaration and convert each resolved dense prior and posterior
with `SquareRootMNIW.from_dense`. Preserve both when resuming a learner
that uses `replace`. A legacy file can recover only the precision present
in its stored words.

`NIW.sample(key)` returns one mean vector and its covariance.
`MNIW.sample(key)` returns the full regression matrix `[A b]` and its
noise covariance. The location or coefficients are conditional on the same
covariance draw. Pass `sample_shape=20` or a tuple such as `(4, 5)` to
prepend batch dimensions to both arrays. A single draw retains every event
axis, including a one-dimensional covariance's `(1, 1)` shape.

Use a scalar JAX random key, splitting it for independent calls. The same
key, posterior, batch shape, and software environment reproduce the same
pair of NumPy arrays. Call the method outside `jax.jit` and `jax.vmap`,
using `sample_shape` for a batch. Sampling runs between trials with
float64 working arithmetic and the common dtype of the location and scale
matrices for both outputs. A proper inverse-Wishart law requires
`nu > d - 1`. Its average covariance exists for `nu > d + 1`.
If a draw overflows
or loses covariance rank at output precision, the call raises
`FloatingPointError`. The example compares a draw with the covariance used
by `rollover()` and the posterior average reported by `mean_cov()`.
[Joint Gaussian draws](examples/joint_gaussian_draws.py)

A declared `component_niw` learns the means and full covariances of a
`gaussian_mixture` from its centered conditional moments. When a record
also contains categorical evidence, use `cffg.mixed_learning` to update all
observed fields with one set of responsibilities. For example, an object with
an uncertain position and an observed type can teach several components in
proportion to how well each explains the record.

```python
import jax
from cffg.mixed_learning import score, update

@jax.jit
def learn_batch(bank, observations):
    log_likelihood, weights, scored = score(bank, observations, include_mixing=True)
    posterior, updated = update(bank, observations, weights)
    return posterior, log_likelihood, scored & updated
```

`MixedBank` stores component priors and their active mask. `MixedBatch` holds
a mean and covariance for each continuous observation, a boolean presence
mask and one integer array per categorical field. Use zero covariance for a
known point and category index `-1` for a missing field. Scores are absolute
expected log likelihoods in nats. Set `include_mixing=False` to assign
components by observed features alone. Inspect the returned validity flag
before using the result. `bank.state_dict()` saves a compact snapshot of
the rounded parameters using the existing v2 layout. Saving leaves the live
learner intact. Reloading with `MixedBank.from_state_dict(snapshot)` starts
from the saved values with zero rounding remainders. For experiments that
need to continue exactly across a restart, use `bank.state_dict(exact=True)`.
The v3 snapshot includes the corrections needed for subsequent updates.
Resume on the same backend and numerical configuration for exact replay.
Both snapshot modes occupy a fixed amount of uncompressed storage for a
given bank shape and precision, regardless of episode count.

### Tune mixed-learning speed

`MixedBank` keeps the small remainder from each update and can add it back
on a later observation. `RoundedBank` stores one floating-point word per
parameter. Converting once before training can reduce time spent updating
a bank. The same public functions support both representations.

```python
from cffg.mixed_learning import RoundedBank, score, update

rounded = bank.as_rounded()
scores, weights, valid = score(rounded, batch)
rounded, updated = update(rounded, batch, weights)
saved = rounded.state_dict()
resumed = RoundedBank.from_state_dict(saved)
```

The conversion discards any accumulated rounding remainders. A rounded bank
stores one word per parameter and rounds each update immediately. For example,
four float32 increments of 0.25 at a count of 2²² can all disappear while the
update reports valid. To resume compensation, call `rounded.as_compensated()`;
the new residuals start at zero. Both `state_dict()` and `state_dict(exact=True)`
on a rounded bank write all its state in v2. Select `RoundedBank.from_state_dict`
to continue using rounded arithmetic. A v3 input to that method is validated
before its remainders are discarded. The choice applies to the standalone
`score` and `update` functions, including compiled streams. Component lifecycle
operations and the AXIOM agent use their own compensated banks.

The table gives warm milliseconds per update on an Apple M2 Max CPU with
JAX/jaxlib 0.10.2 and NumPy 2.5.1. The fixture has one record per update,
32 slots (28 active), six continuous features and two categorical fields.
The last column shows the median paired time ratio and its middle 50% range.
For example, 0.59 means the rounded updates took 59% as long.

| Precision | Work per tick | Compensated ms | Rounded ms | Rounded / compensated |
| --- | --- | ---: | ---: | ---: |
| float32 | Update with fixed weights | 0.057 | 0.034 | 0.59 (0.55–0.71) |
| float32 | Score, then update | 0.165 | 0.102 | 0.62 (0.59–0.66) |
| float64 | Update with fixed weights | 0.068 | 0.039 | 0.56 (0.51–0.60) |
| float64 | Score, then update | 0.189 | 0.104 | 0.56 (0.54–0.57) |

Each mode first learned from the same 32 batches. Three warm-up blocks
preceded 12 alternating timed pairs. Each block ran eight updates on
device and synchronized the outputs. The fixed-weight comparison reused
identical assignments. The score-and-update comparison let each bank compute
its own assignments from the observed features. Timing excludes compilation
and training setup.

Four observations with weight ¼ should increase the first component’s count
by one. Starting at 16, both modes produced 17 in both precisions. Starting
at 2²² in float32 or 2⁵¹ in float64, compensated learning still added one.
Rounded learning added zero in each case. The initial count determines
whether an individual increment fits between neighboring floating-point values.

From the repository root, run the benchmark with your precision and a
representative number of records and components. The JSON includes timing
samples and count errors. Also check a learned quantity that matters for
your data, such as variance at the largest feature offset you expect.

```sh
JAX_PLATFORMS=cpu uv run python tools/axiom/mixed_learning_speed.py float32
JAX_PLATFORMS=cpu uv run python tools/axiom/mixed_learning_speed.py float64 --records 32 --components 500
```

For independent graph solves, see [CPU thread tuning](#independent-cpu-solves-with-host-threads).

`ComponentBank.state_dict()` applies the same compact default to both the reset
prior and the learned posterior. Both modes save logical IDs, generations and
occupancy. Pass `exact=True` when later updates or merges must reproduce the
uninterrupted result. `ComponentBank.from_state_dict(snapshot)` also reads
exact lifecycle snapshots created before the compact option was introduced.

For a model-requested merge, a compiled `component_bank_device.propose_merge`
can return `NUMERICAL_RANGE` when cancellation obscures a tiny change.
At the host boundary, call `component_bank_device.propose_merge_exact` with
the same bank and references. It transfers the two learned rows and the
donor reset row, computes their exact rational combination, and returns a
two-word candidate if the result is representable. Apply the model's usual
acceptance score to an `OK` candidate.

For fixed-structure parameter sweeps that are not declared learning,
`set_params` updates named runtime parameters without recompiling. Shapes,
factor roles, probability normalization, covariance validity, and tied blobs
are validated.

### Finite parameter hypotheses

`cffg.finite_hypotheses.FiniteHypotheses(candidates, covariance, prior=masses)`
assigns mass to each row of a fixed `[K,P]` parameter array. Each reading has
`D` coordinates. Supply total observation covariance `[D,D]` or a covariance
per candidate `[K,D,D]`. The bank owns both arrays. For each reading, compute a
predicted mean under every candidate and call `bank.update(means, reading)`
with shapes `[K,D]` and `[D]`. A batch adds a leading observation axis to both.
Use `observed=boolean_mask` to omit entire readings, or pass `None` for a
wholly missing batch. Each call consumes its observed readings once.

The return value is the conditional log evidence for that call.
`bank.log_evidence` accumulates the evidence in log units.
`bank.log_weights` and `bank.support` preserve live hypotheses even when
`bank.weights` rounds their probabilities to zero. For another sensor model,
`update_log_likelihood` accepts absolute log likelihoods in candidate order.
Exact zero likelihood is `-inf`. An observation that excludes every live
candidate raises `ImpossibleEvidence` and leaves the batch uncommitted.

`reset()` restores the prior and clears accumulated evidence.
`reset(prior=masses)` starts with a replacement prior. `save(path)` and
`FiniteHypotheses.load(path)` round-trip the fixed model and its carry in one
versioned NPZ. Supply future means in the restored `candidates` row order.
`conditional_model(index, mean)` returns a template and arrays for inspecting
or bundling one candidate's Gaussian density. The pendulum example computes
fresh means from measured angles and candidate lengths.
[Runnable example](examples/finite_hypotheses.py)

### Continuous static parameter particles

`cffg.static_parameter_particles.StaticParameterParticles` approximates a
posterior over a static parameter vector. Give it a registered `FunctionSpec`,
one `[lower, upper]` interval and two positive beta shape parameters per
coefficient, a known positive-definite Gaussian sensor covariance, and a
typed JAX key. The registered mean takes the applied input and a candidate
parameter. Call `update(applied_input, reading)` once for each real reading.
Use `reading=None` for a missing observation. The model conditions on the
applied inputs and assumes independent sensor noise across readings.

The update reports the log predictive density estimate, the effective
sample size before any resampling, ancestry when resampled, and move accept
counts. Use `particles` and `exp(log_weights)` together for posterior summaries.
The weighted samples and the per-run evidence estimate have Monte Carlo
error. Posterior rank checks on simulated data with known parameters can
assess calibration. Distinct parameter values that predict the same readings
remain indistinguishable, as the squared-gain example illustrates.

`save(path)` and `StaticParameterParticles.load(path)` retain the target,
applied history, particles, log weights, evidence, and random key. Restoration
requires the same registered mean version. Each Metropolis move reevaluates
the entire observed history. Memory grows with the number of particles and
readings, and the work per move grows with their product.
[Runnable example](examples/static_parameter_particles.py)

## Persist and resume

Choose the artifact by what must continue:

| Artifact | Stores | Does not store |
|---|---|---|
| Single-template `.cffgz` bundle | Template, source arrays, structure identity, complete declared-learning priors and posteriors | Inference messages, solver progress, agent cadence/RNG, optimizer cursor |
| `Hierarchy.save_bundle` archive | Both templates and arrays, joint boundary, level clocks and statistics, optional child goal window and pending counts | Environment state |
| `RollingAgent` `.npz` checkpoint | Structure-bound rolling beliefs, learning state, cadence, selection RNG, configured functional-mu3 lifecycle | Environment state or a portable replacement for the model bundle |
| Neural training continuation | Versioned parameters and deterministic optimizer/training state for its bound initialization and data | General model/agent state or minibatch cursor |

`save_bundle` and `load_bundle` write and read a single-template `.cffgz`.
The `schema_version` in `manifest.json` identifies its bundle format.
The separate version in `model.json` identifies the template format and can
be `"1"` inside a schema-`"2"` bundle.

| Bundle manifest | Stored data | Current alpha `load_bundle` |
|---|---|---|
| `"1"`, original flat layout | Model and named point arrays under `blobs/` | Raises `BundleError` for unsupported schema |
| `"1"`, with `blob_paths` | Model and point arrays with explicit member paths, including support for plates | Raises `BundleError` for unsupported schema |
| `"2"` | Model, point arrays, and each declared learner's identity, immutable prior and current posterior | Loads after validation. Missing or inconsistent learning records raise `BundleError`. A model without declared learners has an explicit empty inventory. |

Recompile the returned template and point arrays for inference. For declared
learning, use the returned `learnables` to continue from the saved update.
Schema 1 stored no learning history to resume.

**The compatibility guarantee starts with the first stable bundle writer.**
Its single-template archives form the baseline for later stable readers.
Imports from every alpha writer are best effort, including alpha files
marked schema 2. The release that designates the first stable writer will
identify the producer and publish its reference fixtures.

## Hard constraints and MAP

Hard factors can be combined with ordinary discrete probability factors:

- `alldifferent` uses exact combinatorial messages and is capped at
  `n, K <= 10`.
- `exactly_k` and `at_most_k` constrain Boolean-style counts.
- `table` admits explicitly allowed tuples.

In sum-product mode, tree marginals and the hard-factor contribution to BFE are
exact. Compile with `semiring="max"` for discrete max-product, status-gate the
run, call `decode(state)`, and score it with `objective(state)`. On a tree this
is the exact MAP/Viterbi identity. On loops it retains the usual max-product
caveats; `cffg.csp.decimate` is the explicit feasibility-oriented helper. See
[examples/hard_constraint.py](examples/hard_constraint.py).

A hard table can also restrict the categorical selector of a Gaussian mixture
in sum-product mode. The [mixed-family bundle test](tests/test_serialized_factor_workflow.py)
loads one such graph with Gaussian priors and a positive-noise neural mean.
It checks forbidden regimes, posterior moments and the frozen Taylor Bethe
objective against a scalar conditioning calculation.

## Restart the RGB world-model agent

`cffg.axiom_agent.AxiomAgent` takes a 210 × 160 RGB reset frame, a game name,
an action count and a model seed. Supply `SceneSettings` to choose capacities
and tracking parameters. The standard scene has 32 slots and up to 5,000
interaction components. The actor accepts the actual applied command and
native integer reward for each proposed move.

```python
from cffg.axiom_agent import AxiomAgent

actor = AxiomAgent(initial_rgb, "Explode", 3, 88101)
plan = actor.propose()
receipt = actor.observe_applied(plan, next_rgb, applied_action, native_reward)
actor.checkpoint(path, metadata)
resumed = AxiomAgent(initial_rgb, "Explode", 3, 88101)
resumed.restore(path, metadata)
```

`metadata` contains `stage`, `game`, `model_seed`, `game_seed`, `goal_steps`,
`tick`, `source_sha256` and `trace_sha256`. Supply the expected source and
action-trace prefix independently when restoring. The file binds the frame
encoding, scene settings, search and reduction settings, key implementations
and regenerated priors. Use the same reset image and configuration in the
restoring process. The loader also reads the original version-1 exact pilot
files with their original factory. A simulator resumes from its own state or
its retained action tape.

A repeated `propose()` returns the pending decision. `abandon(plan)` discards
it and keeps the planner's advanced key. `observe_applied` consumes the
decision once. Pass `reset_rgb=` with terminal feedback to install the next
reset image while preserving the learned banks and real-action clock.

Exact files retain all learner remainders for bitwise continuation on a
matching runtime. Explicit `exact=False` drops the two posterior banks'
small floating-point remainders at this boundary. The next update resumes
compensated arithmetic. Subsequent beliefs, threshold decisions and sampled
policies can diverge after rounding. Both modes preserve the pending action,
planner and reduction keys, row identities and accumulated reduction records.

At action 9,500 of the retained Explode pilot, the interaction bank had 339
live rows out of 5,000. Original exact, public exact and public compact files
used 1,275,968, 1,227,185 and 1,183,171 bytes. Across six balanced warm
comparisons on one CPU, median restore times were 94.9, 87.4 and 79.7 ms.
Public exact reproduced the full sampled plan and its next key. Compact
selected the same recorded action while changing the plan digest. The
`tools/axiom/checkpoint_cost.py` probe checks both retained pilot snapshots.

## Compare fitted candidates on held-out evidence

Use stable IDs for the original data artifacts. Choose a common observed
alphabet and measurement units for every candidate. Each binding below
represents an independent inference problem. To score observations jointly,
put them on different DATA ports of one unrolled graph in a single binding.

```python
from cffg.structure_scoring import Candidate, Partition, compare_candidates

candidates = [Candidate("small", small_template, small_arrays, small_priors),
              Candidate("split", split_template, split_arrays, split_priors)]
fit = Partition("train", {"episode-4": [{"sensor": 0}, {"sensor": 1}]})
heldout = Partition("test", {"episode-9": [{"sensor": 1}]})
reports = compare_candidates(candidates, fit, heldout)
for name, row in reports.items():
    print(name, row.status, row.total_bfe, row.rank)
```

Each declared learnable updates only during fitting. A fixed candidate can
omit priors. Dirichlet rollover uses the engine's expected log parameters.
The total is the sum of the final ordinary Bethe ledger values in nats.
Raw traces and per-event statuses are available in `row.evaluation_events`.
Only a complete set of converged, finite scores earns a rank. Lower totals
rank first. At working precision, totals tie when their difference fits
within the two candidates' combined rounding allowances. Each allowance is
eight machine epsilons times the sum of `max(1, abs(event_energy))`. The
raw totals keep their original values. Loopy models carry an approximation
notice. A planning graph with goal ports or P-substitution needs a separate
ordinary evaluation graph. Use `grouped=False` for the single-Engine path.

### Decide when to try a different model

A search round tests a specific change to the current model. For example,
suppose a model has three hidden room types. You suspect it could explain
the same readings with two. Fit both versions on the same training records,
then ask which one better predicts a separate set of readings. A tie lets
you keep the current model.

```python
from cffg.structure_operators import PruneState
from cffg.structure_search import search_round

models = {"rooms": (template, fitted_arrays)}
result = search_round("rooms", models, [PruneState("place", 2)], fit, heldout)
for key, row in result.scores.items():
    print(key, row.status, row.total_bfe, row.rank)
print(result.reason, result.selected_id)
```

Each proposal records its parent and its edits. `result.failures` lists edits
that could not produce a candidate. A model that ran and failed inference
has its own status in `result.scores`. A unique best challenger wins. The
incumbent wins a tie for first. Tied challengers ahead of the incumbent, or
a round with no usable scores, leave `selected_id` empty.

To request a round only after repeated poor predictions, keep one
`trigger = ProposalTrigger(threshold=3.0, consecutive=2)` from
`cffg.structure_search`. Call `trigger.observe(score)` once per completed
monitoring evaluation of the incumbent. It returns true on the second
consecutive total above three nats. Changing the model, recovering to the
threshold or below, or failing inference resets the count. Use comparable
amounts of data per evaluation since the threshold applies to a sum.

An external proposer can use `source_candidate("rooms", models)` to get the
incumbent's record, then pass a `StructuralCandidate` identifying that parent
alongside the built-in edits. Keep the selected record, its numeric inputs,
and all referenced models. For another round, replay that record, register
the resulting source under a new key, and supply the record as `incumbent`.
Keep the training data and priors to reproduce a fitted score.

## Batch, extend, render, and estimate

`cffg.colony.Colony` caches one engine per structure hash and vmaps matching
ordinary iterative state layouts. Each member has its own stopping condition
inside a compiled sweep loop and returns its own state, status and traces in a
`RunResult`. A member that stops early keeps its final state while peers continue.
Exact schedules use the same per-instance propagation and certification as
`Engine.run`; they do not fall back to flooding just because they are in a colony.
For a template with a functional `mu3` evaluator, supply a JAX key at spawn.
The member keeps one fixed set of particles across runs until you refresh it:

```python
import jax
from cffg.engine import RunStatus

iid = colony.spawn(template, arrays, mu3_key=jax.random.key(13))
result = colony.run(80, tol=1e-7)[iid]
diagnostics = colony.mu3_diagnostics(iid)  # ESS, weighted moments and status per group
if result.status is RunStatus.CONVERGED:
    marginals = colony.marginals(iid)
next_key = colony.refresh_mu3(iid)  # begin a new particle epoch for this member
```

`mu3_key_cursor(iid)` returns the key available for the next refresh. Equal
inputs and keys reproduce the draws. Give independent members distinct keys.
The host runs each stochastic member through its own `Engine.run`. Inspect its
status before using the result, since poor effective sample size (ESS) can
exhaust the sampling budget and incompatible support can cause divergence.

Mixed GFE uses the host trust controller by default. For repeated solves or a
batch of deterministic GFE members, select the compiled controller explicitly:

```python
result = engine.run(state, 80, tol=1e-8, outer_solver="compiled_trust_region")
by_id = colony.run(80, tol=1e-8, outer_solver="compiled_trust_region")
```

Members sharing a support face can run together while retaining separate
radii, stopping decisions and root certificates. First use can take longer
and use more memory. Adaptive Gaussian and stochastic functional updates
use their existing solvers.

### Independent CPU solves with host threads

For a batch of ordinary iterative solves, you can share one warmed `Engine`
across Python threads. Prepare an immutable `State` per member on the calling
thread. Workers share model parameters and return separate `RunResult` objects.
Keep any changes to Colony membership or stored states on the calling thread.

```python
from concurrent.futures import ThreadPoolExecutor

import jax
from cffg import Engine, build_gridworld, compile_template

template, arrays = build_gridworld(past=1, steps=1, k=4, gfe=False)
engine = Engine(compile_template(template, arrays=arrays))
base = engine.init_state()
states = [engine.bind_data(base, {"act1": 1, "obs1": cell}) for cell in range(4)]

def solve(state):
    result = engine.run(state, 120, damp=0.5, tol=1e-5)
    jax.block_until_ready(result.state)
    return result

solve(states[0])  # Warm the executable before starting workers.
with ThreadPoolExecutor(max_workers=4) as pool:
    results = list(pool.map(solve, states))  # Same order as the inputs.
posteriors = [engine.marginals(result.require_converged())["zm1"] for result in results]
```

On an Apple M2 Max CPU with JAX 0.10.2 in float64, 32 independent Hallway
priors shared one engine for 60 damped sweeps. That benchmark used `tol=None`,
so all 32 results reported `budget_exhausted` as expected. The medians below
cover three warm batches per worker count.

| Host workers | Wall time for all 32 | Solves/s | Member p95, excluding queue | Process peak RSS before output validation |
|---|---:|---:|---:|---:|
| Serial | 2.490 s | 12.9 | 79 ms | 439 MiB |
| 4 | 0.877 s | 36.5 | 112 ms | 513 MiB |
| 8 | 0.748 s | 42.8 | 194 ms | 512 MiB |

Eight workers finished the batch 3.33× faster than serial. Going from four
to eight gained 17% throughput while increasing time in service at p95 by
74%. Every member's state, status and traces matched serial execution exactly
on this workload. Time your own batch with the CPU capacity available to it.
Host threading is opt-in. The separate 8× throughput target for `Colony.run`
is tracked in [chr-d4dl](.tickets/chr-d4dl.md).

### Custom factors, rendering, and resource estimates

The custom factor API registers one ordinary single-arena factor at a time:

- `DiscreteBinding` covers discrete BP/VMP with a declared potential,
  messages, energy, assignment scoring, and optional readout.
- `GaussianBinding` covers a Gaussian conditioning rule with its parameter
  schema and optional iterative behavior.
- `EFBinding` covers scalar exponential-family natural-parameter rules.
- `HostileInputs` records the extension's zero-support, improper/vacuous,
  float32, and scale contract.

`FactorKernel` and `register_kernel` connect those pieces. Registration does not
derive mathematical correctness, a learning family, or a specialized
multi-arena variational object. This surface is explicitly internal-unstable
before 1.0 even though serialized implementation identity and loud missing-
implementation failure are supported.

`cffg.viz` derives a deterministic scene and renders SVG directly; PNG uses the
optional `viz` dependencies. Rendering explains declared structure and
constraints but does not compile or validate numerical inference.
External wires follow deterministic routes around factor boxes. At crowded
factors, ports and parameter terminals use the free sides before sharing one.
A variable name sits beside its wire. A parameter name sits at its square terminal.
Terminals that share a side extend different distances so each caption has room.
Gaussian wires also show `ℝᵈ`, where `d` is the variable's declared dimension.
The extra ring distinguishes a continuous boundary while keeping the filled
observation bead for DATA and the empty bead for an open port. GLUE stays an
ellipsis and fixed parameters stay square terminals.
Disconnected components are laid out independently and stacked without overlap.
Use `render_svg` for a template, or `to_svg` after constructing a scene:

```python
from cffg.viz import build_scene, render_svg, to_svg

svg_text = render_svg(template)       # Template -> SVG string
scene = build_scene(template)        # Template -> positioned Scene
assert to_svg(scene) == svg_text     # Scene -> SVG string
for label in scene.labels():
    print(label.ref, label.text, label.bounds)
```

Each caption gives its template reference, baseline in pixels, horizontal anchor,
font role, and bounding box as `(left, top, right, bottom)`. Bounds use a
deterministic estimate that works without installed fonts. `render_svg` lays out
captions using the requested SVG font sizes.

To inspect the message-passing plan for a compiled engine, add a schedule overlay.

```python
from cffg.viz import derive_schedule_overlay

overlay = derive_schedule_overlay(template, engine)
full_svg = render_svg(template, overlay=overlay)
first_batch_svg = render_svg(template, overlay=overlay.select_step(0))
```

Each arrow points from the factor that writes a message toward its recipient.
Its title lists the zero-based steps in which the same write occurs. Red arrows
identify compiled GFE updates. For an iterative schedule, the plan shows
priming followed by one repeatable iteration. Actual iteration counts, solver
shortcuts and convergence belong to the run result. For a compact plate,
pass `expand_plates(template)` to both overlay derivation and rendering to see
the individual copies. If custom spacing leaves no straight segment clear of
a bead, label or terminal, increase the layout pitch to make room for the arrow.

`cffg.estimate.estimate(engine)` reports exact bytes per persistent arena and parameter
leaf. Its named XLA executables expose backend-reported FLOPs, byte traffic and
planned buffers where supported. For example, `report.executables["flooding_step"]["cost_diagnostic"]`
gives the backend, exception type and message when cost analysis is unavailable.
Each compiled unit has separate lowering, compilation and first-execution times.
Calibration also times the first end-to-end run, including any lazy controller
compilation, and at least five synchronized warm runs. `report.prediction_unit`
identifies the active schedule used by `predict_seconds`. Exact two-pass solves have a
one-run timing. Studio's fresh-process profile also measures startup, compilation
events and peak resident memory.

For a compact plate, inventory the expected array payloads before building the engine.

```python
from cffg.estimate import estimate_plate_storage

storage = estimate_plate_storage(template, dtype="float32", source_dtype="float64")
print(storage["state_bytes"], storage["arenas"], storage["parameter_leaves"])
print(storage["source_bytes"], storage["source_blobs"], storage["topology"])
```

A tied source vector appears once under its logical owner. If 4,096 categorical
factors use it, their compiled parameter group holds 4,096 rows. Specify
`dtype` for the intended JAX execution precision and `source_dtype` for the
common logical source representation. Both totals count numerical payloads
in bytes. The estimate requires neither source files nor an expanded model.
Optional `batch_size` multiplies every State leaf.

For nested plates a child source belongs to each enclosing copy unless the
enclosing fragment declares that source directly. A matching declaration then
follows the enclosing plate's tying rule. For example, two cameras in each
of four rooms can use eight private priors, four room-specific calibrations,
or one calibration shared across rooms.

The source estimator supports fixed-layout categorical, affine Gaussian and
scalar conjugate factors with equality, Chain and Broadcast at each level.
A packer without a known native layout raises `UnknownStorageLayout`. For a
compiled instance, `cffg.estimate.estimate(engine)` can inventory actual State
leaf shapes and request the backend's cost analysis or a timing calibration.
Peak memory during compilation and executable runtime require separate measurements.

## Experiment checklist

For a result that another agent can compare or reproduce, record:

- repository commit, Python/JAX versions, backend, dtype, and whether x64 was
  enabled before import;
- serialized template/bundle identity, model dimensions, schedule, damping,
  iteration budgets, tolerance, and explicit PRNG keys;
- `RunStatus`, iteration count, residual and energy traces, plus every relevant
  `proper`, support, ESS, bound, root, or adjoint diagnostic;
- `objective_contract` and applicable `objective_metadata`, not just the scalar
  returned by `bfe`;
- compilation/first-call time separately from warm execution time;
- whether learning used `accumulate`, `replace`, direct `set_params`, or a fit
  helper, and which artifact is required to resume it.

Use small analytic trees to establish exact identities before moving to loopy,
hybrid, nonlinear, or long-horizon experiments. Increase dimensions under both
the default JAX dtype and x64 when numerical robustness matters.

## Runnable examples

The examples are standalone programs with their own fixtures. Each rejects an
unfinished result and asserts the quantity an experiment should inspect.

| File | Demonstrates | Claim boundary |
|---|---|---|
| [discrete_agent.py](examples/discrete_agent.py) | Bundle, compile/bind/run/read, rolling agent, checkpoint restore | Exact conditioned tree plus registered fixed-A planning |
| [discrete_rollout.py](examples/discrete_rollout.py) | Generic finite-horizon discrete GFE planning | Supported one-step P-substituted objective |
| [linear_gaussian.py](examples/linear_gaussian.py) | LGSSM with a missing observation | Exact tree Gaussian marginals and evidence identity |
| [continuous_control.py](examples/continuous_control.py) | Augmented Gaussian command planning, exact affine DATA taps, tied MNIW from executed transitions | Fixed affine tree and positive-noise goal emission. The actuator clips the proposed mean. |
| [hybrid_control.py](examples/hybrid_control.py) | Finite bounded command selection and one component-MNIW update | Exact categorical selector, positive-variance regressor approximation, and ordinary affine sensor. |
| [exponential_family.py](examples/exponential_family.py) | Gamma–Poisson conjugate inference | Exact registered tree posterior and BFE |
| [hard_constraint.py](examples/hard_constraint.py) | All-different marginals and max-product MAP | Exact bounded tree CSP identities |
| [nonlinear_gaussian.py](examples/nonlinear_gaussian.py) | Sigma-point nonlinear Gaussian inference | Declared approximate objective metadata |
| [physical_mean_training.py](examples/physical_mean_training.py) | Fit one cooling rate across repeated measurements | Certified point updates and objective before and after training |
| [cstr_planning.py](examples/cstr_planning.py) | Registered reactor physics, partial goals, status-bearing plans, portable source bundle | Declared short-horizon Gaussian approximation; no hard actuator bounds |
| [learning_bundle.py](examples/learning_bundle.py) | Declared learning, save/load, later-trial continuation | Current-schema immutable prior plus posterior state |
| [finite_hypotheses.py](examples/finite_hypotheses.py) | Pendulum length inference from noisy velocity readings | Exact posterior on three specified lengths |
| [static_parameter_particles.py](examples/static_parameter_particles.py) | Nonlinear gain inference with an ambiguous sign | Finite-particle posterior and evidence estimate |
| [hybrid_rslds.py](examples/hybrid_rslds.py) | Small recurrent switching LDS | Declared mixture/JJ approximation |

Run one from the repository checkout with, for example:

```sh
uv run python examples/linear_gaussian.py
```

### Replay the learned-place navigation test

This pilot compares two assignments of observed map tiles to places. A CFFG
scores each assignment on reserved movements. You can replay both place-based
policies and a planner using the observed tile map. Run the study from the
repository into a new directory, then verify its tapes and scores.

```sh
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --frozen python tools/navigation/study.py navigation-run
uv run --frozen python tools/navigation/audit.py --root navigation-run
```

Open `navigation-run/index.html` for the standalone guide. The adjacent
`study.json` contains every recorded step and both candidates' scores.

### Predict movement sequences on new layouts

The movement-history study fits three models to the same 4,128 exploration
actions. One pools tiles by their current symbol. Another also learns
two-transition observation and displacement histories. The tile-map baseline
retains the links visited during exploration. All three receive exact achieved
movement, including blocked attempts.

```sh
uv run --frozen python tools/navigation/history_study.py fit movement-run
JAX_PLATFORMS=cpu uv run --frozen python tools/navigation/history_study.py evaluate movement-run
uv run --frozen python tools/navigation/history_audit.py movement-run
uv run --frozen python tools/navigation/history_guide.py movement-run
```

Open `movement-run/index.html` to replay the forecasts and the actions each
planner took. The fit stage requires an empty output directory and seals the
models before evaluation. On two previously unseen layouts, the history model
used a matching fitted row for 93 of 764 three-command predictions. Mean
endpoint surprise was 1.857 nats with history, 1.842 with appearance, and
0.761 with the tile map. Both learned place models reached 2 of 12 goals,
and the map reached 8. These results describe two designed layout changes
with a shared origin and fixed training maps.

## Reference map

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — owners, execution paths, and
  extension change paths.
- [docs/LIMITATIONS.md](docs/LIMITATIONS.md) — exactness, approximation,
  numerical, scaling, and known-defect boundaries.
- [docs/DERIVATIONS.md](docs/DERIVATIONS.md) — project derivations and executable
  test anchors beyond the papers.
- [docs/READING.md](docs/READING.md) — short external reading list.
- [notes/cffg-pt-1.pdf](notes/cffg-pt-1.pdf) and
  [notes/cffg-pt-2.pdf](notes/cffg-pt-2.pdf) — the two CFFG/LAIF papers.
- `src/cffg/core/` — serialized graph language and validation.
- `src/cffg/models/` — supported builders and rSLDS workflow.
- `src/cffg/readouts/` — family-owned result interpretation.
- `tests/` — executable contracts and numerical oracles.

For development, run the tests for the component you changed. For final
validation, run `uv run python tools/dashboard.py --run-suite`. The dashboard
selects the worker count for the host. Add `--workers 1` to run the same short
suite serially. See the project’s [validation and contribution guidelines](AGENTS.md).
