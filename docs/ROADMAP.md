# CFFG Roadmap

Active execution plan aligned to [NORTH_STAR.md](NORTH_STAR.md). Individual ticket acceptance gates and dependencies live in `.tickets/` (`tk ready`, `tk blocked`, `tk dep tree --full`).

## Wave Architecture

```mermaid
flowchart LR
    W0["Wave 0 · Foundation Repairs<br/>Tree MAP · Tier-1 Parity<br/>1D Gaussian Interval EP<br/>Hybrid Partial-Goal Chains"]
    W1["Wave 1 · Core Honesty &<br/>'Adaptive Robot' Milestone<br/>Undamped Residuals · Mask Honesty<br/>Hidden-Regime/Nonlinear Rolling<br/>Port Affine Motor Learning<br/>Portable Scoped Learnables"]
    W15["Wave 1.5 · Time and memory<br/>Logical ticks · Goal coupling<br/>Two-rate learning · Duration gates<br/>Bounded history decision"]
    W2["Wave 2 · Compositional depth<br/>Multi-parent GFE · Structural edits<br/>Studio · Model explanations<br/>Compiled reuse · Wider clocks"]
    W3["Wave 3 · Cognitive substrate<br/>Colony batching · SMC particles<br/>Contingent and inverse inference"]
    W4["Later qualifications<br/>Spatial and symbolic primitives<br/>Downstream agent and game trials"]

    W0 --> W1 --> W15 --> W2 --> W3 --> W4
```

---

## Wave 0 — Foundation Tracks

| Track | Scope | Open Tickets (`tk`) | Status |
|---|---|---|---|
| **Tier-1 Contract & Studio Parity** | `DELTA` hardening parity, Studio wire rename & partial-resize learner safety, planning option admission | — | ✅ Complete |
| **Certified Tree MAP** | Exact log-zero assignment scoring, constrained-tree Viterbi traceback, solver-independent optimality check | — | ✅ Complete |
| **In-Graph Gaussian Interval EP** | Serializable scalar interval factor, damping-safe EP moments, nonlinear/hybrid/Colony composition, rolling & Studio support | — | ✅ [Qualified](../notes/benchmarks/interval-ep.md) |
| **Hybrid Partial-Goal Planning** | Rank-loss diagnostics, shared-subspace backward Gaussian mixtures, mixture ledger contract & batch-BFE guard, unified automatic planning dispatch, rolling learned-dynamics planning, Studio objective view | — | ✅ Complete |

---

## Wave 1 — Core Honesty & "Adaptive Robot" Milestone

Wave 1 unifies solver truthfulness, online dynamics adaptation, and learner portability under one closed-loop 2D `[pos, vel]` robot gate (`cff-ic9i`).

| Ticket | Cohesive Track | Unlocks | Status |
|---|---|---|---|
| `cff-czln` | **Fast-Track Contract Repairs** | Explicit `JOINT` vs. `MEAN_FIELD` rolling boundary guard, schema-driven goal rollover lookup, $O(1)$ `move_steps=0` particle checkpoints, stabilized $4,096+$ tick `Hierarchy` recurrence, lossless `FactorAxisMap.permute` | ✅ Implemented |
| `cff-94mg` | **Solver Residuals, Clamps & Masks** | Pre-damping fixed-point residual gate (`0 <= damp < 1`), persistent fixed-shape `EngineState` decimation clamps (`INFEASIBLE_PROVEN` vs. `SEARCH_FAILED`), mask-honest `rslds_fit`, direct `DATA` on `gaussian_mixture*` | ✅ Implemented |
| `cff-0a1g` | **Hidden-Regime & Nonlinear Rolling** | Hidden-regime IMM mixture and explicit mean-field carry, nonlinear and neural transitions with bundle restore | ✅ Implemented |
| `cff-tn98` | **Port Motor Learning & Online Adam** | Input-port `DATA` conditioning + MNIW `[A, B, b, Q]` ownership on `gaussian_affine`, `Gamma`/`Beta`/`precision `Learnables` adapters, streaming `MeanTrainer.step_online()` | ✅ Implemented |
| `cff-zndo` | **Portable Plate-Scoped `Learnables`** | Automatic `Bundle.learnables` ingestion in `RollingAgent` & `Colony`, `ScopedAddress` $O(1)$ tied plate manifests, explicit `old_to_new` private sensor resize maps | ✅ Implemented |
| `cff-ic9i` | **End-to-End "Adaptive Robot" Gate** | Coupled hidden regime + online `gaussian_affine` motor learning + EP actuator bounds + partial goals + intermittent sensor dropouts + checkpoint intervention replay | ✅ [Robot example](../examples/adaptive_robot.py) |

---

## Contract Honesty, Notation & Scope Firewall (`P1` Pre-Wave-2 / Cross-Wave)

High-priority solver, compiler-parity, notation, and package-boundary tickets surfaced during Wave 1 and the CFFG/LAIF paper review:

| Ticket | Surface | Defect / Contract Unlock | Status |
|---|---|---|---|
| `cpr-k1ou` | **VMP Support vs. Infeasibility** | Separates variational `MEAN_FIELD` log-zero trajectory collapse from proven impossible evidence in `Engine.run` | 🚧 Ready |
| `cff-sq28` | **Functional `mu3` Checkpoint Diagnostics** | Persists and validates optional `FailureDiagnostic` across `RollingAgent` functional-`mu3` checkpoint restarts | 🚧 Ready |
| `cff-5xmr` | **Categorical Tail Ledger & AXIOM Coupling** | Removes literal `1e-12` categorical energy/entropy cutoff and verifies dual-dtype `1e-8` AXIOM spatial coupling | 🚧 Ready |
| `cff-va5z` | **In-Graph Dirichlet `equality` Tying (`D06a`)** | Compiles one `dirichlet` prior wired through `equality` trees across $N$ `MEAN_FIELD` likelihoods | 🚧 Blocked on `cff-5xmr` |
| `cff-r864` | **`NORTH_STAR` Scope Firewall Extraction** | Relocates AXIOM RGB tracking, `structure_fragments` motifs, `benchmarks/`, and `CorridorEnv` out of `src/cffg/` | 🚧 Blocked on `cff-5xmr` |
| `cff-31nw` | **Dirac Delta `δ` Bead Glyph** | Replaces partial-derivative `∂` (`U+2202`) with `δ` (`U+03B4`) in `cffg.viz`, canonical SVGs, and docs | 🚧 Ready |
| `cff-2eif` | **`P_SUBSTITUTION` Expectation Semantics** | Clarifies expectation-only $p(x \mid \text{rest})$ substitution (retaining $\log q(x)$ in numerator) in `CAPABILITIES.md` & Guide 01 | 🚧 Ready |
| `cff-p233` | **Closed-Form `A`-Novelty vs. `mu3(A)` Tilt** | Clarifies closed-form `A`-novelty (`mu3=False`) vs. multi-slice functional `mu3(A)` IS tilt (`mu3=True`) in Guide 02 | 🚧 Ready |

---

## Wave 1.5 — Time and memory (proposed P1)

A controller should learn from each wheel movement while its navigator learns
from a journey. Keeping a destination fixed must not freeze perception.
A different problem arises if a delayed observation can distinguish histories
that were merged earlier. Test time and memory independently.

This is sequencing guidance. The hard prerequisites are in `tk`. Existing P1
correctness work remains active. Start the tick contract, interior goals and
history evidence in parallel. Pull two Wave 2 tasks forward because the
coupled planner needs goals inside the model. Earlier learning can still
proceed while that mathematics is being settled.

| Track | Ticket | Gate | Immediate open requirements |
|---|---|---|---|
| Time | `cap-toqt` | One logical tick, applied input, phase, evidence identity and retry | Ready |
| Goals | `cff-toie` | Interior P-substitution, learned sensors, joint A/C, no new goal types | Ready |
| Learning | `cap-fffn` | Fast commits and one slow commit at rollover with pending state restored | `cap-toqt` |
| Coupling | `cff-03s5` | Update the child plan from slow context, compare joint beliefs and FE with unrolling | `cap-fffn` and `cff-toie` |
| Scheduling | `cap-ttwq` | Independently choose which declared components observe, infer, act and learn across two rates | `cff-03s5` |
| Durations | `cap-t93p` | Action selects a length on the shared grid, held decisions survive restart | `cap-ttwq` |
| Termination | `cff-7i74` | Early exit or timeout, including simultaneous events and soft gates | `cap-t93p` and `cff-03s5` |
| Time acceptance | `cap-d9ci` | Single-rate compatibility and two-rate interruption proof | `cff-7i74` |
| History evidence | `cap-hn8q` | Equal-budget late-evidence decision and numerical controls | Ready |
| Rolling carry | `cap-zgem` | Opt-in K total histories, exact support, conditional moments and replay | Positive `cap-hn8q` decision |
| Consumers | `cap-a5vd` | Keep the joint weights through forecasts and realized learning | `cap-zgem` |
| History decision | `cap-wy3h` | Qualify promotion or record a no-go and dispose of conditional work | `cap-a5vd` |

**Why gate the bank?** In 2,000 downstream simulations four histories reduced
mean miss by 12.1 cm against two. The capture difference was inconclusive.
The prior comparative experiment is at `5c381da3` on the separate Noumenal
stack. Its evidence supports a fair test here. Local compression cost carries
no global free-energy guarantee. Model birth (`cff-qmx7`), selector information
(`cdr-d5zu`) and action-history planning (`chgr-jy7r`) answer different questions.

**Exit.** Demonstrate an override, lost observation and mid-option restart
against an unrolled graph and decide the history case. Then prioritize Wave 2.
Independent mathematical tests may proceed throughout.

## Wave 2 — Compositional depth, modeling and execution

| Ticket | Cohesive Track | Unlocks | Status |
|---|---|---|---|
| `cap-sflr` | **Model explanations** | Trace a public declaration through lowering, automatic selection, rejected alternatives, support and FE | 🚧 Ready (Wave 2) |
| `cap-uqt0` | **Execution reuse** | Measure safe invalidation before adding incremental compilation. Preserve rebuild equivalence and member isolation. | 🚧 Blocked on `cap-sflr` |
| `cpi-l6nv` | **Coupled `additive_logit` Parents (`D19`)** | Belief-dependent local variational bound restoring inter-parent explaining away on observed `additive_logit` factors | 🚧 Ready (Wave 2) |
| `cff-dft8` | **Compact Multi-Parent Discrete GFE** | Factored multi-parent observation `P_SUBSTITUTION` on `noisy_max` and `additive_logit` without $\prod K_i$ table blowup | 🚧 Blocked on `cff-toie`, `cpi-l6nv` |
| `cff-m3xj` | **Incident-Star Structure & Prequential Score** | Neighborhood-complete `SplitState`/`MergeStates`/`PruneGaussianInput` via `FactorAxisMap`, natural-coordinate `posterior - prior` count migration, strictly proper prequential $-\sum_t \log q_t(y_t \mid y_{<t})$ scoring | 🚧 Ready (Wave 2) |
| `cap-a2pw` | **Wider clocks** | Qualify 3+ distinct periods and deterministic event ordering, separate from wall-clock processes | 🚧 Blocked on `cff-7i74` |
| `cff-1710` | **`ScopedAddress` Studio, Sizing & Policy UI** | Lazy `ScopedAddress` host/Studio plate resolution, recursive nested-plate Studio import, `reserve` active/padding byte profiles, Studio `ContingentPlanner` branch-tree view | 🚧 Ready (Wave 2) |
| `cff-6hy0` | **Linear-Gaussian Tree `Engine.eig`** | Exact conditional mutual information $I(X_q; Y_p \mid \mathcal{D}_{\text{obs}})$ ranking unobserved continuous `DATA` ports on linear-Gaussian trees | 🚧 Ready (Wave 2) |

---

## Wave 3 — Cognitive Substrate (Later-Horizon Tier)

| Ticket | Cohesive Track | Unlocks | Status |
|---|---|---|---|
| `cpi-wew1` | **Factored `Template` Contingent Search** | Reachability-pruned observation-contingent policy-tree search directly over multi-parent factored `Template`s without flat joint tables | 🚧 Ready (Wave 3) |
| `cff-6lri` | **Vectorized `Colony` Execution** | Batched `jax.vmap` execution across exact trees, mixed-GFE trust phases, adaptive Gaussian charts, and member-keyed `mu3` | 🚧 Blocked on `cff-toie`, `cff-dft8` |
| `cff-mmgo` | **Marginal-Likelihood SMC Particles** | Belief-aware predictive weighting and bounded fixed-lag `move_steps > 0` rejuvenation | 🚧 Ready (Wave 3) |
| `cff-ozgl` | **Optional warm starts (P3)** | Observation- and prior-conditioned hints with cold retry. Cold mask correctness stays mandatory for all paths. | 🚧 Ready, deferred by priority |
| `cff-wgf9` | **Sophisticated AIF & inverse Theory of Mind** | Non-anticipating rollout and normalized predictive action likelihoods on batched graphs | 🚧 Blocked on `cff-6lri`, `cff-mmgo`, `cff-toie`, `cpi-wew1` |

---

## Mathematical Derivation Track (`cdr-*`)

Targeted capability and certificate extensions grounded in the December 2026 mathematical derivation survey:

| Ticket | Derivation & Surface | Practical Decision / Modeling Unlock | Status |
|---|---|---|---|
| `cdr-d5zu` | **11-Term Gaussian-Softplus Hybrid GFE (`D05`/`D03`)** | Encloses two-regime shared-covariance mixture MI (`arXiv:2611.32270v3`) and local selector solves so costly probes aren't chosen on collapsed-Gaussian optimism | 🚧 Ready |
| `cdr-9z9j` | **Two-Slope Destination-Softmax VMP (`D18`)** | Eliminates $>200\times$ strong-drive regime erasure across $K$-label, two-slope switching models with nonlinear Price-precision Gaussian updates | 🚧 Blocked on `cdr-d5zu` |
| `cdr-091t` | **Gaussian Propeller Multi-Slope Bound (`D18`)** | Linear-growth convex upper bound (`lean/docs/096.md`, `arXiv:2610.32158`) certifying $\ge 3$-slope switching source decisions where shifted Jensen stalls | 🚧 Ready |
| `cdr-k4ny` | **Cholesky + QMC Box Moments & Entropy (`D15`)** | Error-budgeted single-pass conditioned covariance & truncated entropy (`10.1007/s00180-026-01794-8`) qualified across 15-command CSTR reactor windows | 🚧 Ready |
| `cdr-filg` | **Loopy Pairwise-Exclusion Odds Bracket (`H1`)** | BP-free Lee–Seo independence-polynomial + clique-cover probability certificates (`arXiv:2602.02450v2`) for loopy binary conflict scheduling | 🚧 Ready |
| `cdr-or4y` | **Non-Bipartite Matching Entropy & Count (`H1`)** | Blossom feasibility check, Family 113 Bethe matching-entropy error bracket (`lean/docs/113.md`), and general-graph pairing count diagnostic | 🚧 Ready |
| `cdr-x1ei` | **Exact Narrow-Frontier `alldifferent` DP** | Exact $O(n K 2^w)$ cofactor-minor DP (including zero-incoming cavities) and Hopcroft–Karp support checks for $24\times 24+$ gated track assignments | 🚧 Ready |

---

## Scope Firewall and the downstream Aelfrice program

Aelfrice is a separately versioned, experimental consumer of public CFFG.
Its first mission tests whether designs discovered in a specialized model
can be reused by another agent. Its research phases and these engineering
waves are independent. Keep both repos usable without coordinated releases.

| CFFG owns | Aelfrice owns |
|---|---|
| Sparse transitions, generic structural edits and belief semantics | Place discovery, maps, localization strategies and option policies |
| Compiled execution, batching, invalidation and model rebuilds | Resource budgets and choice of experiments |
| Readable declarative models, validation and explainable inference selection | Pattern assembly, convenient vocabulary and sensor adapters |
| Clock rules, evidence and parameter ownership, causal interfaces and checkpoints | Environments, agent identities, message meaning, actual rates and interrupt thresholds |

Hold CFFG to a standalone test. A modeler with the declared inputs and
implementations can reconstruct a model and explain a decision without
Aelfrice. Consolidate duplicate eligibility checks before adding another
facade. A downstream pattern earns upstream consideration with a failing
general model, a reference result, measurements and a clear owner for the fix.

Use a pinned external replay for any migration under `cff-r864`. Keep
independent mathematical regression tests local. No reverse dependency on
the consumer. Existing game tickets retain their integration criteria.
Aelfrice run identifiers are evidence references, never cross-repo `tk` edges.

## Post-Wave-3 Symbiont and game qualification

CFFG qualifies the general operations below. Aelfrice owns agent policies
and domain integrations. The interrupt contract can be developed earlier
once the two-rate schedule exists.

| Ticket(s) | Capability / Qualification Gate | Prerequisites | Status |
|---|---|---|---|
| `cff-831g` | **Bilinear Regime Control & Hitbox Switches** ($A_s x + B_s u$ + interval-threshold discrete selectors) | — | 🚧 Ready |
| `cff-vwy9`, `cff-wu6k` | **Spatial Plate Stencils, Implicit-DP Algebra & `cffg.symbolic` Rule Lowering** | `cff-1710` (+ `cff-dft8` for `cff-wu6k`) | 🚧 Blocked |
| `cff-qmx7`, `cff-16sy` | **Plated `ComponentBank` Birth/BMR Merge & Sparse Spatial/Entity-Slot Transitions** | `cff-1710`, `cff-m3xj` (`cff-16sy` <- `cff-qmx7`) | 🚧 Blocked |
| `cff-cupz` | **Bethe Permanent & Max-Product BP `alldifferent` / Matching Past $n, K \le 10$** | `cdr-x1ei` | 🚧 Blocked |
| `cff-464o` | **Interrupt facts and atomic resume** for the downstream asynchronous runner | `cff-03s5`, `cap-ttwq` | 🚧 Blocked |
| `cff-y8xx`, `cff-ur3s`, `cff-yzap` | **Batched counterfactuals, model-disambiguating EIG and empowerment** | `cff-wgf9`, `cff-6lri`, `cff-m3xj`, `cff-toie`, `cpi-wew1` and intra-track gates | 🚧 Blocked |
| `cff-3fjn`, `cff-uerz` | **Quantal Response / Minimax Mixed Equilibria & Dynamic Bimatrix Payoff Binding** | `cff-wgf9`, `cff-6lri` (`cff-uerz` <- `cff-3fjn`) | 🚧 Blocked |
| `cff-4ya5`, `cff-gftu`, `cff-ons0` | **Qualification Gates:** NetHack (`cff-4ya5`), ARC-AGI-3 (`cff-gftu`), and YOMI Hustle (`cff-ons0`) | Respective substrate tracks above | 🚧 Blocked |

---

## Release, Studio, Performance & Research Backlog

| Ticket | Scope | Status |
|---|---|---|
| `cff-1xig` | Pin immutable `.cffgz` golden compatibility fixtures at the 1.0 release cut | 🚧 Ready |
| `cmw34-mxyy` | Studio support for exact interval observations (`interval_*`) and resource profiling views | 🚧 Ready |
| `cff-26gs` | Bring cold-cache first-run `tools/dashboard.py --run-suite` wall time under 600 seconds | 🚧 Ready |
| `chgr-jy7r`, `chgr-vm5m` | Research: long-horizon planning with action-dependent learned dynamics (`chgr-jy7r`) and cavity-tilted distinct-subspace mixtures (`chgr-vm5m`) | 🚧 Ready |
| `cff-ycpt`, `cff-ljbz`, `cff-o3uo` | Facade & entry-point hygiene: qualified `README.md` symbols (`cff-ycpt`), `cffg.goals` inventory + `cffg.viz` lazy subpackage (`cff-ljbz`), `ir-and-compiler.md` facade sync (`cff-o3uo`) | 🚧 Ready (`P3`) |
| `cff-bq1r`, `cff-13a3`, `cff-4n9s`, `cff-wnp0`, `cff-2hf1` | Doc & gate hygiene: `DELETED_DOC_RE` repo sweep (`cff-bq1r`), Guide 04 `MeanTrainer.step_online` carry (`cff-13a3`), `studio` extra & Part II Figs. 8–9 citations (`cff-4n9s`), `D05` Prop. 6 scope label (`cff-wnp0`), `engine-refinements.md` ticketing & `Ticket: none` gate closure (`cff-2hf1`) | 🚧 Ready (`P3`) |

---

## Cross-Wave Architectural Invariants

| Joint | Design Rule |
|---|---|
| **Undamped Residual First** | `Engine.run` and `Colony.run` verify the normalized undamped map and exact support on returned candidates. |
| **One `FactorAxisMap`** | Studio parent permutation and structure-learning state edits share one port-to-axis registry in `cffg.core`. |
| **Port-Conditioned Controls** | Applied actions enter `gaussian_affine` as port `DATA`, never by mutating `b <- b + B @ u` over `Learnables`. |
| **Logical `ScopedAddress`** | `Learnables` keys by `(plate_path, factor_template, role)`, eliminating $O(N)$ tied-plate JSON bloat and surviving resizes. |
| **Zero New Goal Types** | Distal, hierarchical, and Theory-of-Mind goals are ordinary variables wired through existing factors with interior `P_SUBSTITUTION`. |
| **`vmap`-Clean State Shapes** | Persistent clamps and per-member `Learnables` use fixed-shape JAX arrays on `State` (never Python dicts keyed by active edges). |
| **Honest Predictive Currency** | Collapsed mixture BFE (`gaussian_mixture*`) is an unbounded surrogate (`approximate=True`, `evidence_bound=None`); cross-model comparison uses strictly proper one-step predictive log-likelihoods (`cff-m3xj`), and `Engine.plan` keeps certified `plan_hybrid` bounds distinct from `Engine.run`. |

---

## Deferred Cordon & Parked Threads

| Item | Reason Deferred / Condition to Reopen |
|---|---|
| **Overlapping discrete boundary cliques** | Explicit `JOINT` vs. `MEAN_FIELD` guard ships in Wave 1; revisit junction-tree boundary carry when flat joint size blocks a real task. |
| **Cross-window ambiguous deadline carry** | Keep named refusal and recovery guide; revisit when an agent must act across window boundaries under ambiguous count progress. |
| **Live interactive Studio episode stepping** | Keep safe structural edits, resource sizing, and one-shot planners; revisit if checkpoint diagnosis needs interactive tick stepping. |
| **Unrestricted asynchronous callbacks** | Aelfrice may coordinate external workers. CFFG qualifies logical time and deterministic replay through `cap-d9ci` and `cap-a2pw`. |
| **Analytic BMR pre-screen & auto-proposals** | Un-shortcut incident-star structure operators and causal prequential scoring (`cff-m3xj`) before measuring rescoring bottlenecks. |
| **Subexponential signed `#SAT` / weighted 3-CNF** | Impractical constants and exact-arithmetic signed cancellation requirements (`arXiv:2611.00517`); use small-separator elimination for discrete boundary checks. |
| **Simglucose continual controller (`cff-21ta`, `cff-cr8s`, `cff-t2g3`)** | Parked application benchmark (`docs/todo-notes/glucose-cffg-agent.md`); start only when unparked by Cooper. |
