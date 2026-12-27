# CFFG Roadmap

Active execution plan aligned to [NORTH_STAR.md](NORTH_STAR.md). Individual ticket acceptance gates and dependencies live in `.tickets/` (`tk ready`, `tk blocked`, `tk dep tree --full`).

## How to use the waves

Waves order demonstrations. [Comparison holds](#experiment-comparisons)
override `tk ready`. See the [tick contract](architecture/time.md#boundary-contract), `cwp-184a` or `cff-16sy` for time,
topology or sparse control. Use `tk dep` for technical prerequisites.

```mermaid
flowchart LR
    W0["Wave 0 · Foundation Repairs<br/>Tree MAP · Tier-1 Parity<br/>1D Gaussian Interval EP<br/>Hybrid Partial-Goal Chains"]
    W1["Wave 1 · Core Honesty &<br/>'Adaptive Robot' Milestone<br/>Undamped Residuals · Mask Honesty<br/>Hidden-Regime/Nonlinear Rolling<br/>Port Affine Motor Learning<br/>Portable Scoped Learnables"]
    W15["Wave 1.5 · Time and memory<br/>Logical ticks · Goal coupling<br/>Two-rate learning · Duration gates<br/>Bounded history decision"]
    W2["Wave 2 · Compositional depth<br/>Multi-parent GFE · Structural edits<br/>Studio · Model explanations<br/>Compiled reuse · Wider clocks"]
    W3["Wave 3 · Cognitive substrate<br/>Colony batching · SMC particles<br/>Contingent and inverse inference"]
    W4["Wave 4 · Independent model proofs<br/>Persistent control first<br/>Discovery · Interaction · Transfer"]

    W0 --> W1 --> W15 --> W2 --> W3 --> W4
```

## Wave 0 — Foundation Tracks

| Track | Scope | Open Tickets (`tk`) | Status |
|---|---|---|---|
| **Tier-1 Contract & Studio Parity** | `DELTA` hardening parity, Studio wire rename & partial-resize learner safety, planning option admission | — | ✅ Complete |
| **Certified Tree MAP** | Exact log-zero assignment scoring, constrained-tree Viterbi traceback, solver-independent optimality check | — | ✅ Complete |
| **In-Graph Gaussian Interval EP** | Serializable scalar interval factor, damping-safe EP moments, nonlinear/hybrid/Colony composition, rolling & Studio support | — | ✅ [Qualified](../notes/benchmarks/interval-ep.md) |
| **Hybrid Partial-Goal Planning** | Rank-loss diagnostics, shared-subspace backward Gaussian mixtures, mixture ledger contract & batch-BFE guard, unified automatic planning dispatch, rolling learned-dynamics planning, Studio objective view | — | ✅ Complete |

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

## Contract Honesty, Notation & Scope Firewall (`P1` Pre-Wave-2 / Cross-Wave)

High-priority solver, compiler-parity, notation, and package-boundary tickets surfaced during Wave 1 and the CFFG/LAIF paper review:

| Ticket | Surface | Defect / Contract Unlock | Status |
|---|---|---|---|
| `cwp-ga0j` | **Padded solver parity** | Host and fixed-support phases share the active-dimension gradient floor | ✅ Implemented |
| `cpr-k1ou` | **VMP Support vs. Infeasibility** | Separates variational `MEAN_FIELD` log-zero trajectory collapse from proven impossible evidence in `Engine.run` | ✅ Implemented |
| `cff-sq28` | **Functional `mu3` Checkpoint Diagnostics** | Persists and validates optional `FailureDiagnostic` across `RollingAgent` functional-`mu3` checkpoint restarts | ✅ Implemented |
| `cff-5xmr` | **Categorical Tail Ledger & AXIOM Coupling** | Removes literal `1e-12` categorical energy/entropy cutoff and verifies dual-dtype `1e-8` AXIOM spatial coupling | ✅ Implemented |
| `cff-va5z` | **In-Graph Dirichlet `equality` Tying (`D06a`)** | Compiles one `dirichlet` prior wired through `equality` trees across $N$ `MEAN_FIELD` likelihoods | ✅ Implemented |
| `cff-r864` | **`NORTH_STAR` Scope Firewall Extraction** | AXIOM and benchmarks in `tools/`, motifs and reference models in `tests/oracles/`, corridor simulator in `examples/` | ✅ Implemented |
| `cwp-f7sb` | **Dead `tools/` Pruning & Hygiene** | Removes 112 unreferenced files (24,461 lines) and checks the [tools index](architecture/tooling-and-studio.md#active-tools) | ✅ Implemented |
| `cwp-wath` | **Package layers and modeler facade** | Enforces the [import hierarchy](architecture/README.md#architecture-map), exposes 18 everyday names and supports edge-name goal bindings | ✅ Implemented |
| `cff-31nw` | **Dirac Delta `δ` Bead Glyph** | Uses `δ` (`U+03B4`) for point-mass beads and DATA terminals in `cffg.viz`, Studio and the canonical SVGs | ✅ Implemented |
| `cff-2eif` | **GFE Doc Accuracy (`P_SUBSTITUTION` & `A`-Novelty)** | Clarifies expectation-only `P_SUBSTITUTION` (`CAPABILITIES.md`, Guide 01) and closed-form `A`-novelty vs. `mu3(A)` tilt (Guide 02) | ✅ Implemented |

## Wave 1.5 — Time, evidence and connected decisions

Use the [time glossary](architecture/time.md) to say what a step advances.
Hold a destination for 24 ticks. A reading on tick eight changes the next
motor command. After an interrupt, recover what ran and which credit is pending.

Give many independent components disjoint roles, then connect them under
the same data, clock and budget. A neutral link must preserve the answer.
An informative link must explain a change in a distant decision.

| Start in parallel | Next proof | What must be observable |
|---|---|---|
| ✅ `cap-toqt` defines a logical tick | ✅ `cap-ttwq` schedules components, then `cap-t93p` holds commands | Capture and delivery, applied input, ownership, phase, retry and expiry |
| Shared cursor `cap-toqt` | ✅ `cwp-723z` [rolling recovery](architecture/runtime-and-agents.md#receding-horizon-rollingagent-cffgagentsagent) | `RollingAgent` dispatches on bundle specs, cancels unexecuted proposals and resumes locked feedback. `cwp-e76h` keeps `Hierarchy` as the frozen D16 reference |
| ✅ `cwp-184a` [independence and coupling](../notes/benchmarks/schedules-and-colony.md#4-composed-binary-sensors) | ✅ `cwp-ploz` [held decision comparison](../notes/benchmarks/schedules-and-colony.md#5-held-decisions-across-components) | Evidence, failure scope, delay, cost and restart in both topologies |
| ✅ `cwp-sn63` [delayed credit](derivations/D16-two-timescale-filtering.md#4-bounded-conditional-statistics) | ✅ `cap-fffn` freezes period kernels and commits earned statistics | A forecast alone cannot train the next regime. Check the joint after evidence. |
| ✅ `cwp-tw3w` solves live categorical preferences | ✅ `cff-03s5` [conditional planning](derivations/D16-two-timescale-filtering.md#7-one-step-conditional-planning) uses the realized joint | Reveal a cue, reverse a choice, verify every term against unrolling |
| ✅ `cap-hn8q` publishes [exact history fixtures and a prototype](derivations/D23-mode-banks.md) outside the wheel | `cap-wy3h` reviews separate FGBench `FGB-r3ai` evidence | Replicated benefit at matched cost, with tail and memory bounds |

**Exit.** ✅ `cff-7i74` combines learning and holds for [observed endings](derivations/D26-action-intervals.md#observed-checks).
✅ `cap-d9ci` [replays the shared clock](../notes/benchmarks/schedules-and-colony.md#6-shared-time-exit) with coupled planning, both topologies and `cwp-723z`.
After `cap-d9ci`, `cwp-4tox` prompts Cooper to convene a working group to
rescope Wave 2–4 (including `cwp-wgcm`/`cwp-xbdp`/`cwp-1kt5`/`cwp-la1v`)
against real Wave 1.5 APIs and the 100k–120k core LOC soft ceiling.

Noumenal `5c381da3` reduced mean miss by 12.1 cm in 2,000 trials but the
95% interval for capture gain crossed zero. Reassess on four-tool evidence
and a separate history ablation. Only a favorable review unlocks opt-in
carry (`cap-zgem`) and planning and learning (`cap-a5vd`). Require both.

## Wave 2 — Build, diagnose and revise a model

`cwp-8nyk` lets a modeler find a failed prediction, inspect inference,
edit the neighborhood and replay the decision in a clean CFFG process.
Studio uses the same public data.

| Work | Start or dependency | Proof |
|---|---|---|
| Explain `cap-sflr` (P1) then measure reuse `cap-uqt0` | Start with current models | Change a mask or learner, explain eligibility, compare with a cold rebuild |
| Diagnose `cwp-a33l` | Ready on exact trees and forests | Distinguish one impossible observation from two incompatible readings and trace the implicated ports |
| Address and size `cwp-zxso` then Studio `cff-1710` | Host work ready | Nested names, reserve costs, CLI and browser agree on policy status |
| Edit `cff-m3xj` and predict `cwp-wdcz` | Independent roots | Preserve learned statistics, compare normalized predictions before updates, reject a bad edit atomically |
| Switched control `cff-831g` (P1) and conditioning `cwp-b6s3` (P1) → `cwp-rvqi` | Independent roots (`cwp-b6s3` absorbs `cwp-029k` probe) | Change control authority by regime; preserve a shared discrete cause across continuous steps and separate ordinary evidence from planning |
| Hybrid control loop `cwp-vsda` | `cap-d9ci`, `cwp-4tox`, `cff-831g`, `cwp-h6o0`, `cwp-rvqi`, `cwp-f4cu` | Revise a fast command during a slow commitment and restore learned statistics |
| Hybrid sensing `cwp-h6o0`, transition learning `cwp-f4cu`, thresholds `cwp-0t4k` | Explanation, credit and existing interval rules respectively | Carry a probe into a rolling window, learn a switching law, qualify a discrete box event |
| Preferences `cff-toie`, `cwp-rvqi`, `cwp-dd3u` | Facing pair before generalization. Learned sensors can start now. | One context drives continuous dynamics and preferences. Sensor and preference updates have distinct owners. |
| Multi-parent effects `cpi-l6nv` then `cff-dft8` | General interior rule also needed for GFE | Explaining away, epistemic choices and bounded memory |
| Time `cwp-9w2u`, `cwp-7sud`, `cap-a2pw` | Learning for bounded replay, observed stops for latent endings and wider clocks | Late packet, unobserved survival, three coprime periods |
| Segmentation `cwp-wgcm` | After `cwp-7sud` | Infer overlapping starts, ends and returns within supplied processes. Later evidence revises a boundary while past actions stand. |
| Contextual scheduling `cwp-xbdp` | `cwp-ploz` + `cff-7i74` | Change future sensing, inference, renewal and learning independently with every region in memory. |
| `cff-6hy0` | Ready | Rank missing observations on a linear-Gaussian tree by conditional information |

## Wave 3 — Choose an experiment and infer another agent’s beliefs

`cff-wgf9` tests an observer who must decide before a private cue arrives.
The observer can revise its next choice after seeing an action. Compare the
result to a belief tree with the same information and to a deliberately
clairvoyant control.

| Track | Work | Qualification |
|---|---|---|
| Scale | `cff-6lri` and `cff-mmgo` can start independently | Vectorize current exact, mixed, adaptive and stochastic paths. Verify particle predictions before testing bounded rejuvenation (`cwp-8ax0`). |
| Plan | `cpi-wew1` + `cff-6lri` → `cwp-jms4` | One action per observable history. Preserve unreachable and unexpanded branch distinctions. |
| Infer | `cwp-tw3w` + `cff-6lri` → `cwp-cplw` | Update odds using normalized action predictions. Hide the other agent's private cue. |
| Compare | `cwp-wdcz` + `cff-6lri` → `cff-y8xx` | Fork predictive branches without mutation and compare calibrated hypotheses (`cwp-cqpw` parked) |
| Accelerate | `cff-ozgl` stays P3 | Cold starts must work. Check hints against cold replay before reuse. |

## Mathematical Derivation Track (`cdr-*`)

Targeted capability and certificate extensions grounded in the December 2026 mathematical derivation survey:

| Ticket | Derivation & Surface | Practical Decision / Modeling Unlock | Status |
|---|---|---|---|
| `cdr-d5zu` | **11-Term Gaussian-Softplus Hybrid GFE (`D05`/`D03`)** | Encloses two-regime shared-covariance mixture MI (`arXiv:2611.32270v3`) and local selector solves so costly probes aren't chosen on collapsed-Gaussian optimism | 🚧 Ready |
| `cdr-9z9j` | **Two-Slope Destination-Softmax VMP (`D18`)** | Eliminates $>200\times$ strong-drive regime erasure across $K$-label, two-slope switching models with nonlinear Price-precision Gaussian updates | 🚧 Blocked on `cdr-d5zu` |
| `cdr-x1ei` | **Exact Narrow-Frontier `alldifferent` DP** | Exact $O(n K 2^w)$ cofactor-minor DP (including zero-incoming cavities) and Hopcroft–Karp support checks for $24\times 24+$ gated track assignments | 🚧 Ready |

## Scope Firewall: CFFG, Aelfrice & FGBench

Three repositories keep math, relaxed agent exploration, and neutral refereeing
apart. Hold CFFG to a standalone test: a modeler can reconstruct any `.cffgz`
model and explain a decision without Aelfrice or FGBench.

| CFFG owns (strict math) | Aelfrice owns (relaxed symbiont) | FGBench owns (neutral referee) |
|---|---|---|
| Factor-graph IR, sparse/hybrid rules, `cffg.goals`, generic structural edits & conjugate BMR | Optional horizontal affordances, discovered patterns, symbolic DSLs (`aw-il1i`), non-FE evaluators (`aw-78wq`, `aw-ne2m`) | Environments, challenges, literal per-environment adapters, diagnostic `probes/`, immutable run records (`FGB-3xsp`) |
| Compiled execution, batching, invalidation, logical clocks, checkpoints & single-rule math tests | FSL/RGM proposers & LLM `.cffgz` edit-repair loops (`aw-1vj9`), delayed advice (`ael-wn37`), open-ended discovery (`aw-c8fw`) | Four-tool + `BOZO` comparisons (`FGB-o78m`), Rover → `CausalLatch-SL` → NetHack → Transfer milestones, `comparison-hold` |

Literal adapters in FGBench bind observations, route declared outputs, apply
commands, and record results—never fusing beliefs, ranking actions, updating
learners, or repairing failed solves. Consolidate duplicate eligibility checks
before adding facades. Use a pinned external replay before retiring any path
in `cff-r864`; keep engine regressions local and cite external runs by ID only.

### Experiment comparisons

Every scored FGBench experiment compares `cffg-raw` (and optional packaged
`cffg-aelfrice`) against PPO, hybrid-aif, and RxInfer under FGBench's
`docs/COMPARISONS.md` (`FGB-o78m`). On pilots and synthetic ablations, a
pre-registered `BOZO` rationale may skip an obviously uninformative rival
unilaterally; milestone and transfer skips require Cooper sign-off. A miss,
invalid or uncertain result pauses `CFFG` and `FGBench` under `comparison-hold`
until Cooper gives direction (unscored horizontal prototyping in relaxed
`Aelfrice` stays unblocked). After bootstrap and before work, stages or landing
check the coordinator's `D=$HOME/.local/state/cffg-comparisons` (`cffg` and
`fgbench` queues per `AGENTS.md`). Check fixed math references locally; task
scores require the full comparison.

## Wave 4 — Model proofs for long-running tasks

**First target after the rover.** In `cff-4ya5`, retain an uncertain assignment
through ten changes over 30,000 world transitions. Reveal a clue on return.
Check forced waits, costs, calibration, regret and recovery on both topologies.
FGBench tests NetHack survival (`fgb-ip9y`, `fgb-siyn`) separately.

| Ready work | Next step | Evidence needed by `cff-4ya5` |
|---|---|---|
| Sparse transitions `cff-16sy` | `cwp-t43s` with `cff-7i74` and `cff-03s5` | Controlled fast steps and slow credit with no dense transition table |
| Scoped plates `cwp-zxso` | Active slots `cwp-amj9` | Hide, remove and reuse an entity without stale evidence |
| Matching `cdr-x1ei` and preferences `cwp-tw3w` | Wide matching `cff-cupz` + preferences → `cwp-rvvz` | Choose a costly measurement under a joint identity belief |
| Diagnostics `cff-sq28`, `cpr-k1ou` and time `cap-toqt` | `cap-ttwq` + diagnostics → `cff-464o` | Interrupt without losing evidence or consuming it twice |
| Edits `cff-m3xj` and `cwp-zxso` | Add `cff-464o` → `cwp-mm2t` | Replace a local graph while retaining global correlations |

Measure local reuse (`cwp-c3cs`) on both topologies after `cap-uqt0` and `cwp-ploz`.
After `cwp-184a`, add a distinct communicating arm that passes only new
evidence across declared ports (`cwp-d5o8`).

### Parallel Wave 4 paths

| Motivation | CFFG demonstration | What earns the claim |
|---|---|---|
| Dynamic residency | [Region accounting](derivations/D25-region-accounting.md) `cwp-v9kp` + `cwp-mm2t` + `cap-uqt0` → `cwp-1kt5` | At fixed rates, change a reload decision by a distant cue or cost. Preserve joint beliefs and surprise. |
| Both controls | `cwp-xbdp` + `cwp-1kt5` + replay `cwp-9w2u` → `cwp-la1v` | Cross fixed and contextual schedules with full and bounded memory on a small revisit. This and `cff-4ya5` are independent proofs. |
| ARC-AGI-3 | `cff-gftu` joins entity slots `cwp-amj9`, stencils `cff-vwy9`, selection `cwp-pw1u`, birth `cff-qmx7`, and probes `cff-ur3s` → `cwp-wuza` | Identify observable rules, preserve ties on hidden goals and transfer to a new layout (empowerment `aw-ne2m` & symbolic DSL `aw-il1i` live in Aelfrice) |
| YOMI Hustle | `cff-ons0` combines switched control, stops, forks, masked outcomes `cff-uerz`, thresholds `cwp-0t4k`, and opponent inference `cwp-cplw` | Calibrated simultaneous-control beliefs & opponent adaptation under lockouts (minimax/security evaluators `aw-78wq` live in Aelfrice) |
| Poker | `cwp-cplw` → `cwp-0gu0` + contingent play `cwp-jms4` → `cwp-ysay` | Preserve information sets and contingent beliefs through hidden deals, folds and reveals (sequence-form exploitability `aw-78wq` lives in Aelfrice) |
| Personal tutor | `cwp-huea` joins multi-parent effects, contingent choice, credit, prediction and static gap/reset recipe | Diagnose two causes, reset a transient variable and verify a delayed outcome (`cwp-7fyc` parked). |

These proofs check declared models without a game or human. Run every
performance experiment under the four-tool rule, including synthetic tasks.

## Release, Studio, Performance & Research Backlog

| Ticket | Scope | Status |
|---|---|---|
| `cff-1xig` | Pin immutable `.cffgz` golden compatibility fixtures at the 1.0 release cut | 🚧 After `cwp-8nyk` and `cff-831g` |
| `cwp-e76h` | Freeze `Hierarchy` as compact D16 oracle and retire duplicated two-rate agent plumbing | ✅ Scheduled replay, one episode owner and shared checkpoint validation |
| `cmw34-mxyy` | Studio support for exact interval observations (`interval_*`) and resource profiling views | 🚧 Ready |
| `cff-26gs` | Bring cold-cache first-run `tools/dashboard.py --run-suite` wall time under 600 seconds | 🚧 Ready |
| `chgr-jy7r`, `chgr-vm5m` | Research: long-horizon planning with action-dependent learned dynamics (`chgr-jy7r`) and cavity-tilted distinct-subspace mixtures (`chgr-vm5m`) | 🚧 Ready |
| `cff-2hf1` | Consolidated P3 doc & gate hygiene sweep (`DELETED_DOC_RE` sweep, Guide 04 receivers, `studio`/`dev` extras & Part II Figs. 8–9, `D05` Prop. 6 scope label, `engine-refinements.md` & `Ticket: none` closure) | 🚧 Ready (`P3`) |

## Cross-Wave Architectural Invariants

| Joint | Design Rule |
|---|---|
| **Undamped Residual First** | `Engine.run` and `Colony.run` verify the normalized undamped map and exact support on returned candidates. |
| **One `FactorAxisMap`** | Studio parent permutation and structure-learning state edits share one port-to-axis registry in `cffg.core`. |
| **Port-Conditioned Controls** | Applied actions enter `gaussian_affine` as port `DATA`, never by mutating `b <- b + B @ u` over `Learnables`. |
| **Logical `ScopedAddress`** | `Learnables` keys by `(plate_path, factor_template, role)`, eliminating $O(N)$ tied-plate JSON bloat and surviving resizes. |
| **Zero New Goal Types** | Distal, hierarchical, and Theory-of-Mind goals are ordinary variables wired through existing factors with interior `P_SUBSTITUTION`. |
| **`vmap`-Clean State Shapes** | Persistent clamps and per-member `Learnables` use fixed-shape JAX arrays on `State` (never Python dicts keyed by active edges). |
| **Honest Predictive Currency** | Collapsed mixture BFE (`gaussian_mixture*`) is an unbounded surrogate (`approximate=True`, `evidence_bound=None`); cross-model comparison uses strictly proper one-step predictive log-likelihoods (`cwp-wdcz`), and `Engine.plan` keeps certified `plan_hybrid` bounds distinct from `Engine.run`. |

## Deferred Cordon & Parked Threads

| Item | Reason Deferred / Condition to Reopen |
|---|---|
| **Overlapping discrete boundary cliques** | Explicit `JOINT` vs. `MEAN_FIELD` guard ships in Wave 1; revisit junction-tree boundary carry when flat joint size blocks a real task. |
| **Cross-window ambiguous deadline carry** | Keep named refusal and recovery guide; revisit when an agent must act across window boundaries under ambiguous count progress. |
| **Live interactive Studio episode stepping** | Keep safe structural edits, resource sizing, and one-shot planners; revisit if checkpoint diagnosis needs interactive tick stepping. |
| **Unrestricted asynchronous callbacks** | Aelfrice may coordinate external workers. CFFG qualifies logical time and deterministic replay through `cap-d9ci` and `cap-a2pw`. |
| **Automatic structure proposal invention (`0.5`)** | Pure conjugate BMR scoring (`0.3`) is folded into `cff-m3xj` alongside `cwp-wdcz` prequential scoring; FSL/RGM/LLM proposal loops and open-ended discovery live downstream in relaxed Aelfrice (`aw-1vj9`, `aw-c8fw`). |
| **Subexponential signed `#SAT` / weighted 3-CNF** | Impractical constants and exact-arithmetic signed cancellation requirements (`arXiv:2611.00517`); use small-separator elimination for discrete boundary checks. |
| **Speculative zero-dependent leaves (`cdr-filg`, `cdr-or4y`, `cdr-091t`, `cdr-k4ny`, `cwp-uv2x`, `cwp-7fyc`, `cwp-cqpw`)** | Parked (`P3`) with explicit reopening criteria in each ticket until a real model hits a witness or Wave 2 rescoping (`cwp-4tox`) reopens them. |
| **Simglucose continual controller (`cff-21ta`, `cff-cr8s`, `cff-t2g3`)** | Parked pending Cooper (`docs/todo-notes/glucose-cffg-agent.md`). Apply the four-tool rule if reopened. |
