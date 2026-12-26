# CFFG Roadmap

Active execution plan aligned to [NORTH_STAR.md](NORTH_STAR.md). Individual ticket acceptance gates and dependencies live in `.tickets/` (`tk ready`, `tk blocked`, `tk dep tree --full`).

## How to use the waves

Waves order demonstrations. [Comparison holds](#experiment-comparisons)
override `tk ready`. Start with `cap-toqt`, `cwp-184a` or `cff-16sy` for time,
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
| `cwp-ga0j` | **Padded solver parity** | Compare active and reserved dimensions in trust-region stopping and host handoff | Ready to probe |
| `cpr-k1ou` | **VMP Support vs. Infeasibility** | Separates variational `MEAN_FIELD` log-zero trajectory collapse from proven impossible evidence in `Engine.run` | 🚧 Ready |
| `cff-sq28` | **Functional `mu3` Checkpoint Diagnostics** | Persists and validates optional `FailureDiagnostic` across `RollingAgent` functional-`mu3` checkpoint restarts | 🚧 Ready |
| `cff-5xmr` | **Categorical Tail Ledger & AXIOM Coupling** | Removes literal `1e-12` categorical energy/entropy cutoff and verifies dual-dtype `1e-8` AXIOM spatial coupling | 🚧 Ready |
| `cff-va5z` | **In-Graph Dirichlet `equality` Tying (`D06a`)** | Compiles one `dirichlet` prior wired through `equality` trees across $N$ `MEAN_FIELD` likelihoods | 🚧 Blocked on `cff-5xmr` |
| `cff-r864` | **`NORTH_STAR` Scope Firewall Extraction** | Relocates AXIOM RGB tracking, `structure_fragments` motifs, `benchmarks/`, and `CorridorEnv` out of `src/cffg/` | 🚧 Blocked on `cff-5xmr` |
| `cff-31nw` | **Dirac Delta `δ` Bead Glyph** | Replaces partial-derivative `∂` (`U+2202`) with `δ` (`U+03B4`) in `cffg.viz`, canonical SVGs, and docs | 🚧 Ready |
| `cff-2eif` | **`P_SUBSTITUTION` Expectation Semantics** | Clarifies expectation-only $p(x \mid \text{rest})$ substitution (retaining $\log q(x)$ in numerator) in `CAPABILITIES.md` & Guide 01 | 🚧 Ready |
| `cff-p233` | **Closed-Form `A`-Novelty vs. `mu3(A)` Tilt** | Clarifies closed-form `A`-novelty (`mu3=False`) vs. multi-slice functional `mu3(A)` IS tilt (`mu3=True`) in Guide 02 | 🚧 Ready |

## Wave 1.5 — Time, evidence and connected decisions

Use the [time glossary](architecture/time.md) to say what a step advances.
Hold a destination for 24 ticks. A reading on tick eight changes the next
motor command. After an interrupt, recover what ran and which credit is pending.

Give many independent components disjoint roles, then connect them under
the same data, clock and budget. A neutral link must preserve the answer.
An informative link must explain a change in a distant decision.

| Start in parallel | Next proof | What must be observable |
|---|---|---|
| `cap-toqt` defines a logical tick | `cap-ttwq` schedules components, then `cap-t93p` holds commands | Capture and delivery, applied input, ownership, phase, retry and expiry |
| Shared cursor `cap-toqt` | `cwp-723z` unifies recovery | Cancel an unexecuted proposal and recover the last valid checkpoint after an interrupted write |
| `cwp-184a` checks independence and coupling | `cwp-ploz` joins the scheduler | Evidence, failure scope, delay, cost and restart in both topologies |
| `cwp-sn63` checks delayed credit | `cap-fffn` adds learning to the tick | A forecast alone cannot train the next regime. Check the joint after evidence. |
| `cwp-tw3w` derives live categorical preferences | `cff-03s5` couples them to the learner | Reveal a cue, reverse a choice, verify every term against unrolling |
| `cap-hn8q` publishes exact history fixtures and a prototype | `cap-wy3h` reviews separate Aelfrice `aw-vs7q` evidence | Replicated benefit at matched cost, with tail and memory bounds |

**Exit.** `cff-7i74` combines learning and holds for observed endings.
`cap-d9ci` joins it with coupled planning, both topologies and `cwp-723z`.
Check the one-rate default, an override, a lost reading and a mid-option
restart. A fixed-duration option, an observed stop and an inferred end
have different learning consequences.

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
| Switched control `cff-831g` and `cwp-029k` (P1) | Independent roots | Change control authority by regime. Measure error under a shared cause. |
| `cwp-029k` → public conditioning `cwp-b6s3` → `cwp-rvqi` | Compare conditional Gaussian trees with projection | Preserve the common cause across steps and separate ordinary evidence from planning |
| Hybrid control loop `cwp-vsda` | `cap-d9ci`, `cff-831g`, `cwp-h6o0`, `cwp-rvqi`, `cwp-f4cu` | Revise a fast command during a slow commitment and restore learned statistics |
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
| Compare | `cwp-wdcz` + `cff-6lri` → `cff-y8xx` → `cwp-cqpw` | Fork without mutation. Distinguish conditioning from intervention and same-unit counterfactuals. |
| Accelerate | `cff-ozgl` stays P3 | Cold starts must work. Check hints against cold replay before reuse. |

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

## Scope Firewall and the downstream Aelfrice program

Aelfrice tests a specialized rover, then reuse by other agents. Its research
phases and CFFG engineering waves have independent evidence requirements.

| CFFG owns | Aelfrice owns |
|---|---|
| Sparse transitions, generic structural edits and belief semantics | Place discovery, maps, localization strategies and option policies |
| Compiled execution, batching, invalidation and model rebuilds | Resource budgets and choice of experiments |
| Readable declarative models, validation and explainable inference selection | Pattern assembly, convenient vocabulary and sensor adapters |
| Clock rules, evidence and parameter ownership, causal interfaces and checkpoints | Environments, agent identities, message meaning, actual rates and interrupt thresholds |

The adapter can bind observations, route declared outputs, apply commands
and record results. It cannot fuse beliefs, rank actions, update statistics
or repair a failed solve. Record a gap if a public operation is missing.

Hold CFFG to a standalone test. A modeler with the declared inputs and
implementations can reconstruct a model and explain a decision without
Aelfrice. Consolidate duplicate eligibility checks before adding another
facade. A downstream pattern earns upstream consideration with a failing
general model, a reference result, measurements and a clear owner for the fix.

Use a pinned external replay before retiring any path in `cff-r864`. Keep
engine regressions local. Cite external runs by ID without cross-repo edges.

### Experiment comparisons

Every experiment, including synthetic studies, pilots, ablations and repeats,
requires CFFG, PPO, hybrid-aif and RxInfer built by four distinct coding agents.
A separate evaluator applies Aelfrice's `docs/COMPARISONS.md` (`aw-j2ct`) outside
the wheel. Freeze the primary CFFG arm and fair budgets. Require parity or
better against each rival and any declared wins. A miss, invalid or uncertain
result stops both projects under `comparison-hold` until Cooper gives direction.
After bootstrap and before work, stages or landing check the coordinator's `D=$HOME/.local/state/cffg-comparisons`.
Only confirmed absence before first setup allows non-experiment work without stores. Access denial or uncertainty blocks work.
Once `D` exists or setup has begun, use `TICKETS_DIR` for both live stores per AGENTS. Branch files cannot grant clearance.
The coordinator runs Aelfrice's `tk query` check for each worker. Require fresh clearance and matching active `comparison-run` tickets for every builder, pilot or study.
Any `open` or `in_progress` hold, missing, unreadable or inconsistent state blocks both projects.
Check fixed reference values, replay and resource invariants locally. Every task score needs all four.

## Wave 4 — Model proofs for long-running tasks

**First target after the rover.** In `cff-4ya5`, retain an uncertain assignment
through ten changes over 30,000 world transitions. Reveal a clue on return.
Check forced waits, costs, calibration, regret and recovery on both topologies.
Aelfrice tests NetHack survival separately.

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
| ARC-AGI-3 | `cff-gftu` joins rules `cff-wu6k`, entity slots `cwp-amj9`, stencils `cff-vwy9`, selection `cwp-pw1u`, birth `cff-qmx7`, capacity `cff-yzap` and fixed then adaptive probes `cff-ur3s` → `cwp-wuza` | Identify observable rules, preserve ties on hidden goals and transfer to a new layout |
| YOMI Hustle | `cff-ons0` combines switched control, stops, forks, masked outcomes `cff-uerz` and minimax `cff-3fjn` with response `cwp-xhnu` | Bound security loss and measure exploitation separately, including lockouts |
| Poker | `cwp-cplw` → `cwp-0gu0` plus contingent play → `cwp-ysay` | Preserve information sets through hidden deals, folds and public reveals. Check against a full strategy oracle. |
| Personal tutor | `cwp-huea` joins multi-parent effects, contingent choice, credit, prediction and unequal gaps `cwp-657c` | Diagnose two causes, reset a transient variable and verify a delayed outcome. `cwp-7fyc` probes coefficient learning separately. |

Modular constraints (`cwp-uv2x`) can proceed independently of spatial indexing.
These proofs check declared models without a game or human. Run every
performance experiment under the four-tool rule, including synthetic tasks.

## Release, Studio, Performance & Research Backlog

| Ticket | Scope | Status |
|---|---|---|
| `cff-1xig` | Pin immutable `.cffgz` golden compatibility fixtures at the 1.0 release cut | 🚧 After `cff-r864`, `cap-d9ci`, `cwp-8nyk`, `cff-831g` and `cff-sq28` |
| `cmw34-mxyy` | Studio support for exact interval observations (`interval_*`) and resource profiling views | 🚧 Ready |
| `cff-26gs` | Bring cold-cache first-run `tools/dashboard.py --run-suite` wall time under 600 seconds | 🚧 Ready |
| `chgr-jy7r`, `chgr-vm5m` | Research: long-horizon planning with action-dependent learned dynamics (`chgr-jy7r`) and cavity-tilted distinct-subspace mixtures (`chgr-vm5m`) | 🚧 Ready |
| `cff-ycpt`, `cff-ljbz`, `cff-o3uo` | Facade & entry-point hygiene: qualified `README.md` symbols (`cff-ycpt`), `cffg.goals` inventory + `cffg.viz` lazy subpackage (`cff-ljbz`), `ir-and-compiler.md` facade sync (`cff-o3uo`) | 🚧 Ready (`P3`) |
| `cff-bq1r`, `cff-13a3`, `cff-4n9s`, `cff-wnp0`, `cff-2hf1` | Doc & gate hygiene: `DELETED_DOC_RE` repo sweep (`cff-bq1r`), Guide 04 `MeanTrainer.step_online` carry (`cff-13a3`), `studio` extra & Part II Figs. 8–9 citations (`cff-4n9s`), `D05` Prop. 6 scope label (`cff-wnp0`), `engine-refinements.md` ticketing & `Ticket: none` gate closure (`cff-2hf1`) | 🚧 Ready (`P3`) |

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
| **Analytic BMR pre-screen & auto-proposals** | Un-shortcut incident-star structure operators and causal prequential scoring (`cff-m3xj`, `cwp-wdcz`) before measuring rescoring bottlenecks. |
| **Subexponential signed `#SAT` / weighted 3-CNF** | Impractical constants and exact-arithmetic signed cancellation requirements (`arXiv:2611.00517`); use small-separator elimination for discrete boundary checks. |
| **Simglucose continual controller (`cff-21ta`, `cff-cr8s`, `cff-t2g3`)** | Parked pending Cooper (`docs/todo-notes/glucose-cffg-agent.md`). Apply the four-tool rule if reopened. |
