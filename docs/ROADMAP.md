# CFFG Roadmap

Active execution plan aligned to [NORTH_STAR.md](NORTH_STAR.md). Individual ticket acceptance gates and dependencies live in `.tickets/` (`tk ready`, `tk blocked`, `tk dep tree --full`).

## Wave Architecture

```mermaid
flowchart LR
    W0["Wave 0 · Foundation Repairs<br/>Tree MAP · Tier-1 Parity<br/>1D Gaussian Interval EP<br/>Hybrid Partial-Goal Chains"]
    W1["Wave 1 · Core Honesty &<br/>'Adaptive Robot' Milestone<br/>Undamped Residuals · Mask Honesty<br/>Hidden-Regime/Nonlinear Rolling<br/>Port Affine Motor Learning<br/>Portable Scoped Learnables"]
    W2["Wave 2 · Compositional Depth<br/>Interior P-Substitution (0 New Goal Types)<br/>Multi-Parent Discrete GFE<br/>Two-Clock Hierarchy Learning<br/>Incident-Star Structure Operators<br/>ScopedAddress Studio & Contingent UI"]
    W3["Wave 3 · Cognitive Substrate<br/>Vectorized vmap Colony<br/>Belief-Aware SMC Particles<br/>Context Warm-Start Amortization<br/>Sophisticated AIF & Theory of Mind"]

    W0 --> W1 --> W2 --> W3
```

---

## Wave 0 — In-Flight Foundation Tracks

| Track | Scope | Open Tickets (`tk`) | Status |
|---|---|---|---|
| **Tier-1 Contract & Studio Parity** | `DELTA` hardening parity, Studio wire rename & partial-resize learner safety, planning option admission | `ct1r-renn`, `ct1r-42zq`, `ct1r-ksai`, `ct1r-ul0i` | 🚧 Ready |
| **Certified Tree MAP** | Exact log-zero assignment scoring, constrained-tree Viterbi traceback, solver-independent optimality check | `ctmr-yxun`, `ctmr-rrvx`, `ctmr-wqr8` | 🚧 Ready |
| **In-Graph Gaussian Interval EP** | Serializable scalar interval factor, damping-safe EP moments, nonlinear/hybrid/Colony composition, rolling & Studio support | `cgir-a7rb` | 🚧 Rolling and Studio supported, epic qualification pending |
| **Hybrid Partial-Goal Planning** | Rank-loss diagnostics, shared-subspace backward Gaussian mixtures, mixture ledger contract & batch-BFE guard, unified automatic planning dispatch, rolling learned-dynamics planning, Studio objective view | `cff-mlah`, `cff-nnzx`, `chgr-2y37`, `chgr-tnds` | 🚧 Learned rolling plans implemented; ledger guard, auto-dispatch & Studio pending |

---

## Wave 1 — Core Honesty & "Adaptive Robot" Milestone

Wave 1 unifies solver truthfulness, online dynamics adaptation, and learner portability under one closed-loop 2D `[pos, vel]` robot gate (`cff-ic9i`).

| Ticket | Cohesive Track | Unlocks | Status |
|---|---|---|---|
| `cff-czln` | **Fast-Track Contract Repairs** | Explicit `JOINT` vs. `MEAN_FIELD` rolling boundary guard, schema-driven goal rollover lookup, $O(1)$ `move_steps=0` particle checkpoints, stabilized $4,096+$ tick `Hierarchy` recurrence, lossless `FactorAxisMap.permute` | ✅ Implemented |
| `cff-94mg` | **Solver Residuals, Clamps & Masks** | Pre-damping fixed-point residual gate (`0 <= damp < 1`), persistent fixed-shape `EngineState` decimation clamps (`INFEASIBLE_PROVEN` vs. `SEARCH_FAILED`), mask-honest `rslds_fit`, direct `DATA` on `gaussian_mixture*` | ✅ Implemented |
| `cff-0a1g` | **Hidden-Regime & Nonlinear Rolling** | Hidden-regime IMM mixture and explicit mean-field carry, nonlinear and neural transitions with bundle restore | ✅ Implemented |
| `cff-tn98` | **Port Motor Learning & Online Adam** | Input-port `DATA` conditioning + MNIW `[A, B, b, Q]` ownership on `gaussian_affine`, `Gamma`/`Beta`/precision `Learnables` adapters, streaming `MeanTrainer.step_online()` | ✅ Implemented |
| `cff-zndo` | **Portable Plate-Scoped `Learnables`** | Automatic `Bundle.learnables` ingestion in `RollingAgent` & `Colony`, `ScopedAddress` $O(1)$ tied plate manifests, explicit `old_to_new` private sensor resize maps | ✅ Implemented |
| `cff-ic9i` | **End-to-End "Adaptive Robot" Gate** | Coupled hidden regime + online `gaussian_affine` motor learning + EP actuator bounds + partial goals + intermittent sensor dropouts + checkpoint intervention replay | ✅ [Robot example](../examples/adaptive_robot.py) |

---

## Wave 2 — Compositional Depth (Hierarchy, Bidirectional Goals, Structure, Studio)

| Ticket | Cohesive Track | Unlocks | Status |
|---|---|---|---|
| `cff-toie` | **Interior-Edge GFE & Learned-Sensor Goals** | Pure `jax.vmap`-clean interior-edge `P_SUBSTITUTION` on `matrix_cat` and `gaussian_mixture*` (**zero new goal types**), joint filter-`A` + episode-`C` goal lowering | 🚧 Wave 2 |
| `cff-dft8` | **Compact Multi-Parent Discrete GFE** | Factored multi-parent observation `P_SUBSTITUTION` on `noisy_max` and `additive_logit` (paired with `cpi-l6nv` parent coupling) without $\prod K_i$ table blowup | 🚧 Wave 2 |
| `cff-m3xj` | **Incident-Star Structure & Prequential Score** | Neighborhood-complete `SplitState`/`MergeStates`/`PruneGaussianInput` via `FactorAxisMap`, natural-coordinate `posterior - prior` count migration, strictly proper prequential $-\sum_t \log q_t(y_t \mid y_{<t})$ scoring (exact-tree fast path, mixture add/prune safe) | 🚧 Wave 2 |
| `cff-03s5` | **Two-Clock `Hierarchy` Learning & Planning** | Active `Learnables` commits at fast/slow rollover cadences and extrinsic-cavity parent-to-child planning proven against an explicitly unrolled two-rate CFFG | 🚧 Wave 2 |
| `cff-1710` | **`ScopedAddress` Studio, Sizing & Policy UI** | Lazy `ScopedAddress` host/Studio plate resolution, recursive nested-plate Studio import, `reserve` active/padding byte profiles, Studio `ContingentPlanner` branch-tree view | 🚧 Wave 2 |

---

## Wave 3 — Cognitive Substrate (Later-Horizon Tier)

| Ticket | Cohesive Track | Unlocks | Status |
|---|---|---|---|
| `cff-6lri` | **Vectorized `Colony` Execution** | Batched `jax.vmap` execution across exact trees, mixed-GFE trust phases, adaptive Gaussian charts, and member-keyed `mu3` | 🚧 Wave 3 |
| `cff-mmgo` | **Marginal-Likelihood SMC Particles** | Belief-aware predictive weighting and bounded fixed-lag `move_steps > 0` rejuvenation | 🚧 Wave 3 |
| `cff-ozgl` | **Context-Conditioned Warm-Start Hints** | Observation- and prior-conditioned `GaussianAmortizer` proposals with cold-fallback certification | 🚧 Wave 3 |
| `cff-wgf9` | **Sophisticated AIF & Inverse Theory of Mind** | Recursive belief-tree rollouts and parallel latent-goal/mental-model hypothesis banks on vectorized `Colony` (with `cpi-wew1` factored contingent search) | 🚧 Wave 3 |

---

## Mathematical Derivation Track (`cdr-*`)

Targeted capability and certificate extensions grounded in the December 2026 mathematical derivation survey:

| Ticket | Derivation & Surface | Practical Decision / Modeling Unlock | Status |
|---|---|---|---|
| `cdr-d5zu` | **11-Term Gaussian-Softplus Hybrid GFE (`D05`/`D03`)** | Encloses two-regime shared-covariance mixture MI (`arXiv:2611.32270v3`) and local selector solves so costly probes aren't chosen on collapsed-Gaussian optimism | 🚧 Ready |
| `cdr-9z9j` | **Two-Slope Destination-Softmax VMP (`D18`)** | Eliminates $>200\times$ strong-drive regime erasure across $K$-label, two-slope switching models with nonlinear Price-precision Gaussian updates | 🚧 Blocked on `cdr-d5zu`, `cff-94mg` |
| `cdr-091t` | **Gaussian Propeller Multi-Slope Bound (`D18`)** | Linear-growth convex upper bound (`lean/docs/096.md`, `arXiv:2610.32158`) certifying $\ge 3$-slope switching source decisions where shifted Jensen stalls | 🚧 Ready |
| `cdr-k4ny` | **Cholesky + QMC Box Moments & Entropy (`D15`)** | Error-budgeted single-pass conditioned covariance & truncated entropy (`10.1007/s00180-026-01794-8`) qualified across 15-command CSTR reactor windows | 🚧 Ready |
| `cdr-filg` | **Loopy Pairwise-Exclusion Odds Bracket (`H1`/`S1f`)** | BP-free Lee–Seo independence-polynomial + clique-cover probability certificates (`arXiv:2602.02450v2`) for loopy binary conflict scheduling | 🚧 Ready |
| `cdr-or4y` | **Non-Bipartite Matching Entropy & Count (`H1`/`S1f`)** | Blossom feasibility check, Family 113 Bethe matching-entropy error bracket (`lean/docs/113.md`), and general-graph pairing count diagnostic | 🚧 Ready |
| `cdr-x1ei` | **Exact Narrow-Frontier `alldifferent` DP (`S1f`)** | Exact $O(n K 2^w)$ cofactor-minor DP (including zero-incoming cavities) and Hopcroft–Karp support checks for $24\times 24+$ gated track assignments | 🚧 Ready |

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
| **3+ clock / event-driven runtime** | Prove two-clock learning and extrinsic-cavity coupling in `cff-03s5` first. |
| **Analytic BMR pre-screen & auto-proposals** | Un-shortcut incident-star structure operators and causal prequential scoring (`cff-m3xj`) before measuring rescoring bottlenecks. |
| **Subexponential signed `#SAT` / weighted 3-CNF** | Impractical constants and exact-arithmetic signed cancellation requirements (`arXiv:2611.00517`); use small-separator elimination for discrete boundary checks. |
| **Simglucose continual controller (`cff-cr8s`, `cff-t2g3`)** | Parked application benchmark (`docs/todo-notes/glucose-cffg-agent.md`); start only when unparked by Cooper. |
