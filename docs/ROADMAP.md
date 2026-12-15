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
| **Tier-1 Contract & Studio Parity** | Changing-transition prior validation, heterogeneous `Colony` atomicity, `DELTA` hardening parity, Studio wire rename & partial-resize learner safety, planning option admission | `ct1r-2do2`, `ct1r-9qqy`, `ct1r-renn`, `ct1r-42zq`, `ct1r-ksai`, `ct1r-ul0i` | 🚧 Ready |
| **Certified Tree MAP** | Exact log-zero assignment scoring, constrained-tree Viterbi traceback, solver-independent optimality check | `ctmr-tlet`, `ctmr-yxun`, `ctmr-rrvx`, `ctmr-wqr8` | 🚧 Ready |
| **In-Graph Gaussian Interval EP** | Serializable scalar interval factor, damping-safe EP moments, nonlinear/hybrid/Colony composition, rolling & Studio support | `cgir-d7lm`, `cgir-zmb5`, `cgir-01n4`, `cgir-9sok`, `cgir-a7rb` | 🚧 Ready |
| **Hybrid Partial-Goal Planning** | Rank-loss diagnostics, shared-subspace backward Gaussian mixtures, rolling learned-dynamics planning, Studio objective view | `chgr-blty`, `chgr-m5hj`, `chgr-g6k8`, `chgr-6xdy`, `chgr-2y37`, `chgr-tnds` | 🚧 Ready |

---

## Wave 1 — Core Honesty & "Adaptive Robot" Milestone

Wave 1 unifies solver truthfulness, online dynamics adaptation, and learner portability under one closed-loop 2D `[pos, vel]` robot gate (`cff-ic9i`).

| Ticket | Cohesive Track | Unlocks | Status |
|---|---|---|---|
| `cff-czln` | **Fast-Track Contract Repairs** | Explicit `JOINT` vs. `MEAN_FIELD` rolling boundary guard, schema-driven goal rollover lookup, $O(1)$ `move_steps=0` particle checkpoints, stabilized $4,096+$ tick `Hierarchy` recurrence, lossless `FactorAxisMap.permute` | 🚧 Ready |
| `cff-94mg` | **Solver Residuals, Clamps & Masks** | Pre-damping fixed-point residual gate (`0 <= damp < 1`), persistent fixed-shape `EngineState` decimation clamps (`INFEASIBLE_PROVEN` vs. `SEARCH_FAILED`), mask-honest `rslds_fit`, direct `DATA` on `gaussian_mixture*` | 🚧 Blocked on `ctmr-tlet` |
| `cff-0a1g` | **Hidden-Regime & Nonlinear Rolling** | Inferred hidden-regime IMM Gaussian mixture carry in `HybridRollingAgent`, closed-loop nonlinear/neural rolling transitions & bundle restore | 🚧 Blocked on `cff-czln`, `cff-94mg` |
| `cff-tn98` | **Port Motor Learning & Online Adam** | Input-port `DATA` conditioning + MNIW `[A, B, b, Q]` ownership on `gaussian_affine`, `Gamma`/`Beta`/precision `Learnables` adapters, streaming `MeanTrainer.step_online()` | 🚧 Ready |
| `cff-zndo` | **Portable Plate-Scoped `Learnables`** | Automatic `Bundle.learnables` ingestion in `RollingAgent` & `Colony`, `ScopedAddress` $O(1)$ tied plate manifests, explicit `old_to_new` private sensor resize maps | 🚧 Blocked on `ct1r-2do2`, `ct1r-9qqy` |
| `cff-ic9i` | **End-to-End "Adaptive Robot" Gate** | Coupled hidden regime + online `gaussian_affine` motor learning + EP actuator bounds + partial goals + intermittent sensor dropouts + checkpoint intervention replay | 🚧 Milestone Gate |

---

## Wave 2 — Compositional Depth (Hierarchy, Bidirectional Goals, Structure, Studio)

| Ticket | Cohesive Track | Unlocks | Status |
|---|---|---|---|
| `cff-toie` | **Interior-Edge GFE & Learned-Sensor Goals** | Pure `jax.vmap`-clean interior-edge `P_SUBSTITUTION` on `matrix_cat` and `gaussian_mixture*` (**zero new goal types**), joint filter-`A` + episode-`C` goal lowering | 🚧 Wave 2 |
| `cff-dft8` | **Compact Multi-Parent Discrete GFE** | Factored multi-parent observation `P_SUBSTITUTION` on `noisy_max` and `additive_logit` (paired with `cpi-l6nv` parent coupling) without $\prod K_i$ table blowup | 🚧 Wave 2 |
| `cff-m3xj` | **Incident-Star Structure & Prequential Score** | Neighborhood-complete `SplitState`/`MergeStates`/`PruneGaussianInput` via `FactorAxisMap`, natural-coordinate `posterior - prior` count migration, causal prequential `-log p(y_{1:T})` scoring | 🚧 Wave 2 |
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

## Cross-Wave Architectural Invariants

| Joint | Design Rule |
|---|---|
| **Undamped Residual First** | `Engine.run` and `Colony.run` check $\|\mathcal{T}(\mu) - \mu\|_\infty$ before iterative box EP or loopy interior GFE land. |
| **One `FactorAxisMap`** | Studio parent permutation and structure-learning state edits share one port-to-axis registry in `cffg.core`. |
| **Port-Conditioned Controls** | Applied actions enter `gaussian_affine` as port `DATA`, never by mutating `b <- b + B @ u` over `Learnables`. |
| **Logical `ScopedAddress`** | `Learnables` keys by `(plate_path, factor_template, role)`, eliminating $O(N)$ tied-plate JSON bloat and surviving resizes. |
| **Zero New Goal Types** | Distal, hierarchical, and Theory-of-Mind goals are ordinary variables wired through existing factors with interior `P_SUBSTITUTION`. |
| **`vmap`-Clean State Shapes** | Persistent clamps and per-member `Learnables` use fixed-shape JAX arrays on `State` (never Python dicts keyed by active edges). |

---

## Deferred Cordon & Parked Threads

| Item | Reason Deferred / Condition to Reopen |
|---|---|
| **Overlapping discrete boundary cliques** | Explicit `JOINT` vs. `MEAN_FIELD` guard ships in Wave 1; revisit junction-tree boundary carry when flat joint size blocks a real task. |
| **Cross-window ambiguous deadline carry** | Keep named refusal and recovery guide; revisit when an agent must act across window boundaries under ambiguous count progress. |
| **Live interactive Studio episode stepping** | Keep safe structural edits, resource sizing, and one-shot planners; revisit if checkpoint diagnosis needs interactive tick stepping. |
| **3+ clock / event-driven runtime** | Prove two-clock learning and extrinsic-cavity coupling in `cff-03s5` first. |
| **Analytic BMR pre-screen & auto-proposals** | Un-shortcut incident-star structure operators and causal prequential scoring (`cff-m3xj`) before measuring rescoring bottlenecks. |
| **Simglucose continual controller (`cff-cr8s`, `cff-t2g3`)** | Parked application benchmark (`docs/todo-notes/glucose-cffg-agent.md`); start only when unparked by Cooper. |
