---
id: cff-m3xj
status: closed
deps: [cff-czln, cff-zndo, cff-mlah]
links: [cwp-wdcz]
created: 2026-12-14T21:52:30Z
type: feature
priority: 2
assignee: coopwilliams
tags: [reduce-limitations, structure-learning, learnables, scoring]
---
# Generalize incident-star structure operators and migrate learned statistics in natural coordinates

## Why / Capability

A candidate edit must preserve real learning. Today, built-in operators
stop at one-prior, one-emission stumps (`0.1`),
reject or discard active `Learnables` counts (`0.2`) and cannot promote online
`ComponentBank` discoveries into graph learners (`0.4`).

## Acceptance Criteria

1. `0.1`: Refactor `SplitState`, `MergeStates`, `AddRegime` and
   `PruneGaussianInput` around `cff-czln`'s `FactorAxisMap` to update every
   incident port across multi-sensor emissions, self-transitions (both row and
   column axes), `noisy_max`/`additive_logit`/`gaussian_affine` nodes and plates
   inside reserved `Arena` capacity (`cff-pjyu`).
2. `0.2 & 0.4`: Transfer `Learnables` experience in each family's additive
   natural coordinates ($\Delta\eta = \eta_{\text{post}} - \eta_{\text{prior}}$,
   never subtracting displayed Gaussian means/covariances or double-counting
   priors on merge), keeping `ComponentBank` donor-prior reset semantics
   distinct from state merges. Label jittered split allocations as approximate
   warm-starts compared against replay (including between-group scatter), and
   evaluate candidates on isolated snapshots so rejection rolls back live graph,
   counts and PRNG keys atomically.
3. `0.3` (pure conjugate BMR scorer): add a compact (~100 LOC) closed-form
   conjugate log-evidence prior-replacement scorer (`a -> b` on fixed counts
   `n`: reduced-minus-full log evidence `log B(b+n)-log B(b)-log B(a+n)+log B(a)`,
   NLE change minus this). Verify exact refits on fixed assignments, including
   `a=(1,1), b=(2,1), n=(1,0)` giving `+log(4/3)`. Keep fractional latent
   counts, collapsed Gaussian merges, and topology changes explicitly outside
   exact BMR (score them via `cwp-wdcz` causal prequential NLL).
4. Compare migration against replay on correlated inputs (mass/owner
   conservation, support/parameter validity, explicit lossy error). Exercise
   sparse support, `f32`/`f64`, and $10\times$ trace/state scale.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- **Reviewable atomic delivery:** Keep this as one `tk` ticket authorizing up
  to 3 atomic stacked PRs (`0.3` fixed-count conjugate BMR prior replacement,
  `0.1` `FactorAxisMap` incident-star edits, `0.2 & 0.4` `Δη` natural-coord
  migration); close only after migration passes replay.
- Change-path rows: **New IR field** / edits (`agents/structure_operators.py`),
  **Learnable or checkpoint feature** (`vm/learn.py`, `kernels/component_bank.py`),
  and **Runtime numerical or status invariant** (`AGENTS.md` standing surfaces).
  FSL/RGM/LLM proposal invention lives downstream in Aelfrice (`aw-1vj9`).

## Notes

**2026-12-30T14:19:08Z**

Pre-code design check — 0.3 fixed-count BMR. Runtime numerical or status invariant. Extract the existing gamma-ratio arithmetic from kernels/transition_change.py and share one Dirichlet evidence difference over independent simplex columns. Public host function validates fixed integral counts on equal sparse faces, returns reduced minus full log evidence and its NLE sign, and accumulates in float64 for both source precisions. No solver, arena, IR, learner or checkpoint change. Exercise the existing JAX and NumPy kernels, float32 and float64, singleton faces, zeros, vacuity, large and nearly equal priors, input reversal, 100× counts, rational refit oracle and the requested log(4/3). No fractional latent counts or topology comparisons here.

**2026-12-30T14:19:08Z**

What avoids cancellation for fixed-count BMR? kernels/transition_change.py already uses _log_ratio and _log_rising with log1p and shifted differences. Reuse that kernel and check support and integral counts at the new boundary. Use an independent exact rational predictive product (tests/test_transition_change_derivation.py), the +log(4/3) witness at common large scale and donor reversal. High confidence from source audit.

**2026-12-30T14:20:05Z**

A cancellation probe used a=(m,m), b=(m+1,m), n=(m,0). The ratio is always 4/3 by conjugacy, yet the previous large-count branch returned 0.296875 nats at m=10^12 and 1.0 at 10^14. Subtract the shorter increments based on the prior difference versus the count. The independent JIT/vmap reversal witness and all 35 transition checks passed.

**2026-12-30T14:27:36Z**

`cffg.kernels.bmr.fixed_count_bmr` returns reduced minus full log evidence and the opposite NLE change. The (1,1) → (2,1) witness with n=(1,0) gives +log(4/3). Fixed assignments on equal sparse faces are required. Topology edits and fractional latent counts use the predictive path in #394.

Extract the transition filter’s gamma-ratio arithmetic and use it once for both evidence surfaces. Cancel the shorter increments before subtracting large log values. The full scorer fits in 98 physical lines, including the shared primitives. No IR, arena, model policy, or domain code added.

Against `wave2/06-cwp-wdcz`, `src/cffg/` has +101 / −48 lines (net +53). No file moves. Core totals 58908 nonblank, non-comment Python lines excluding Studio, within the 68,000-line limit through 2B.

Runtime numerical or status invariant. Public structural scoring is a validated float64 host reduction of float32 or float64 inputs. The shared column formula runs eagerly, under JIT and under vmap. No solver schedule, learning or restart schema changes.

Validation — 57 focused BMR and transition checks passed. Exact rational refits cover sparse transition tables, a singleton and an empty column. The scale-invariant reversal holds at 10^14. A separate deterministic 600-column probe over prior exponents from −20 to 20 agreed with direct log accumulation within 9.1e-11 nats. `uv run python tools/dashboard.py --run-suite` passed with 4,269 passed and 3 skipped in 380 s. Documentation, hygiene, README, dependency and whitespace checks passed.

Keep cff-m3xj in progress for the incident-star edits and natural-coordinate migration PRs.

**2026-12-30T14:29:06Z**

Pre-code design check — 0.1 incident edits. New IR field / edits and Runtime numerical or status invariant. Keep Template unchanged. Add a port-preserving variable replacement and let one proposal validate several existing declaration anchors at once. Share FactorAxisMap’s expanded alias, equality, plate, tied-parameter and rolling-axis traversal with permutation. Replace the one-emission special cases with role-dependent mass redistribution and conditional pooling, proper Gaussian moments and contiguous parent-block removal. Retain the existing proposal identity and JSON checks and require successful source and destination compilation under the requested reservation. Scope the migration path separately in 0.2. Test both precisions, sparse support, invalid/empty columns and conflicting readers, 10× domains, host edit/replay, grouped JIT and tight versus padded runs. No new solver, message or checkpoint algebra.

**2026-12-30T14:29:06Z**

How should all incident axes change? core/factor_axes.py connected and uses resolve equality and plate copies. Use each physical blob once and check each role. Parametric carrier size is the product of table extents. Split output mass and duplicate conditioning columns, both on self transitions. kernels/multiparent_discrete uses concatenated parent blocks, ordinal max and additive biases. Split logits by adding log shares to biases. Arbitrary output merges can be lossy. Preserve ports across scoped edits and reduce gaussian_affine arity to gaussian_linear at one parent. compiler/reserved_layout keeps some exact shapes. Check tight vs reserved execution. High confidence from source and tests/test_{plate_permutations,multiparent_discrete,capacity}.py.

**2026-12-30T14:44:25Z**

Apply split, merge, regime birth, pruning and affine input removal to connected factor roles. Both transition axes, multiple sensors, ordinal and additive conditionals, Gaussian moment scatter, carrier sizes and plate wiring follow the same edit. Replay checks numeric identities and compilation with requested capacity. A deliberate change replaces the old blanket Gaussian-split rejection with exact duplicate-child recovery and malformed-input checks.

Removed the single-emission restriction and the blanket plate rejection. Shared FactorAxisMap traversal reconciles occurrences with permutation. Scoped transactions reuse the existing action codec and validation. A source-free Gaussian ancestor can be removed, while another reader remains connected. Test scenarios are confined to tests. No new inference path or task policy.

Against `wave2/07-cff-m3xj-bmr`, `src/cffg/` has +539 / −262 lines (net +277). No file moves. Core totals 59158 nonblank, non-comment Python lines excluding Studio, within the 68,000-line limit through 2B.

New IR field / edits and Runtime numerical or status invariant. No Template schema or checkpoint changes. Host transforms feed normal tight, capacity-reserved, auto, flood and grouped vmap paths. Explicit capacity limits are checked on both compiles. Auto buckets and unsupported embeddings may still need new executables. Merge projections are labeled. Active learners still require explicit migration.

Validation — 84 focused edit, proposal, search, codec and plate checks passed. Separate prequential and controlled-affine checks passed. Cases cover f32/f64, ten private transitions, both axes of a sparse absorbing transition, grouped estimates, mixed Gaussian heads, covariance scatter, stale arrays, invalid capacity and a retained reader. `uv run python tools/dashboard.py --run-suite` passed with 4,284 passed and 3 skipped in 389 s. Documentation, hygiene, README, dependency graph and whitespace checks passed.

Ticket stays in progress for natural-coordinate migration and bank export. The next PR will use the same index and input-block maps.

**2026-12-30T14:46:07Z**

Pre-code design check — 0.2/0.4. Learnable or checkpoint feature, New IR field / edits and Runtime numerical or status invariant. Reuse the incident edit plan and exact compiled learner inventory. Rebase only posterior-minus-prior additive statistics on explicit destination priors, with one shared centered NIW transfer for graph and bank donors. Preserve active support, both transition axes, root precision and the intercept. Reject projection hazards, dropped nonzero evidence, owner ambiguity, invalid or saturated parameters and stale sources. Build isolated proposals and evaluate via compare_predictions with no mutation or PRNG use. Test correlated replay, lossy split witness, missing heads, both-word bank carries, f32/f64, 10× state/trace, single/vmap, reserved versus tight, snapshot and bundle restoration. No new IR, solver, device state or persistence format.

**2026-12-30T14:46:07Z**

Which experience survives migration? kernels/conj.py, component_niw_learning.py and hybrid_learning.py imply NIW coordinates (κ,κμ,Ψ+κμμᵀ,ν), MNIW (Λ,MΛ,Ψ+MΛMᵀ,ν), with Λ=RᵀR for square roots. Subtract each immutable prior once, preserve both axes and the intercept, then validate with Learnables.from_persistent_state. With prior Λ=I,M=0,Ψ=1,ν=3 and pairs ±(1,2,3), dropping x₂ should recover slope 2 and Ψ=7. component_bank._values retains both words. Export generation-checked rows with head-specific support, transposing category counts. Changing hazards require replay. High confidence from algebra and source.

How should bank rows enter a graph? A connected two-head probe using tests/test_hybrid_readouts.py and tests/test_component_bank.py compiled and learned. In graph order transfer (alpha, component NIW, category matrices transposed to [C,K]), each with separate evidence mass because missingness differs. Subtract both words of each reset prior before converting to destination precision. Check active logical IDs and generations, distinct refs, donor retirement and rebirth. High confidence from kernels/component_bank.py, families.py, component_niw_learning.py and the probe.

**2026-12-30T15:02:28Z**

Apply learned edits against a snapshot of the fitted graph. Rebase earned counts and centered Gaussian statistics onto explicit destination priors. Promote live bank generations with their compensated counts and separate head exposures. Label split allocations approximate and require replay when a discarded statistic or change history cannot be recovered.

Reuse the edit plan and native learner serialization. Share centered NIW transfer with the existing donor update. Keep migration outside inference, add no IR or policy wrapper, and keep all concrete scenarios in tests. The opt-in D5 search test now checks the refusal of batch mixture ranking and a separate analytic density oracle (cw-52fv).

Against `wave2/08-cff-m3xj-edits`, `src/cffg/` has +448 / −20 lines (net +428). No file moves. Core totals 59520 nonblank, non-comment Python lines excluding Studio, within the 68,000-line limit through 2B.

Learnable or checkpoint feature, New IR field / edits and Runtime numerical or status invariant. Changes stay on the host side of the current compiled plans. Test tight and reserved edits, both transition axes, independent single and grouped scoring, dense and root MNIW, checkpoint and bundle replay. Parent arrays, learner and keys survive rejected proposals.

Validation — Full dashboard passed 4,305 tests with 3 skipped in 388.73 s. The focused run including slow cases exposed one outdated D5 expectation, repaired and rerun with all 4 structure-search cases passing. Independent assignment replay shows a lossy split (scatter 5 vs 3). Hostile cases include f32/f64, stale generations, missing heads, 100 correlated rows, 20 regimes, cancellation at a large reset and nonzero experience on a removed state.

Closes the three-part ticket. The next qualification combines edit replay with prediction and action at a shared cutoff.
