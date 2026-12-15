# Consumer Scale Harnesses & rSLDS Topology / NASCAR Studies

Historical evaluation receipts extracted from `ARCHITECTURE.md` and `LIMITATIONS.md` (`S1i`).

## Evaluation at scale: what consumer harnesses taught us (2026-07-09)

One round of library-consumer evaluation (three independent harnesses in
sibling experiment folders, engine consumed as an editable dependency,
nothing committed here) — the durable engine-level findings:

**Confirmed at scale.**
- *Exactness survives real graphs*: a two-level 784-leaf plate classifier's
  decisions matched the closed-form posterior on 100% of items; a hybrid
  switching filter matched its independent numpy reference to 3e-12 *in
  situ*, not just in unit fixtures.
- *The compile boundary is the killer feature*: compile-once/swap-params
  turns trial loops from ~90 s to ~2 s; streaming filters hold literally
  flat memory over 10⁵ steps at ~455 steps/s (all growth is one-time JIT
  warmup). This is what "parameters are inputs" was for.
- *Epistemic value is real and cheap*: information-gain-driven observation
  selection reached ~84% of full-observation accuracy from a quarter of the
  input, +27 points over random selection at the same budget — computed
  from engine beliefs with a page of numpy (cff-gul8 promotes it inward).
- *Conjugate continual learning behaves*: online hard-EM recovered
  switching dynamics to 0.009 Frobenius error; the no-transition-curiosity
  Dirichlet count-learning arm recovered planning performance to 0.80 success
  over 200 episodes. GFE-TM behavioral calibration is tracked separately in
  LIMITATIONS S1c and cff-2gev.
- *Long-horizon GFE planning beat a QMDP baseline* (0.79 vs 0.64 success)
  through H=20 — with a measured degradation at H=25 (LIMITATIONS S1g,
  cff-5edo).

**Bottlenecks found (each a ticket, in priority order).**
- The historical 49-patch classifier used a linear equality chain to connect
  the patches. `cffg.core.equality_tree.plan_equality_tree` now generates the
  balanced tree used by Broadcast expansion and structural branch edits.
  For `N` leaves the hub-to-leaf bound is `ceil(log2(N))` equality factors.
  Synchronous whole-model convergence also depends on paths inside the
  patches. On the frozen 49-patch classifier this cut the longest outer path
  from 48 to 11 equality factors and the full-model sweep count from 80–81 to
  43–44. On the Apple M2 Max CPU, single/batched throughput rose from
  20.4/28.2 to 36.2/47.7 images/s. The maximum difference from independently
  contracted posterior probabilities was below 5e-13. Both 784-leaf topology
  variants held 401,648 bytes of numerical state. The inputs, timing boundaries
  and separate size fixture are specified in
  `tools/hierarchy/broadcast_protocol.json`.
- Hybrid nodes originally lacked soft sufficient statistics and predictive
  readouts; cff-lquu resolved that consumer boundary.
- Long rollouts re-solve cold every step and degrade past ~20 slices
  (cff-5edo). The structural edit API now provides `fan_out` and
  `observe_interior`. Role-bearing non-discrete writes use the `set_params`
  contract in §3b.

**Method note.** The evaluation discipline that made this productive:
every harness declares numeric pass/fail standards *before* running,
misses require a one-line diagnosis phrased in engine terms (those lines
became the tickets above verbatim), and oracle baselines are implemented
independently in numpy so the engine is never graded on its own homework.
Consumer-harness conventions live in README ("Consume the engine from an
experiment harness").

## Canonical rSLDS consumer validation (2026-07-31)

A fresh consumer used CFFG commit `6c01812` as a pinned Git dependency and
reconstructed the current stick-breaking Linderman NASCAR generator without
editing this repository. At the canonical `T=10,000`, `K=4`, latent `d=2`,
observed `dy=10` scale, fixed-generating-parameter inference converged in 248
sweeps: latent-state RMSE `0.001264`, MAP regime accuracy `99.95%`, mean
true-regime probability `0.999106`, and regime NLL `0.001223`. This validates
the assembled recurrence, switching-dynamics, emission, mixed-schedule, and
ledger path at scale. The separate experiment and provenance artifacts live in
`../experiments/cffg-nascar-validation` at commit `0543683`.

That run did **not** validate the paper-style learned model or an rSLDS
advantage over an SLDS, because it supplied generating emission, dynamics, and
recurrence parameters. cff-l7y4 added the separate observed-only path described
in §2d and evaluated it in the same sibling experiment. Statistical authority
stayed phase-separated: fitting received observations, configuration, priors,
and keys; generating states and parameters entered only the later affine/label
alignment and diagnostics. Each rSLDS/SLDS arm compiled one engine, used the
same 8,000/2,000 split and two-coordinate budget, and compared K=4 structure
parity plus the formula-selected K=5 closest parameter budget.

At the preregistered `T=10,000`, seed-0 final, every inner and post-write final
inference converged; every fit truthfully retained outer
`budget_exhausted`. The rSLDS versus same-K SLDS held-out mean log-likelihood
margin was `+0.313296`, passing the registered `+0.005` claim. Its aligned
latent RMSE was `0.001583` versus `0.001559`, and aligned regime accuracy was
`86.325%` versus `88.8875%`; both registered recovery claims missed and no
recovery advantage is asserted. The K=5 control scored `31.762280` held-out
mean log likelihood and `99.6375%` regime accuracy; no comparison claim against
it was registered. Only the rSLDS rollout passed the boundedness gate, with
periodicity `0.517638`, but that was not a preregistered advantage claim.

The learned-result artifact pins package commit `4b82b07`, experiment-code
commit `1350e72`, final artifact commit `f4e7b0f`, and SHA-256
`99d02c92315357e1d778146c7b7ca74cd20aa2390f4ad165ed17515fba29548e`.
Whole-command time was 2,063 seconds with 5.16 GB peak RSS. Cold lowering is
measured separately by the fresh-process cff-r6bl benchmark. On the same Apple
M2 Max CPU/x64 environment, three workers per path gave `T=10,000` median setup
of `741.361` seconds before incidence indexing and `24.060` seconds after, a
`30.81x` speedup. Median converged inference was `27.342` versus `27.020`
seconds. Messages, exact support, categorical and Gaussian readouts, BFE, and
statuses were identical at `T=100`, `1,000`, and `10,000`; both paths retained
seven shape-batched operation bodies. Indexed peak RSS was `1.948` GiB.

The evidence lives in `../experiments/cffg-nascar-validation` at commit
`1b1b714`; `results.json` SHA-256 is
`5432c42ba6795850898e878ebdfad39ef82f8cc7dbf83ddc6f98c8ed3d4651db`
and the environment/profile/raw-artifact manifest SHA-256 is
`515bd5e2dc05741953e225912f62c8d7b0136a3d1d6b9855938b117bcd7f033b`.

#### Measured recurrence topology tradeoffs

On an Apple M2 Max CPU with JAX 0.10.2 and float64, balanced trees shortened
the path to a leaf and took longer to fit at every registered size. Both arms
started from identical observations and uniform transition probabilities.
Each learned one two-dimensional slope plus an intercept per gate, shared
across source regimes. At K=32 both stored 31 such vectors and 17,152 bytes
of numeric priors and posteriors across all four learned families.

The table gives equal-weight means over two paired seeds. Fit times include
cold JAX compilation. Differences are balanced minus decision list. A positive
log-likelihood difference, negative latent RMSE difference or positive regime
accuracy difference favors balanced.

| Generating family | Fitted K | Fit seconds, list / balanced | Peak fit RSS MiB, list / balanced | Δ nats per held-out observation | Δ latent RMSE | Δ regime accuracy, percentage points |
|---|---:|---:|---:|---:|---:|---:|
| Matched K | 4 | 14.24 / 15.57 | 1,615 / 1,728 | +0.0083 | +0.00038 | −6.25 |
| Matched K | 8 | 15.35 / 16.55 | 1,644 / 1,727 | −0.0013 | −0.00035 | −3.13 |
| Matched K | 16 | 15.96 / 17.84 | 1,635 / 1,722 | +0.0132 | +0.00107 | 0 |
| Matched K | 32 | 17.98 / 19.98 | 1,667 / 1,759 | +0.0130 | −0.00135 | −10.94 |
| Four-mode NASCAR | 4 | 14.56 / 16.27 | 1,621 / 1,692 | +0.2091 | −0.01383 | −23.44 |

Each fit used 64 training observations, four parameter updates and a 32-step
test suffix. All 20 terminal inner solves converged and all 20 outer fits
exhausted the budget. The predictive scores describe these returned points.
They integrate regime and state uncertainty using four paired 512-particle
replicates. The matched-K differences are small relative to the particle
variability on several individual seeds. Recovery uses a training-only affine
state map and a training-only regime assignment applied to filtered suffix
estimates. At K=32 each training prefix visited 26 of the 32 true regimes.
Unmapped predictions count as incorrect. The separate NASCAR generator has
four regimes and a decision-list law. These short cold fits leave long-horizon
and warm-throughput tradeoffs unresolved.

[Registered settings](../../tools/rslds_topology_protocol.json) ·
[Paired results and per-seed differences](../rslds-topology-comparison/campaign.json) ·
[Full receipts, input arrays, work, phase times and particle replicates](../rslds-topology-comparison/receipts.zip)

#### Earlier decision-list NASCAR comparison

The learned NASCAR comparison reports held-out prediction, aligned recovery,
and bounded long-rollout periodicity against same-`K` and closest-budget SLDS
controls. On the single preregistered `T=10,000` seed, the rSLDS passed only
the held-out prediction claim against same-K SLDS (`+0.313296` versus a
`+0.005` margin). Its aligned latent RMSE and regime accuracy were worse, so
neither recovery advantage is claimed. No claim was registered against the
closest-budget K=5 SLDS, which had the best held-out likelihood and regime
accuracy. The rSLDS alone produced a bounded 10,000-step rollout, but that
observation was not preregistered as an advantage.

All fits exhausted their registered two-coordinate outer budget despite
converged inner and final inference. Under the former independent categorical
coordinate, the compact pilot's fixed `0.9` damping attempt after the third
replacement entered a real finite message cycle despite proper recurrence and
Gaussian beliefs and finite FE. The D9 structured recurrence path converges on
the first registered damping attempt for that pinned fixture. The fitter still
restarts any finite exhausted solve from the same parameter-bound state with a
bounded convex step-expansion schedule; a synthetic status-bearing regression
preserves that mechanism independently of the superseded fixture. Exhausting
every registered retry returns `budget_exhausted`; no monotone-progress
guarantee is claimed for arbitrary loopy hybrid graphs. This correction does
not remove the recurrence JJ/point-posterior bound, point-parameter
approximation, single-seed boundary, or sensitivity to the initializer and
outer budget. The historical learned command took 2,063 seconds and 5.16 GB
peak RSS.

The retry loop is deterministic-only. A graph with a functional `mu3` update
is rejected before fitting because this API does not accept an explicit key or
promise reuse of one fixed particle set across attempts. Fit coordination is
still rSLDS-specific: status-gated retries and snapshot comparison are
plausibly reusable, but no second production fitter yet proves the same
contract, so the repository exposes no general fitting framework.

cff-r6bl removed the quadratic degree/port rescans from cold validation and
grounding, but it did not create a variable-shape or rSLDS-private executor.
The graph remains statically shaped: changing horizon, regime count, latent or
observation dimension, dtype, or schedule selects a distinct JAX executable,
while same-shape observations and parameters remain runtime inputs. The
measured `30.81×` `T=10,000` setup speedup covers one rSLDS instance with
`K=4`, latent `d=2`, observed `dy=10`, auto/mixed scheduling, x64, and the CPU
backend on an Apple M2 Max. Other models, schedules, dtypes, devices, and
batched execution receive no performance claim from that result. The indexed
path still spends a `15.296`-second median in host CFFG lowering and `6.631`
seconds across state setup and JAX readiness at that horizon; broader schedule
fusion and device-loop work remain cff-yl0a and cff-wbhu. The 10,000-step
timing and direct-memory cases stay in the external experiment, not the default
test suite.
