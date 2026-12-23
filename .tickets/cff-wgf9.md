---
id: cff-wgf9
status: open
deps: [cff-6lri, cff-mmgo, cff-toie, cpi-wew1]
links: [cff-ozgl]
created: 2026-12-15T03:04:29Z
type: epic
priority: 3
assignee: coopwilliams
tags: [reduce-limitations, cognitive, aif, tom, colony]
---
# Qualify Sophisticated Active Inference and inverse Theory of Mind on vectorized Colony banks

## Why / Capability

Group R8 cognitive milestone. With interior-edge `P_SUBSTITUTION` (`cff-toie`),
per-member `Colony` `Learnables` persistence (`cff-zndo`), factored contingent
search (`cpi-wew1`), and Wave 3's vectorized `Colony`, marginal-likelihood
particles (`cff-6lri`, `cff-mmgo`), CFFG can execute deep multi-step belief-tree rollouts
(**Sophisticated Active Inference**) and parallel mental-model inference
(**inverse Theory of Mind**) on one batched graph substrate—provided both avoid
hindsight clairvoyance and cross-model free-energy comparison fallacies.

## Acceptance Criteria

1. **Sophisticated Active Inference (non-clairvoyant belief trees):** Execute a
   depth $\ge 3$ epistemic cue-and-exploitation task via branched observation
   belief rollouts on `Colony` (`cff-6lri` + `cpi-wew1`). Enforce strict
   **pre-cue causal action non-anticipativity** (branches sharing observed
   history up to step $t$ commit to one shared action $u_t$ until the cue
   arrives). Match `tests/test_contingent_search.py:90–103` depth-4 `CueTask`
   in float32/64 at both `cue_cost=2.8` (buys cue, follows its direction, gains
   `0.4` over immediate commitment) and `cue_cost=3.6` (commits immediately) on
   both decisions and expected losses, then scale to a wide factored model
   without Cartesian state/observation flattening.
2. **Inverse Theory of Mind (calibrated demonstrator policy likelihoods):** Step
   a vectorized `Colony` bank of $M$ candidate demonstrator models carrying
   distinct hidden goals (wired as ordinary variables via interior-edge
   `P_SUBSTITUTION`, zero bespoke goal types), beliefs or learned histories
   (`cff-zndo`). Update observer beliefs over demonstrator models strictly via
   normalized **demonstrator action likelihoods**
   $P(u_{\text{other}, t} \mid b_{m, t}, C_m, \beta)$ conditioned on what the
   demonstrator observed—never scoring raw internal free energy as a likelihood.
3. **Observational equivalence, policy calibration & private-cue isolation:**
   Verify (a) candidate models with distinct internal free-energy baselines that
   induce identical observable action distributions preserve exact prior odds;
   (b) on a held-out binary action with uniform priors, known precision and
   softmax logit differences $\pm \log 3$ ($P(\text{left}) = 0.75$ vs. $0.25$),
   prior odds `2:1` update to exact `6:1` on observing `left` across
   checkpoint/restore (rejecting uncalibrated sharpening such as `18:1`); and
   (c) when only the demonstrator sees a fair private binary cue swapping
   `0.75 <-> 0.25`, marginalizing that unobserved cue keeps observer odds at
   `2:1` without leaking private demonstrator evidence.
4. Verify member-permutation invariance, zero post-warmup XLA retraces across
   ticks, exact-zero (`NEG`) impossible demonstrator actions/observations,
   missing observer readings and float32/float64 execution.

5. Prove correctness from cold starts without cff-ozgl. Re-run parity with
   context hints if enabled. Hypothesis construction and agent policy belong
   to Aelfrice. CFFG owns causal inference and calibrated predictive readouts.

## Design & Guardrails

- `docs/architecture/README.md` **Runtime numerical or status invariant** and
  **Learnable or checkpoint feature** (`colony.py`, `contingent_search.py`,
  `agent.py`). Enforce North Star Decision 2: compare free energies only within
  one fixed generative model and evidence state; cross-agent inference goes
  through predictive action/observation likelihoods.
- Duplicated execution surfaces: verify `host/JIT`, `flooding/scheduled` /
  `two_pass` / `mixed`, `single-instance/vmap` (`Colony` vs. sequential `Engine`
  oracle) and `current/legacy checkpoint` restore parity.
