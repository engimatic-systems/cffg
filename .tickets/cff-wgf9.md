---
id: cff-wgf9
status: open
deps: [cff-6lri, cff-mmgo, cff-ozgl, cff-toie, cpi-wew1]
links: []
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
particles and context-conditioned warm starts (`cff-6lri`, `cff-mmgo`,
`cff-ozgl`), CFFG can execute deep multi-step belief-tree rollouts
(**Sophisticated Active Inference**) and parallel mental-model inference
(**inverse Theory of Mind**) on one batched graph substrate—provided both avoid
hindsight clairvoyance and cross-model free-energy comparison fallacies.

## Acceptance Criteria

1. **Sophisticated Active Inference (non-clairvoyant belief trees):** Execute a
   depth $\ge 3$ epistemic cue-and-exploitation task via branched observation
   belief rollouts on `Colony` (`cff-6lri` + `cpi-wew1`). Enforce strict
   **pre-cue causal action non-anticipativity**: branches sharing observed
   history up to step $t$ must commit to one shared action $u_t$ until the
   disambiguating cue observation arrives, matching exact `ContingentSearch`
   commitments on a small factored oracle and scaling to a wide factored model
   without Cartesian state/observation flattening.
2. **Inverse Theory of Mind (calibrated demonstrator policy likelihoods):** Step
   a vectorized `Colony` bank of $M$ candidate demonstrator models carrying
   distinct hidden goals (wired as ordinary variables via interior-edge
   `P_SUBSTITUTION`, zero bespoke goal types), beliefs or learned histories
   (`cff-zndo`). Update observer beliefs over demonstrator models strictly via
   normalized **demonstrator action likelihoods**
   $P(u_{\text{other}, t} \mid b_{m, t}, C_m, \beta)$ conditioned on what the
   demonstrator observed—never scoring raw internal free energy as a likelihood.
3. **Observational-equivalence invariance:** Two candidate demonstrator models
   whose distinct hidden preferences or internal free-energy baselines induce
   identical observable policy distributions on visited states must preserve
   their exact prior odds ratio across steps, while a disambiguating choice
   shifts posterior mass toward the true goal and survives mid-episode `Colony`
   checkpoint and restore.
4. Verify member-permutation invariance, zero post-warmup XLA retraces across
   ticks, exact-zero (`NEG`) impossible demonstrator actions/observations,
   missing observer readings and float32/float64 execution.
5. Update `README.md`, `docs/ARCHITECTURE.md` and `docs/LIMITATIONS.md`.

## Design & Guardrails

- `docs/ARCHITECTURE.md` **Runtime numerical or status invariant** and
  **Learnable or checkpoint feature** (`colony.py`, `contingent_search.py`,
  `agent.py`). Enforce North Star Decision 2: compare free energies only within
  one fixed generative model and evidence state; cross-agent inference goes
  through predictive action/observation likelihoods.
- Duplicated execution surfaces: verify `host/JIT`, `flooding/scheduled` /
  `two_pass` / `mixed`, `single-instance/vmap` (`Colony` vs. sequential `Engine`
  oracle) and `current/legacy checkpoint` restore parity.
