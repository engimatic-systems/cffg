---
id: cdr-d5zu
status: closed
deps: []
links: [cff-toie]
created: 2026-12-17T19:57:30Z
type: feature
priority: 1
assignee: coopwilliams
tags: [derivation, hybrid, gfe, mixtures]
---
# Enclose two-regime shared-covariance Gaussian mixture MI and GFE selector updates

## User Story

As a robotics or active-sensing engineer configuring a controller with a disruptive calibration or diagnostic probe (`gaussian_mixture*` under `P_SUBSTITUTION`), I want CFFG to score two-regime sensor mutual information to certified tolerances instead of an optimistic collapsed-Gaussian upper bound, so my robot skips costly probes whenever their real expected mode-disambiguation gain is smaller than their disruption cost.

## Why / Capability

`D05` (`src/cffg/hybrid_gfe.py`) currently replaces the predictive Gaussian mixture $q_w(x) = \sum_s \rho_s \mathcal{N}(x; \bar{x}_s, P_s)$ by a single moment-matched Gaussian, overstating two-mode $\mathcal{N}(\pm 2, 1)$ probe MI (`0.804719` nats, or `0.693147` capped at $\log 2$, vs. exact `0.63272019` nats) and flipping a `0.66`-nat sensing decision from optimal `Idle (+0.0273)` to `Probe (-0.1447)`. Integrating Ruijie Li's 11-term positive minimax normal-CDF mixture for $\sigma(x)$ (`arXiv:2611.32270v3`, $\delta \le 1.26 \times 10^{-11}$) encloses $\mathbb{E}\log(1 + e^T)$ for Gaussian log-ratios $T_i \sim \mathcal{N}(\log(\rho_j/\rho_i) - d^2/2, d^2)$ when two live modes share predictive covariance $\Sigma$, and yields a strictly convex held-component selector solve ($R'(p) \ge 4$, $|p - p^*| \le |R(p)|/4$).

## Acceptance Criteria

1. Derive (in `docs/derivations/D05-hybrid-gfe-epistemics.md` and `D03-gaussian-mixtures.md`) and implement a reusable dtype-checked 11-term Gaussian-softplus primitive $B(\mu, v) \approx \mathbb{E}\log(1 + e^T)$ ($T \sim \mathcal{N}(\mu, v)$) with direct deterministic evaluation at $v = 0$, closed-form $\partial_\mu B = \sum_i w_i \Phi(\mu/r_i)$ and $\partial_\mu^2 B = 2\partial_v B = \sum_i w_i \phi(\mu/r_i)/r_i$, and two-sided real-arithmetic enclosure $\delta\sqrt{\mu^2 + v}$ plus verified `float32` rounding/cancellation bounds.
2. Apply $B(\mu, v)$ to `D05` hybrid `P_SUBSTITUTION` whenever at most two live selector modes share predictive covariance $\Sigma$ (within a `jnp.finfo(dtype)`-scaled relative check) and expose the same mixture entropy on `D03` edges where both components are retained (never claiming to reconstruct discarded mode histories). Drop zero-support (`NEG`) modes before taking logarithms, omit incoming selector log-odds from the node GFE ledger, and emit extrinsic outgoing log-odds by subtracting the recipient's incoming message.
3. Solve the held-component local selector root $R(p) = \log[p/(1-p)] + \Delta c - D_1 + D_2 = 0$ with globalized Newton/bracketing, certifying $|p - p^*| \le |R(p)|/4$ via interval-enclosed softplus residuals and requiring a resolved sign outside the enclosure before claiming a policy preference. Reproduce `Idle (+0.0273)` at $d = 4$, cost `0.66` nats (`I = 0.63272019` within $10^{-9}$ in `float64`) and $p^* = 0.3494165353$ at $\Delta c = 1.2$ against independent quadrature.
4. Hostile inputs: verify unequal priors, nearly coincident modes ($d \to 0$), one live mode ($I = 0$), tiny survivor weights near underflow, vacuous/improper cavities, `float32` vs. `float64` guards, and $100\times$ observation dimensions ($d_x \ge 100$). Keep $K \ge 3$ and unequal-covariance mixtures explicitly on their documented `D05` contract, and compose cleanly with `cff-toie` interior-edge `P_SUBSTITUTION`.

## Design & Guardrails

- Change-path rows: **New factor or rule family** and **Runtime numerical or status invariant** (`src/cffg/hybrid_gfe.py`, `src/cffg/mixg.py`, `src/cffg/ledger_terms.py`, `docs/derivations/D05-hybrid-gfe-epistemics.md`, `docs/CAPABILITIES.md`, `docs/LIMITATIONS.md`).
- Duplicated execution surfaces: verify `host/JIT`, `flooding/scheduled`, and `single-instance/vmap` (`Colony`); `current/legacy checkpoint` is `N/A` (template/blob schema unchanged).


## Notes

**2026-12-23T06:55:54Z**

Which coefficients and error model apply? Li arXiv:2611.32270v3 §§3.1, 3.4 and Theorem E.1, LogisNormIntegral v0.3.3 inst/certs/minimax_k11.csv. At 22 bracketed extrema the Arb check of float64 coefficients gives max error 1.258440302e-11. CPU JAX 0.10.2 float32 evaluation over 260,046,849 inputs gave max absolute error 0.86 eps for phi(z) - z Phi(-z). High confidence for checked CPU math. Device libm portability needs separate verification.

**2026-12-23T06:59:17Z**

D05 now uses the Li 11-term softplus rule on one or two supported equal-covariance modes. D03 exposes entropy intervals for retained predictive components. General mixtures keep the documented collapse. Quadrature and a real Colony probe confirm the cost decision and p=0.3494165353. The 75 related tests and 9 dedicated tests passed. The rounding allowance assumes the checked CPU math library. The final dashboard follows at stack head.
