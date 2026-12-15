# Mathematical Derivations

Formal message, free-energy, and globalization derivations extending Koudahl et al. (Part I) and van de Laar et al. (Part II).
Each file pairs a **plain-English companion** with the **formal derivation** and **executable test anchors**.

> [!NOTE]
> Identifier `D10` was skipped during early ticket numbering; `D1` through `D20` below are the complete set.

## Derivation Index

| ID | Topic | Factor / Runtime Surface | Objective Contract | Document |
|---|---|---|---|---|
| **D1 / D1a** | Dynamics curiosity & changing transitions | `transition_mixture` (`P_SUBSTITUTION`), reset hazard | Exact next-step Dir KL; optimistic latent-state bound | [D01-dynamics-curiosity.md](D01-dynamics-curiosity.md) |
| **D2** | Exponential-family natural-parameter message contract | `gamma`, `beta`, `poisson_obs`, `bernoulli_obs` | Exact conjugate tree messages & BFE | [D02-exponential-family-contract.md](D02-exponential-family-contract.md) |
| **D3** | Gaussian mixtures, collapse rules & partial-goal chains | `gaussian_mixture(_linear)`, `Engine.plan_hybrid` | Assumed-density moment match (lower-bounds mixture BFE) | [D03-gaussian-mixtures.md](D03-gaussian-mixtures.md) |
| **D4** | Gaussian conjugate learning & precision VMP | `NIW`, `MNIW`, `SquareRootMNIW`, `gaussian_prec` | Exact mean-field VFE (`gaussian_prec`); between-trial EM rollover | [D04-gaussian-conjugate-learning.md](D04-gaussian-conjugate-learning.md) |
| **D5** | Hybrid GFE epistemics & LGSSM policy-independence | Hybrid `P_SUBSTITUTION`, discrete regime channel | Theorem (LGSSM constant) + bounded regime-channel GFE | [D05-hybrid-gfe-epistemics.md](D05-hybrid-gfe-epistemics.md) |
| **D6a** | In-graph VMP Dirichlet parameter edges & ledger | `dirichlet` + `MEAN_FIELD` likelihood | Exact naive mean-field VFE | [D06a-vmp-dirichlet-edges.md](D06a-vmp-dirichlet-edges.md) |
| **D6b** | Functional `mu3(A)` message & importance sampling | `cffg.mu3_is.v1`, `prepare_mu3` | Self-normalized IS over Part II App. C.1 predictive | [D06b-functional-mu3.md](D06b-functional-mu3.md) |
| **D6c** | Conjugate `mu1(c)` learned-goal message | Dirichlet goal prior + GFE composite | Exact conjugate Dirichlet update & shared KL ledger | [D06c-learned-goal-mu1.md](D06c-learned-goal-mu1.md) |
| **D6d** | Static nonlinear parameter inference with particles | `static_parameter_particles` | Finite-population SMC / Metropolis estimate | [D06d-static-parameter-particles.md](D06d-static-parameter-particles.md) |
| **D7** | Mixed-GFE outer stationarity & trust-region globalization | Coupled discrete/hybrid GFE outer solver | Certified first-order fixed-support stationarity | [D07-mixed-gfe-stationarity.md](D07-mixed-gfe-stationarity.md) |
| **D8** | Recurrent stick-breaking transitions via Polya-Gamma VMP | `recurrence_link`, binary logistic trees | Jaakkola-Jordan / PG variational upper bound on VFE | [D08-polya-gamma-recurrence.md](D08-polya-gamma-recurrence.md) |
| **D9** | Structured categorical pair smoothing for recurrence | `recurrence_link` pair beliefs & PG learning | Exact pair belief on categorical trees; JJ drive bound | [D09-structured-categorical-recurrence.md](D09-structured-categorical-recurrence.md) |
| **D11** | Pair-conditioned Gaussian recurrence regions | Research evaluation (why local pair Gaussian is insufficient) | Negative/boundary derivation (not production) | [D11-pair-conditioned-gaussian-recurrence.md](D11-pair-conditioned-gaussian-recurrence.md) |
| **D12** | Hybrid regime/state separators | Research prototype (`test_hybrid_separator_derivation.py`) | Research derivation (production deferred) | [D12-hybrid-separators.md](D12-hybrid-separators.md) |
| **D13** | Adaptive nonlinear Gaussian conditionals | `gaussian_nonlinear` (Taylor & sigma-point), directed chain | Frozen-chart conditional stationarity surrogate | [D13-adaptive-nonlinear-gaussian.md](D13-adaptive-nonlinear-gaussian.md) |
| **D13a** | Exact zero-noise coordinatewise neural activations | `interval_potential`, `interval_activation` | Exact piecewise interval forest sum-product | [D13a-exact-interval-activations.md](D13a-exact-interval-activations.md) |
| **D14** | Total derivatives of an adaptive neural fixed point | `FixedPointDifferentiator`, `MeanTrainer`, `GaussianAmortizer` | Exact local implicit derivative at certified root | [D14-implicit-fixed-point-derivatives.md](D14-implicit-fixed-point-derivatives.md) |
| **D15** | Planning with hard Gaussian actuator bounds | `bounded_actions`, reactor box evaluator | Truncated-Gaussian moment projection | [D15-bounded-actuator-planning.md](D15-bounded-actuator-planning.md) |
| **D16** | Filtering two categorical timescales | `Hierarchy` two-clock categorical runtime | Exact two-rate joint boundary filter | [D16-two-timescale-filtering.md](D16-two-timescale-filtering.md) |
| **D17** | Committing to a categorical action after each reading | `ContingentPlanner`, `ContingentSearch` | Exact causal policy-tree expected preference loss | [D17-contingent-policy-trees.md](D17-contingent-policy-trees.md) |
| **D18** | Destination-softmax recurrence & shifted Jensen bound | Research comparison vs. shipped stick-breaking | Research bound (`test_destination_softmax_derivation.py`) | [D18-destination-softmax-recurrence.md](D18-destination-softmax-recurrence.md) |
| **D19** | Multi-parent categorical conditionals | `noisy_max`, `additive_logit` | `noisy_max` exact on trees; `additive_logit` Holder upper bound | [D19-multiparent-categorical.md](D19-multiparent-categorical.md) |
| **D20** | Multi-parent affine Gaussian conditionals & mixtures | `gaussian_affine`, `gaussian_affine_mixture` | `gaussian_affine` exact on trees; mixture uses D3 moment projection | [D20-multiparent-gaussian-affine.md](D20-multiparent-gaussian-affine.md) |
