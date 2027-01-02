# Mathematical Derivations

Formal message-passing, free-energy, differentiation, and globalization derivations extending [Koudahl et al. (Part I, arXiv:2306.08014)](https://biaslab.github.io/pdf/arxiv/2306.08014.pdf) and van de Laar et al. (Part II).

Every derivation document follows a uniform three-part structure:
1. **Plain-English Intuition** — the modeling question, geometric or variational insight, and architectural decision.
2. **Formal Derivation & Update Rules** — coordinates, message updates, Bethe/GFE ledger accounting, and numerical/rank invariants.
3. **Scope & Executable Anchors** — exact validity boundaries and test oracles verifying the mathematics in float32 and float64.

> [!NOTE]
> Identifier `D10` was retired during early recurrence exploration (a whole-model trajectory candidate superseded by local region analysis); the tables below index shipped derivations and research analyses.

## Shipped Engine Rules & Planners

These derivations specify the message rules, free-energy terms, outer solvers, implicit gradients, and specialized planners active in the `cffg` runtime.

| ID | Topic | Factor / Runtime Surface | Objective & Bound Contract | Document |
|---|---|---|---|---|
| **D1 / D1a** | Dynamics curiosity & changing transitions | `transition_mixture` (`P_SUBSTITUTION`), reset hazard | Exact next-step Dirichlet KL; optimistic latent-state bound | [D01-dynamics-curiosity.md](D01-dynamics-curiosity.md) |
| **D2** | Exponential-family natural-parameter contract | `gamma`, `beta`, `poisson_obs`, `bernoulli_obs` | Exact conjugate tree messages & Bethe free energy | [D02-exponential-family-contract.md](D02-exponential-family-contract.md) |
| **D3** | Gaussian mixtures, collapse rules & partial-goal chains | `gaussian_mixture(_linear)`, `Engine.plan`, `Engine.plan_hybrid` | Assumed-density moment match (no general bound); clique VFE upper-bounds $-\log p(y)$ | [D03-gaussian-mixtures.md](D03-gaussian-mixtures.md) |
| **D4** | Gaussian conjugate learning & precision VMP | `NIW`, `MNIW`, `SquareRootMNIW`, `gaussian_prec` | Exact mean-field VFE (`gaussian_prec`); between-trial EM rollover | [D04-gaussian-conjugate-learning.md](D04-gaussian-conjugate-learning.md) |
| **D5** | Hybrid GFE epistemics, joint categorical inputs, live preferences & LGSSM policy-independence | Hybrid `P_SUBSTITUTION`, discrete regime channel | Theorem (LGSSM constant) + bounded regime-channel GFE | [D05-hybrid-gfe-epistemics.md](D05-hybrid-gfe-epistemics.md) |
| **D6a** | In-graph VMP Dirichlet parameter edges & ledger | `dirichlet` + `MEAN_FIELD` likelihood | Exact naive mean-field VFE | [D06a-vmp-dirichlet-edges.md](D06a-vmp-dirichlet-edges.md) |
| **D6b** | Functional $\mu_3(A)$ message & importance sampling | `cffg.mu3_is.v1`, `prepare_mu3` | Self-normalized IS over Part II App. C.1 predictive | [D06b-functional-mu3.md](D06b-functional-mu3.md) |
| **D6c** | Conjugate $\mu_1(c)$ learned-goal message | Dirichlet goal prior + GFE composite | Exact conjugate Dirichlet update & shared KL ledger | [D06c-learned-goal-mu1.md](D06c-learned-goal-mu1.md) |
| **D6d** | Static nonlinear parameter inference with particles | `static_parameter_particles` | Finite-population SMC / Metropolis estimate | [D06d-static-parameter-particles.md](D06d-static-parameter-particles.md) |
| **D7** | Mixed-GFE outer stationarity & trust-region globalization | Coupled discrete/hybrid GFE outer solver | Certified first-order fixed-support stationarity | [D07-mixed-gfe-stationarity.md](D07-mixed-gfe-stationarity.md) |
| **D8** | Recurrent stick-breaking transitions via Pólya-Gamma VMP | `recurrence_link`, binary logistic trees | Jaakkola–Jordan / PG variational upper bound on VFE | [D08-polya-gamma-recurrence.md](D08-polya-gamma-recurrence.md) |
| **D9** | Structured categorical pair smoothing for recurrence | `recurrence_link` pair beliefs & PG learning | Exact pair belief on categorical trees; JJ drive bound | [D09-structured-categorical-recurrence.md](D09-structured-categorical-recurrence.md) |
| **D13** | Adaptive nonlinear Gaussian conditionals | `gaussian_nonlinear` (Taylor & sigma-point), directed chain | Frozen-chart conditional stationarity surrogate | [D13-adaptive-nonlinear-gaussian.md](D13-adaptive-nonlinear-gaussian.md) |
| **D13a** | Exact zero-noise coordinatewise neural activations | `interval_potential`, `interval_activation` | Exact piecewise interval-forest sum-product & BFE | [D13a-exact-interval-activations.md](D13a-exact-interval-activations.md) |
| **D14** | Total derivatives of an adaptive neural fixed point | `FixedPointDifferentiator`, `MeanTrainer`, `GaussianAmortizer` | Exact local implicit derivative at certified root | [D14-implicit-fixed-point-derivatives.md](D14-implicit-fixed-point-derivatives.md) |
| **D15** | Planning with hard Gaussian actuator bounds | `bounded_actions`, reactor box evaluator | Exact truncated-Gaussian conditioning on closed blocks | [D15-bounded-actuator-planning.md](D15-bounded-actuator-planning.md) |
| **D15a** | In-graph Gaussian interval expectation propagation | `gaussian_interval`, `gaussian_box`, `gaussian_range`, `gaussian_box_event`, `Engine.interval_command` | Scalar evidence and binary box projection (no general evidence bound) | [D15a-gaussian-interval-ep.md](D15a-gaussian-interval-ep.md) |
| **D16** | Filtering two categorical timescales | Two-rate `RollingAgent` and `Hierarchy` | Joint filter, seven-term BFE, delayed credit and conditional GFE | [D16-two-timescale-filtering.md](D16-two-timescale-filtering.md) |
| **D17** | Contingent categorical policy trees & causal search | `ContingentPlanner`, `ContingentSearch` | Exact causal policy-tree expected preference loss | [D17-contingent-policy-trees.md](D17-contingent-policy-trees.md) |
| **D19** | Multi-parent categorical conditionals | `noisy_max`, `additive_logit` | `noisy_max` exact on trees; `additive_logit` conditional Jensen upper bound | [D19-multiparent-categorical.md](D19-multiparent-categorical.md) |
| **D20** | Multi-parent affine Gaussian conditionals & mixtures | `gaussian_affine`, `gaussian_affine_mixture` | `gaussian_affine` exact on trees; mixture uses D3 moment projection | [D20-multiparent-gaussian-affine.md](D20-multiparent-gaussian-affine.md) |
| **D21** | Conditional tree MAP traceback & exact certification | `Engine.decode`, `RunResult.map_certificate` | Exact minimization & dyadic-rational verification of stored log factors on forests | [D21-tree-map.md](D21-tree-map.md) |
| **D26** | Action-dependent intervals | `TerminationGate`, `TickCursor` | Observed binary checks, applied stops, irregular rollover and zero evidence from deterministic expiry | [D26-action-intervals.md](D26-action-intervals.md) |

## Research & Boundary Analyses

These derivations evaluate alternative variational parameterizations and document formal counterexamples explaining why specific approximations were rejected or deferred in favor of the shipped runtime architecture.

| ID | Topic | Scope & Prototype Surface | Key Mathematical Finding | Document |
|---|---|---|---|---|
| **D11** | Pair-conditioned Gaussian recurrence regions | `tests/oracles/regime_pair.py` (negative result; `D9` remains runtime) | Local pair Gaussians cannot receive external source–state association across singleton ports | [D11-pair-conditioned-gaussian-recurrence.md](D11-pair-conditioned-gaussian-recurrence.md) |
| **D12** | Hybrid regime/state separators | [`solve_hybrid`](../architecture/arenas-and-hybrid.md#hybrid-separator-kernel) (`hybrid-regime-ec-v1`) | Regime-indexed Gaussian separators resolve `D11` twins; reflected-mixture counterexample bounds history merging | [D12-hybrid-separators.md](D12-hybrid-separators.md) |
| **D18** | Destination-softmax recurrence & shifted Jensen bound | Research comparison vs. `D8`/`D9` stick-breaking | Global quadratic bound blows up as $K/4$ under label splitting; shifted Jensen distorts strong drives $>200\times$ | [D18-destination-softmax-recurrence.md](D18-destination-softmax-recurrence.md) |
| **D23** | Bounded Gaussian histories | Public JAX prototype and independent enumeration in `tests/` | Forward KL bounds one reduction. A later fix can reverse the preferred action. | [D23-mode-banks.md](D23-mode-banks.md) |
| **D25** | Region accounting | Research bounds for `cwp-v9kp` and the [time roadmap](../architecture/time.md) | One-cut tree reduction preserves scale. A substituted predictive channel can require a belief-dependent objective. | [D25-region-accounting.md](D25-region-accounting.md) |
