# Known Limitations of the CFFG/LAIF Engine

Status: reviewed against the implemented library on 2026-09-22. "Hard" means
inherent to the mathematical framework (constrained Bethe free energy + message
passing + LAIF); finishing the roadmap does not remove it. "Soft" means a
current implementation, modeling, numerical, or scaling boundary that later
work could remove.

A *named approximation* is usable only with the narrower claim stated here. An
*unsupported feature* has no executable contract. A *known defect* is accepted
by some current code path but must not be treated as supported input or output.
Ticket closure by itself is not delivery evidence: tickets closed as "not
pursuing" describe research history, not production capability. The README
capability table is the entry map; this document qualifies its claims.

Failure attribution is diagnostic, not a repair or an accuracy certificate.
Ordinary and exact runs retain the first observed local failure; global checks
can report a reason without a known factor. Adaptive outer solves report
terminal local evidence when available; derivative-kernel failures and budget
exhaustion can still have unknown ownership. Rejected trial/shadow failures
are discarded after recovery. A trust-region collapse attributes its selected
trial only when every trial at that step was invalid, not whenever a rejected
trial happened to fail. This is attribution, not a full evaluation history. Agent
checkpoints omit these run-local records, so a restored cached unsuccessful
result can have `failure=None`; its `status` remains authoritative.

## Hard limitations

**H1. Bethe is an approximation on loopy graphs.** Stationary points of the BFE
equal fixed points of belief propagation, and that is exact only on trees. On
loopy graphs marginals are approximate, the iteration may not converge, may
oscillate, or may converge to a wrong fixed point — and there is no general
certificate telling you which happened. Damping and good schedules mitigate;
nothing eliminates. Every interesting agent model (loops through time, shared
parameters) is loopy.

`Engine.eig` scores one missing categorical sensor at a time on an acyclic
sum-product component. Both endpoints must represent categorical random
variables. The path must use ordinary BP factors or categorical equality.
Requests involving a loop, a continuous endpoint, max-product inference,
a parameter carrier, or a path through a constrained update such as VMP or
P-substitution raise an error. The supplied state carries the evidence from
branches off the path. After binding a reading, run inference to convergence
before scoring the other sensors.

**H2. The posterior family is bounded by the constraint vocabulary.** The
papers' mean-field and structured factorizations discard posterior correlations
across beads by construction. This runtime executes registered naive
mean-field combinations; arbitrary structured mean-field partitions and
general edge/node form constraints are unsupported, not implicit. Strongly
correlated or multimodal joint posteriors (explaining-away between factorized
variables, symmetric modes) cannot be represented, only projected onto the
chosen executable family. Richer constraints widen the mathematical family,
but each needs its own syntax, update, and ledger before the runtime can use it.

**H3. Fixed structure during inference.** Each engine works on one template
with a fixed graph, state count and factorization. Continual learning updates
its parameters. The host-side search in S6 can propose a different template
and compare both models on held-out observations.

**H4. Tabular representation → combinatorial state walls.** Discrete variables are
one-hot; joint states are Kronecker products. The T-maze is 4 positions × 2 reward
contexts = 8 states; every new orthogonal feature multiplies. A matrices are
|X|×|Z|, controlled transitions |Z|²×|U|. The tabular path has no representation learning or amortization: raw pixels,
audio, or text cannot be consumed without a
hand-built (or externally learned) discretization/featurization front-end. This is
tabular RL's scaling wall, inherited intact. Neural hybrid nodes (S5) can push it
back but change the free-energy semantics at the boundary.

The factored rollout builder reduces a transition from a flat
`U(K₁⋯Kₙ)²` table to the sum of its declared block-conditionals, but does not
make Cartesian products free. A declared coupling still creates a categorical
product edge and deterministic selector tables proportional to that product;
a joint sensor still stores `|X|×(K₁⋯Kₙ)`. Separate block rollover is an
explicit mean-field family and therefore cannot preserve posterior
correlations between blocks. Use a joint `BeliefBinding` when those
correlations are load-bearing, accepting its product-size boundary belief.

The default stationary factored transition-novelty declaration requires full
support. A changing transition can use a proper Dirichlet on a smaller,
immutable face. Its raw table and reset counts must agree on exact exclusions.
Installing counts requires every allowed concentration and its normalized mean to
remain positive and normal in the target dtype. A float32 subnormal can survive
storage and still flush to zero in XLA arithmetic. An unrepresentable face
raises an error. Excluded outcomes retain zero mass. Fixed transitions and
deterministic product couplings can also retain their structural zeros.

**H5. Planning is finite-horizon inference; policies are factorized.** LAIF's win
is linear-in-T policy inference, but T must be chosen, and a receding horizon is
myopic beyond it: payoffs more than T steps out exert zero pull. Further, the
control posterior factorizes per timestep (mean-field over u_t), so the agent
infers marginal action tendencies, not contingent plans ("if the cue says left,
go left" as a *policy tree*). Sophisticated-inference-style conditional planning
is outside this factorization; replanning every tick recovers much of it in
practice but is not the same object. The costly-cue behavioral tier makes this
boundary executable: the open-loop second-action marginal is not treated as a
conditional policy, while replanning after the cue chooses the indicated arm
and improves realized return over the BFE ablation. S4 provides a separate
causal search when callers need a conditional commitment.

**H6. Globalized GFE is still non-convex.** Part II §4.5 documents that the
naive fixed-point iteration can diverge, and its local Newton solve does not
coordinate a whole mixed graph. CFFG now globalizes that coupled outer residual
with a fixed-support trust-region method and reports root, nonroot stationary
merit, exhaustion, divergence, and infeasibility separately. A certified root
establishes first-order constrained stationarity on the active support under D7's
assumptions; it does not prove a local minimum, a global optimum, or correctness
of the Bethe approximation on a loopy graph. Initialization can therefore still
select a poor stationary point, as Part II Fig. 9's bimodal win histogram warns.

**H7. Conjugate learning assumes stationarity unless a transition declares a change model.**
Stationary learners accumulate evidence indefinitely. A transition learnable
with a reset hazard uses the D1a bounded approximation. It preserves the
one-event mixture mean and trace of covariance before projecting; repeated
projection can alter later predictions and raise or lower D1 novelty. An
inferred transition contributes a fractional-count power likelihood, whose
normalizer has no hidden-path evidence interpretation. Within one planning
window the forecast law is frozen. The environment's actual change frequency
and the behavioral value of this model require independent evaluation.
More generally, a misspecified model can accumulate high confidence in an
inaccurate prediction. Low evidence can indicate a poor fit.

The two-position, two-mode changing-corridor study stopped at its
pre-change readiness check in both preregistered development protocols.
At least 16 real probe visits and forecast parameter novelty at or below
0.08 nat on each of the last eight warmup ticks were required. The table
shows the maximum over those eight ticks. The two worlds share the same
physical trajectory before the scheduled change.

| Warmup protocol | Development seed | Probe visits | Stationary maximum (nat) | Changing maximum (nat) | Development cells passed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Alternating left/right | 19501 | 33 | 0.01476 | 0.08897 | 2/6 |
| Observed-position/mode acquisition | 19511 | 45 | 0.01114 | 0.14709 | 2/6 |
| Observed-position/mode acquisition | 19512 | 53 | 0.00948 | 0.05189 | 6/6 |

The changing learner with ordinary planning transitions had the same
warmup novelty as the changing learner with transition P-substitution.
The shared actions and observations determine both posteriors. On tick 126
of seed 19511 the probe stayed at the left endpoint, an outcome with
probability 0.08 under the unchanged environment. Its forecast novelty rose
from 0.0609 to 0.1471 nat at the next tick. All six formal seeds remained
sealed. Post-change prediction, information seeking, task success and
comparative compute therefore remain unmeasured. Cooper retained the
sustained-settling requirement and stopped this comparison. The frozen
development tapes and receipts are in `notes/changing-corridor-readiness`.
Ticket ctcp-qodi records the source versions and replay commands.

An offline replay of seed 19511 compared the stored forecasts with an exact
learner that keeps every possible time of the last reset. Both used the same
0.005 reset probability on every tick and saw the same 45 probe outcomes.
Immediately before the probe stayed put, the library gave that outcome a
2.51% chance. The exact learner gave it a 9.50% chance. At the next decision,
forecast novelty reached 0.14709 nat in the library and 0.08228 nat in the
exact learner. Both crossed the 0.08 ceiling on that tick alone in the final
eight. With a fixed movement rule, the exact learner peaked at 0.01114 nat
in that window. Compressing the reset histories into a single Beta distribution
amplified the spike. Retaining the full history still leaves this seed short
of readiness. The frequency of such spikes across trajectories remains unknown.
The [replay tool](../tools/changing_corridor_exact_replay.py) reproduces the
[128 pre-action forecasts](../notes/changing-corridor-readiness/v2/exact-replay-19511.json).

**H8. Factors must have tractable local expectations.** Every node needs its
average energy and entropy contributions computable (closed form, quadrature, or
low-variance sampling) for the FE ledger to be exact. Factors without that —
arbitrary black-box likelihoods, implicit simulators — can only enter through
approximating surrogates, which reintroduces exactly the shortcut-taking the
project forbids.

**H9. Latent-state identifiability.** Learned latent categories are only defined
up to permutation (and sometimes merging) — the engine may learn a perfectly
predictive A matrix whose state labels mean nothing to a human. Interpretability
of learned structure is not provided by the math; it comes from priors and
constraints the modeler adds.

## Soft limitations

The implemented surface includes discrete BP/VMP/GFE, linear Gaussian and
exponential-family inference, hard constraints and discrete MAP, assumed-density
hybrid and recurrent models, positive-noise nonlinear/neural Gaussian factors,
declared between-trial learning, current-schema persistence, rolling agents,
ordinary Colony batching, graph rendering, and compiled resource estimates.
The sections below state the exactness, objective, persistence, input, and scale
boundaries for those capabilities.

**S1. Message-rule coverage (the big one).** We have: BP/VMP for
Cat/Dirichlet/equality/δ/transition-mixture, GFE messages for the discrete
goal-observation composite, and BP for the linear-Gaussian family (gaussian,
gaussian_linear, Gaussian equality — cff-4e5z: Kalman-smoother parity, exact
continuous tree identity BFE = −log p(y)). Scalar exponential-family BP covers
Gamma–Poisson and Beta–Bernoulli conditioned-observation graphs. Between
converged runs, declared
NIW, MNIW, component-NIW, component-MNIW, and Pólya–Gamma weight learning covers
`gaussian`, `gaussian_linear`, `gaussian_mixture`, `gaussian_mixture_linear`,
and `recurrence_link`.
Endpoint-aware `moment_matching(factor, role, MomentProjection.GAUSSIAN)` is an
executable declaration for registered Gaussian factors, including the
positive-noise nonlinear and neural rules. It selects first and second moments
at one named factor endpoint; it is not a general EP constraint language. The
older factor-only `MOMENT_MATCHING` payload remains loadable so callers can
migrate it explicitly with a supplied endpoint and projection, but compilation
and diagram generation reject it rather than guessing. Supported declarations
are rendered and compiled; legacy declarations are neither.
Everything outside these named paths requires a separately selected derivation
or registration ticket. The following bullets mix delivered boundaries with
explicit gaps; present-tense executable claims, not ticket closure, distinguish
them. Epic cff-ahps records the finite integrated baseline and does not promise
that every gap below will be implemented:
- *Additional conjugate adapters* — Gamma precision and EF learning remain
  separate paths rather than `LearnableSpec` families. The rSLDS uses the
  generic hybrid pairings; other factor/family combinations need their own
  declared adapter and hostile-input contract.
- *Hybrid discrete–continuous (switching KF, mixture collapse)* — implemented
  by cff-pksr; the first place exact FE meets a necessary approximation
  (mixture entropy).
- *Nonlinear continuous factors* — `gaussian_nonlinear` supports positive-noise
  Gaussian conditionals with registered deterministic means, Taylor or fixed
  sigma-point approximations, and endpoint moment constraints. Its normalized
  frozen Gaussian Bethe energy has conditional stationarity only. The adaptive
  fixed point also enforces coefficient/cavity consistency; no stationarity of
  the total adaptive energy or bound on original nonlinear evidence is claimed.
  The full residual and finite energy change certify the returned point in a
  fixed reference chart, not its next update or a newly whitened chart. Difficult
  graphs may exhaust their budgets. Singular noise, invalid beliefs, and
  unrepresentable sigma-point spread fail explicitly; no ridge repairs them.
  Negative sites are permitted when combined beliefs remain proper. Full run
  control retains host authority; local updates, coordinate conversion, bounded
  Gaussian-only adaptive proposals and trust kernels support JIT. The proposal
  phase refreshes coefficients at every map and repeats the original host
  certificate before acceptance. Failed proposals consume the caller's budget
  before trust fallback; no global convergence or same-basin guarantee follows.
  Discrete/EF/functional plans do not use this proposal phase. Metrics are fixed
  within a solve but dynamic between solves; a changed layout/support/dtype or
  callback still needs a new kernel. Colony still controls adaptive runs per
  instance, not as one fully compiled batched control loop.
  Bounded startup can wait for numerically compatible partial inputs at
  neutral-at-entry, not-yet-admitted sites. Its sweeps consume `n_iters`; no
  approximation point, physical evaluation, finite energy or convergence is
  claimed while waiting. It cannot defer established sites or a loss of
  readiness after admission. Unresolved inputs exhaust truthfully with a
  pending factor diagnostic. Readiness has the stated D13 numerical-resolution
  band and conservatively refuses subnormal fallback entries; it is not an
  exact PSD/rank proof. Run-local admission does not change checkpoints.
  The reconstructed CSTR fixture in `tests/test_cstr_planning.py` distinguishes
  this missing-information failure from RK4 evaluations or sigma-point moments
  exceeding floating-point range. Its strict-update tests call sweeps without
  startup; fresh affine partial-goal chains now pass the dense Gaussian oracle.
  `examples/cstr_planning.py` supplies a separately declared supported candidate:
  past=0, horizon=2, nominal retained parameters, initial mean zero and
  P0=diag(.01,.001,1e-4,.1). Its normalized coordinates are concentration,
  temperature, additive concentration bias and coolant action. Current DATA
  is [-1/3,.2] (concentration .8 in raw model units, temperature 330 K).
  Zero concentration/action goals target .85 and 298.5 K, with variance
  diag(4e-4,1); current-observation variance is diag(1e-4,1e-4).
  Process covariance is Qp=diag(1e-4,4e-4,4e-6,.25). Both Taylor/sigma-point,
  f32/f64 and auto/flood have fresh and converged-warm checks at these defaults.
  The auto temperature-goal grid adds zero temperature targets (325 K), fixes
  other goal variances, and tests Qp multipliers {.01,1,100} crossed with
  temperature-goal variances {.01,1} in both methods/dtypes. These are enumerated
  cases, not an interval-wide guarantee. The 60-iteration budget uses
  tau=max(1e-6,64*eps) and actual finite FE-change/residual certificates in the
  solver's frozen chart. Independent affine conditioning and physical ODE
  comparisons are in `tests/test_cstr_envelope.py`; they do not make the
  nonlinear posterior exact.
  Physics evaluation clips initial concentration to [.1,1.6], temperature to
  [200,450] K and coolant to [275,322] K. Intermediate/final RK4 states are not
  clipped; the action belief is passed through unchanged. These are not hard
  [295,302] K actuator bounds. Larger priors/horizons, other observations or
  constants and closed-loop control performance require separate validation.
  The standalone D15 bounded decision accepts a closed, proper frozen Gaussian
  and finite static bounds. The input covariance must resolve as positive
  definite in the solve dtype after scaling each coordinate to unit variance.
  Unresolved input returns `INVALID_GAUSSIAN`. If lifting the conditioned
  covariance loses rank, the solve returns `NUMERICAL_FAILURE`. Both outcomes
  mask the command and scores. The dense entry point admits up to two constrained
  coordinates. Longer horizons require a model expressed as independent action
  marginals, each of width at most two. Only nuisance coordinates can be shared
  through the Gaussian state conditional. A connected H15 reactor box,
  non-Gaussian separator messages, adaptive relinearization and point clamps
  require different inference support. The bounded coolant example measures
  a two-command tracking fixture. Its tracking change does not establish a
  reactor reward or deadline improvement. Numerical quadrature can return a
  failure for sharply correlated, broad or nearly unit-mass pairs.
  The graph-backed evaluator requires a certified CPU directed-chain result
  issued by the declaration's compiled engine. Only interior nonterminal state
  legs can name commands. State coordinates are lifted around the frozen
  Taylor coefficients of that result. On the retained H2 initial window,
  conditioning increased the first coolant command by about 0.672 K and the
  absolute one-step concentration tracking error by about 0.00106 in physical
  concentration units. This example evaluates one common initial plant state.
  The original failed CSTR invocation was not retained; wide-prior tests are
  mechanism reproductions, not incident replay or a proven noise threshold.
  Automatic directed execution covers a single chain of constant-dimensional
  Taylor states on one CPU device, with a fixed Gaussian prior, one transition
  group and one linear DATA likelihood per state. Rows can have distinct
  parameters and noise. The model can omit observations at runtime and use
  partial goals. Declared learnables, interacting nonlinear factors,
  sigma-point methods and other topologies use the existing coupled route.
  Explicit schedules, fixed budgets without a tolerance and forced trust
  solves also use the existing execution paths. Directed inference builds its
  proposal on the host and verifies it against the compiled engine update and
  objective. The implicit differentiator independently checks its own JAX
  residual before admitting a returned state.
  The later retained native validation is separately reproduced by
  `tools/cstr_runtime_fixture.py` and `tools/benchmark_adaptive_runtime.py`:
  P4/H15, four RK4 substeps, true constants, P0=diag(1,1,1e-4,1),
  Q=Qp=diag(1e-5,1e-5,4e-6,.25), original emissions and tolerance 1e-6.
  The selected open-grid budget is 100; the source initial observation and
  labeled synthetic changes are not the missing historical closed-loop inputs.
  Linearization is the performance acceptance path. Sigma-point startup's
  `improper_tilt / tr1 / startup` failure remains separate and explicit.
  Cold compilation and compilation-warm, repeated-base plans must be reported
  separately, including changed-observation compilation behavior. The host
  controller's 7 ms uses a different numerical model and is not a parity oracle.
  Matched Apple M2 Max, Python 3.12.13, JAX/JAXlib 0.10.2 and identical frozen
  locks: repeated-base medians 36.9305→0.1059 s (348.8×); changed-observation
  medians 120.6778→0.1075 s (1122.3×). Two synthetic populated-history/preview
  cases measured 988.7× and 1117.0×, including binding and synchronization.
  Cold first-run time, including compilation, was 130.7154→26.4802 s (4.9×).
  All nine cases passed the unchanged certificates; maximum baseline-whitened
  mean/covariance differences were 2.72e-5/1.14e-6, normalized full-FE difference
  8.32e-8, and coolant mean difference 4.21e-6 K. No warm timed JIT compilation
  occurred, even with changed masks/preview. These are plan benchmarks, not a
  59-step closed-loop replay or a universal speed guarantee; 1600× was not reached.
  Zero noise, nonlinear GFE, and continuous-to-discrete means remain excluded.
- *Gaussian/continuous GFE messages* — RESOLVED as a position, 2026-07-12
  (cff-dfpi, DERIVATIONS.md D5): none will be added, and that is a theorem,
  not a gap. Additive-control linear-Gaussian models provably have
  policy-independent epistemic terms (Koudahl 2021; re-derived and pinned in
  `test_additive_lgssm_epistemics_constant_across_policies`), so a
  Gaussian-only GFE message family has nothing to express. Continuous
  epistemics live on the discrete regime/selector variables of hybrid
  models instead — see S1h. The fixed-goal exterior hybrid composite is
  executable; arbitrary interior, nonlinear, and Gaussian-only forms are not.
The registry architecture exists precisely so each of these lands as an isolated
contribution.

**S1a. Executable registration covers three single-arena bindings.**
`FactorKernel` (`cffg.kernels`, ARCHITECTURE 2e) binds scalar EF and ordinary
discrete BP/VMP and Gaussian factors, including external implementations. The discrete
binding requires a log-potential accessor for support, joint beliefs and
assignment scoring; it is not a sparse/combinatorial factor interface.
A registered Gaussian kernel declares one exterior DATA role. An interior
Gaussian equality can additionally observe a whole vector shared by ordinary
built-in Gaussian priors and affine conditionals. The compiler requires at
most one such observation per equality-connected variable. Distinct latent
variables can be observed at both ends of an affine factor. Partial-coordinate
or noisy measurements use an affine emission with positive-definite noise.
Nonlinear, hybrid and external endpoints have no interior-tap rule.
When the applied command is known and the preceding state remains uncertain,
an affine filter can place the command in the transition offset `b + B @ u`.
Whole-vector taps after execution suit records where every coordinate of
`[state; action]` is known. The hybrid learning recipe centers an input prior
on the known regressor with a small positive covariance. The outcome can
still move that regressor and alter the fitted coefficients. The exact
categorical selector gates component responsibilities independently.
[Continuous](../examples/continuous_control.py) · [Hybrid](../examples/hybrid_control.py)
Gaussian mean-field and nonlinear rules are not delivered by this interface. Structural
equality, hard constraints, Dirichlet parameter-edge composites, GFE
composites and multi-arena factors remain separate plans. Registration alone
does not add a new conjugate-learning rule or inference method.
The registration API itself is internal-unstable pre-1.0; only the
serialized `(impl, version)` manifest and its loud-failure guarantee are
stable now.

The [extension matrix](ARCHITECTURE.md#bounded-factor-extension-paths) documents
these separate owners and their accepted modes. Ownership checks and the existing
external-factor oracles protect the extension boundary; they do not establish a
new rule's mathematical validity, performance or production readiness. Runtime
callbacks remain trusted local code, not serialized model or checkpoint payloads.

**S1b. Gaussian numerics.** Rules do not require incoming precisions to be
invertible: improper/vacuous messages propagate exactly. Potentially singular
Schur systems use a Moore-Penrose limit whose numerical-rank cutoff scales with
dtype and matrix dimension; accepted proper beliefs use unregularized Cholesky
solves, so there is no deliberate ridge bias or unit-dependent information
floor. At working-precision rank boundaries, directions below that relative
cutoff are treated as unconstrained. Continuous δ-clamps are rejected by design: a Gaussian
observation is *conditioned into* its likelihood node (a huge-precision clamp
would diverge the differential-entropy ledger). Nonsymmetric, non-PD, or
non-finite beliefs make node/edge energy terms `+inf`; marginal readouts return
NaNs, and sufficient-statistic readouts also carry `proper=False` — deliberate
loudness, not a plausible negative covariance.

Exact-tree certification checks a fresh message recomputation at each entry's
own scale. It is not an accuracy guarantee for posterior moments or evidence.
Gaussian equality cavities exclude the recipient before summing; the older
total-minus-recipient arithmetic caused the retained PCGym first-order chain
to fail certification in float32. Restoring only that old rule reproduces the
reported residual of `0.0006103515625`; the current rule certifies without
changing certificate tolerances.

The three-dimensional, past-4/horizon-15 retained fixture and its constant-goal
horizon-150 scale variant are checked against independent dense conditioning
in both precisions (`tests/test_first_order_precision.py`). The retained
conditioned and fully unobserved cases require errors at most
`sqrt(finfo(dtype).eps)` in the uncertainty-scaled mean norm, relative
covariance spectral norm, and relative evidence weight
`abs(expm1(F_reference - F))`. For float32 the allowance is about 0.000345.
For the fully unobserved normalized tree the reference energy is exactly zero.
The reference reproduces covariance inversion before runtime casting. A separate
float64 solve of the stored messages isolates readout error.

These accuracy bounds apply to the tested parameters and horizons. Choose
`JAX_ENABLE_X64=1 uv run python experiment.py`, or set
`jax.config.update("jax_enable_x64", True)` **before constructing arrays**,
when tighter moment or evidence comparisons are needed.

The free-energy breakdown labels the fixed observation term `epistemic`
because it equals negative mutual information for a known channel. For
uncertain parameters, `parameter_aware_epistemic` also includes the model’s
parameter uncertainty. For a learned goal, the structural row and shared
Dirichlet row retain the stable accounting in D6c. The transition component
`optimistic_transition_information_bound` assumes the next state is
observable. Hybrid GFE rows carry the direction
`reported_gfe_lower_bounds_exact` under the mixture approximation described
in D5. A component value describes the state passed to the readout.

**S1c. Dynamics curiosity is an optimistic bound.** The GFE-TM composite
(cff-fk2u, `epistemic_b=True`; derivation in docs/DERIVATIONS.md D1) gives
transition learning an epistemic channel: the parameter-novelty term is
*exactly* the expected KL of the next Dirichlet update. Two honest limits:
(1) z' is latent, so the channel prices information as if the next state
were revealed — by data processing it upper-bounds the realizable gain
about B, tightly only when sensors pin the state down; (2) the fixed point
is solved over the joint (state, action) simplex, O((K·U)³) per composite
per sweep — fine at planning scale, a structure-exploitation ticket at
colony scale. Models containing the composite report GFE, not BFE (no
−log Z identity claimed). Because its substituted next-state edge is
interior, its outgoing message is the cavity `log q_w - mu_down`, and its
ledger contribution is the direct node-local G_tm from D1 Proposition 1;
downstream message couplings are not node energy.
Do not transfer that caveat to the ordinary goal-observation composite: its
channel is the realizable observation itself. The costly-cue sensor-quality
tier checks that its posterior MI and sensing probability weaken together as
observation noise rises, reaching the random-distractor posture at chance.

**S1d. Hybrid mixture inference is assumed-density; its BFE is a lower
bound.** The `gaussian_mixture(_linear)` collapse rules (cff-pksr,
DERIVATIONS.md D3) moment-match every Gaussian-edge mixture message to one
Gaussian — the IMM/ADF family of approximations, and the reason exact
switching-KF inference (exponential in T) stays tractable. Honest
accounting: (1) marginals are approximate away from single-node models —
the switching-KF tier measures the gap against exact enumeration and pins
it with headroom rather than pretending parity; (2) selector messages and
node energies, including the public responsibility-weighted learning
statistics, are exact *for the beliefs the engine holds*; the one-step public
predictive exposes both the conditional mixture components and the same
moment-matched Gaussian used by the forward message, not an exact multi-step
switching posterior; (3) the approximated ledger term is the interior Gaussian
edge entropy, which
scores the collapsed Gaussian — the max-entropy density for its moments —
so each +H is an over-estimate and the reported BFE *lower-bounds* the
mixture-Bethe value at the same moments (bound direction pinned in
`tests/test_mixg.py`). Same optimistic-bound reporting stance as S1c.
(4) Observed mixture outputs (regime-dependent emissions with a DATA port)
are rejected at compile time in v1 — route observations through a plain
`gaussian_linear` emission node; (5) rank-deficient per-regime backward
messages have no well-defined normalized collapse and fall back to vacuous.
The known-selector rolling agent carries a full Gaussian state after binding
the applied categorical selector. A persistent hidden regime would need a
joint regime/state boundary. For affine vector commands, the runtime owns
the effective transition offset `b + B @ applied` and requires its own blob.
Configure a separately parameterized filter source, such as the observation
model, when learning in that affine controller.
Full-rank A_s alone is not sufficient: each supported backward component must
inform every input direction. In the retained PCGym position/velocity model,
scalar position goals leave rank-one messages. The first action is exactly
unchanged between horizons 1 and 15 and when only the distant goal changes,
despite convergence and a changed terminal posterior/energy. This is a
planning limitation. In the two-step version, changing the final goal from 0
to 2 switches the exact first choice from action 0 (98.87%) to action 2
(97.02%). The converged solver gives action 0 78.69% in both cases.
At 15 steps the exact first choice stays the same for these goals. The
research comparison includes exact path enumeration and a Gaussian
approximation that recovers the two-step action switch but overstates the
15-step log evidence by 67.785 nats for final goal 2. `Engine.plan_hybrid` uses exact
inference for up to 64 supported paths with the default budgets. Above this
cutoff it uses paired variational inference when A and Q agree across live
actions within each step. Its variational score includes the joint entropy of adjacent action choices.
It recovers the two-step switch. The method can still miss dependence across
an intervening action. In the D3.6 example the best Markov approximation gives
opposite first and third pushes 50% probability against an exact 83.7%.
A width-three action clique recovers the exact 83.7% on this three-step
example. Width four also represents the full joint on any four-step chain.
Longer chains can retain dependencies beyond the chosen clique width.
Convergence establishes stationarity within the declared approximation.
At fixed dimensions a sweep scales linearly with horizon. The number of sweeps
depends on the model. The host solver exposes numerical range failures.

The planner requires a proper initial Gaussian, independent categorical
selectors, affine transitions with proper noise and Gaussian observation
goals. Exact mode enumerates all supported paths. Auto also uses exact
inference for switching matrices or covariances up to the chosen
`max_paths` (default 4,096) and raises above that cap. Path count bounds the
number of sequences. Wall time also depends on horizon and continuous
dimensions. The paired route admits the shared-dynamics
15-step example with 14,348,907 paths.
[Exact and approximate planning derivations](DERIVATIONS.md#d33-when-the-goal-specifies-only-position)
Numerical moment collapse checks its computed covariances and output, not just
the input precisions. If an admitted component calculation overflows or loses
propriety, it emits nonfinite messages and the run fails with local attribution;
an internal collapse safe-inverse placeholder is not a valid approximation. This differs
from the vacuous fallback for components not yet normalizable during
initialization. Component producers retain Schur rank evidence before matrix
reconstruction and test backward rank before forming a Gram matrix; a rounded
null direction is not accepted as information. Proper-input covariance-form
branches check their computed intermediates without imposing a global
condition-number cutoff. Backward numerical-rank tests use equilibrated
coordinates and can still classify unresolved near-dependencies as vacuous
(`tests/test_mixture_rank.py`). The unchanged retained float64 model now reaches
the declared-rule fixed point in 16 undamped sweeps: the first finite energy
appears at sweep 15. Its agreement with the independent approximate-rule
oracle is not an exact-posterior or useful-planning claim. No automatic retry
or extra covariance floor is introduced.

Float32 convergence does not imply float64-level posterior accuracy. Selector
updates, node-energy weights and learning responsibilities now share centered
relative evidence for proper Gaussian inputs; the retained three-step test no
longer allows error from subtracting large common Gaussian constants. Improper
inputs whose combined joint is integrable retain the canonical joint formula
and its potential cancellation. No general condition-number or posterior-error
certificate is supplied. Extremely scaled but finite inputs can still overflow
the whitened evidence system; this is reported as invalid evidence, not repaired
by a floor or accepted as a finite posterior. These numerical changes do not
repair the partial-goal planning limitation above.

Default raw Gaussian statistics can round different conditional variances
to the same second moment. Declared NIW, ordinary MNIW and component MNIW
consume centered statistics. Default MNIW families store dense coefficient
precision. With two unit-variance predictors at 2²⁷ and identity prior,
rounding the updated diagonal loses the precision of their difference.
The dense centered fold raises before committing. The opt-in square-root
families retain that contrast at 4, and at 6 within 4 × 10⁻¹⁵ after
checkpoint recovery and a second update. A dense float64 accessor still
fails on that example. The root can itself become numerically rank
deficient, particularly when stored in float32. Raw second moments and
legacy checkpoints cannot recover information lost before conversion.

The mixed learner carries a second word for means, counts and Gaussian scale
in the caller's dtype. In the translated float32 test (1,024 observations at
10001, starting mean 10000), uninterrupted learning yields a scale of
950.200012 against 950.2 analytically. Reloading an exact checkpoint after
every observation reproduces the same state. Reloading the compact format
each time gives 1154.7771, a 21.53% error. Reloading every 128 observations
in this case gives 949.9255, a 0.029% error. Saving alone has no effect on
later updates. Choose exact checkpoints when restart frequency or a future
decision makes the discarded precision material. Two finite words also
have a finite range. The declared `component_niw` family uses a separate
float64 host accumulator.

A compiled component merge can report `NUMERICAL_RANGE` at ordinary scales.
For example, a scalar donor with prior mean 1, mean weight 2 and scale 1
receives one point at zero. The stored two-word approximations to its mean
2/3 and scale 5/3 imply tiny nonzero changes to a receiver centered at
zero with unit weight and scale. In float32 the exact mean transfer is
about −8.88 × 10⁻¹⁶. The device guard checks the estimated arithmetic error
against both the resulting value and the change. A host caller can retry
that pair with `propose_merge_exact`, then apply its usual score. This retry
synchronizes the selected rows and can still refuse an unrepresentable
posterior.

The finite parameter bank in `cffg.finite_hypotheses` sums normalized
conditional likelihoods over its declared candidates. Exactness applies to
that discrete model and the supplied predictions. A continuous parameter
posterior needs a justified approximation, and moving or jittering candidates
requires a separate inference rule. The Gaussian update takes one complete
reading or an explicitly missing row. Correlated readings need a joint
likelihood or the correct sequential conditional densities.

The continuous static particle implementation in
`cffg.static_parameter_particles` supports independent beta priors on finite
intervals and a registered, deterministic Gaussian conditional with known
covariance. The posterior and single-run evidence are finite-population
estimates. Sensor ambiguities persist and low effective sample size can
require more particles. Each fixed Metropolis move replays all readings.
An arithmetic overflow or a parameter that rounds onto a bound rejects
initialization or leaves the last committed update intact. This can occur
with a prior concentrated very close to an interval endpoint. The Gaussian
conditional has positive density throughout the target's support.

**S1e. Gaussian parameter learning is EM-rollover; flooding VMP is not
strictly monotone.** Continuous conjugate learning (cff-7c5o, DERIVATIONS.md
D4) has two honest edges. (1) NIW/MNIW updates run *between* trials from
node-belief sufficient statistics, rolling the expected natural parameters
(mean, E[W] = νΨ⁻¹) into the next trial — empirical-Bayes EM, the exact
mirror of the Dirichlet count loop. Messages built from E[W] are the VMP
geometric-mean messages, but the x-dependent trace term that would feed
*parameter* uncertainty into *state* inference (inflated effective noise) is
deferred; in-loop parameter uncertainty exists today only where it is exactly
tractable — `gaussian_prec`'s Gamma-precision edge. `accumulate` adds an
independent trial to the current posterior; `replace` recomputes one sequence
coordinate from the immutable initial prior. Neither operation turns point-
parameter inference into full joint VB. Generic registration also supports
component-NIW/`gaussian_mixture`, component-MNIW/`gaussian_mixture_linear` and
PG-weights/`recurrence_link`. A missing downstream sensor can leave a valid
dynamics prediction and valid local statistics. Skip such records and
goal-conditioned plans when accumulating observed transitions. Exact-zero
mixture responsibilities retain the component prior. Exact-zero structured
recurrence exposure likewise retains the source/stick prior. The recurrence
posterior keeps source-regime, stick,
and augmented drive-coordinate axes. Gamma precision and external EF-kernel
adapters remain outside the declared-learning registry. (2) "VMP monotonically
decreases free energy" holds for sequential coordinate updates; this engine
floods (Jacobi), which converges to the same fixed point but can take
bounded non-monotone steps on multi-node models (measured ≈4e-3 nats at
damp 0.5, ≈0.2 undamped; single-node flooding is monotone to machine
precision — both pinned in `tests/test_gauss_vmp.py`). The mean-field ledger
itself is exact: BFE at the `gaussian_prec` fixed point equals −log evidence
by quadrature to 1e-6.

**S1f. Constraint factors and min-sum: exact but bounded envelope.** The
constraint library (cff-e8zk) computes all messages AND Bethe node energies
exactly by combinatorial DP (never materializing the K^n potential), so
sum-mode BFE = −log Z holds even through indicator factors. The envelope:
`alldifferent` is capped at n, K ≤ 10 at compile (the bitmask-permanent DP;
larger instances need Huang–Jebara approximate messages, arXiv:0908.1769 —
a follow-up, and it would make that node's ledger term approximate).
Min-sum (`semiring="max"`) is discrete-only in v1 (VMP/GFE/Gaussian/EF/
hybrid groups reject it) and reports `Engine.objective` — an exact
−log f(x̂) at the decoded assignment — while `bfe` deliberately raises: an
objective value is not a free energy. Max-product on loopy graphs keeps BP's
usual caveat (exact on trees — the pinned Viterbi identity; on loops, exact
for unique-MAP bipartite matching per Bayati–Shah–Sharma, otherwise a
heuristic that decimation, `cffg.csp.decimate`, drives to feasibility).

**S1g. Long receding-horizon plans: measured envelope (2026-07-09).** On a
60-state aliased-corridor planning stack, GFE planning beat a QMDP baseline
(0.79 vs 0.64 success, median 13 vs 19 steps) at horizons 5–20 with
per-env-step planning time growing roughly linearly (0.6 s at H=5 → 1.9 s
at H=20, sweep-dominated), but success *dropped* to 0.57 at H=25 (2.5 s per
step). The degradation is DIAGNOSED: pure under-convergence — messages
travel ~one slice per sweep, and a fixed 120-sweep budget leaves the H=25
control posterior at residual 5.5 (vs 4.9e-4 at 400 sweeps). Fixes are
mechanical, not research: depth-aware/tol-driven sweep budgets in the agent
loop plus warm-started replanning (cff-5edo). Related measured limits:
on an M2 Max CPU (x64, JAX 0.10.2), the ordinary public-API benchmark
uses 32 distinct Hallway priors and 60 damped sweeps. From `51ae6a7` to
`8ae5bdb`, warm Colony time fell from 9.550 to 2.568 s and 32 sequential
Engine runs from 6.430 to 2.466 s. Colony reached 0.96× the throughput of
the compiled sequential runs, below the 8× target. The compiled group made
15 device submissions at both one and 60 sweeps. These medians use one warmup
and three repetitions per arm (`tools/benchmark_ordinary_iteration.py`).
The historical 1.54× CPU ratio used a handwritten batched sweep on a GFE graph. Exact-eligible colony members use
standalone propagation and certification per instance; this preserves exact
schedule semantics but does not yet provide vectorized exact execution.
The default mixed-GFE controller runs per instance. The optional
`outer_solver="compiled_trust_region"` batches deterministic GFE members
with matching chart layouts and support. The host handles hardening and root
certification. A support change or invalid auxiliary proposal can return the
remaining iterations to the host. Adaptive Gaussian and functional solves retain
their existing controllers. On a CPU/float64 32-member T-maze batch with a
10-step trust budget, the first host/compiled calls took 10.9/17.4 s and
the repeated calls took 2.58/0.50 s. Process peak RSS was 865/1,369 MiB.
Those measurements cover one first and one repeat call per mode. The GFE-TM curiosity composite
costs ~4× a plain act() in every slice and its novelty channel outcompetes
the goal channel while counts are near-uniform. After the cff-hp3y cavity and
ledger repair, the like-for-like 25-episode Hallway rerun scored 0.16 success
and 2.650 visitation-weighted transition KL versus 0.76 and 2.534 for the
learn-only/no-curiosity arm: the unannealed channel bought neither task return
nor faster early learning in that setting. Annealing or disabling it is
cff-2gev.
Until cff-5edo lands, require `RunStatus.CONVERGED` and inspect both FE and
message-delta traces before trusting a plan deeper than ~20 slices.
(Small-sample numbers: 14 episodes per horizon —
direction is reliable, third digits are not.)

**S1h. Continuous epistemics are discrete-channelled; the regime channel is
a declared optimistic bound.** The cff-dfpi position (DERIVATIONS.md D5,
2026-07-12): purposeful exploration in continuous/hybrid models comes from
P-substitution on *hybrid mixture* composites, never from Gaussian-only GFE
messages — additive-control linear-Gaussian epistemics are provably
policy-independent (Koudahl 2021, re-derived as D5 Prop. 5), so "make the
uncertainty discrete" (regimes, sensor choices, operating modes) is the
supported modelling recipe, matching Collis et al. 2024. Honest edges:
(1) the regime channel I(x;s) needs a Gaussian-mixture entropy and is scored
with the D3 moment-matched collapse — an upper bound on the entropy, so the
scored information gain over-states the exact channel (measured 1.86 nats
scored vs log 2 realizable on well-separated regimes) and the reported GFE
lower-bounds the exact substituted objective, the same optimism family as
S1c/S1d; the exact channel's H[q(s)] ≤ log K cap and a two-sided sandwich
are computed as diagnostics (bound directions pinned by quadrature in
`tests/test_hybrid_epistemics.py`). (2) The per-regime state channel
I(x;z|s) and the goal cross-entropy are exact. (3) Nonlinear observation
maps and heteroscedastic noise remain out of closed form by nature (H8);
regime mixtures are their tractable discretization. (4) v1 scope solves the
substituted fixed point over the regime simplex only — continuous edges keep
their D3 BP/collapse messages (full coupled stationarity would let the
epistemic term push per-regime state beliefs toward wishful separation;
excluded until derived and tested). The engine supports only an exterior
substituted output facing a fixed Gaussian goal. Interior predictive cavities,
learned Gaussian goals, and Prop. 6 parameter novelty remain follow-up work.

**S1i. Recurrent logistic transitions use a structured categorical belief and
a declared JJ bound.** A
`recurrence_link` represents `p(z_t | z_{t-1}, x_t)` with `K - 1`
source-specific stick-breaking logits for each previous regime. Its
Pólya–Gamma auxiliary is replaced by the coordinate-optimal mean-field
factor, equivalently the Jaakkola–Jordan lower bound on expected log
transition probability. The reported recurrence VFE therefore upper-bounds
the exact-transition variational VFE at the same Gaussian belief; dense
one-dimensional quadrature measures this gap in
`tests/test_recurrence_link.py`. D9 preserves the source/destination pair and
uses it for categorical and Gaussian messages plus the pair-region entropy.
Fixed coefficients support any validated ordered binary destination tree in
ordinary sum mode. Gate visits can couple regime labels to the drive. An
uncertain drive therefore admits both a PG/JJ gap and a posterior
factorization gap even on a single transition. The constant-logit case admits
exact finite enumeration. The PG update supports independent, source-tied and partially shared gate
coefficients on a declared binary tree. The coefficient posterior is Gaussian
in natural form, with literal zero increments for unvisited gates. Installing
point means for the next trial omits coefficient uncertainty from the ensuing
transition messages. P-substitution and max-product on recurrence factors
remain unsupported. A legacy learning checkpoint without recoverable D9
identity or a compatible canonical source-specific layout cannot be restored.
On a compiler-classified acyclic ordinary categorical component, this is exact
sum-product for the bounded transition tables. On a categorical loop, the
same time-local rules are Bethe pseudomarginals and do not define one exact
path posterior. The remaining factorization separates the categorical path
from the Gaussian drive and PG auxiliaries, so a strongly coupled or
multimodal joint posterior can remain inaccurate even when the coordinate
residual converges. D11 evaluates a pair-conditioned Gaussian candidate with
explicit moment consistency and rejects it as a sufficient repair: separate
source and drive boundaries lose association inferred by external switching
factors even when the local JJ bound is exact. D12 derives hybrid regime/state
separators that repair that association loss in a NumPy research experiment,
not in the production engine. Its production chain was later closed as "not
pursuing"; the closed cff-ffsg, cff-f3jz, and cff-ulbz tickets did not land their
acceptance criteria on this branch. D12 keeps one conditional Gaussian per
regime at a boundary; histories sharing that regime can remain multimodal. Its
temporal reflected-mixture example has
exact JJ factors and zero EC residual yet opposite exact learning biases that
the approximation returns as zero. This is not an exact source-learning
guarantee. Destination-selected affine dynamics, declared hybrid ownership,
and stationary ordinary adapters define its accepted scope; cutting an
externally inferred regime/state association into two singleton ports is
unsupported. The candidate's JJ energy
upper-bounds the literal-factor EC energy at the same feasible region beliefs,
but neither has a general bound against true negative log evidence. It does
not establish source recovery, Gaussian trajectory exactness, or a
horizon-independent convergence budget. Its signed Gaussian messages would also
require compatible boundary consumers (cff-f3jz and cff-ulbz). The NumPy D12
experiment solves held auxiliaries and requires proper forward initialization;
it is derivation evidence, not an importable inference capability or current
production promise. The executable recurrence path remains D9.

The current v1 requires equal regime cardinalities
`K >= 2`, a proper Gaussian drive, finite fixed
`weights[K,K-1,d]`/`offsets[K,K-1]`, and sum-product semantics. Between-trial
PG learning accumulates the same structured pair-derived at-risk and
signed-success masses as the Gaussian drive message into independent Gaussian
posteriors for `[weight; offset]`. It rolls only posterior means into the next
inference state. Thus weight uncertainty does not enter recurrence messages or
the next PG coordinate; this is empirical-Bayes variational EM, not full joint
VB over weights and auxiliaries. The pair is derived from the current state
rather than independently serialized. Learned recurrence checkpoints identify
the D9 structured-pair statistic, factor/source ownership, dtype, shapes, and
exact-value digests.
Pre-manifest D8 and early unidentified D9 posterior arrays share the same keys
and shapes, so both are conservatively rejected instead of silently resumed.
Alpha CFFGZ loading accepts only the current schema. Older model-only bundles
are rejected, and missing learning history is never inferred from point values.
The stable compatibility floor is the first stable bundle writer. All alpha
imports are best effort, including alpha schema 2. The first stable release
must supply reference archives from its actual writer.
Flooding and mixed scheduling solve the same coordinates,
but neither guarantees monotone progress on every loopy hybrid graph.

D18 derives a separate destination-softmax bound for factorized source
and destination beliefs. In its 32-label replicated example, the source
probability is 0.000335 under the quadratic bound and 0.40744 under the
quadrature reference. D18.6’s shifted Jensen bound gives 0.37754 for
2, 4 and 32 replicated labels. At four times the drive amplitude it gives
0.000335 against the exact 0.07050. Both are research bounds. The shipped recurrence uses stick-breaking gates.

All declared-learning families supply versioned persistent-state
descriptors. The generic checkpoint inventory describes immutable priors and
current posteriors, but flat `Learnables` checkpoints restore only posteriors;
they retain the caller's destination priors. Schema-2 CFFGZ bundles store both
complete states and resume a later trial at a
committed learning boundary. Fit exports retain that coordinate's original
priors and current posteriors; they do not resume an outer fitting loop at its
interrupted iteration. They do not store inference messages, solver
progress, executing agent or hierarchy state, PRNG streams, or optimizer state.
Use the corresponding runtime checkpoint API for mid-run continuation.
For the two-level categorical filter, `Hierarchy.save_bundle` writes a
hierarchy archive containing both models, the clocks, the joint boundary
and any pending child goal counts. Load it with `Hierarchy.load_bundle`.
The four unchanged nonrecurrence families
have deterministic legacy posterior migration; unidentified recurrence
posteriors have none.
Compact plate composition supports bonds between declared host ports.
Bonding a generated copy port or Broadcast hub requires `expand_plates` on
that operand first. Built-in factors compile directly to slot addresses.
A model with a third-party parameter packer or configuration callback may
also allocate concrete graph records for that callback. Compiled state,
parameter arrays and public named slot tables still grow with copy count.

The recurrence learning readout carries the Gaussian covariance computed
directly from precision; it does not reconstruct covariance as
`second - mean @ mean.T`. After a scale-relative symmetry and PSD check it uses
an exactly symmetrized covariance for the PG statistics. Material asymmetry,
negative eigenvalues, non-finite moments, and a mean outer product that
overflows the dtype remain loud failures. Factor-local diagnostics report the
failed predicate and dtype-scaled tolerance, but they do not repair or relax an
invalid belief.

The end-to-end `cffg.models.rslds` helpers preserve these same approximation
boundaries. `RSLDSLearning.update` accumulates initial-regime, per-regime
dynamics, and recurrence evidence across distinct trials; calling it again on
one sequence would count that sequence again. `fit_rslds` is the separate
one-sequence cadence: each outer coordinate starts from immutable priors,
atomically replaces the declared initial-regime, component-MNIW dynamics, PG
recurrence, and tied-emission posteriors, and writes all point estimates into
a fresh state. The compatibility facade keeps emission fixed; applications
that learn it across distinct trials use the same four declarations through
`Learnables`. Neither cadence learns the continuous initial-state mean or
covariance, which remain initializer outputs. Neither cadence carries parameter
uncertainty into the next hidden-state solve, so both remain empirical-Bayes
variational EM rather than joint VB.

The PCA/transition-pair initializer fixes one observation-derived coordinate
system and regime order, but those choices are not scientifically identifiable:
another affine latent representation or label permutation can describe the
same observed process. Recovery numbers therefore require post-fit affine and
label alignment and do not establish uniquely recovered physical parameters.
The authoritative outer residual is a fixed-point diagnostic over the
normalized potentials and point parameters installed into the next solve, not
a derived scalar variational objective. The historical posterior/reporting
snapshot and an observation-derived transition-function residual remain
diagnostic only. A finite outer budget stays `budget_exhausted`, even when each
inner engine run converged and the returned point parameters are useful.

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

[Registered settings](../tools/rslds_topology_protocol.json) ·
[Paired results and per-seed differences](../notes/rslds-topology-comparison/campaign.json) ·
[Full receipts, input arrays, work, phase times and particle replicates](../notes/rslds-topology-comparison/receipts.zip)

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

**S1j. Schedules: measured envelope (cff-d56d, revised 2026-07-27 after
review).** Two-pass schedules make tree and chain inference O(E) with
exact marginals and FE; loopy pure BP gets colored Gauss–Seidel sweeps;
models with iterative structures get block-phased mixed scheduling. Only δ
form constraints and models with nothing schedulable still flood (plus any
run with `damp>0` on an otherwise-exact model). Live matched-shape
reference (same machine, same timing protocol, M2 Max CPU/x64,
`uv sync --group bench` for the reference library; the benchmark asserts
posterior parity against the reference smoother, so both engines provably
solve the same model): hostile K=2 chains run status-bearing at 13-23x the
reference smoother through T=256 (kernel 9-13x; flooding was
1,400-6,500x) — the reference denominator is 14-40 µs, so a few µs of
run-to-run jitter swings that ratio several x; ordinary K=8 chains at
7-8x; LGSSM d=4/m=2 at 15-18x (kernel 13-17x). That straddles the
original 20x envelope with little margin. These July measurements used
the generic scheduled executor. The earlier recorded
minimal-output reference (0.0171-0.0198 ms at T=256) projected only the
requested smoother output inside JIT (and supplied precomputed HMM
likelihoods), allowing XLA to eliminate the rest of the posterior work; it
is ~1.5-2x faster and remains a useful strict kernel ceiling, but it is a
different output contract rather than machine variance. Honest residuals:
the exact certificate is elementwise,
`max(|new-old| / (1+|old|)) <= 64 eps`, so neither graph depth nor an
unrelated large-magnitude block can widen it. Gaussian readouts now group
same-dimension edges and allow a named subset. Quoted inference timings
above retain their original output contracts. The HMM slice lowering covers
one square transition and emission of the same cardinality with a ternary
equality in the recognized port order. Rectangular emissions, max-product,
other phase groupings, and Gaussian chains use the generic schedule.
On the M2 Max CPU in x64, the T=256, K=2 fused kernel took 0.263 ms
for all 4,100 message values, compared with 0.705 ms for the generic
kernel. The strict smoother took 0.0186 ms and the full-posterior smoother
0.0454 ms. The public CFFG solve including certification took 0.592 ms.
These are medians of 40 synchronized calls after 20 warmups.

Run `uv run --group bench python tools/benchmark_hmm_scan.py --output FILE`
to compare both propagation kernels and the two live Dynamax references.

**S2. Importance-sampling noise in parameter messages.** The message to A is a
non-conjugate log-message evaluated by importance sampling; variance grows with
column dimensionality. CFFG fixes particles within an inference attempt, so its
trace is deterministic conditional on the key; independently refreshed policy
score epochs still vary and therefore support burn-in averaging. Low ESS is
reported as budget exhaustion rather than silently accepted. Better estimators
(Laplace approximation of the message, quadrature, reparameterized control
variates) are incremental research that would directly improve learning
stability. Colony runs functional `mu3` through the host controller once per
member. Keys, particle sets and outcomes are member-local. Large populations
therefore pay for one sampling allocation and solve per member.
`RollingAgent` supports one functional evaluator lifecycle with explicit keys,
fixed epochs, loud status, posterior rollover, and exact checkpoint replay.
Its default `learn_a` workflow remains an analytic Dirichlet-moment
approximation; only a planning template whose serialized constraints compile
to `cffg.mu3_is.v1` is evidence that `mu3(A)` ran. The agent does not average
multiple refreshed policy-score epochs automatically: callers may explicitly
refresh, while `Engine.score_mu3_epochs` remains the averaging API. Arbitrary
stochastic factor families and vectorized stochastic solves remain future work.

Fixed mu3 particles must contain finite, nonnegative probabilities. Preparation,
the importance rule, and checkpoint restore require each outcome column to sum
to one within 128 machine epsilons of the particle dtype. Exact zeros are valid.
A malformed particle makes its entire importance update diverge.

The agent's fixed-memory trial loop likewise uses separate immutable planning
and filtering templates. It does not mutate the paper's literal graph when an
observation changes from a planning constraint to data. A two-state, two-action,
fixed-A oracle proves the two-window transformation for two consecutive steps
with one joint categorical boundary: literal before/after snapshots,
independent action and filter enumeration, exact-zero rollover, float32, and
the derived past-evidence ledger offset are executable checks. This does not
generalize the equivalence to mean-field, continuous, hybrid, hierarchical,
learned-parameter, or arbitrary loopy boundaries; those retain only the named
two-window implementation claim until they receive their own oracle.

**S3. Deep temporal / hierarchical models.** The exact two-level categorical
filter supports a fixed number of fast ticks per slow transition, including
partially observed trajectories. With `R` regimes, `X` fast states and `O`
possible observations, a dense fast tick takes `O(R X² + O X)` work. The
second term accounts for the emission entropy used for missing readings.
The slow rollover takes `O(R² X)` work. The joint regime/state messages and
conditional path moments occupy `O(R X)` entries. Accumulating the fast and
slow transition statistics requires another `R X² + R²` entries. These sizes
are independent of the number of elapsed ticks. Continuous levels,
event-triggered durations, discovery of
spatial regions, and sparse motion between uncertain neighboring cells are
outside this schedule. See DERIVATIONS D16.

**S4. Contingent planning.** A separate finite categorical policy template
can precommit through one or two future observations. Its objective is
physically expected negative log preference, with an ordinary tree Bethe
ledger (DERIVATIONS D17). The original H5 action-marginal LAIF objective
retains its factorization. Inputs must provide proper causal observation
kernels and finite preferences in [0, 1]. A zero preference at a reached
history excludes that policy. An observation history of zero physical mass
has zero cost and no executable action.

The host `ContingentSearch` accepts a categorical controlled hidden-state
model with up to six reading layers. It returns the D17 MAP commitment and
its physical expected loss at zero pruning tolerance. Every action expansion
consumes the modeler's `max_nodes` budget. Dense, fully reachable trees can
exhaust that budget. A positive `prune_prob_tol` can leave branches open and
their upper loss bound infinite. A partial policy makes no feasibility claim
for a skipped branch with a hard exclusion. The actual conditioned belief
is retained there for `replan_from`. The host search has no serialized
prefix tables or full-policy Gibbs readout.

With a constant branching factor `B` and `A` actions per stage, depth two
has `1+B+B²` histories. The largest prefix has `A³` states, and each
last-stage copy-and-append transition is stored as a dense `A³ × A²` CPT.
Construction defaults to at most 256 histories and 1,000,000 scalar CPT
entries counted over factor instances. That entry limit permits at most
4 MB of float32 or 8 MB of float64 CPT payload before sharing. Template
text, compiler working memory, file headers and runtime buffers add to it.
Greater depth requires a different scale contract. The solver uses arena
precision for joint MAP and has no guarantee of resolving sub-ulp policy
differences. A positive source mass below working precision or a positive
weighted cost that rounds to zero during construction raises an error.

**Exact interval activations.** D13a admits fixed coordinatewise invertible
two-slope maps on product interval potentials, within an interval-only
sum-product forest. Working parameter blobs are fixed per instance, and
external DATA binds interval likelihoods. Point evidence, coupled coordinates,
cycles, zero slopes and bridges to Gaussian messages require other
representations. There is no parameter-learning rule for the exact factor.
The interval-count limit applies per coordinate and per materialized message.
Crossed knots can split cells, and intersecting a prior with a likelihood can
increase the count again. A failed update leaves the caller's complete state
available. Improper evidence and a zero-volume event have different results.
Positive-noise neural factors continue to use D13.

**S5. Neural Gaussian means and recognition.** Dense neural means now enter
positive-noise Gaussian conditionals through Taylor linearization or fixed
sigma points (DERIVATIONS D13). Their labeled frozen Gaussian Bethe terms
claim conditional stationarity only. Rebuilding coefficients as cavities
change adds a fixed-point consistency condition; the resulting adaptive root
need not make the total reported energy stationary, and that energy has no
established nonlinear evidence bound. Exact zero noise remains cff-u06e;
arbitrary nonlinear P-substitution and Gaussian-only GFE are unsupported.

Point training for registered physical and neural means differentiates the
complete adaptive root and approximate ledger under a local isolated
differentiable-root assumption (D14). Root and
original-adjoint residual checks detect failed or exhausted numerical solves;
they do not prove nonsingularity in every direction, global uniqueness or a
minimum. Stochastic mu3 and discrete point-mass decisions are rejected.
Adam continuation is deterministic and full-batch; it binds the original
training initialization and data. It does not provide weight uncertainty,
minibatch scheduling or conjugate posterior learning. Each changed weight vector
still requires a forward solve, a fresh root certificate and an adjoint solve.
The first step also pays the compilation cost of those derivative programs.

A converged step can have a zero gradient for every value of a physical
constant. For example, a temperature reading at zero elapsed time carries no
information about the cooling rate. The trainer reports a point estimate and
Adam moments. The separate finite parameter bank computes posterior weights
over the supplied candidates using their declared likelihoods.

The learned initializer is an affine recognition output layer over declared
polynomial features of scalar Gaussian observations. It predicts Gaussian
messages only, requires proper proposed beliefs without clipping, and leaves
final certification to the normal solver. The bounded paired benchmark
checks matching roots and a positive work-reduction confidence interval;
there is no universal speedup or same-root theorem for multiple-root models.
This deterministic API has no particles or importance sampling.

**S6. Scope of structural search.** The host can try the supplied mixture
and affine edits or replay an externally proposed edit or fragment. Each
candidate explains the same held-out data through an ordinary Bethe ledger.
Loops use the Bethe approximation, and constraints such as mean-field
factorization can also affect evidence accuracy on trees. A high score
can reflect noisy data, parameter error or a poor model structure. The
threshold only requests a comparison of the proposed alternatives. Their
ranking uses the evaluation partition for selection. A claim about future
performance requires independently reserved data.

**S7. Scale engineering.** Sparse A/B matrices, factored transition tensors,
GPU-resident arenas, incremental recompilation, smarter (residual) schedules —
ordinary optimization work, unbounded appetite.
Nested plates compile to concrete slot and parameter arrays. Memory for those
arrays grows with the product of the active dimensions. An agent declaration
belongs on the outer model. An outer bond can use an inner Broadcast hub or
a surviving boundary port. A Broadcast connects its copies through a balanced
tree of equality factors. Doubling the number of copies adds at most one
equality hop from the hub to the farthest copy. Each copy still has its own
message slots. The 64-by-64 compile benchmark in the README measures setup
for a grid of independent observed pixels.
Scoping and disjoint merging preserve compact storage. When declared names
overlap another operand's plate prefix, collision checking can temporarily
materialize the copies. Distinct top-level scopes avoid that cost.

Resource estimates use the initialized array dtype and the selected backend.
XLA executable reports are backend-dependent. An unavailable cost model or a
malformed result carries a diagnostic. Planned temporary buffers omit runtime
allocator overhead and other applications. Measure peak process RSS and device
memory on the intended host. The Studio trace replays increasing iteration
budgets with hardening disabled and has different timing overhead from the
synchronized benchmark. Profiles apply to the model revision, seed, cache and
hardware they record.

Studio indexes supported template JSON, native bundles and Studio projects in
enabled roots. Learning models require a complete bundle for portable import.
Open a compact plate to edit its shared fragment. The inspector displays the
first copy’s values. Resizing a fragment with declared learning owners requires
a replacement bundle containing the updated learning state.
Explicit coordinate maps and reinitialization work for supported parameter
roles. Families with additional shape or learning constraints can require a
user-supplied complete learning state or a replacement model. Private simulator
execution uses the pinned arm64 Linux runtime on the Studio host.

**S9. Fixed GFE probabilities.** Compilation requires finite, nonnegative
entries in fixed likelihoods, goals and transition tables. The goal and each
conditional distribution must sum to one within the compiler's normalization
tolerance. Literal zeros retain their log-zero encoding. Learned parameters
use positive Dirichlet concentrations, whose totals represent prior strength.

Graph rendering is deterministic documentation of the declared template and
supported constraint decorations. A successful SVG/PNG/scene render does not
compile the model, run inference, or certify that numerical inputs and results
fall inside the envelopes above.

### Multi-parent categorical conditionals

`noisy_max` assumes conditionally independent ordinal causes and an
independent leak. Tree marginals and evidence are exact. Cycles between
shared parents and several children receive ordinary loopy Bethe inference.
`additive_logit` uses a subnormalized Hölder potential. Its tree free energy
upper bounds the physical negative log evidence, while its marginals can
shift in either direction. Loopy free energies carry no global bound. The static Hölder potential factors across
parents once the child is clamped. Evidence for one parent therefore cannot
explain away another parent through this factor.
Both rules use fixed blobs and sum-product. A request for the full joint
node belief materializes the requested Cartesian output. Ordinary messages,
support checks, energy and edge marginals use compact contractions.

### Multi-parent affine Gaussian models

`gaussian_affine` is exact on linear Gaussian trees with proper combined
beliefs. Flat incoming directions survive as subspaces, and an unanchored
joint belief has infinite energy. `gaussian_affine_mixture` accepts fixed
transforms and independent Gaussian selector effects. Its D3 projections
retain each effect’s first two moments. The reported projected energy can
fall on either side of the physical mixture score. Selector-dependent
joint transforms, a separate parameter table per selector combination, and
conjugate learning of the parent matrix blocks are outside this family.
Both the pure and factored hybrid support single-instance and batched
Colony execution. Their declarations and numeric blobs remain separate.

## The one-paragraph honest summary

The implemented library is a transparent, compositional factor-graph and active-
inference engine spanning tabular discrete models, registered continuous and
exponential-family factors, bounded hard constraints, declared hybrid/nonlinear
approximations, between-trial learning, rolling agents, persistence, rendering,
and ordinary same-structure batching. Exact claims apply only to the registered
factor/constraint combinations named in `docs/ARCHITECTURE.md`; other delivered
rows carry the approximation and objective labels above. Core inference uses a
declared graph. The AXIOM Gameworld experiment tracks objects in RGB frames
and learns identities, motions and interactions within fixed-capacity banks.
Its evaluation includes one 10,000-step Explode run. The usual LAIF controller
replans at each tick. The separate categorical planner in S4 can commit to
actions through one or two future readings. Loopy inference retains its
convergence and accuracy caveats. Treat the estimator and stochastic Colony surfaces as partial,
alpha bundles as current-schema artifacts, and administratively closed research
chains as non-capabilities. Its natural habitat remains experiments whose state
ontology and local factor semantics can be designed and audited explicitly.
