# CSTR Nonlinear Planning & Directed-Chain Benchmarks

Historical fixture parameters, RK4 envelope notes, and Apple M2 Max timing medians extracted from `LIMITATIONS.md` (`S1`).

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
