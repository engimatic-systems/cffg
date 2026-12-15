# Gaussian Precision, Partial-Goal Planning, and MNIW Studies

Historical numerical experiments extracted from `LIMITATIONS.md` (`S1b`, `S1d`).

## First-Order Float32 Precision & Equality Cavities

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

## Partial-Goal Hybrid Action-Clique Comparisons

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
[Exact and approximate planning derivations](../../docs/derivations/D03-gaussian-mixtures.md#d33-when-the-goal-specifies-only-position)

## Centered MNIW, Two-Word Checkpoints, and Component Merges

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
