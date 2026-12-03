---
id: cff-xo1s
status: open
deps: []
links: [cff-qj57]
created: 2026-12-03T05:12:29Z
type: feature
priority: 2
assignee: coopwilliams
tags: [gfe, solver, performance, numerics]
---
# Skip reverse-mode adjoint compilation when candidate outer sweeps converge

## Background in Plain English — WHY

When a mixed-GFE model runs under the default `trust_region` outer solver, `solve_outer` starts with damped forward message-passing sweeps. On most models, these forward candidate sweeps reach a stationary fixed point before any trust-region step is needed.

Even when those forward sweeps already converge, `solve_outer` (`src/cffg/outer.py`) still compiles and calls `root_diagnostics` (`src/cffg/outer_trust.py`), which traces `jax.vjp` backward through the entire multi-stage `outer_map` and every implicit GFE Newton solve just to compute the merit gradient norm at a near-zero residual. On the 51-block Wren planning model (64 schedule stages and 50 GFE nodes), compiling and running that single reverse-mode adjoint raises cold solve time from 11.1 seconds (`picard`) to 50.4 seconds (`trust_region`) and warm solve time from 0.14 seconds to 3.19 seconds, even though zero trust-region steps are taken.

Skipping reverse-mode adjoint compilation when candidate sweeps already certify a fixed point removes that compile and runtime penalty while keeping full Steihaug trust-region globalization as an automatic lazy fallback whenever candidate sweeps do not converge. Any replacement root check must keep the `codg-0sy5` safety guarantee that fixed points with undefined derivatives report divergence rather than false convergence.

## Outcomes / Acceptance Criteria — WHAT

1.1 When the damped candidate phase in `solve_outer` reaches a primal fixed point satisfying the coordinate residual, Bethe-free-energy stationarity, exact active-support, feasibility, and local inner-solver checks, neither `trust_region` nor `compiled_trust_region` compiles a reverse-mode pullback (`jax.vjp` or `jax.linear_transpose`) over `outer_map`.
1.2 When candidate sweeps fail to converge within `candidate_budget`, `solve_outer` lazily compiles and enters the existing matrix-free Steihaug trust-region solver with unchanged globalization behavior.
2.1 A primal fixed point with an undefined or nonfinite derivative (including `sqrt(abs(x))` at zero in 1 and 32 coordinates, in both float32 and float64) continues to report `OuterTerminationReason.NONFINITE_EVALUATION` and `RunStatus.DIVERGED` (`codg-0sy5`).
2.2 Finite nonroots, empty exact-support faces (`RunStatus.INFEASIBLE`), nonfinite primal evaluations (`RunStatus.DIVERGED`), and local GFE Newton failures retain their existing statuses and failure diagnostics (`cff-g7rc`).
2.3 `RunResult.outer_gradient_norm` (or its documented candidate-phase stationarity certificate) has an explicit, falsifiable mathematical definition recorded in `docs/DERIVATIONS.md` D7 and `README.md` if its candidate-root realization changes from the reverse-mode gradient norm.
3.1 On a wide multi-stage mixed-GFE planning benchmark with at least 40 GFE nodes and 50 schedule stages where candidate sweeps converge, cold first-solve wall time under `outer_solver="trust_region"` improves by at least 3x over compiling reverse-mode `root_diagnostics`, with identical action posteriors and Bethe free energy within dtype-scaled tolerance.
3.2 Hostile-input tests pass for sparse exact-zero categorical support, vacuous incoming messages, float32 and float64 precision, and 50 or more GFE composite nodes.

## Methodological Suggestions — HOW

These methods are optional suggestions; the implementer may choose another sound design that meets every outcome above.

Two candidate approaches satisfy criterion `2.1` without reverse-mode `jax.vjp`:
1. **Smooth-family `C^1` certificate plus local nonsingularity:** Prove in `docs/DERIVATIONS.md` D7 that when every active group in a compiled `Engine` belongs to a continuously differentiable (`C^1`) built-in family on fixed interior categorical support and positive-definite Gaussian precision — and every local GFE Newton Jacobian converged nonsingularly — the composite outer Jacobian is finite, so primal residual and Bethe-energy stationarity certify the root directly (`merit = 0.5 * ||r / scale||_2^2`) with zero whole-graph autodiff; retain a derivative probe for arbitrary `solve_outer` callables or nonsmooth kernels.
2. **Single forward-mode `jax.jvp` finiteness probe:** Evaluate one forward directional derivative `jax.jvp(scaled_residual, (coordinates,), (probe,))` along a nowhere-zero tangent vector `probe`, which runs in forward primal memory without reverse tape allocation or stage transposition while still producing `NaN`/`Inf` on singular kinks such as `sqrt(abs(x))` at zero. Benchmark both options on the 50-GFE wide model before finalizing.

Ensure `OuterKernelProvider` keeps `_make_trust_kernel` lazy until candidate sweeps actually exhaust `candidate_budget`.

Architecture change-path row: **Runtime numerical or status invariant** (`src/cffg/outer.py`, `src/cffg/outer_trust.py`, `src/cffg/outer_kernels.py`, `src/cffg/outer_strategy.py`, and `docs/DERIVATIONS.md` D7).

Duplicated execution surfaces checked:
- `host/JIT`: host-controlled `trust_region` and `compiled_trust_region` must share the same candidate-root certification and nonfinite-derivative rejection behavior.
- `flooding/scheduled`: flooding and mixed schedules both supply `outer_map` and must agree on certified roots.
- `single-instance/vmap`: `Colony` batched mixed-GFE runs (`vmap`) must preserve status and stationarity parity.
- `current/legacy checkpoint`: structurally irrelevant (`N/A`) because outer root certification mutates no persisted learning or bundle state.

## Future work

No downstream solver work is blocked by this ticket; sibling ticket `cff-qj57` addresses forward stage-loop compilation and arena capacity bucketing across structural edits.

## Definitions

- **Adjoint / reverse-mode pullback (`jax.vjp`):** Computing derivatives backward from outputs to inputs, which requires storing forward intermediate values across all schedule stages and implicit local solves.
- **Candidate phase:** The initial bounded sequence of damped forward message-passing sweeps that `solve_outer` runs before invoking trust-region globalization.
- **Generalised free energy (GFE):** The active-inference variational objective produced by applying P-substitution to future observation factors.
- **`jax.jvp`:** Forward-mode directional derivative propagation, which runs alongside a single forward pass without storing a multi-stage backward tape.
- **Merit function:** One half the squared Euclidean norm of the scaled outer fixed-point residual (`0.5 * ||r / scale||_2^2`).
- **Primal fixed point:** A state that one undamped forward message-passing sweep maps back to itself within numerical tolerance.
- **Steihaug trust-region solver:** The matrix-free truncated conjugate-gradient globalization method entered when damped forward sweeps fail to converge.
- **Vacuous message:** A neutral message that adds no information when combined with other incoming messages.
- **`vmap`:** JAX's vectorizing transformation for running one compiled kernel across a batch of model instances.


