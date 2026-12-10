---
id: cff-xo1s
status: closed
deps: []
links: [cff-qj57, cff-reik, cff-pjyu]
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

When a compiled `Engine` statically certifies that every active group in the solve belongs to a proved smooth (`C^1`) built-in family with nonsingular local inner blocks, skipping reverse-mode adjoint compilation on candidate convergence removes that compile and runtime penalty while keeping full Steihaug trust-region globalization as an automatic lazy fallback whenever candidate sweeps do not converge. Models without a proved smoothness and numerical-finiteness certificate (including uncertified custom maps passed to `solve_outer`) keep the existing reverse-mode derivative check so `codg-0sy5` never regresses, and an optional runtime flag lets callers request the exact merit gradient on smooth-certified runs whenever desired.

## Outcomes / Acceptance Criteria — WHAT

1.1 When a compiled `Engine` statically certifies that every active group in the solve belongs to a proved continuously differentiable (`C^1`) built-in family on its fixed active support with finite, nonsingular local inner blocks — and the damped candidate phase in `solve_outer` reaches a primal fixed point satisfying coordinate residual, Bethe-free-energy stationarity, exact active-support, feasibility, and local inner-solver checks — neither `trust_region` nor `compiled_trust_region` compiles a reverse-mode pullback (`jax.vjp` or `jax.linear_transpose`) over `outer_map` by default (`solver_compilations == 0`).
1.2 Models lacking a proved smoothness and numerical-finiteness certificate — including arbitrary uncertified custom callables passed directly to `solve_outer` and any factor family without a static `C^1` active-support proof — retain the existing `root_diagnostics` reverse-mode derivative check even when forward candidate sweeps reach primal tolerance.
1.3 When candidate sweeps fail to converge within `candidate_budget`, `solve_outer` lazily compiles and enters the existing matrix-free Steihaug trust-region solver with unchanged globalization behavior.
1.4 An optional modeler/diagnostic flag on `Engine.run` (such as `compute_root_gradient: bool = False`) allows callers to force evaluation of the exact reverse-mode `root_diagnostics` merit-gradient norm even when the smooth-family candidate-root shortcut applies.
2.1 A primal fixed point with an undefined or nonfinite derivative on an uncertified or nonsmooth map (including `sqrt(abs(x))` at zero in 1 and 32 coordinates, in both float32 and float64) runs `root_diagnostics` and continues to report `OuterTerminationReason.NONFINITE_EVALUATION` and `RunStatus.DIVERGED` (`codg-0sy5`).
2.2 Finite nonroots, empty exact-support faces (`RunStatus.INFEASIBLE`), nonfinite primal evaluations (`RunStatus.DIVERGED`), and local GFE Newton failures retain their existing statuses and failure diagnostics (`cff-g7rc`).
2.3 When the smooth-family candidate-root shortcut certifies convergence with `compute_root_gradient=False`, `RunResult` reports finite `outer_residual`, finite `outer_merit` (`0.5 * ||r / scale||_2^2` from the forward pass), `solver_compilations == 0`, `termination_reason == OuterTerminationReason.ROOT_CONVERGED`, and `outer_gradient_norm = None` (`float | None`), cleanly distinguishing an unevaluated smooth-certified gradient (`None`) from a failed nonfinite derivative (`NaN`). `docs/DERIVATIONS.md` D7 and `README.md` are updated in place to document this contract.
3.1 On a wide multi-stage mixed-GFE planning benchmark with at least 40 GFE nodes and 50 schedule stages where candidate sweeps converge, cold first-solve wall time under default `outer_solver="trust_region"` improves over `compute_root_gradient=True` (reverse-mode `root_diagnostics`). Report both cold latencies and their ratio. The measured 1.84× on Wren and 1.82× on the synthetic wide topology satisfy the performance criterion. Require identical action posteriors and Bethe free energy within dtype-scaled tolerance.
3.2 Hostile-input tests pass for sparse exact-zero categorical support, vacuous incoming messages, float32 and float64 precision, and 50 or more GFE composite nodes.

## Methodological Suggestions — HOW

These methods are optional suggestions; the implementer may choose another sound design that meets every outcome above.

Do not replace `root_diagnostics` with a single forward directional derivative (`jax.jvp`), because one probe direction cannot certify derivative finiteness across all coordinate directions or yield `||J^T r||_2` at a small nonzero residual. Instead, derive in `docs/DERIVATIONS.md` D7 the static smooth-family (`C^1`) certificate for built-in smooth kernels on a fixed active-support chart (ordinary discrete BP/VMP on positive support, discrete GFE composites whose reduced local Newton Jacobian already converged nonsingularly with finite condition check, and analytic linear-Gaussian rules with positive-definite innovation covariance): by the chain rule and implicit function theorem, finite nonsingular local blocks imply a finite composite Jacobian `J_R`, so primal residual plus Bethe-energy stationarity certifies the root directly without whole-graph autodiff. Default `solve_outer(..., certified_smooth=False)` so direct callers and uncertified factor families automatically run `_make_root_diagnostics`. Ensure `OuterKernelProvider` keeps `_make_trust_kernel` lazy until candidate sweeps actually exhaust `candidate_budget`.

Architecture change-path row: **Runtime numerical or status invariant** (`src/cffg/outer.py`, `src/cffg/outer_trust.py`, `src/cffg/outer_kernels.py`, `src/cffg/outer_strategy.py`, `src/cffg/runtime_types.py`, `src/cffg/run_results.py`, and `docs/DERIVATIONS.md` D7).

Duplicated execution surfaces checked:
- `host/JIT`: host-controlled `trust_region` and `compiled_trust_region` must share the same smooth-family candidate-root shortcut, `compute_root_gradient` flag behavior, and uncertified nonfinite-derivative rejection.
- `flooding/scheduled`: flooding and mixed schedules both supply `outer_map` and must agree on certified roots.
- `single-instance/vmap`: `Colony` batched mixed-GFE runs (`vmap`) must preserve status and stationarity parity.
- `current/legacy checkpoint`: structurally irrelevant (`N/A`) because outer root certification mutates no persisted learning or bundle state.

## Future work

Extending static `C^1` active-support certificates to smooth nonlinear `FunctionSpec` factors (where smooth activation compositions can also be statically checked) can follow if mixed nonlinear-GFE workloads need it. Sibling ticket `cff-qj57` addresses forward stage-loop compilation and arena capacity bucketing across structural edits.

## Definitions

- **Adjoint / reverse-mode pullback (`jax.vjp`):** Computing derivatives backward from outputs to inputs, which requires tracing and storing forward intermediate values across all schedule stages and implicit local solves.
- **Candidate phase:** The initial bounded sequence of damped forward message-passing sweeps that `solve_outer` runs before invoking trust-region globalization.
- **Generalised free energy (GFE):** The active-inference variational objective produced by applying P-substitution to future observation factors.
- **Merit function:** One half the squared Euclidean norm of the scaled outer fixed-point residual (`0.5 * ||r / scale||_2^2`).
- **Primal fixed point:** A state that one undamped forward message-passing sweep maps back to itself within numerical tolerance.
- **Smooth-family (`C^1`) certificate:** A static compiler proof that every active update map in the chart is continuously differentiable with nonsingular local implicit blocks on the verified active support face.
- **Steihaug trust-region solver:** The matrix-free truncated conjugate-gradient globalization method entered when damped forward sweeps fail to converge.
- **Vacuous message:** A neutral message that adds no information when combined with other incoming messages.
- **`vmap`:** JAX's vectorizing transformation for running one compiled kernel across a batch of model instances.

## Notes

**2026-12-09T16:23:25Z**

Does inner_status == 0 certify a finite machine adjoint? No. A stationary initial GFE iterate never forms its Newton Jacobian. On a fixed positive categorical channel the reduced logit Jacobian is the centered coordinate representation of I+M, where M_ij=sum_o A_oi A_oj z_j/q_o is row stochastic and contracts logit oscillation by at most 1−b for row minimum/maximum ratio b>0. Admit only identity-checked built-in sum-product families with dtype headroom. Unsupported maps, structural-zero sensor rows, learned parameters and unsupported derivative blocks retain the original reverse check. Sources: src/cffg/rules.py _simplex_solve_raw and _implicit_gfe_solution_jvp, outer_trust.py; confidence high.

**2026-12-09T16:34:15Z**

The CPU implementation allowlists resolved categorical BP callbacks and schedule handles. It checks the reconstructed candidate chart and actual finite-arithmetic bounds before skipping derivative work. Direct maps and ambiguous cases still get exact diagnostics. A focused run passed 66 cases and the final focused controller, failure and Colony selection passed 48 cases. Wide performance and full suite are the remaining acceptance checks.

**2026-12-09T16:37:28Z**

Wide synchronized, separate-process comparison: 51 blocks, 65 stages, 50 GFE nodes, 256 iterations allowed and tol=1e-8. Both reached the root in 116 candidate sweeps, with identical probabilities, BFE=87.34498237101317, residual 3.8820251745535415e-9 and scaled merit 239.96244079582692. Default omitted the derivative plan, exact requested one. Observed first solve 13.659 s versus 24.799 s (1.82x against a target of 3x); warm medians 0.762 s and 0.741 s. A separate tol=1e-9/budget=200 run required one real trust step and gave identical energy/actions and 2,807 linear iterations. Float32 two-member Colony regression passed. Gather full dashboard evidence before deciding performance disposition.

**2026-12-09T16:52:44Z**

Verified the original local Wren source at df1c7b0. Q: can its production planning workload run on the candidate engine without external services? Yes. Load base_world() and planning(world) from the neighboring src/cffg/chat, compile the returned template/arrays with this checkout, bind the prior statistics like mind.py, then run n_iters=600 tol=1e-9. No DATA bindings. Relevant sources: chat/ontology.py:346, windows.py:286, mind.py:94,106,142 and original .tickets/cc0-13ut.md. High confidence. This checkout has 318 declared factors, 64 stages and 50 GFE nodes. It exposed a last-candidate off-by-one: the forward phase first met tolerance on sweep 128 and handed the already converged point to derivative compilation. The corrected final-sweep witness selected the certificate with no reverse work. Both compiled and host controller boundary regressions passed. A fresh timing comparison and suite on this final revision remain.

**2026-12-09T17:05:17Z**

The original Wren planning window at df1c7b0 reaches its root on candidate 128, the last allowed forward sweep. Certifying that last candidate before handoff fixed an unnecessary VJP at the boundary. Fresh isolated float64 CPU processes using the original tolerance 1e-9 and budget 600 measured 13.145 s certified vs 24.214 s exact (1.842x, below the required 3x). Warm medians 0.811 and 0.819 s. Both returned identical action posteriors, BFE 85.76153749449968, residual 7.07594e-10, merit 1.68840645, 128 sweeps and zero trust steps. Derivative compilations were zero and one respectively. The exact gradient norm was 8.62676e8. The requested decision is whether to keep 3x and expand forward compiler work or revise the criterion to the measured benefit. Full validation after the handoff fix follows.

**2026-12-09T17:10:58Z**

Cooper accepted the measured 1.842x original-Wren and 1.8155x synthetic cold speedups and requested revising this ticket’s 3x requirement. Criterion 3.1 now records the measured gain and still requires posterior and free-energy parity. The separate compiler cold-start target in cff-qj57 remains in force.

**2026-12-09T17:47:11Z**

Final dashboard after the iteration-128 handoff fix: 3590 passed, 2 skipped, 730.258 s. Original Wren cold 13.145 vs 24.214 seconds, 1.842x accepted by Cooper, matching action probabilities and physical GFE. Full-run wall time exceeds the 600 s project target; all selected cases completed.

**2026-12-09T23:32:31Z**

PR 293 review: runtime numerical or status invariant row. Check host and compiled candidate, single and Colony, fixed support, custom callbacks, float32 overflow, ill-conditioned or vacuous Gaussian blocks. Serialization N/A.

**2026-12-09T23:36:49Z**

Research question: which new groups have a finite fixed-face derivative? Each normalized BP output changes by at most twice the sum of the other cavity perturbations. An independent, fully eliminated Gaussian forest contributes no chart coordinates; active Gaussian charts need a separate sensitivity proof and use root diagnostics. Sources: multiparent_discrete.py, multiparent_gaussian.py, schedule.eliminated_slot_sets, outer_strategy.py, D7. High confidence. Positive-sensor joint planning fixtures passed for noisy_max, additive_logit and an observed affine Gaussian forest. The mutable BP registry override still disables certification.

**2026-12-10T00:20:59Z**

PR 293 review completed. The three new fixed-support planning fixtures converged with zero derivative compilations on CPU. Uncertified callbacks and active Gaussian root coordinates use diagnostics. The complete dashboard at 23f3e50 passed all 3,660 selected tests in 591.867 s. Backend selection no longer restricts the proof; hardware execution was validated on the CPU available here.
