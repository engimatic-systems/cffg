---
id: cff-1nhc
status: closed
deps: []
links: [cff-ghmd]
created: 2026-12-03T05:12:29Z
type: feature
priority: 2
assignee: coopwilliams
tags: [gaussian, hybrid, factors, hierarchy]
---
# Support multi-parent continuous and hybrid conditional factors for deep graphs

## Background in Plain English — WHY

On `main`, every continuous Gaussian conditional (`gaussian_linear` and `gaussian_nonlinear`) accepts only one continuous parent variable, and every hybrid switching conditional (`gaussian_mixture_linear`) accepts one continuous parent plus one discrete selector.

When a modeler wants several continuous hidden traits to drive one continuous state or sensor, they must either pack separate variables into one combined vector (losing modular graph edges and independent priors) or chain binary helper factors with artificial noise. When several discrete switches steer a continuous child, the modeler must multiply all discrete state counts into one flat selector variable. Deep continuous and hybrid hierarchies need conditional factors that accept multiple continuous and discrete parent edges directly without vector packing or exponential regime tables.

## Outcomes / Acceptance Criteria — WHAT

1.1 A multi-parent linear-Gaussian factor represents `y = b + sum_{j=1}^m A_j x_j + noise` across two or more distinct Gaussian parent edges with positive-definite innovation covariance.
1.2 On multi-layer linear-Gaussian factor trees, variable marginals and Bethe free energy match the exact block-joint Gaussian posterior and negative log marginal likelihood within a dtype-scaled tolerance.
1.3 A factored multi-parent hybrid conditional lets multiple continuous parent edges and/or multiple discrete selector edges steer a Gaussian child with parameter storage and per-update selector work linear in the sum of discrete selector state counts (`sum_j K_j`) at fixed continuous vector dimensions, rather than scaling with the Cartesian product `prod_j K_j` (with polynomial matrix costs in continuous dimension `d` stated separately).
1.4 Reusing `mixg.py`'s Gaussian first- and second-moment mixture collapse (`docs/DERIVATIONS.md` D3) rather than a general Expectation Propagation engine, every forward, backward, and discrete-selector message and local energy term is derived in `docs/DERIVATIONS.md` and explicitly qualified in `docs/LIMITATIONS.md` as exact for the factored moment-matched Gaussian surrogate (not exact over all `prod_j K_j` joint mixture combinations).
2.1 Template JSON serialization, `.cffgz` bundles, and plate expansion round-trip multi-parent continuous and hybrid factors without inline parameter arrays.
3.1 In the hybrid factor, exact log-zero discrete parent states contribute zero mixture weight without `0 * inf` or `NaN`, and empty discrete support reports `RunStatus.INFEASIBLE`; for the pure Gaussian multi-parent factor, discrete zero-support handling is provably `N/A` because Gaussian densities have full continuous support.
3.2 One or more vacuous (zero-precision) continuous parent cavities remove outgoing precision only along the subspace controlled by those vacuous parents (`range(A_j)`), preserving full informative messages in orthogonal coordinates (for example when independent parents drive separate output coordinates), and improper required combined beliefs report failure and infinite energy.
3.3 Float32 and float64 updates use square-root, QR, or Schur information-form reductions with `jnp.finfo(dtype)` guards and no literal numeric ridges.
3.4 Scale checks pass with at least 16 parent edges on one factor and continuous vector dimension at least 64.

## Methodological Suggestions — HOW

These methods are optional suggestions; the implementer may choose another sound design that meets every outcome above.

For `gaussian_multi_linear`, follow `src/cffg/gauss.py`'s rank-safe joint least-squares / left-null-space elimination (or prefix-suffix QR factorization in information/root space) so zero-precision parent cavities project out only their controlled subspaces `range(A_j)` while preserving precision in unaffected coordinates without subtracting infinite covariances. For the factored hybrid conditional (for example `y = b + sum_j A_{j, s_j} x_j + noise`), extend `src/cffg/mixg.py` and `docs/DERIVATIONS.md` D3 by collapsing each other parent's `K_k`-component Gaussian contribution to its mean and covariance before scoring or updating parent `j` across its `K_j` states. If building both the pure Gaussian and hybrid multi-parent families exceeds one context window, split the hybrid family into a dependent child ticket before starting code.

Architecture change-path rows: **New factor or rule family** and **New IR field** (variadic or indexed parent role bindings).

Duplicated execution surfaces checked:
- `host/JIT`: host propriety checks and JIT-compiled Gaussian/hybrid stage kernels must agree on information parameters, propriety flags, and local energies.
- `flooding/scheduled`: synchronous sweeps and colored/exact schedules must both execute the new groups, including two-pass exact tree schedules on pure multi-parent linear-Gaussian forests.
- `single-instance/vmap`: `Colony` batched execution must run the multi-parent Gaussian kernel across batches; document whether the multi-parent hybrid plan supports `vmap` in v1 or matches existing `mixg` batching rules.
- `current/legacy checkpoint`: deliberately excluded (`N/A`) in v1 because joint MNIW learning over multi-parent matrix tuples is deferred to future work; fixed parameter blobs use standard bundle loading.

## Future work

Conjugate MNIW parameter learning across multiple continuous parent matrices and multi-drive Gaussian gates on `recurrence_link` (`sum_j w_j^T x_j`) are deferred to follow-up tickets. Sibling ticket `cff-ghmd` tracks deep multi-parent discrete factors.

## Definitions

- **Bethe free energy (BFE):** The sum of factor-local energy and entropy terms minus edge-entropy overcounting corrections; on an acyclic linear-Gaussian factor tree it equals minus the log marginal likelihood.
- **Cavity belief:** The incoming belief on an edge formed by multiplying all incident messages except the factor's own outgoing message.
- **Information form (`eta`, `Lambda`):** Representing a Gaussian message by its precision matrix `Lambda = Sigma^{-1}` and precision-weighted mean `eta = Lambda mu`, which represents an uninformative vacuous message cleanly as `(0, 0)` and partial subspace information with a positive-semidefinite `Lambda`.
- **Matrix-Normal Inverse-Wishart (MNIW):** The conjugate prior distribution over a linear-Gaussian factor's transition matrix, offset, and noise covariance.
- **Moment matching (Gaussian mixture collapse):** Projecting a Gaussian mixture onto the single Gaussian distribution with the same first and second moments, as implemented in `src/cffg/mixg.py` (`docs/DERIVATIONS.md` D3).
- **QR / Schur reduction:** Numerically stable matrix decompositions for marginalizing Gaussian variables and projecting out vacuous subspaces without inverting singular or ill-conditioned matrices.
- **Vacuous message:** A zero-precision message carrying no information about a variable.
- **`vmap`:** JAX's vectorizing transformation for running one compiled kernel across a batch of model instances.

## Notes

**2026-12-09T16:40:11Z**

Implementation research for PR #285. Q: how can distinct affine Gaussian parents send backward information when another incoming cavity is vacuous? A: integrate the other parents and output likelihood in residual space using the existing information-form elimination, then pull the residual potential back along the target transform (A_j^T eta and A_j^T Lambda A_j). Explicitly preserve nullspaces; a vacuous parent erases only its image directions. Concatenating incoming information blocks inside the local algebra allows reuse of linear_forward, linear_energy and linear_observed_energy while retaining separate graph edges. A first factored hybrid can use an additive selector offset per parent with shared continuous transforms. The D3 moment projection then lives on the same support subspace, and context probabilities factorize across selectors. Arbitrary selector-dependent nullspaces need a new moment contract. Source: src/cffg/gauss.py (linear and observed kernels), src/cffg/mixg.py, docs/DERIVATIONS.md D3, analytic Gaussian marginalization. High confidence in the Gaussian elimination identity; hybrid surrogate must still be derived and tested against path enumeration.

**2026-12-09T16:49:06Z**

Change path: New factor or rule family. Pure Gaussian grouping resolves fixed out and ordered continuous parents, including observed output; compare host and compiled schedules, per-instance and Colony, JSON/plates/bundles. Fixed parameters have no legacy learning checkpoint. Hybrid selector contributions are independent additive Gaussian offsets with shared continuous transforms and D3 projected messages. Compare selectivities, child moments, backward information and local energy to enumerated small surrogates. Preserve informative orthogonal subspaces with vacuum messages and require a proper combined continuous belief for finite energy. F32/F64 and 16 parents of dimension 64 form the hostile scale case.

**2026-12-09T17:04:10Z**

Rank-safety research: can a Gram matrix distinguish independent near-parallel vacuous parents in float32? Forming the Gram matrix squares the condition number and can erase a resolvable singular direction. Use QR-compressed augmented equations and a direct SVD of the whitened design. A transformed null vector that vanishes by cancellation also needs a matrix-vector roundoff bound before column normalization. Source: output-space elimination in D20 and analytic fixtures with a 1e-4 separating angle and an exactly annihilated null axis. Both focused regressions pass, as do the other 14 affine/hybrid cases. Confidence is high for the tested ranks and dtype-scaled thresholds.

**2026-12-09T17:31:01Z**

Final dashboard on 08c4f41 accounted for 3,618 selected cases. 3,616 passed, two skipped, zero failures in 731.489 s. The 16 Gaussian/hybrid cases used 79.931 aggregate worker seconds; the slowest was the combined pure Gaussian bundle, replica and Colony case at 10.634 s. The preceding discrete suite took 656.192 s. Additional development ran during this gate, so the elapsed difference is not an isolated estimate of Gaussian test cost. Preserved the required 64-dimensional, sparse, float32 and serialization coverage. Ready for review in PR #290; the independent-effect Gaussian projection has no general bound on full-mixture negative log evidence.
