---
id: cff-1nhc
status: open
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
1.2 On multi-layer linear-Gaussian trees, variable marginals and Bethe free energy match the exact block-joint Gaussian posterior and negative log marginal likelihood within a dtype-scaled tolerance.
1.3 A factored multi-parent hybrid conditional lets multiple continuous parent edges and/or multiple discrete parent edges steer a Gaussian child with parameter storage and per-update work linear in the sum of parent dimensions and state counts rather than the product of discrete parent cardinalities.
1.4 Every moment-matched hybrid message and energy term has an explicit derivation in `docs/DERIVATIONS.md` and an honest approximation boundary in `docs/LIMITATIONS.md`.
2.1 Template JSON serialization, `.cffgz` bundles, and plate expansion round-trip multi-parent continuous and hybrid factors without inline parameter arrays.
3.1 In the hybrid factor, exact log-zero discrete parent states contribute zero mixture weight without `0 * inf` or `NaN`, and empty discrete support reports `RunStatus.INFEASIBLE`; for the pure Gaussian multi-parent factor, discrete zero-support handling is provably `N/A` because Gaussian densities have full continuous support.
3.2 One or more vacuous continuous parent cavities leave outgoing messages to remaining edges neutral instead of subtracting infinite covariances, and improper required combined beliefs report failure and infinite energy.
3.3 Float32 and float64 updates use square-root, QR, or Schur information-form reductions with `jnp.finfo(dtype)` guards and no literal numeric ridges.
3.4 Scale checks pass with at least 16 parent edges on one factor and continuous vector dimension at least 64.

## Methodological Suggestions — HOW

These methods are optional suggestions; the implementer may choose another sound design that meets every outcome above.

For `gaussian_multi_linear`, avoid subtracting a parent's covariance from a summed covariance when any parent cavity has zero or near-singular precision; prefix-and-suffix covariance accumulation across the `m` parents handles zero-precision cavities cleanly in `O(m)` matrix operations. For the factored hybrid conditional (for example `y = b + sum_j A_{j, s_j} x_j + noise`), extend the `DERIVATIONS.md` D3 moment-matching collapse per parent edge so each parent marginalizes over its own `K_j` selector states before combining moments. If building both the pure Gaussian and hybrid multi-parent families exceeds one context window, split the hybrid family into a dependent child ticket before starting code.

Architecture change-path rows: **New factor or rule family** and **New IR field** (variadic or indexed parent role bindings).

Duplicated execution surfaces checked:
- `host/JIT`: host propriety checks and JIT-compiled Gaussian/hybrid stage kernels must agree on information parameters, propriety flags, and local energies.
- `flooding/scheduled`: synchronous sweeps and colored/exact schedules must both execute the new groups, including two-pass exact tree schedules on pure multi-parent linear-Gaussian forests.
- `single-instance/vmap`: `Colony` batched execution must run the multi-parent Gaussian kernel across batches; document whether the multi-parent hybrid plan supports `vmap` in v1 or matches existing `mixg` batching rules.
- `current/legacy checkpoint`: deliberately excluded (`N/A`) in v1 because joint MNIW learning over multi-parent matrix tuples is deferred to future work; fixed parameter blobs use standard bundle loading.

## Future work

Conjugate MNIW parameter learning across multiple continuous parent matrices and multi-drive Gaussian gates on `recurrence_link` (`sum_j w_j^T x_j`) are deferred to follow-up tickets. Sibling ticket `cff-ghmd` tracks deep multi-parent discrete factors.

## Definitions

- **Bethe free energy (BFE):** The sum of factor-local energy and entropy terms minus edge-entropy overcounting corrections; on an acyclic linear-Gaussian graph it equals minus the log marginal likelihood.
- **Cavity belief:** The incoming belief on an edge formed by multiplying all incident messages except the factor's own outgoing message.
- **Information form (`eta`, `Lambda`):** Representing a Gaussian message by its precision matrix `Lambda = Sigma^{-1}` and precision-weighted mean `eta = Lambda mu`, which represents an uninformative vacuous message cleanly as `(0, 0)`.
- **Matrix-Normal Inverse-Wishart (MNIW):** The conjugate prior distribution over a linear-Gaussian factor's transition matrix, offset, and noise covariance.
- **Moment matching:** Projecting a Gaussian mixture onto the single Gaussian distribution with the same mean and covariance (`docs/DERIVATIONS.md` D3).
- **Prefix-suffix scan:** Accumulating partial sums from the left and right of an array so every leave-one-out sum is formed without subtraction.
- **QR / Schur reduction:** Numerically stable matrix decompositions for marginalizing Gaussian variables without inverting ill-conditioned matrices directly.
- **Vacuous message:** A zero-precision message carrying no information about a variable.
- **`vmap`:** JAX's vectorizing transformation for running one compiled kernel across a batch of model instances.


