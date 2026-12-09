---
id: cff-ghmd
status: closed
deps: []
links: [cff-1nhc]
created: 2026-12-03T05:12:28Z
type: feature
priority: 2
assignee: coopwilliams
tags: [discrete, factors, hierarchy]
---
# Support parameterized multi-parent discrete factors for deep hierarchies

## Background in Plain English — WHY

Today a discrete conditional factor in CFFG can take at most two parent variables: `matrix_cat` takes one parent, and `transition_mixture` takes one parent plus one selector. To connect three or more discrete causes to one child variable, an author must create a helper variable over every combination of parent states. The probability table grows by multiplying all parent state counts together.

In the Wren chatbot model, combining an 8-option move, a 7-topic question, and a 9-state user intent already required a 504-column table. That table growth pushed the model author to make 47 of 51 variables standalone chains with zero parents instead of building deeper hidden traits. Deep discrete models need conditional factors whose parameter count and message-passing work grow with the sum of parent sizes rather than their product.

## Outcomes / Acceptance Criteria — WHAT

1.1 A `Template` can declare a probabilistic discrete conditional factor with three or more discrete parent edges without introducing an intermediate joint-product variable or a dense Cartesian conditional probability table.
1.2 At least one exact low-parameter binary or ordinal multi-parent family (such as Noisy-OR or Noisy-MAX) computes forward and backward sum-product messages and local Bethe node energy in time linear in the number of parent edges for a fixed child cardinality.
1.3 An additive-logit categorical conditional family (where each parent contributes a per-parent log-weight table before child softmax normalization) supports arbitrary finite parent and child cardinalities.
1.4 Every approximate message or energy term used by an additive-logit discrete factor has a formal derivation in `docs/DERIVATIONS.md` and an explicit scope statement in `docs/LIMITATIONS.md`.
1.5.1 On multi-layer loop-free factor trees with three to five parents per factor, exact-rule families (such as Noisy-OR or Noisy-MAX) match direct joint-table enumeration for all variable marginals and Bethe free energy (`F = -log Z`) within a dtype-scaled tolerance.
1.5.2 On loopy multi-parent directed acyclic graphs (for example two observed children sharing two or more parents, which forms an undirected factor-graph cycle), exact-rule families converge to finite stationary Bethe beliefs and report a separate loopy-Bethe approximation comparison against joint enumeration rather than claiming exact global parity.
1.5.3 For variational additive-logit categorical conditionals, on loop-free factor trees the reported variational free energy `F_tilde` is verified to be a valid upper bound on exact negative log-evidence (`F_tilde >= -log Z` up to dtype-scaled rounding tolerance), with its bound gap and marginal error also reported on loopy multi-parent directed acyclic graphs.
2.1 Template JSON serialization, `.cffgz` bundle archives, plate expansion, and programmatic/Studio dependency edits round-trip multi-parent discrete factors while keeping numeric parameter arrays in external blob files.
3.1 Exact zero inhibition or leak probabilities preserve exact log-zeros (`NEG`) without `0/0` indeterminate divisions, and an empty supported joint assignment reports `RunStatus.INFEASIBLE`.
3.2 Vacuous incoming parent or child messages act as neutral uniform inputs, and nonfinite inputs report `RunStatus.DIVERGED`.
3.3 Float32 and float64 executions derive all numeric guards from `jnp.finfo(dtype)` with no literal floors.
3.4 Scale tests pass with at least 16 discrete parents on one factor (exceeding 65,536 binary parent combinations) and child cardinality at least 64.

## Methodological Suggestions — HOW

These methods are optional suggestions; the implementer may choose another sound design that meets every outcome above.

For Noisy-OR and Noisy-MAX, compute child-to-parent cavity products in log-complement space using prefix and suffix cumulative scans across the parent axis so exact zero terms never divide zero by zero. For additive-logit categorical factors (`p(y | x_1, ..., x_m) = softmax(b + sum_j W_j[:, x_j])`), compare a shifted-Jensen, Bouchard, or Pólya–Gamma log-sum-exp upper bound (as in `docs/DERIVATIONS.md` D8 and D18) against chained latent discrete-sum reductions before choosing the runtime rule. If implementing both Noisy-OR/MAX and general additive-logit conditionals exceeds one session, split the additive-logit family into a dependent child ticket before starting code.

Architecture change-path rows: **New factor or rule family**, **New IR field** (if variadic parent role maps extend `x0..x{n-1}`), and **Studio model editing and experiments** (multi-parent `add_dependency` authoring).

Duplicated execution surfaces checked:
- `host/JIT`: host reference sweeps and JIT-compiled stage kernels must agree on outgoing messages, exact-support masks, and local node energies.
- `flooding/scheduled`: synchronous sweeps and colored/exact schedules must both execute the new discrete factor groups.
- `single-instance/vmap`: `Colony` batched execution must run the new discrete kernel across member batches.
- `current/legacy checkpoint`: deliberately excluded (`N/A`) in v1 because parameter blobs are fixed inputs loaded through existing bundle paths; learned posteriors belong to follow-up work.

## Future work

Conjugate or variational parameter learning over multi-parent discrete weights and direct P-substitution epistemic rules on multi-parent discrete likelihoods are deferred to follow-up tickets after forward inference and Bethe free energy accounting land. Sibling ticket `cff-1nhc` tracks the corresponding capability for continuous and hybrid graphs.

## Definitions

- **Additive-logit conditional:** A categorical distribution whose child log-probabilities before normalization equal a bias vector plus one weight vector per parent state.
- **Bethe free energy (BFE):** The sum of factor-local energy and entropy terms minus edge-entropy overcounting corrections.
- **Cartesian conditional probability table (CPT):** A dense table listing child probabilities for every combination of parent states, with column count equal to the product of parent cardinalities.
- **Factor tree:** A factor graph whose undirected bipartite factor-variable graph has no cycles; unlike a general multi-parent directed acyclic graph, shared parents never reconnect through multiple children.
- **Negative log-evidence (`-log Z`):** Minus the natural logarithm of the exact normalizing partition sum over all unobserved variables given the clamped observations.
- **Noisy-OR / Noisy-MAX:** Parameterized multi-parent discrete conditionals in which each parent independently triggers or raises a child outcome with its own activation probability, plus an optional background leak probability.
- **Prefix-suffix scan:** Computing the product of all elements except index `j` by combining the product of elements before `j` with the product of elements after `j`, avoiding division.
- **Vacuous message:** A uniform log-space message that adds no information when combined with other incoming messages.
- **`vmap`:** JAX's vectorizing transformation for running one compiled kernel across a batch of model instances.

## Notes

**2026-12-09T16:40:11Z**

Implementation research for PR #285. Q: how can exact Noisy-MAX and a bounded additive-logit factor avoid the parent Cartesian product? A: convolve each parent’s ordinal contribution with a running maximum. For mass functions p and g, mass at k is p(k)G(k)+P(k-1)g(k). Reverse the convolution to obtain each parent cavity in another linear pass; no division by a zero CDF is needed. The exact node energy uses the local joint identity F_node=sum_j E_q[log incoming_j]-log Z_node. For additive logits choose positive weights alpha_j summing to one and distribute the bias. Hölder upper bounds the softmax normalizer by the product of the per-parent normalizers with scaled logits. The resulting positive star potential is a pointwise lower bound on the conditional, hence its exact tree negative log evidence upper bounds the original one. Report loopy errors separately. Source: D17/support conventions, src/cffg/kernel_bindings.py, src/cffg/execution/support.py, src/cffg/kernel_runtime.py and src/cffg/registered/lowering.py; high confidence in the identities, dense oracles and integration remain to be implemented. A native implementation must replace dense support checks on both host and JIT paths and preserve explicit joint readouts. Use 17 binary parents to strictly exceed 65,536 assignments.

**2026-12-09T16:40:38Z**

Change path: New factor or rule family. Implement fixed out plus ordered x0 through xN roles and compact BP messages/energy. Mirror exact support on host and compiled scheduled checks. Flooding/scheduled and single-instance/Colony must agree; current/legacy checkpoints N/A because parameters are fixed. Round-trip source JSON, bundle and plate declarations. Use explicit log zeros, empty support, vacuous input, both dtypes and 17 binary parents with 64 child states as executable acceptance cases.

**2026-12-09T16:46:17Z**

Implemented native Noisy-MAX contractions and additive-logit Hölder messages/energy in log space. Exact zero support is checked on host and device with no Cartesian potential allocation. Explicit joint readouts alone request Cartesian output. The binary test has 17 separate parent edges, 64 child states and a largest packed table of 2,176 entries. Independent f64 tree F=1.08469203 for Noisy-MAX. The additive physical F=1.27439794 and surrogate F=2.48296303; its largest marginal error was 0.11314229. On the two-shared-parent DAG, Noisy-MAX loopy F=1.39751554 vs 1.34325052 enumerated, maximum marginal error 0.03768894; additive loopy F=2.85595972 vs 2.17355471 physical and error 0.23392931. Tested sparse support, runtime NaNs, arity edits via Studio and programmatically, .cffgz and replicated factors. Full gate remains.

**2026-12-09T17:04:28Z**

The full integration run caught missing diagram glyphs and README vocabulary entries. Added both named families to the public factor table and assigned short labels on rendered graphs. The two previously failing checks pass after the fix. A fresh full suite follows.

**2026-12-09T17:16:10Z**

Final dashboard at 69284a0 accounted for all 3,602 selected cases: 3,600 passed, two skipped, zero failures, 656.192 s on four workers. The 18 multi-parent cases used 39.983 aggregate worker seconds; the slowest was the 17-parent Noisy-MAX test at 5.150 s. The inherited baseline also exceeded the 600 s target (646.911 s). Kept the specified large and hostile cases. Reviewed the rendered labels and README vocabulary tests, ticket dependencies and whitespace; PR #289 is ready.
