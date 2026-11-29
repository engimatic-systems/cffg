---
id: csfw-o8xf
status: closed
deps: []
links: []
created: 2026-11-28T14:43:25Z
type: task
priority: 2
assignee: coopwilliams
parent: cff-ahps
---
# Verify an executable mixed-family graph survives bundle reload

## Background in Plain English

The universal factor library has separate examples for neural and hybrid inference, and for hard discrete constraints. Cooper needs one saved model whose constraint actually changes inference and whose original and restored programs agree.

## Outcomes / Acceptance Criteria

1. A single connected native Template combines a categorical prior, a table of allowed pairs, a Gaussian prior, a discrete-selected Gaussian transition, and a positive-noise registered neural mean. The tables and weights are external blobs.
2. Saving and loading it preserves source declarations, array contents, and derived arena layout. The public sum-product route returns the permitted discrete support, Gaussian moments, and a finite objective compared to an independent calculation on a tractable fixture.
3. Compiling the same restored graph under incompatible max-product semantics produces the documented specific error. Record focused and dashboard results and leave the parent epic open.

## Methodological Suggestions

Use the New factor or rule family change path for integration checks across template/blob serialization, compiler grouping, public schedule, energy and readouts. Host/JIT, vmap, per-rule f32 and 10–100× scale math use existing family gates. This fixture changes no numerical kernels, schedules, runtime status contracts, schema or checkpoint codec. Include an exactly forbidden pair with positive incoming weight. Proper positive noise avoids vacuous or improper final Gaussian states.

## Future work

The parent epic retains its long-horizon, plate and diagram prerequisites and its broader coverage audit. This witness grants no additional semiring or GFE capabilities.

## Definitions

A table factor forbids every pair absent from its list. A bundle contains a declarative graph and the arrays it references. Arenas are the numerical arrays and address plans rebuilt when that graph is compiled.


## Notes

**2026-11-28T14:54:08Z**

Final fixture has a tanh hidden unit with a proper input cavity. The two allowed regimes have opposite slopes and the same predictive density at the goal. Independent conditioning gives P(input)=(0.4,0.6,0), P(regime)=(0.6,0.4,0) and frozen Taylor Bethe energy 1.9874988598379297 nats. The 1e-8 absolute tolerance matches the requested solver residual on a scalar unit-scale problem with positive noise and moderate innovation variance. Compare the registered metadata, blob values/types, arena offsets, group membership, packed parameters and three Gaussian marginals after reload. Max-product rejects Gaussian/hybrid groups. Both auto and flood passed in 30.37 s via uv run --frozen --no-sync pytest -q -o addopts="" tests/test_serialized_factor_workflow.py. The auto path stays in the short suite and the explicit flood duplicate stays opt-in. Implementation changes are confined to the witness, its dashboard registration, and the user-guide link.

**2026-11-28T16:21:14Z**

The canonical four-worker dashboard gate on c6521cb passed all 2,839 selected tests. Dashboard wall time was 430.488 s. The log and HTML are preserved in ~/agent-share/cffg-backlog-gates/csfw-o8xf/. This closes the bounded AC2 witness; cff-ahps stays open.
