---
id: cgfs-ot9h
status: closed
deps: [cgfs-qdj0]
links: []
created: 2026-12-02T18:42:33Z
type: feature
priority: 2
assignee: coopwilliams
---
# Qualify numeric goal regions and penalties on continuous planning factors

## Background in Plain English — WHY

Modelers want to specify numeric targets, ranges and costs on real-valued quantities. Their meaning depends on which graph factors can carry the requested goal backward during planning.

## Outcomes / Acceptance Criteria — WHAT

1.1 Implement the approved numeric region and penalty forms on explicitly qualified native families. Exercise each method with one simple analytically checkable case.
2.1 For an affine Gaussian point target, match a normalized likelihood and preserve uncertainty outside the sensed directions. Demonstrate band endpoint semantics on a compatible interval model.
3.1 Report unsupported constructions precisely and exercise sparse/improper, float32 and larger-domain inputs. Document the qualified scope.

## Methodological Suggestions — HOW

Use the family table and the architecture index for factor ownership, normalization and serialization. Separate the authoring vocabulary from each qualified lowering.

## Future work

Timed and rolling bindings belong to cgfs-oqid. Any new factor algebra needs its own focused numerical qualification.

## Definitions

A lowering gives a declaration native graph factors. A Gaussian target uses a mean and covariance to define relative preference.

## Notes

**2026-12-02T23:39:48Z**

Architecture change paths are IR/source reconstruction and runtime numerical invariants. Use standard serialized factors and native host/JIT, single/batch and auto/flood inference. Compare saved and reloaded source on calibrated Gaussian and interval examples. Exercise proper covariance, exact/empty interval support, f32/f64 and high dimension. No new solver or learned checkpoint shape.

**2026-12-03T00:15:51Z**

Qualified at 6ee7a0f. Native Gaussian, interval and finite factors retain their calibrated graph ledgers after source bundle reload. Simple cases include a projected N(2, 0.5) posterior, half-open hard and finite-miss bands, shared finite verdicts and sparse or impossible support. Focused coverage includes f32/f64, 32-dimensional Gaussian, 16-dimensional intervals, 1,024 joint assignments and exact Boolean completion at scalar cut boundaries. The canonical dashboard passed 3,584 tests in 646.911 s. Report #283 demonstrates six cases on this same source with independent numerical references. Gaussian bands and unrestricted continuous path forecasts lack a native lowering; the host can score realized readings. See README sections Continuous goals and penalties and Goals on a rolling agent.
