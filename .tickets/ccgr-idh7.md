---
id: ccgr-idh7
status: in_progress
deps: [cgfs-ot9h]
links: []
created: 2026-12-02T23:49:27Z
type: task
priority: 2
assignee: coopwilliams
---
# Show what precision and hard bounds do to two continuous state beliefs

## Background in Plain English — WHY
Model builders can set a target tolerance or a penalty for missing an interval. The authored strength alone does not tell them how much posterior probability will fall near their target.

## Outcomes / Acceptance Criteria — WHAT
1. Run native state inference for a two-coordinate position, changing the precision and sign of an x target. Show the unaffected independent y coordinate.
2. Run a scalar gauge with a hard allowed band and a finite miss cost. Measure attained mass, absolute Bethe free energy and a disjoint infeasible case. Check against independent integrals.
3. Publish an offline interactive guide, measured evidence, credit and reproduction instructions on a separate review branch based on the qualified implementation. Verify mobile, keyboard and served bytes.

## Methodological Suggestions — HOW
Use public goal authoring, bundle round trip, Engine readouts and a closed-form oracle. Use the architecture goal-authoring change path. This isolated report consumes native execution. Engine kernels, ledger, lowering, persistence and scheduling changes are N/A.

## Future work
Closed-loop execution and empirical outcome frequencies require a controller and plant. They are outside this two-model companion.

## Definitions
Precision is inverse variance. A miss cost in nats sets the log weight outside the band. Posterior mass is the integral of the normalized state belief over the band.


## Notes

**2026-12-02T23:55:18Z**

Development checks use six independent CPU float64 models, each through lower, bundle save/load, compile, run and a public native marginal. Independent Gaussian product and piecewise interval integration check means, covariance, in-band posterior mass, normalization and absolute BFE. Disjoint hard support must return INFEASIBLE with positive infinite BFE. The guide uses an offline local evidence record. No production, selection, test discovery or dependency changes.
