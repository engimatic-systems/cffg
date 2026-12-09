---
id: ccgr-idh7
status: closed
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

**2026-12-03T00:03:12Z**

Sealed on the clean continuation 6ee7a0f16db5fec44508d71e2edb5151c042c1df with JAX_PLATFORMS=cpu uv run --frozen --no-sync python tools/continuous_goals/measure.py --output ROOT. Six serialized native cases passed all independent assertions, including the infeasible case. The tighter goal raises x alignment mass from 22.28% to 56.64%; the swapped target mirrors x and preserves independent y. Gauge posterior mass is 50% with the finite penalty and 100% with the hard band, with positive infinite energy for disjoint hard support. Carbon Low supplied two explanatory sentences, edited and checked by Codex. Hosted and file-mode Playwright checks passed at 390 and 1280 px for six settings, keyboard, playback, status, local links and width. All three served files are byte-identical to the archived output. Evidence SHA256 fcb33d05598e284951532efaed2638bcfa0a105956b0a7962344d553e883d654. Reproduction, numeric source and authorship are recorded in notes/goal-formulation/continuous/provenance.json. Isolated report tooling qualifies by native samples and changed-artifact checks; the production team owns its separate gate.
