---
id: cw-aqlj
status: closed
deps: [cff-831g]
links: []
created: 2026-12-30T16:34:30Z
type: bug
priority: 2
assignee: coopwilliams
---
# Keep the first switched affine sweep finite after a centered learning update

The second rolling proposal after a two-regime observation can fail on the first soft sweep in float32, even when the transition is frozen. Reproduce the nonfinite step message independently of a particular rolling fixture.

## Design

Pre-code check — Message rule, energy and sufficient statistic. Isolate which outgoing component violates the Gaussian admission contract, reuse existing projection machinery and preserve invalid-input diagnostics. Check JIT/eager, f32/f64, vacuous cavities, log-zero gates and rescaled gains. No checkpoint or solver changes.

## Acceptance Criteria

A learned pair of gains survives vacuous initialization and the rolling follow-up, with no admission widening for invalid cavities. Retain rank checks and re-run switched factor and hybrid tests.


## Notes

**2026-12-30T16:38:38Z**

The first flood sweep can have one proper parent and a fresh vacuous coordinate. A nonzero column maps that free coordinate to an unbounded image. A rounded Schur difference went negative. The mixture kernel now certifies this case before collapse while checking invalid cavities, noise and gains. Regression failed pre-fix and passed afterward. All 60 mixture-rank and switched-affine tests passed with both slow and default cases in 185.85s. The next rolling proposal converged for frozen and learned tables in both dtypes. Shared single and batched message path, no API or checkpoint change.
