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

**2026-12-30T17:22:44Z**

Zipper 3 revision pre-code check — The original fix was incomplete. The review reproduced a rotated rank-one cavity and a staggered pair of priors in a proper tree. Replace the caller-specific shortcut in mixg with a square-root projection in gaussian_components.forward_component, sharing the balanced input elimination and fixed-rank derivative with the existing Gaussian kernel. Keep a separate certificate for lost directions and retain resolvable null-space tilts. Preserve invalid diagnostics. No IR, scheduling, public API or checkpoint change. Test f32/f64, rotated and scaled singular input, exact zero support, finite tilts, shared-subspace rank, eager/JIT/vmap, flood and auto.

**2026-12-30T17:22:44Z**

Independent side probes — how to certify a vacuous image without a rounded Schur difference? For SPD noise and a truly flat parent, image precision rank equals output width minus rank of the free gain. Existing gaussian_components._rank_evidence and vm/mixture_rank.py distinguish a resolved full row span, a true zero map and a partial span. The latter may still convey information and must stay unready. The analytic two-dimensional control gives mean 74/133 and variance 59/133. Reproduction on 128 well-conditioned 2D maps found 39 invalid and one spuriously proper result in float32. High confidence from a direct device probe plus independent graph reproduction.

**2026-12-30T17:30:46Z**

Resolved at the shared kernel. The two caller paths now use the same balanced design SVD and fixed-rank derivative as ordinary Gaussian elimination. Removed the axis-only shortcut. Five regressions failed before the correction, including staggered flood and rotated inputs. Orthogonal projection preserved the correct status on all 512 fully free maps and 1,800 rotated rank-one maps per dtype. All 148 Gaussian, mixture and affine checks passed including slow tests. D03.1 records the rank and tilt identities.
