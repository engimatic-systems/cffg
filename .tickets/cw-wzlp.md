---
id: cw-wzlp
status: closed
deps: [cdr-d5zu]
links: []
created: 2026-12-30T19:05:46Z
type: bug
priority: 2
assignee: coopwilliams
---
# Propagate a signed Gaussian output site through a proper affine integral

A coupled predicted preference returns a legitimate negative precision. With u and w|u both of variance .5, y predictive N(.5,5), C=N(y|w,1), Engine declares convergence at w=(.25,1.75) but leaves u=(0,.5). The combined conditional is proper. linear_backward silently replaced the signed site by a vacuous one, breaking adjacent marginal consistency and the score.

## Design

Pre-code check — Runtime numerical or status invariant. Reuse the signed Schur complement in gaussian_linear and its ordinary affine consumers. Keep existing stable projection for PSD and rank loss, preserve transient and invalid-input policy. Verify VM energy, derivatives and host/JIT execution. No new IR or checkpoints.

## Acceptance Criteria

Require u=(.125,.6875) and FE .5 log(4 pi)+5.25/4. Exercise signed and null-precision tilts with finite combined SPD, improper combinations, ordinary PSD, f32/f64, rank loss and 10x. Keep existing nonfinite and unsupported geometry guards.


## Notes

**2026-12-30T19:06:28Z**

Side probe — The registered linear kernel gates both cavity directions on PSD in gauss.py, and gaussian_projection.likelihood_axes clips negative eigenvalues. Use each unshifted conditional block instead on resolved signed sites, reuse the backward JVP elimination and share forward curvature with the conditional preference. Retain existing QR and partial projections on PSD and active-rank inputs. High confidence. A public solve reproduced the stale prior and a false score of 2.3748871235.

**2026-12-30T19:08:53Z**

Both directions now use direct integration for resolved signed sites and retain rank-aware QR on positive sites. Falsified the stale-prior result and verified (u=.125, variance=.6875, FE=2.5780121235) through the upcoming conditional composite. 111 related Gaussian, Kalman and affine tests passed including slow, f32/f64, 10D mixed signed/positive/flat batches, improper sites, rectangular maps and JVP. A public integration regression accompanies cff-toie.
