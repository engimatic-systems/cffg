---
id: cw-uzy8
status: closed
deps: [cgir-d7lm]
links: []
created: 2026-12-31T00:31:15Z
type: bug
priority: 2
assignee: coopwilliams
---
# Keep scalar truncation derivatives finite at an open endpoint

A finite threshold with an absent opposite endpoint yields NaN in the reverse derivative of tilted variance. The unused uniform-interval calculation squares an infinite width before masking. This blocks Gaussian event updates when the threshold follows the cavity location.

## Design

Pre-code design check — Runtime numerical or status invariant. Mask the unused width before any square or log in kernels/gaussian_interval.interval_moments. Reuse the flat finite uniform case unchanged. Check direct, JIT and vmap derivatives in both dtypes against finite differences at moderate and remote limits, including the reflected direction. Degenerate support, improper flat inputs, narrow and scaled cases retain existing statuses. Shared scalar algebra covers both schedules, no checkpoint or transport changes.

## Acceptance Criteria

Finite reverse gradients agree with the derivative of the one-sided variance in both directions and precisions. Existing uniform-case and support tests pass.


## Notes

**2026-12-31T00:33:33Z**

Finite operands before the square and log retain flat finite-interval behavior. Direct and vmapped JIT reverse derivatives at ±1 and ±9 agree with independent erfcx finite differences in f32/f64. CFFG_SUITE_CACHE=1 uv run pytest -q tests/test_gaussian_interval.py -k 'conditional_moments or variance_derivatives' passed 4 tests including scale, empty and improper inputs. Combined dashboard gate follows in cwp-0t4k.
