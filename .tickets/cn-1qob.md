---
id: cn-1qob
status: closed
deps: [cn-weqe]
links: []
created: 2026-12-23T06:24:05Z
type: task
priority: 2
assignee: coopwilliams
parent: cn-9y6j
tags: [noumenal]
---
# Calibrate learned sensor messages for terminating data ports

A camera trained under a different class prior should add only its new information.

## Design

Reference rows New factor or rule family and Runtime numerical or status invariant. Compose terminating ports with existing factors.
No runtime changes. Architecture index consulted. Engine, Colony, learning, host/JIT, ledger, checkpoint and Studio implementation changes N/A. Use existing public surfaces.

## Acceptance Criteria

Train and calibrate separately. Swap deployment priors. Check exact discrete and continuous reference updates, missing inputs, unsupported priors, float32 and extreme odds. Document evidence constants and rejected Gaussian sites.

## Notes

**2026-12-23T06:25:13Z**

How to supply neural evidence? A bounded binary event through matrix_cat and a one-slice identity LGSSM realize the posterior, with separate scale corrections. Sources tests/test_runtime_status.py:14, src/cffg/models/kalman.py:49, upstream docs/capabilities.md:220. High confidence.

**2026-12-23T06:27:14Z**

D22 sensor conversion and held-out prior swap passed. uv run --frozen pytest -q tests/test_noumenal_recognition.py passed three cases. The sensors module produced 0.239 corrected vs 0.489 naive nats. A calibrated likelihood ratio still lacks the absolute frame density. Joint application follows separately.
