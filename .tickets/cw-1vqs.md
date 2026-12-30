---
id: cw-1vqs
status: closed
deps: [cap-d9ci]
links: []
created: 2026-12-30T23:21:56Z
type: bug
priority: 2
assignee: coopwilliams
---
# Preserve pending goal dtype and filter energy at restart

An unclocked rolling C-only f32 probe serialized an outstanding goal through JSON and restored f64 counts. Its public boundary identity changed. After observe, filter_energy restored as None despite a signed evidence receipt.

## Design

Pre-code check — Learnable or checkpoint feature. Restore using the recorded probability dtype after numeric validation and the bounded receipt for unclocked evidence. Reject incomplete staged counts before installing. Host codec only, no new IR or solver. Verify with current/legacy, f32/f64 joint and C-only windows.

## Acceptance Criteria

Checkpoint an outstanding proposal and a completed observation. Preserve boundary, counts, retry and signed filter energy. Reject malformed count values and partial owner sets atomically.


## Notes

**2026-12-30T23:22:43Z**

The f32 proposal now restores with the identical boundary digest and the completed filter retains 0.69314718 instead of None. Reject lossy JSON casts and incomplete pending sets before mutation. The focused two-owner regression passed, including a truncated legacy stage. cwp-dd3u runs the full integration suite.
