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

**2026-12-30T23:30:08Z**

Additional pre-code finding — Named v2 windows fingerprinted the dynamic C prior twice. Identical bindings with a different constructor seed for C restored unclocked but failed when bindings={} was supplied. Reuse compiled goal-prior owners for both static digests. Accept the old v2 base digest only when it matches all original arrays. Ensure an unowned C remains static. Verify failed planning, restore and retry under both versions.

**2026-12-30T23:30:30Z**

Named v2 now hashes the same active learned-goal exclusions in both digests. Original v2 fingerprints remain accepted for matching programs. The new focused test preserves a previous stage through a budget failure, restores with a different constructor prior, retries successfully and checks strict legacy identity.
