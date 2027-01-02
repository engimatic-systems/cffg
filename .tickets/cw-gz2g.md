---
id: cw-gz2g
status: closed
deps: [cwp-zxso]
links: []
created: 2026-12-30T15:04:52Z
type: bug
priority: 2
assignee: coopwilliams
---
# Validate compact clock parameters and readouts against their scoped plate owners

A shared learnable available on the grounded graph fails compact clock validation as unknown. Command and output declarations currently have the same top-level-only lookup.

## Design

Pre-code check — New IR field / edits and Learnable or checkpoint feature. Reuse the sparse scoped declaration projection already used by AgentSpec. Reject absent, stale or ill-typed addresses before allocating. No change to numeric, scheduling, restart or JIT paths.

## Acceptance Criteria

Clock parameter, output, action and duration bindings resolve nested private and shared owners consistently before and after expansion, including invalid or stale names. Exercise a shared owner on the edit and replay qualification.


## Notes

**2026-12-30T15:06:01Z**

The compact clock verifier now shares the scoped projection with AgentSpec. Nested shared and private owners, command durations and resize invalidation agree with the grounded declarations. The targeted clock, scheduling, interval and nested-plate run passed 46 tests. No device state, serialization or new scheduling behavior.
