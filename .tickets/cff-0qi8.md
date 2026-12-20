---
id: cff-0qi8
status: closed
deps: [cff-grun]
links: []
created: 2026-12-19T15:34:25Z
type: task
priority: 2
assignee: coopwilliams
---
# Bound the local dashboard compilation cache at 2 GiB

Reuse JAX executables across trusted default-suite runs and worktrees on Apple silicon and NVIDIA hosts. Keep storage finite and preserve exact default coverage without choosing the device for the user.

## Design

Follow the tooling verification path. No engine change-path row. Keep dashboard, pytest controller and xdist workers aligned. Host/JIT, scheduling and batching retain existing execution. No checkpoint or model changes. Use a private per-user location, an explicit uncached mode and an indexed eviction policy.

## Acceptance Criteria

Enforce a 2 GiB cache with least recently used eviction shared by workers. Preserve JAX executable keys, dtype isolation and device configuration. Check a smaller limit under contention, invalidation, disabled mode and reuse in a new process. Qualify with a complete passing default dashboard and inspect warm wall time. Distinguish measured and untested devices.


## Notes

**2026-12-19T15:42:15Z**

Why use an indexed store? High confidence from JAX 0.10.2 _src/lru_cache.py and _src/compilation_cache.py. The built-in bounded store locks and scans every file and access-time sidecar for a new key. With 23,000 entries a measured insert took 541–564 ms and a missing sidecar raised FileNotFoundError. The public API exposes directory and reset controls only. Use a pytest-only constructor adapter, retain JAX keys and verification, and disable auxiliary XLA files. No new dependency.

The first stress test series exposed a race between eviction and a delayed write. Both now share a write transaction. Three runs of four processes writing 300 distinct 8 MiB payloads each retained 255 entries in 2,141,343,744 bytes and passed integrity_check. 53 serial runner, verifier and cache tests passed. The same group plus Kalman and interval checks passed all 56 on four workers with strict cache errors. Full default cold and warm results to follow.

**2026-12-19T16:01:30Z**

Implemented in 282af4a5. The dashboard opens a private 2 GiB SQLite LRU with a 10 ms minimum, or accepts --no-jax-cache. JAX still owns platform choice, keys and executable validation. Update the pytest-only adapter if JAX's private file cache constructor changes. No NVIDIA hardware was available. Linux path and CUDA preference checks passed.

On the M2 Max, four workers passed all 3,872 tests with zero skips in 686.944 s empty and 327.085 s warm. The cold run logged the known JAX GC warning during teardown. Complete records and exit zero on both. The warm database had 23,470 entries in 418.4 MiB and passed integrity_check. The three CSTR and float64 mask slow cases passed with strict cache errors, cold and warm. No coverage moved.
