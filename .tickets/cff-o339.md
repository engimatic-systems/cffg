---
id: cff-o339
status: open
deps: [cgir-01n4]
links: []
created: 2026-12-16T07:02:22Z
type: task
priority: 2
assignee: coopwilliams
---
# Recover the ten-minute short-suite budget without reducing coverage

The four-worker gate measured 627.669, 643.55 and 674.781 seconds on successive stacks. Preserve all correctness and numerical protection while reducing repeat execution costs.

## Design

Follow the test discovery and execution change path. Check serial and four-worker collection, JAX cache identity and dtype isolation. Numerical kernels and checkpoint formats are N/A. The latest 3745-test report includes 25.482s for the archived PCGym window, 22.255s for registration and 20.166s for the float32 masked chain. Independent worker durations overlap.

## Acceptance Criteria

Use measured per-test times to find redundant work, retain the full default test selection and assertions, and measure a complete passing dashboard run under 600 seconds on the qualified host. Separate cold-start measurements and estimates. Consult Cooper before any coverage trade.


## Notes

**2026-12-16T08:52:11Z**

Measured 694.543 s at #321 with all 3792 tests complete. Slowest case was the new online streaming resume (27.326 s) with fresh JAX charts across trainers. Investigate reusable dynamic chart coordinates while preserving cross-data restart parity. Existing PCGym 23.522 s and physical training registration 23.120 s.
