---
id: cff-o339
status: closed
deps: [cgir-01n4, cff-grun, cff-0qi8]
links: [cff-grun]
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

**2026-12-18T05:52:25Z**

At 738f58df, four workers passed all 3,778 default tests in 693.01 s. Largest individual durations were the archived PCGym window (21.821 s), registration (21.531 s) and float32 masked ticks (20.672 s). The five added Studio cases took 19.567 s of aggregate worker time, mainly interval growth (9.939 s) and HTTP admission (9.272 s). Durations overlap across workers. Preserve energy and pre-enqueue checks when investigating shared setup costs.

**2026-12-18T06:44:45Z**

At 1e50875c, four workers passed all 3,794 default tests in 708.88 s. The archived PCGym window took 23.801 s, registration 22.162 s and the auto mixed-family workflow 20.108 s. The new shared-unit cases took 12.255 and 11.677 s, the scaled-sensor cases 8.216 and 7.604 s. Worker timings overlap. Investigate repeated JAX compilation while keeping both dtypes, selector orders and analytic checks.

**2026-12-18T18:44:40Z**

Second #316/#317 review at 917efe5e. Four workers completed 3,799 default tests in 726.418 s. PCGym archived window took 22.740 s, registration 20.849 s and the float32 masked chain 19.772 s. The five new rotated-rank and tilt cases totaled 6.403 worker seconds with overlapping execution. Retain the accuracy and coverage checks.

**2026-12-16T08:52:11Z**

Measured 694.543 s at #321 with all 3792 tests complete. Slowest case was the new online streaming resume (27.326 s) with fresh JAX charts across trainers. Investigate reusable dynamic chart coordinates while preserving cross-data restart parity. Existing PCGym 23.522 s and physical training registration 23.120 s.

**2026-12-16T09:43:48Z**

Final Wave 1 dashboard passed all 3802 cases on four workers in 709.176 s. The longest individual cases were online training continuation (26.631 s), mixed-mask adaptive chart isolation (26.432 s), registration and legacy work counts (23.107 s), and PCGym (22.186 s). Worker times overlap. Compare chart compilation reuse with both dtype orders and live mask patterns before changing any scheduling. Coverage remains intact.

**2026-12-19T02:34:30Z**

Audit of main at 69de1517. Why keep the final gate? Of 26 local dashboard entries from 7c2b48b through 026ca7c0, six failed (67 of 293 run minutes). cff-94mg caught a traced-mask defect after focused passes. The 26 recorded commits differ in test inputs even ignoring runtime history. Agent roles and dirty state are unknown. Recommend focused review and one owner per landing candidate, eventually required CI. No policy change.

What is already qualified? cia12-ibdi measured 431.397 s for 2,838 cases with four workers and fixture reuse on the M2 Max. High confidence in the recorded run, no separate effect estimate. The #324 preview at 026ca7c0 matched the merge tree. All 3,862 passed in 755.911 s, with 2,897.913 summed case seconds. At fixed costs perfect four-way balance still needs 724.48 s. The four largest files account for 13.7%.

Focused pilot at 69de1517 on M2 Max, Python 3.12.13, JAX 0.10.2. Ran gaussian_interval, mixture_rank, physical_mean_training and hybrid_engine with four loadfile workers. Identical 75 IDs passed each time. Wall seconds with JAX disk cache off / empty / warm were 115.466 / 101.544 / 71.827 at a 0.1 s threshold. All three partial reports were correctly rejected by validate_junit. One sample each, no suite estimate. Local data in ~/agent-share/cffg-suite-audit-69de1517/.

Next measure full cold and warm gates with private local caching, comparing IDs, skips, dtype and mask ordering, memory and disk cost. Keep the 600 s target open. No cases moved. No test execution changes in this audit.

**2026-12-19T09:12:29Z**

cff-grun qualified an opt-in 10 ms JAX disk cache on 69de1517. Median wall time was 322 s warm against 770 s uncached. Both changed-revision trials passed under 464 s. Empty caches still needed 681–702 s. All default cases remain required. Use notes/benchmarks/jax-persistent-cache.md for commands, evidence and cache trust limits. Next decide adoption and bound disk growth, then address the cold deficit. Runner defaults and validation policy are unchanged.

**2026-12-19T16:01:31Z**

At 282af4a5 all 3,872 default cases passed with zero skips. The 2 GiB cache meets the repeat-run goal in 327.085 s on the M2 Max. Cold start took 686.944 s and remains tracked in cff-26gs. No default coverage removed. See cff-0qi8 for concurrency and teardown details.
