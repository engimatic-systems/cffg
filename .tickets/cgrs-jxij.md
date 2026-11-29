---
id: cgrs-jxij
status: closed
deps: []
links: []
created: 2026-11-28T16:58:52Z
type: feature
priority: 3
assignee: coopwilliams
parent: cff-t2g3
tags: [glucose, offline]
---
# Score recorded eight-hour glucose episodes offline

## Background in Plain English

A reviewer needs to score a saved eight-hour simulator record without replaying a controller. The old experiment ran through the native stop and included later samples. A new score should show both how often a start reached the simulator's stop and how much of the recorded glucose lay outside each reported band.

## Outcomes / Acceptance Criteria

1. An importable offline scorer accepts eight-hour episode starts with stable IDs and elapsed model-glucose intervals. An empty or shortened start remains in the denominator and has an explicit incomplete outcome.
2. The scorer uses the first recorded native stop, including its step, elapsed time, direction and interval-average glucose. It counts the episode once and reports the number of trailing rows excluded.
3. Legacy reconstruction must be explicitly selected. It applies the pinned strict native rule and identifies its result separately from recorded flags.
4. The score separately reports inclusive 70–180 range counts, below/above range counts, strict below-54 and above-250 excursion counts, and the number of started episodes containing an excursion. Observed glucose fractions have a stated sample denominator.
5. Focused offline tests cover native boundaries, data-source selection, the retained 008 terminal and 014 excursion cases, incomplete starts, inconsistent records, and the old module's identity. The 24-hour reference, controller and simulation code retain their existing behavior.

## Methodological Suggestions

Read elapsed post-action model BG, not the sensor column. Use one explicit episode entry per start. Validate cadence and finite model BG while scanning the scored prefix. Mark legacy input explicitly and retain the source of each terminal count. Use small archived excerpts and compare real CSV counts offline. Runtime numerical or status invariant is relevant only to benchmark reporting. Engine schedules, host/JIT, single/vmap and checkpoint migrations are not affected. Sparse support and improper messages are inapplicable. Check nonfinite records, real numeric fields and both a tiny fixture and the archived 32,000 intervals.

## Future work

The open controller and prospective evaluation remain in cff-t2g3. Scoring recorded episodes does not run a simulator or depend on the stopped long-horizon planner.

## Definitions

Model BG is the simulator's interval-average blood glucose. The native stop is the pinned simulator flag for BG strictly below 10 or above 600 mg/dL. An excursion is an observed BG sample below 54 or above 250. An incomplete start ends before the planned clock and has no validated native stop.


## Notes

**2026-11-28T17:02:22Z**

The importable scorer is separate from glucose.py. Call score_recorded_episodes with one RecordedEpisode per explicit start and Interval rows for the observed prefix. Counts use observed model glucose through the first valid stop. Episode counts use all supplied starts, including empty or shortened ones. Raw native flags and explicit legacy-BG inference have separate started and stop totals. Inconsistent flags, invalid model readings and noncontiguous prefixes are errors.

Focused validation: uv run --frozen --no-sync pytest -q tests/test_glucose_scoring.py passed 23 tests. The production scorer processed the two retained archives from 5427d48 using metrics.csv as the supplied inventory and traces.csv model BG. Run 008 had 100 listed starts, 99 completions, one inferred low stop at step 111 / 333 minutes / 9.741013182396976 mg/dL, and 49 rows excluded from that start. Run 014 had 200 listed starts and 32,000 scored intervals, with 26,546 in range, 450 below, and 5,004 above. It had 50 low and 948 high excursions across 48 episodes, with zero inferred stops. No simulator module was imported. The archive contains no native flags or record of any missing starts.

Validation is scoped to a new standalone scorer and its isolated tests. It changes no existing simulator, runtime, benchmark metric, dependencies or suite selection. git diff --check and tk dep cycle passed. The 24-hour benchmark blob e4027f46 is identical to #222 and the historical 5427d48 tree. cff-t2g3 and cff-21ta remain open.
