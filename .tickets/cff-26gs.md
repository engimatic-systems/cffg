---
id: cff-26gs
status: open
deps: [cff-o339]
links: []
created: 2026-12-19T16:01:31Z
type: task
priority: 3
assignee: coopwilliams
---
# Bring first-run dashboard time under ten minutes

Make the first default run fast on a developer host without an existing JAX compilation cache. At 282af4a5 all 3,872 cases passed in 686.944 seconds starting empty, compared with 327.085 on replay.

## Design

Use the tooling verification path. Profile repeated setup and compilation across the whole four-worker run, including the 28.0 s masked mixture chart, 22.2 s archived PCGym window and 21.9 s serialized workflow. Durations overlap. Preserve independent state, both precisions, scheduled and batched behaviors, restart and numerical assertions. No matching architecture row for the runner.

## Acceptance Criteria

Measure a complete passing dashboard under 600 s with a newly created, empty cache on the qualified host. Report warm time separately, preserve all default IDs and coverage, and verify worker integrity and the 2 GiB cap. Consult Cooper before trading coverage for speed.


## Notes

**2026-12-19T16:01:52Z**

The previous qualification retained the default selection, with new tests for the cache. Use a new private JAX_COMPILATION_CACHE_DIR for a cold measurement so existing developer entries remain available.
