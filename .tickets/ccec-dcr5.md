---
id: ccec-dcr5
status: closed
deps: []
links: [ctcp-qodi]
created: 2026-11-28T17:45:53Z
type: task
priority: 2
assignee: coopwilliams
---
# Explain the curiosity spike on the recorded corridor warmup

## Background in Plain English

In the stopped corridor experiment, an unlikely move in a familiar situation raised the learner's estimate of how much it could learn by trying that action again. Cooper asked whether an exact learner with the same beliefs about change would also have crossed the original readiness ceiling. The archive identifies the starting situation, action and result on each of the 128 warmup steps for development seed 19511.

## Outcomes / Acceptance Criteria

1. Bind the replay to the archived version 2 protocol and trace hashes for seed 19511.
2. Compare the recorded pre-action forecast at each step with an exact calculation that allows the movement rule to reset and an exact calculation that keeps the rule fixed.
3. Reconstruct the library's compressed update independently, including on steps without observations of the target transition.
4. Report scores immediately before and after the rare move, the final eight-step maxima, and the verdict under the original ceiling of 0.08 nat.
5. Check the exact calculation independently and qualify the interpretation as evidence for this development trace.

## Methodological Suggestions

Each possible time of the most recent reset gives one explanation for the observed outcomes. Keep the probability of each explanation and its two outcome counts. The archive also contains the native forecast counts for comparison.

The nearest architecture change path is the runtime numerical or status invariant. This offline reporting tool reads fixed artifacts. Host/JIT, flooding/scheduled, single/batched and checkpoint versions are N/A because the replay does not modify or execute those surfaces. Check the derived artifact with independent arithmetic and input hashes.

## Future work

The behavioral comparison in ctcp-qodi remains stopped. Any change to the learner or new evaluation would be separate work.

## Definitions

- **Reset hazard** is the assumed chance that the movement rule is redrawn at one step.
- **D1 novelty** is the information the learner expects one more observed move to provide about the current movement probabilities, in natural-log units called nats.
- **Beta distribution** represents uncertainty over one probability with two possible outcomes.

## Notes

**2026-11-28T17:51:19Z**

All five criteria met on the 128 recorded warmup ticks for development seed 19511. The column had 45 visits, including a stay on tick 126. Forecasts use only outcomes from earlier ticks. At ticks 126 and 127 the stored learner gave 0.06088452 and 0.14708965 nat. The exact reset model gave 0.02572612 and 0.08227648 nat. Both breached the original 0.08 ceiling at tick 127 alone during the final eight. The exact fixed-rule model gave 0.01064695 and 0.01050387 nat and peaked at 0.01114173 during that window. Before the stay, its probability was 2.51% under the stored forecast, 9.50% under the exact reset forecast, and 8% under the physical law. The approximation amplified a spike already present under exact inference. This one tape supplies no frequency estimate or post-change behavior.

Independent verification asked whether summing over the last reset at each tick reproduces the exact sequential filter. A separate standard-library calculation used rational Beta segment likelihoods and harmonic-number entropies. The maximum discrepancy across both assumptions and all 128 ticks was 8.33e-16 nat for novelty and 7.78e-16 for movement probability. Both verdicts agreed. Reconstructing the separate compressed learner also reproduced every recorded forecast and posterior count within the checks in the tool. The largest novelty discrepancy was 1.56e-15 nat. This supports the numerical conclusion on this recorded path. Independent source, curves and comparison are at ~/agent-share/changing-corridor-exact-19511/{segmentation.py,preaction-d1.json,all-ticks-comparison.json}.

Reproduce with `uv run --frozen python tools/changing_corridor_exact_replay.py`. Repeated execution reproduced the tracked notes/changing-corridor-readiness/v2/exact-replay-19511.json byte for byte, SHA-256 7dc98dee1533c5269da9d4c829d410c2d65b53bfb908088f43c3919497c6ee86. The tool verifies the original protocol, tape and readiness hashes. The initial Beta(1,1) case, original readiness windows, independently recomputed curves, py_compile, git diff --check and tk dep cycle all passed. The isolated reporting-tool gate applies because the only executable change is an offline reader of archived data with no library or simulator imports. The comparison stays closed at its recorded stop. No new trajectories were generated.
