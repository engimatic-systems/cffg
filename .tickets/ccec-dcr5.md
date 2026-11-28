---
id: ccec-dcr5
status: in_progress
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
