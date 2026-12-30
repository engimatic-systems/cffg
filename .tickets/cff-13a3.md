---
id: cff-13a3
status: closed
deps: []
links: []
created: 2026-12-21T22:34:00Z
type: chore
priority: 3
assignee: coopwilliams
tags: [docs, learning, guides]
---
# Clarify MeanTrainer online method receivers and TrainingStep.state carry in Guide 04

## Why / Capability

In `docs/guides/04-learning-and-bundles.md` (§2, line 36), the **Streaming point
updates** row lists `initial_online_state(key=...)`,
`step_online(state, readings, tick=state.tick)`, and
`save_online_checkpoint` / `load_online_checkpoint` without their `MeanTrainer`
(or `NeuralTrainer`) receiver and tells callers to *"carry the returned state"*.
In `src/cffg/training.py:241-298`, all four are trainer instance methods and
`step_online(...)` returns a `TrainingStep` whose `.state`
(`OnlineTrainingState`) must be carried to the next call (passing `TrainingStep`
directly raises `ValueError`).

## Acceptance Criteria

1. Update `docs/guides/04-learning-and-bundles.md` (§2, **Streaming point
   updates**) to qualify `MeanTrainer.initial_online_state`,
   `MeanTrainer.step_online`, and `MeanTrainer.save_online_checkpoint` /
   `load_online_checkpoint` (noting `NeuralTrainer` shares the online API).
2. State explicitly that `step_online` returns a `TrainingStep` whose `.state`
   (`OnlineTrainingState`) is carried across ticks—including all-masked ticks
   where `step.applied` is `False` while `step.state.tick` advances.
3. Keep `docs/guides/04-learning-and-bundles.md` within its `<= 420`-line budget
   and 3-sentence paragraph cap, and pass `uv run python tools/check_docs.py`,
   `uv run pytest tests/test_hygiene.py tests/test_readme.py`, `tk dep cycle`,
   and `git diff --check`.

## Design & Guardrails

- Documentation-only clarification verified against `src/cffg/training.py` and
  `examples/physical_mean_training.py`.
- Change-path row: `N/A` (user-guide accuracy).
- Duplicated execution surfaces: `N/A`.

## Notes

**2026-12-26T07:57:32Z**

Consolidated into cff-2hf1 (single P3 doc and gate hygiene sweep).
