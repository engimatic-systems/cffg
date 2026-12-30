---
id: cwp-svr4
status: closed
deps: []
links: [cwp-xqoz]
created: 2026-12-23T20:46:42Z
type: task
priority: 1
assignee: coopwilliams
tags: [planning, wave15]
---
# Make the time, learning and history proofs independently schedulable

Turn the draft into reviewable math and execution tickets. Give rolling and two-rate users an incremental way to test actual actions, delayed learning, goals and memory.

## Design

Roadmap and tickets only. Architecture index and all four duplicate surfaces N/A for this planning change. Children name the affected paths.

## Acceptance Criteria

Check both positive and negative paths. Verify the runnable roots and their dependency trees, cite the numerical probes and keep the vision intact.

## Notes

**2026-12-23T20:53:02Z**

Verified with tk ready, tk blocked, tk dep tree --full cap-d9ci and
cap-wy3h. Each bracketed group needs every input. Prerequisite --> dependent.

    ready cap-toqt --> cap-ttwq --> cap-t93p
    ready [cwp-sn63, cap-toqt] --> cap-fffn
    ready cwp-tw3w + cap-fffn --> cff-03s5
    ready cwp-184a + cap-ttwq --> cwp-ploz
    [cap-t93p, cap-fffn] --> cff-7i74
    [cff-7i74, cff-03s5, cwp-ploz] --> cap-d9ci
    ready cap-hn8q --> cap-wy3h --> if approved cap-zgem --> cap-a5vd

Wave 1.5 needs cap-d9ci and the decision, independent of its sign.
Reviewed D16, Part II, compression and solver ownership. See the individual
oracle tickets. Keep experiments and actual schedules downstream.

**2026-12-23T20:53:21Z**

Done. Time, two-rate credit, facing-pair goals, paired topologies and conditional memory are separate. The next implementation roots are above. The public Aelfrice sensor test at 5209499 is independent supporting evidence, not a dependency. Documentation and tickets only. uv run python tools/check_docs.py, uv run pytest tests/test_hygiene.py tests/test_readme.py (8 passed), tk dep cycle and git diff --check passed.

**2026-12-24T18:50:21Z**

The earlier tree predates rolling checkpoint consolidation. See cwp-n1q8 for the additional cap-d9ci prerequisite. Use current tk dependencies.
