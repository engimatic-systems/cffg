---
id: cw-dklw
status: closed
deps: [cwp-vsda]
links: []
created: 2026-12-30T23:09:51Z
type: task
priority: 2
assignee: coopwilliams
---
# Separate switching-path replay from the closed-loop comparisons

The 4440-pass warm suite took 505 seconds. Four workers accumulated 356, 490, 363 and 405 seconds with 66 seconds of switched-option cases on the critical worker. Added assignment checks run in that same group.

## Design

Pre-code design check — Tooling and Studio. Group simulator-free path enumeration, projected ledger and sparse filter checks in their own test file. Use the existing shared reference and EPIC_FILES. Preserve all cases, markers and assertions. No scheduler, library or persistence changes. Host/JIT, mapped and dtype coverage unchanged.

## Acceptance Criteria

Verify unchanged scenario inventory and a passing full warm run under 500 seconds.


## Notes

**2026-12-30T23:18:31Z**

Split simulator-free filtering cases into test_switched_replay.py and moved the common command assertion into the shared fixture. Compared identical ASTs for 10 test and helper definitions, including decorators. All eight parametrized cases still collected. Updated the dashboard index and D03 link. Complete suite improved from 506s to 487s with 4440 passes and 3 skips and the existing scheduler.
