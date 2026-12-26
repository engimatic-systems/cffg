---
id: cwp-u1ji
status: closed
deps: []
links: []
created: 2026-12-26T03:51:29Z
type: task
priority: 1
assignee: coopwilliams
tags: [roadmap, review]
---
# Refine Wave 4 proofs for missing turns, hidden commitments and shared evidence

## Why / Capability

Turn the gaming review into small, reproducible tests of what a modeler can
express. Keep the engine useful before anyone scores a game.

## Acceptance Criteria

- Make zero-time readings and forced sparse gaps explicit in cap-ttwq and
  cwp-t43s. Preserve honest evidence, actions and restart.
- Clarify fixed reference cases for cff-4ya5, cff-gftu, cff-ons0 and cwp-huea.
  Separate game claims from local qualification.
- Keep one coordinator check for a sandboxed worker. Verify the existing
  dependency paths without adding a campaign gate.

## Design & Guardrails

- Roadmap and tickets only. Architecture change-path row and duplicated
  execution surfaces are N/A. Future proofs retain their runtime and
  checkpoint obligations.

## Notes

**2026-12-26T03:52:53Z**

The clock, sparse model and proofs now specify what changes on a new
reading, a passive wait or a public reveal. The coordinator can clear a
sandboxed worker. No new prerequisites. Next start with cap-toqt or a
parallel root. Do not infer task performance from these checks.

Selected paths from tk ready, blocked and dep tree --full.
Prerequisite --> dependent. Stars mark ready roots. Other inputs omitted.

    * cap-toqt --> cap-ttwq --> cap-t93p --> cff-7i74 --+
    * cff-16sy -----------------------------------------+--> cwp-t43s --> cff-4ya5
      cap-fffn --> cff-03s5 ----------------------------+
    * cff-uerz --> cff-ons0
    * cff-yzap --> cff-gftu
    * cwp-657c --> cwp-huea

Passed uv run python tools/check_docs.py, uv run pytest tests/test_hygiene.py
tests/test_readme.py (8), tk dep cycle and git diff --check. Planning only.
