---
id: cwp-c5jm
status: closed
deps: []
links: []
created: 2026-12-26T07:57:06Z
type: task
priority: 1
assignee: coopwilliams
tags: [roadmap, hygiene, review]
---
# Add anti-bloat PR guardrails, cleanup tickets, Wave 2 rescope gate, and roadmap pruning

## Why / Capability

Prevent Amelia-Bedelia ticket accretion and core `src/cffg/` bloat across
Waves 1.5–4 while tightening the ticket backlog, adding pre-code design
checks, adding the Wave 1.5 → Wave 2 rescoping reminder, and mirroring the
pre-registered `BOZO` rival escape hatch.

## Acceptance Criteria

- Add anti-Amelia-Bedelia rule, `## PR writing` subtraction/modularity check
  (100k–120k core LOC soft ceiling, move-vs-deletion honesty), and pre-code
  design check rule to `AGENTS.md` (keeping `<= 300` lines).
- Add the concise pre-code design check to open Wave 1.5–4 feature tickets.
- Add `cwp-f7sb` (dead `tools/` pruning), `cwp-wath` (6 layered subpackages
  + AST import DAG + slim facade), `cwp-e76h` (freeze `Hierarchy` as D16
  oracle after `cff-03s5`), and `cwp-4tox` (Wave 1.5 → Wave 2 rescope gate).
- Expand `cff-r864` (non-AXIOM `experiments/` to `tests/oracles/`) and
  `cwp-723z` (unified `RollingAgent` surface); absorb/merge redundant tickets
  (`cwp-029k` → `cwp-b6s3`, `cwp-657c` → `cwp-huea`, `cff-ycpt`/`ljbz`/`o3uo`
  → `cwp-wath`, `cff-bq1r`/`13a3`/`4n9s`/`wnp0` → `cff-2hf1`, `cff-p233` →
  `cff-2eif`), mark `cwp-184a` test-only, move `cff-wu6k` on `cff-gftu` from
  `deps` to `links`, park 7 zero-dependent speculative leaves, and mirror
  `BOZO` in `docs/ROADMAP.md`.

## Design & Guardrails

- Ticket- and documentation-only planning pass (`N/A` for runtime change-path
  rows and duplicated execution surfaces). Validate with `tools/check_docs.py`,
  `tests/test_hygiene.py`, `tests/test_readme.py`, `tk dep cycle`, and
  `git diff --check`.

## Notes

**2026-12-26T08:02:00Z**

Prepared for 4-way alignment (Neon, Astra, Carbon, `g-sbtrktr`). Net -10
closed/absorbed tickets plus 7 parked (`P3`) speculative leaves; `AGENTS.md`
258/300 lines, `ROADMAP.md` 246/250 lines. Morning options memo for Cooper
covers `cffg.goals` placement (Option A keep+amend `cap-toqt`/`cwp-wath` vs
Option B split) and optional downstream move of non-FE game-theory/empowerment/DSL tickets.

Legend: prerequisite --> dependent (* = ready)
    cff-5xmr* --> cff-r864 --> cwp-wath --> cff-1xig
    cwp-f7sb* (links cff-r864)
    cap-toqt* --> cwp-723z + cap-ttwq + cff-03s5 --> cwp-e76h (links cff-1xig)
    cap-d9ci --> cwp-4tox --> cwp-vsda (links cap-wy3h, cwp-8nyk)
    cwp-b6s3* (absorbs cwp-029k) --> cwp-rvqi --> cwp-vsda
