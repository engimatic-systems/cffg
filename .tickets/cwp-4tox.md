---
id: cwp-4tox
status: open
deps: [cap-d9ci]
links: [cap-wy3h, cwp-8nyk]
created: 2026-12-26T07:57:06Z
type: task
priority: 1
assignee: coopwilliams
tags: [wave15, wave2, roadmap, review]
---
# Wave 1.5 exit · Convene Cooper working group to rescope Wave 2

## Why / Capability

Wave 2–4 tickets were drafted before Wave 1.5's logical tick, scheduled
components, and unified rolling runtime exist in code. Running a brief
working-group rescoping pass right after `cap-d9ci` closes prevents
Amelia-Bedelia implementation of stale specs and holds core `src/cffg/` under
its 100k–120k LOC soft ceiling.

## Acceptance Criteria

- Notify Cooper to convene a short working group before Wave 2 fans out
  (without blocking currently ready independent Wave 2 math roots).
- Audit Wave 1.5 receipts (`cap-d9ci`, optional `cap-wy3h` evidence if
  available, and FGBench Rover `FGB-zoqz` / `CausalLatch-SL` `FGB-7o36`
  findings if landed), measure current core `src/cffg/` LOC against the
  100k–120k soft ceiling, and harvest `rg -F 'OVERLOAD?' .tickets/` into
  `docs/architecture/time.md` or a targeted cleanup.
- Review Wave 2–4 tickets—explicitly including `cap-a2pw`, `cwp-wgcm`,
  `cwp-xbdp`, `cwp-v9kp`, `cwp-1kt5`, `cwp-la1v`, and any parked leaves—and
  record keep, merge, cut, or reorder decisions calibrated to the real Wave
  1.5 APIs and current coding-agent capabilities.
- Close only on Cooper's explicit sign-off with updated `tk` links and
  passing doc/dependency hygiene checks.

## Design & Guardrails

- Planning and review gate only; zero runtime code changes, no downstream
  FGBench or Aelfrice prerequisite, and no mass dependency rewrite of ready
  Wave 2 roots.
- Change-path row and duplicated execution surfaces: `N/A`.
