---
id: cap-wy3h
status: open
deps: [cap-hn8q]
links: [cap-d9ci, cap-a5vd, cwp-4tox, cff-69qb]
created: 2026-12-23T20:09:47Z
type: epic
priority: 1
assignee: coopwilliams
tags: [hybrid, wave15]
---
# Wave 1.5 · Decide whether bounded history retention earns implementation

## Why / Capability

Different histories can end in the same regime. Decide whether keeping extra
alternatives materially improves decisions at a fixed cost before adding a new
rolling representation.

## Acceptance Criteria

- Verify cap-hn8q's public prototype and mathematical fixtures. This allows
  review to start. Require separate, version-matched downstream evidence
  against the frozen effect, replication, tail and resource limits before
  deciding. Record an unresolved review if absent. Keep the default.
- Require separate verdicts against PPO, hybrid-aif and RxInfer on
  both tasks (FGBench `FGB-r3ai`, honoring valid pre-registered `BOZO` with
  Cooper sign-off). A failed or invalid comparison stops `CFFG` and `FGBench`
  for Cooper before any disposition below.
  Inconclusive bounds also stop work. Passing the tool gate alone
  cannot justify retaining extra histories. A never-run study gives no
  permission to promote. If Cooper cancels, retire dependent work first.
- On a negative or inconclusive bank review after clearance, retire cap-zgem
  and cap-a5vd as unimplemented before closing this review, so they cannot
  silently become ready. Record a trigger for reopening and keep the
  measurements. Keep one-per-mode as the default.
- On success, authorize the opt-in implementation. Require cap-zgem and
  cap-a5vd before advertising a bank. Track consumer support, persistence,
  limits, approximation and costs in the capability matrix on delivery.
- Wave 1.5 exits on this recorded decision. A favorable research result alone
  ships no runtime.

## Design & Guardrails

- Distinct from model birth (cff-qmx7), selector information (cdr-d5zu) and
  action history (chgr-jy7r).
- Derived component coordinate and Learnable or checkpoint feature in
  conditional tickets. All four execution surfaces N/A at this review.
