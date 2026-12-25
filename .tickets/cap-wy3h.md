---
id: cap-wy3h
status: open
deps: [cap-hn8q]
links: [cap-d9ci, cap-a5vd]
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

- Review cap-hn8q against its preregistered effect, replication, tail risk and
  resource limits. Publish positive, negative and inconclusive findings. Keep
  one-per-mode as the default.
- Require separate verdicts against PPO, hybrid-aif and RxInfer on
  both tasks (Aelfrice aw-vs7q). A miss or unresolved comparison stops
  development in both projects for Cooper before any disposition below.
  Passing that gate alone cannot justify retaining extra histories.
- On a negative or inconclusive bank review after clearance, retire cap-zgem
  and cap-a5vd as unimplemented before closing this review, so they cannot
  silently become ready. Record a trigger for reopening and keep the
  measurements.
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
