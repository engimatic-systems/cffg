---
id: cw-68yx
status: closed
deps: []
links: []
created: 2026-12-30T13:05:14Z
type: bug
priority: 1
assignee: coopwilliams
parent: cap-uqt0
---
# Include Colony execution settings in spawn compatibility

A cached cyclic BP spawn accepted two_pass after an auto spawn. An independent rebuild rejects the same request. Enabling reserve also returned an unreserved cached engine. Measured on 949cc59c.

## Design

Runtime numerical or status invariant. Pre-code check — Extend existing spawn identity using schedule, observed-data cutting and normalized capacity. No new cache or solver. Host admission affects single and grouped runs, automatic and flood. No checkpoint or precision change. Ensure changing outer options cannot reuse unapproved dispatch.

## Acceptance Criteria

Agree with fresh admission when schedule, cut_observed_data or reserve changes. Leave existing members untouched. Reverting the settings reuses the original entry. Numeric bindings and per-member support isolation remain intact.


## Notes

**2026-12-30T13:05:14Z**

Runtime numerical or status invariant. Pre-code check — Extend existing spawn identity using schedule, observed-data cutting and normalized capacity. No new cache or solver. Host admission affects single and grouped runs, automatic and flood. No checkpoint or precision change. Ensure changing outer options cannot reuse unapproved dispatch.

**2026-12-30T13:05:45Z**

Compared the pre-fix cached acceptance on a cyclic graph to the fresh two_pass rejection and reproduced reserve loss. Extended the existing spawn match with policy and normalized reservation. No new layout or cache. Host checks for rejection, switching masking and reverting reserve plus precision and registry controls passed (3 tests). Full suite recorded on parent cap-uqt0 before opening its PR.
