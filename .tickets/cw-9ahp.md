---
id: cw-9ahp
status: closed
deps: [cff-831g]
links: []
created: 2026-12-30T17:27:04Z
type: bug
priority: 2
assignee: coopwilliams
---
# Preserve backward status severity when another switched input is unready

With a missing output and a free opposing parent, the direct backward scan can incorrectly report dropped information. Its readiness override also hides an invalid rank.

## Design

Pre-code check — Message rule and solver diagnostics. Keep the existing ordered status enum and combine the same per-role flags at the VM classification site. One path for auto and flood and all group lanes. No numerical tolerance, message, checkpoint or solver changes.

## Acceptance Criteria

A genuinely missing output remains vacuous. An informative output with a partial free image still reports lost information. Higher severity diagnostics cannot be overwritten.


## Notes

**2026-12-30T17:28:12Z**

Direct scan reproduced the false dropped-information label with missing output. VM rank classification now combines the existing status codes by severity. Missing, present and invalid-likelihood probes passed, as did the measured-role and staggered-input checks. No changes to message arithmetic.
