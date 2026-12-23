---
id: cap-wy3h
status: open
deps: [cap-a5vd]
links: [cap-d9ci]
created: 2026-12-23T20:09:47Z
type: epic
priority: 1
assignee: coopwilliams
tags: [hybrid, wave15]
---
# Wave 1.5 · Decide and qualify bounded history retention for rolling beliefs

## Why / Capability

Different histories can end in the same regime. A later observation can
distinguish them only if the rolling boundary retained enough information.
Find out whether that memory deserves a permanent opt-in representation.

## Acceptance Criteria

- Decide the cost and decision case in cap-hn8q. If it passes, qualify
  cap-zgem and cap-a5vd as one coherent capability before advertising it.
- Retain current defaults and single-Gaussian consumers. Do not silently
  project a richer bank at a consumer boundary. Include checkpoint version,
  objective scope and failures in the supported-consumer matrix.
- If the proof fails, publish the evidence, record an explicit no-go and
  retire or rescope the two conditional tickets before closing the epic.
  Closing a research ticket alone gives no permission to promote the code.
- Revisit the decision when a different real graph exposes a failure,
  rather than increasing capacity by default.

## Design & Guardrails

- Distinct from cdr-d5zu (selector information), cff-qmx7 (component
  birth and model reduction), and growing the action window in chgr-jy7r.
- D12 and the downstream compression proof inform the research. No general
  backward message, evidence bound or cross-model score follows.
- Architecture rows Derived component coordinate and Learnable or checkpoint
  feature are covered by children. Execution changes N/A at epic level.
