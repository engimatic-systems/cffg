---
id: cwp-wgcm
status: open
deps: [cwp-7sud]
links: [cwp-huea, cwp-9w2u, cwp-v9kp, cwp-la1v]
created: 2026-12-26T06:02:08Z
type: feature
priority: 3
assignee: coopwilliams
tags: [wave2, time, segmentation, parked]
---
# Infer overlapping intervals and distinguish a resumed process from a fresh start

## Why / Capability

After overlapping activity, infer whether the original process resumed.
A later report can revise the boundaries of the interruption.

## Acceptance Criteria

- Given finite processes, transition laws, overlap and nesting bounds and
  a smoothing lag, infer joint starts, pauses, unresolved ends and returns.
  Distinguish continuity from a fresh draw that happens to agree.
- Derive a normalized forward update and bounded smoothing over cuts, ages,
  identity and state. Preserve continuing variables on reset. Account for
  survival, censoring, hazard, cut entropy and conditional counts once.
  Compare with exhaustive histories on D25 §3 and the case below.
- A holds one bit on {1,2} and another possibly equal bit on {4,5}.
  B starts at 2 or 3 and ends at 3 or 4 inclusive. Independent fair
  choices set both boundaries, the initial bit, whether to resume it at
  4 and the fresh bit used otherwise. Only at 1,2,4,5 report A's bit
  XOR B-present with independent 75% accuracy.
- With reports 000 then 0000, P(resume) moves from 1/2 to 5/9. P(start 2 and
  end 4) becomes 1/8 versus 1/9 under independence. With 0001 require 3/7 for
  resume. Make the next prediction or choice depend on the joint. Never
  rewrite prior commands or finalized learning.
- Keep same-time observations distinct from elapsed dynamics. Contrast later
  evidence with delayed delivery (cwp-9w2u). Match posterior, FE, pending
  credit, keys and next decision across failure, retry and restart. Cover zero
  hazards, missing, impossible and vacuous data, f32/f64, 10× processes and
  100× duration. Report approximation error against exact small cases.
  Distinguish budget exhaustion and divergence. Reject invalid updates.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest IR/Arena/Engine
  extension that passes the oracle and what code gets unified or deleted (`none`
  with evidence). Use existing factors first; downstream proposals enter only
  at `cwp-mm2t` edit boundaries with zero retroactive credit.
- New factor or rule family and Learnable or checkpoint feature (`AGENTS.md`
  standing surfaces; see `cwp-huea` for reset semantics). Inventing processes,
  clocks or abstractions is outside this task.

## Notes

**2026-12-26T06:10:16Z**

Do later reports really revise the boundaries? Weight the 32 equally
likely choices above by 3 per matching report and 1 per mismatch.
For 000, 0000 and 0001 the normalizers are 256, 576 and 448. Exact
enumeration confirms the three joint checks. High confidence for this law.
