---
id: cwp-la1v
status: open
deps: [cwp-xbdp, cwp-1kt5, cwp-9w2u]
links: [cwp-wgcm, cff-4ya5]
created: 2026-12-26T06:02:08Z
type: task
priority: 2
assignee: coopwilliams
tags: [wave4, time, regions]
---
# Combine inferred schedules and region requests on one replayable trace

## Why / Capability

Demonstrate that changing when a region runs and changing where it lives work
independently and together without an external controller doing the reasoning.

## Acceptance Criteria

- Cross fixed/contextual cadence with full/bounded residency on one small
  declared model. All four infer their own requests from identical external
  inputs. The full graph independently applies the same timing law and
  simulates the same capacity responses without discarding state. Never
  supply its decisions, due sets or acceptance flags to the bounded run.
- Use D25's two histories. After eviction a fixed policy always renews. A
  contextual policy renews next if P(X=Y) exceeds .8, giving yes and no.
  Require both actual reload and actual deferral. Perturb the cost alone.
  Check independent components and a connected model with an informative link.
- Switch unequal regions on a supplied binary cut, then return. Include a
  same-time prompt, a forced gap, late evidence inside the replay window and
  an urgent interrupt while the target is absent. A missed deadline or refusal
  must be visible. Never gain FE by hiding a surprising term.
- Match actions, support, cut responsibilities, signed owners, counts, keys
  and status with unrolling. Restart mid-switch, retry failed loads, test
  conflicting or expired deliveries and retain issued decisions. Check
  f32/f64, sparse, impossible and vacuous data and 100× repeated switches.
- Report resident peak plus archive growth, missed deadlines and actual work
  per phase. Require no fresh compilation on warmed declared shapes. Expose
  failed convergence and rollback. A full graph with masked slots cannot stand
  in for bounded residency.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest IR/Arena/Engine
  extension that passes the oracle and what code gets unified or deleted (`none`
  with evidence). Fixed model proofs only, no task scores.
- Runtime numerical or status invariant and Learnable or checkpoint feature
  (`AGENTS.md` standing surfaces). Parallel Wave 4 proof reusing `cff-4ya5`'s
  revisit pattern (neither blocks the other; keep `cwp-c3cs` separate).

## Notes

**2026-12-26T06:10:16Z**

Can a broken scheduler pass replay? Yes, if it receives the unbounded
run's decisions. D25 §4's joint cue distinguishes independent choices
from copying and from using two uniform marginals. High confidence for
this two-bit model. Boundary and actuator decisions must be observable.
