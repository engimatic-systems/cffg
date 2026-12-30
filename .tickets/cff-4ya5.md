---
id: cff-4ya5
status: open
deps: [cwp-amj9, cwp-t43s, cwp-mm2t, cwp-rvvz, cwp-c3cs, cwp-d5o8]
links: [cwp-8nyk, cwp-1kt5, cwp-la1v]
created: 2026-12-15T06:04:11Z
type: epic
priority: 2
assignee: coopwilliams
tags: [gamer-roadmap, nethack, symbiont, hierarchy, csp]
---
# Wave 4 · Preserve correlated identity and control through 30,000 world transitions and repeated region changes

## Why / Capability

First Wave 4 target after the rover. A model must keep what it learned across
changing regions, interrupt a long commitment and choose an informative action
under a limited computation budget.

## Acceptance Criteria

- Compose cwp-t43s, cwp-amj9, cwp-mm2t and cwp-rvvz on a versioned procedural
  sequence of 30,000 world transitions and at least ten region changes with
  revisits. Compare many independent components with one connected graph using
  cwp-ploz. Replay neutral links, then an informative dependency.
- Keep a 26-label synthetic assignment belief across changes and reveal a late
  clue after returning. On fixed traces check pre-reveal predictions, remote
  updates and recovery from false commitments. Cut the revealing link.
  Verify calibration and expected action regret against a known law on a
  small independently eliminated case. Test a forced gap during a revisit.
- Count k forced transitions as k and same-time inputs as zero. Track
  decision ordinals, component ticks and solver sweeps separately. Keep
  the fixed-rate proof independent of cwp-la1v. It establishes neither
  belief-driven changes of cadence nor bounded dynamic residency.
- Record reserve, working set, archive size, retraces and cold, median and p99
  costs on a named host. Target median fast ticks below 8 ms and below 2% slow
  calls at a fixed declared cadence. Report misses and verify they cannot be
  hidden by skipping work or losing events.
- Require f32/f64, missing and impossible evidence, bounded memory,
  interrupted edits and mid-option restart. Compare next actions, signed
  terms, statuses, counts and keys with uninterrupted replay. Export and
  reproduce without an environment or Aelfrice.
- Combine 2,048 sparse states, 26 labels and a probe in one connected
  model. Run cwp-c3cs under the same clock and inject one local
  failure. Add cwp-d5o8 as a communicating control, kept distinct
  from the genuinely independent arm.

## Design & Guardrails

- Runtime numerical or status invariant and Learnable or checkpoint feature.
  Verify host/JIT, flooding/scheduled on oracles, single/vmap members and
  current/legacy checkpoints.
- Check model invariants locally. Score any synthetic task experiment and
  NetHack survival separately under the four-tool rule. Symbolic causal-rule
  authoring lives downstream in Aelfrice (`aw-il1i`); FGBench `fgb-ip9y` and
  `fgb-siyn` are external benchmark targets.
