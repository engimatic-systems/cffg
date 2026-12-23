---
id: cff-4ya5
status: open
deps: [cff-464o, cff-wu6k, cff-cupz, cff-7i74, cff-16sy]
links: []
created: 2026-12-15T06:04:11Z
type: epic
priority: 2
assignee: coopwilliams
tags: [gamer-roadmap, nethack, symbiont, hierarchy, csp]
---
# Qualify 50-floor persistent survival, >10 permanent-BP item-ID and variable-duration hierarchy for NetHack

## Why / Capability

Gamer-roadmap frontier epic targeting FGBench `fgb-lukq` / `fgb-ip9y`
(`fgb-mzz5`) and `fgb-siyn` (BOSS 2: full 50-floor NetHack NLE ascension).
Removes the three engine walls blocking 30,000-turn roguelikes (`alldifferent`
`n, K <= 10` cap, fixed-clock `Hierarchy`, and dense `O(K^2)` floor
transitions `H4`) alongside an async surprise-gated Symbiont loop.

## Acceptance Criteria

1. Close `cff-464o` (interrupt/resume), `cff-wu6k` (`cffg.symbolic`), `cff-cupz`
   (permanent-BP `bipartite_matching` up to `K=64`), `cff-7i74` (event-triggered
   `Hierarchy` termination gates `b_t`), and `cff-16sy` (degree-bounded sparse
   spatial transitions + masked entity slots).
2. Qualify an integrated 30,000-step multi-floor procedural dungeon fixture in
   float32 and float64: maintain <8 ms median fast-tick latency, wake the slow
   mock/LLM planner on <2% of turns, retain calibrated 26-potion bipartite
   posteriors across 10 floor `.cffgz` transitions, and verify
   checkpoint/restart parity.

3. Require the Aelfrice runner receipt (ael-wn37) against the same pinned
   CFFG revision as the qualification. Host the game and LLM loop downstream.
   Closing local prerequisites alone cannot establish a successful game run.

## Design & Guardrails

- Target FGBench benchmarks: `fgb-lukq`, `fgb-ip9y`, `fgb-mzz5`, `fgb-siyn`
  (`fgb-iz3i`).
- Architecture change-path rows & duplicated execution surfaces are verified in
  each child ticket; `N/A` at the epic level.
