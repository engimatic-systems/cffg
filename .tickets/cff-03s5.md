---
id: cff-03s5
status: closed
deps: [cff-czln, cff-0a1g, cff-toie]
links: []
created: 2026-12-14T21:52:30Z
type: feature
priority: 2
assignee: coopwilliams
tags: [reduce-limitations, hierarchy, learning, goals]
---
# Couple two-clock Hierarchy learning and child goal planning via extrinsic cavity messages

## Why / Capability

Audit 4.3 and 4.4 leave the shipped two-clock `Hierarchy` runtime incomplete:
fast and slow transition counts accumulate without updating `Learnables` (`4.3`),
and inferred slow-context beliefs never flow into child goal planning (`4.4`).
Meanwhile, finite-horizon multi-rate hybrid active inference needs an executable
reference inside one bidirectional `Template`.

## Acceptance Criteria

1. `4.3`: Admit declared `Learnables` updates on fast and slow factors in
   `Hierarchy`, committing fast and slow sufficient statistics at their
   respective tick and period cadences (e.g., 3 fast and 1 slow commit across 3
   events at thickness 2), preserving regime–state correlation and surviving
   mid-period checkpoint and restore.
2. `4.4`: Couple slow-fast perception automatically to child goal planning and
   condition the next fast filter tick on the executed action. Exchange
   **extrinsic cavity messages** across clock boundaries (excluding parent prior
   mass as in `hierarchy_kernel.py:19–52` and handling exact-zero prior support
   without `(-inf) - (-inf)` NaNs so uninformative fast ticks never double-count
   the slow prior).
3. Qualify the coupled two-clock runtime against one explicitly unrolled
   two-timescale CFFG across observed and all-missing/uninformative readings:
   verify uninformative fast readings preserve slow prior odds, reversing the
   slow context flips the child's chosen action, and restored mid-period runs
   match uninterrupted runs in float32 and float64.
4. Prove finite-horizon hybrid multi-rate active inference (one slow context
   driving $K$ fast continuous/hybrid steps and variable-driven preferences via
   `cff-toie` and `cff-0a1g`) inside a single bidirectional `Template`.

## Design & Guardrails

- Change-path rows: **Learnable or checkpoint feature** and **Runtime numerical
  or status invariant** (`hierarchy.py`, `hierarchy_model.py`,
  `hierarchy_goals.py`, `hierarchy_io.py`). Keep the general $N$-clock /
  event-triggered imperative runtime wrapper (`4.2`) deferred.
- Duplicated execution surfaces: verify `host/JIT`, `flooding/scheduled` (on the
  unrolled single-graph reference) and `current/legacy checkpoint` archives;
  `single-instance/vmap` is `N/A` for the two-clock host coordinator.

## Notes

**2026-12-23T07:17:46Z**

Hierarchy now updates declared stationary Dirichlet transitions on each clock and restores them mid-period. A one-step child plan receives the joint regime and state posterior once. The next fast filter consumes the executed action. The general event-triggered runtime remains deferred.

The unrolled reference agreed across observed and missing readings in both schedules. A bidirectional hybrid template with two fast observations and latent preferences demonstrated cross-step action reversal. Restore and learning cadence passed in both precisions. The hierarchy, hygiene and README selection passed (36 tests), along with documentation and dependency checks.

The combined stack passed uv run python tools/dashboard.py --run-suite with 3966 passed and 3 skipped in 401.42 seconds. Ready for zipper review.
