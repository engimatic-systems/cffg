---
id: cff-831g
status: open
deps: [cff-ic9i, cgir-a7rb]
links: []
created: 2026-12-15T06:04:11Z
type: feature
priority: 2
assignee: coopwilliams
parent: cff-ons0
tags: [gamer-roadmap, yomi-hustle, hybrid, interval, control]
---
# Support bilinear regime-switched control (A_s x + B_s u) and interval-threshold discrete hitbox switches

## Why / Capability

Targets FGBench `fgb-za4q` and advanced contact-regime variants of `fgb-ad2h`.
Epic `cff-ic9i` explicitly excludes bilinear switching (`A_s x + B_s u` where
discrete move/contact regime `s` changes continuous control/DI authority `B_s`),
and `S1i` `recurrence_link` cannot plan across spatial box-threshold discrete
triggers (`x in [lo, hi] -> hit/wall-splat`).

## Acceptance Criteria

1. Extend selector-conditioned hybrid dynamics (`gaussian_mixture_linear` /
   `gaussian_affine_mixture`) and `component_mniw` motor learning (`cff-tn98`)
   to full regime-specific `[A_s, B_s, b_s, Q_s]` transitions under applied and
   planned controls `u_t`, propagating shared-subspace backward goal messages
   (`chgr-g6k8`) and `cgir-a7rb` action interval bounds.
2. Derive (in `docs/DERIVATIONS.md`) and register a moment-matched spatial
   box-indicator gate coupling a Gaussian coordinate slice `x_t[idx]` to a
   binary/categorical event edge (`in_box` vs. `out_of_box`) via `cgir-d7lm`
   truncated-Gaussian cavity masses and moments, with explicit EP energy
   accounting.
3. Qualify on a 2-regime aerial-DI vs. grounded-dash kinematic controller with a
   narrow hazardous hitbox zone: verify switching `B_s` reverses optimal
   pre-contact positioning and agrees within declared EP tolerance against dense
   Monte Carlo / grid quadrature.
4. Hostile inputs: exercise `B_s = 0` (zero control authority during hitstop),
   zero-probability (`NEG`) regimes, extreme tail box thresholds (>8 sigma
   without `0/0` NaNs in float32), and 10x state dimensions.

## Design & Guardrails

- Target FGBench tickets: `fgb-za4q`, `fgb-ad2h`.
- Change-path rows: **New factor or rule family**, **Learnable or checkpoint
  feature**, and **Runtime numerical or status invariant**
  (`multiparent_gaussian.py`, `gaussian_learning.py`, `DERIVATIONS.md`).
- Duplicated execution surfaces: verify `host/JIT`, `flooding/scheduled`,
  `single-instance/vmap` (`Colony`), and `current/legacy checkpoint` `.cffgz`
  bundles.
