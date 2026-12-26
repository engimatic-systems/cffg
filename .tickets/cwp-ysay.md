---
id: cwp-ysay
status: open
deps: [cwp-0gu0, cwp-jms4]
links: []
created: 2026-12-23T20:58:43Z
type: epic
priority: 2
assignee: coopwilliams
tags: [wave4, poker]
---
# Wave 4 · Qualify sequential hidden-information belief calibration and contingent play

## Why / Capability

Test multi-round contingent inference (`cwp-jms4`) over preserved private
information sets (`cwp-0gu0`) against an opponent whose policy adapts to
public actions, keeping non-FE equilibrium/CFR exploitability evaluation
downstream in Aelfrice (`aw-78wq`).

## Acceptance Criteria

- Compose `cwp-0gu0` (information-set preservation across private observations,
  public reveals, and folds) with `cwp-jms4` (contingent policy rollouts
  without hindsight) on serialized multi-round hidden-deal models (six-deal
  three-rank Kuhn-shaped and two-round public-reveal Leduc-shaped graphs).
- Verify exact posterior calibration at every reachable information set
  (including stops with no reveal) and contingent expected value against
  independent full-tree enumeration. Show where a clairvoyant control or
  showdown-only estimator fails, and prove calibrated adaptation to a biased
  opponent policy.
- Export normalized information-set reach and action posteriors cleanly for
  downstream sequence-form exploitability checks (Aelfrice `aw-78wq`).
- Test sparse, vacuous, and unreachable branches, `f32`/`f64`, 10× histories,
  and checkpoint restart with finite bounds or named budget outcomes.

## Design & Guardrails

- Runtime numerical or status invariant and Learnable or checkpoint feature
  (`AGENTS.md` standing surfaces). Keep equilibrium/CFR solvers downstream
  (`aw-78wq`) and tournament benchmarks in FGBench.

## Notes

**2026-12-23T20:59:28Z**

Does the one-step saddle proof transfer? No. Best responses must share decisions inside information sets. See Zinkevich et al. §3 (https://papers.nips.cc/paper_files/paper/2007/file/08d98638c6fcd194a4b1e6992063e944-Paper.pdf) and OpenSpiel exploitability (https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/python/algorithms/exploitability.py). High confidence under the stated finite perfect-recall assumptions.
