---
id: cff-qmx7
status: open
deps: [cff-m3xj, cwp-zxso]
links: [cwp-amj9]
created: 2026-12-15T06:04:11Z
type: feature
priority: 2
assignee: coopwilliams
parent: cff-gftu
tags: [gamer-roadmap, symbiont, axiom, plates, structure-learning]
---
# Bind online ComponentBank birth and BMR merge slots natively inside plated Templates

## Why / Capability

Targets FGBench `fgb-fjq4` (`fgb-a6rq`), `fgb-z107`, `fgb-bkh0` and `fgb-siyn`.
AXIOM's gradient-free object-interaction learner
(`src/cffg/experiments/axiom_*.py`, `car-zieb`) learns arcade mechanics in 10k
frames but operates on standalone `MixedBank` arrays outside `Template` IR;
binding dormant-masked `ComponentBank` slots directly to plated
`Template` factors unifies fast object discovery with `Engine` planning.

## Acceptance Criteria

1. Extend `LearnableSpec` and plated mixture factors (`component_niw` /
   `component_mniw` and categorical mixture heads) to bind a fixed-capacity
   `ComponentBank` / `DeviceBank` with an explicit active-component mask,
   executing online surprise-thresholded slot activation (`birth`) and scheduled
   BMR donor-prior-reset merges (`cff-m3xj` `0.4`) without changing static XLA
   arena shapes.
2. Ensure inactive dormant slots contribute exact log-zero (`NEG`) mixing mass
   during `Engine.run` / `Colony.run` and zero spurious entropy/KL terms to the
   Bethe/GFE ledger, while preserving two-word compensated float32 carries in
   `.cffgz` bundles (`exact=True`).
3. Hostile inputs: exercise `SlotStatus.FULL` saturation at capacity ceiling
   (loud status without silent overwrite), sparse single-observation births,
   float32 vs. float64 5,000-step online streams, and 64-object × 256-component
   plated banks.
4. Match standalone `DeviceBank` birth/merge decisions and predictive
   Student-t and Dirichlet scores on a synthetic stream in CFFG. Include
   all-missing and impossible data, invalid scatter, rollback and restart.
   Retain the recorded Gameworld comparison outside the wheel. Keep slot
   activation and removal between solves. Entity identity is separate.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Target FGBench tickets: `fgb-fjq4`, `fgb-z107`, `fgb-bkh0`, `fgb-siyn`.
- Change-path rows: **Learnable or checkpoint feature**, **New IR field**, and
  **Runtime numerical or status invariant** (`component_bank_device.py`,
  `component_niw_learning.py`, `learn.py`, `ledger_terms.py`).
- Duplicated execution surfaces: verify `host/JIT` (`ComponentBank` vs.
  `DeviceBank`), `flooding/scheduled`, `single-instance/vmap` (`Colony`), and
  `current/legacy checkpoint` `.cffgz` round-trips.
