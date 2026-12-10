---
id: cpi-l6nv
status: open
deps: [cff-ghmd]
links: []
created: 2026-12-09T23:32:53Z
type: task
priority: 2
assignee: coopwilliams
tags: [reduce-limitations]
---
# Couple parent beliefs in the additive-logit variational update

## Background in Plain English — WHY
Observing a child in the current static Hölder approximation leaves its parents independent through that factor. A parent that already explains the observation should change what we infer about the others.

## Outcomes / Acceptance Criteria — WHAT
1. Derive and document a belief-dependent local objective for an additive-logit child.
2. Demonstrate parent-to-parent explaining away under a clamped child against exact small enumerations.
3. Check that the updates and reported free energy use the same approximation, including sparse support, float32, vacuous inputs, and large parent sets.

## Methodological Suggestions — HOW
These suggestions are optional; the implementer may choose another sound method. Compare a shifted-Jensen, Bouchard, or Pólya–Gamma tilt around the sum of the expected parent weights. Consult D8 and D18, and quantify marginal and evidence error against the static product. Architecture change-path row: **New factor or rule family** (`src/cffg/multiparent_discrete.py`, `docs/DERIVATIONS.md` D19). Duplicated execution surfaces: `host/JIT`, `flooding/scheduled`, and `single-instance/vmap` (`Colony`) must agree; `current/legacy checkpoint` is deliberately excluded (`N/A`) while parameter blobs remain fixed.

## Future work
This extends the conditional introduced in cff-ghmd. No further work identified.

## Definitions
A variational tilt is an auxiliary parameter chosen using the current beliefs. Explaining away means evidence for one cause changes belief in another after observing their shared effect.
