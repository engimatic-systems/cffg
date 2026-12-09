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
Compare a shifted-Jensen, Bouchard, or Pólya–Gamma tilt around the sum of the expected parent weights. Consult D8 and D18. Quantify marginal and evidence error against the static product.

## Future work
This extends the conditional introduced in cff-ghmd. No further work identified.

## Definitions
A variational tilt is an auxiliary parameter chosen using the current beliefs. Explaining away means evidence for one cause changes belief in another after observing their shared effect.

