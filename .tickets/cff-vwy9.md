---
id: cff-vwy9
status: open
deps: [cwp-zxso]
links: [cwp-pw1u, cwp-uv2x]
created: 2026-12-15T06:04:11Z
type: feature
priority: 2
assignee: coopwilliams
parent: cff-gftu
tags: [gamer-roadmap, arc-agi-3, plates, csp, stencils]
---
# Compile relative plate offsets and explicit boundary conditions

## Why / Capability

Wire local interactions across a plate without copying its entire graph on the
host. Keep boundary conditions and any shared latent transform visible.

## Acceptance Criteria

- Extend cff-6s31 and cwp-zxso with declared relative offsets and clamp, wrap
  and constant padding. Compile direct indices and reject invalid axes and
  padding. Check aliased border cells, self-neighbors and repeated inputs with
  the required equality wiring. Include a serializable coordinate permutation
  for fixed index maps, with an explicitly checked inverse. Distinguish
  a bijection from a repeated index or padding.
- Resize from H1×W1 to H2×W2 between solves. Verify remapped private
  learner identities, a single tied owner, initialized new cells, stale
  data rejection, and rollback against a fresh expanded reference.
- Compare addressing, marginals, local messages and signed ledger against
  explicit expansion for a small stencil, including a cycle. Require BFE =
  −log Z and MAP parity on exact tree controls. Check a loopy case against
  enumeration with approximation and status stated.
- Run a two-level 64×64 grid without expand_plates. Target a warm sweep below
  50 ms on a named host. Report dispatch, memory, compilation, failure scope
  and retraces. Exercise vacuity, sparse and contradictory clamps, f32/f64 and
  10–100× cells. Verify slot masks and restart.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- New IR field. Cover plates, validation, indexes, compiler, estimator and
  ledger ownership. Compare host/JIT, flooding/scheduled and two-pass where
  eligible, single/vmap and current/legacy bundles.
- Fixed shape per solve. cwp-pw1u owns indexed selection and cwp-uv2x owns
  modular arithmetic. cff-gftu tests composition on geometric transforms.
  FGBench fgb-pq43 and fgb-bkh0 are external.
