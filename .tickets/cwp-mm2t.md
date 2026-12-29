---
id: cwp-mm2t
status: open
deps: [cff-464o, cff-m3xj, cwp-zxso]
links: [cwp-v9kp]
created: 2026-12-23T20:57:11Z
type: feature
priority: 2
assignee: coopwilliams
parent: cff-4ya5
tags: [wave4, persistence]
---
# Replace a model region atomically while preserving a correlated boundary

## Why / Capability

A local region can disappear and later return while evidence about global
identities continues to accumulate. Preserve a joint law across the change,
including when unary marginals hide correlations.

## Acceptance Criteria

- Serialize a persistent region plus replaceable scoped subgraphs. Compare
  returning to a region with an explicit full-history reference. Preserve
  parameter identities, priors, evidence cutoffs, clocks, pending statistics
  and keys. State an explicit working-set and archive budget.
- Use two different joint laws with identical unaries and an informative later
  observation. Require different correct predictions after replacement. Do not
  rebuild a joint by multiplying saved marginals. Reject unsupported overlap
  before mutation or disclose and measure an approved projection.
- Test simultaneous advice and a new observation, stale proposal, incompatible
  schema, partial load and failed migration. Success must match checkpoint,
  edit and reload. Failure leaves the old graph runnable. Verify signed FE for
  comparable owners and resumption at the next action.
- Exercise sparse and impossible transitions, vacuous regions, f32/f64,
  10–100× swaps and bounded resident state. Report which edits recompile.
- Admit a newly supplied process only at a declared edit boundary.
  Preserve transferred owners under explicit migration. Do not splice
  proposals into an active solve or credit new owners for old evidence.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Derived component coordinate and Learnable or checkpoint feature. Reuse
  structural edits, scoped IDs and bundle restoration. Verify host/JIT,
  flooding/scheduled oracle, single/vmap where supported and current/legacy
  restore.
- Storage policy and semantics of each region are downstream. No domain
  registry.
