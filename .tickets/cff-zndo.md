---
id: cff-zndo
status: closed
deps: [ct1r-2do2, ct1r-9qqy]
links: []
created: 2026-12-14T21:50:53Z
type: feature
priority: 1
assignee: coopwilliams
parent: cff-ic9i
tags: [learnables, plates, bundle, colony]
---
# Preserve Learnables state across bundles, Colony spawns and ScopedAddress plate resizes

## Why / Capability

Audit 1.6, 7.1, 4.5, 4.7 and 4.8 break experiential memory across containers and
plates: spawning `RollingAgent` or `Colony` from saved bundles drops learned
counts (`1.6`, `7.1`), while expanded copy-name manifest keys strand calibrations
on plate resize (`4.5`), drop tied source-exclusion subsets (`4.7`), and bloat
shared plate manifests as $O(N)$ (`4.8`).

## Acceptance Criteria

1. `1.6 & 7.1`: Keep `Learnables` priors, sufficient statistics and ownership as
   the source of truth when constructing categorical `RollingAgent` (including
   filter-only sensor owners) and spawning `Colony` members from bundles. Write
   per-member natural parameters strictly into fixed-shape `state.params` arrays
   (preserving `Colony` `_batch_signature`). Match standalone `Engine` marginals
   and BFE/GFE on both opposite-count (`(9,1)` vs. `(1,9)`) and equal-mean /
   different-concentration probes, prove learning on one `Colony` member leaves
   siblings untouched, and verify save, resume and next-tick learning parity.
2. `4.5 & 4.7`: Key `Learnables` manifests by immutable `ScopedAddress` tuples
   giving every nested plate level its own copy identity. Regular tied owners
   count their prior once and persist `exclude_sources` distinctly from missing
   `g_mask=0` readings; private owners preserve identity via unambiguous
   `old_to_new` mappings across middle deletion, reorder and addition (rejecting
   conflicting destinations, seeding new devices at their prior, and keeping
   shared-$A$ / private-$Q$ outside single-prior MNIW).
3. `4.8`: Keep manifest records $O(1)$ in copy count $N$ for regular tied plate
   owners ($O(|\text{excluded}|)$ for explicit subsets) and validate
   `save_bundle`/`load_bundle` against compact `PlateSpec` without eager copy
   expansion. Report manifest, selector, peak validation host allocation and
   $O(N)$ runtime state bytes separately on a large-$N$ round trip.
4. Exercise float32/64, exact-zero Dirichlet support and a 3-member permuted
   mixed-status `Colony` run. Update `README.md`, `docs/ARCHITECTURE.md` and
   `docs/LIMITATIONS.md`.

## Design & Guardrails

- Change-path rows: **Learnable or checkpoint feature** and **New IR field** /
  plate scoping (`learning_schema.py`, `learn.py`, `bundle.py`, `agent.py`,
  `colony.py`). Share `ScopedAddress` with host and Studio plate resolution.
- Duplicated execution surfaces: verify `single-instance/vmap` (`Colony` batch
  isolation and permutation invariance) and `current/legacy checkpoint` / bundle
  migration; `host/JIT` and `flooding/scheduled` are `N/A` for manifest IO.

## Notes

**2026-12-16T08:51:49Z**

RollingAgent.from_bundles and Colony.spawn_bundle install posterior history, including filter-only owners. Explicit ScopedAddress mappings preserve private calibrations; committed exclusions survive masked ticks. Wired, nested and private owners retain concrete validation. At 8 / 1024 tied scalar Gaussian sensors, manifest bytes 5930 / 5930, JSON selector bytes 154 / 154, tracemalloc peak during save and load 389489 / 477906, live JAX state bytes 960 / 122880 (float32). Full dashboard 3792 passed in 694.543s after updating two EF fixtures on cff-tn98. Docs and cycles clean.
