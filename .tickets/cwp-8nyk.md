---
id: cwp-8nyk
status: closed
deps: [cwp-zxso, cff-m3xj, cwp-wdcz, cap-uqt0, cwp-ploz, cwp-a33l, cff-464o, cw-gz2g, cw-3qsv]
links: [cff-wgf9, cff-4ya5, cwp-4tox]
created: 2026-12-23T20:55:21Z
type: epic
priority: 2
assignee: coopwilliams
tags: [wave2, qualification]
---
# Wave 2 · Explain, edit and replay one model across two execution topologies

## Why / Capability

An author can locate a failed prediction, change an incident neighborhood and
replay the next choice from a saved model. This is a standalone workbench
test.

## Acceptance Criteria

- Use cwp-ploz to vary a shared sensor and one local one. Use cwp-a33l on a
  contradiction and replay a held-out surprise. Locate the declaration,
  chosen method, affected terms and exact guarantee. Supply an explicit
  candidate edit, including a deliberately wrong edit.
- Resize a reserved plate, migrate counts and compare candidates from a common
  cutoff using cwp-wdcz. Reverse the change and recover an unaffected member.
  Require stale-edit rejection, atomic rollback, before/after diffs and a
  costed cold rebuild.
- Export the chosen Template, arrays, learner, event cursor, bindings,
  implementation versions and keys. In a clean CFFG-only process reconstruct
  the next prediction, status, signed FE terms, applied choice and failure
  explanation from public data.
- Repeat disconnected and coupled runs at f32/f64 and 10× size. Include
  missing inputs, impossible support, invalid migrations and a withheld
  candidate with lower FE but worse predictions.

## Design & Guardrails

- Runtime numerical or status invariant and Learnable or checkpoint feature.
  Check host/JIT, flooding/scheduled, single/vmap on eligible members and
  current/legacy restoration.
- The caller supplies the proposed edit and experiment. No policy heuristics,
  Studio or downstream import required.

## Notes

**2026-12-30T15:03:14Z**

Pre-code design check — Runtime numerical or status invariant and Learnable or checkpoint feature. Qualify the existing rolling windows, scoped plate declarations, event boundary, Learnables, propose_learned, compare_predictions and public bundles in tests only. Reuse the held decision and independent sensor oracle with a compact bank of 1/10 private copies. Keep choices, proposed good/bad edits and execution traces outside core. Compare exact tree probabilities, signed entries, rejection rollback, zero support, missingness, grouped/single and auto/flood. Test f32/f64 plus clean interpreter current restore. Reuse the legacy holding checkpoint test. No new inference code, JAX path, production schema, wrapper or dispatch.

**2026-12-30T15:03:14Z**

Which public surfaces are sufficient? The read-only audit identified test_connected_decisions.windows, test_component_topology.sensor, scoped addresses, support_witness, boundary(expected), signed FE and solver_dispatch. Export kernel versions separately because the bundle does not name each implementation. Compare the independent and informative links with a remote cue and a local plate copy. Confidence high from those tests plus test_boundary and test_reuse_audit.

**2026-12-30T15:18:48Z**

Resize a reserved plate, carry earned counts into two explicit edits and compare forecasts at one cutoff. Show how a strong habit gives the worse predictor a lower joint energy. Reverse the structural change, reject stale or invalid edits and cross-check the held decision against exhaustive histories. A fresh interpreter repeats the next prediction, action, signed terms and scoped support failure from saved data.

The fixture and isolated interpreter live under tests. Reuse one compact declaration projection for clock and agent bindings. Move the existing connectivity calculation out of candidate ranking so the engine, rolling feedback and predictive scoring can identify unobserved components consistently. Direct Learnables.accumulate still accepts explicit exclusions.

Against `wave2/09-cff-m3xj-migration`, `src/cffg/` has +64 / −37 lines (net +27). No file moves. Core totals 59541 nonblank, non-comment Python lines excluding Studio, within the 68,000-line limit through 2B.

Runtime numerical or status invariant, Learnable or checkpoint feature and New IR field / edits. Validated single and grouped predictions, auto and flood, tight and reserved, and restored current bundles. No change to serialization. Existing legacy held-command recovery remains covered. Unobserved copies previously raised a shared concentration from 41 to 47 instead of 42. The new check charges just one eligible source.

Validation — Full dashboard passed 4,310 tests with 3 skipped in 388.66 s. All 8 disconnected/connected × f32/f64 × 1/10 initial copies passed, including 6 opt-in cases rerun with explicit rollback assertions. 54 targeted learning, scoring and search cases also passed. See notes/benchmarks/edit-replay.md for per-configuration costs and the lower joint FE reversal.

Completes the Wave 2A qualification. Next up is the hybrid objective after the five-PR zipper review.
