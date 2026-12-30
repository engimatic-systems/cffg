---
id: cwp-a33l
status: closed
deps: []
links: [cpr-k1ou, cwp-184a]
created: 2026-12-23T21:16:22Z
type: feature
priority: 1
assignee: coopwilliams
parent: cwp-8nyk
tags: [support, topology, wave2]
---
# Locate contradictory evidence in an exact categorical tree or forest

## Why / Capability

When a large model has zero support, locate the affected component and show
why. A single impossible measurement differs from a conflict between two
individually valid measurements.

## Acceptance Criteria

- Use fair binary states and 33 sensors. At y1 bind 1 to a matrix_cat with
  columns (1,0). Identify its public DATA binding and factor at
  initialization. Repeat alongside a valid sensor in a disconnected Template
  and with neutral or informative links.
- On a tree of exact copies x1=x0 and identity sensors, y0=0 and y1=1 each
  have mass 1/2. Together they have zero mass. Name both observations and the
  conflicting path or a checkable equivalent. Removing either restores
  support. A neutral link gives joint mass 1/4. Never blame a particular bad
  sensor without evidence.
- Return an inspectable witness using declared names after composition,
  rebinding, permutation and export. Check it independently on small cases. A
  valid witness need not be globally minimal. Distinguish localization, a
  proof of empty support and a solver trajectory that lost support. Preserve
  existing failure precedence.
- Check exact zeros, tiny positive support, vacuity, missing observations,
  improper inputs, f32/f64 and 10–100× larger forests. Assert truthful joint
  failure and independent member isolation. Retry from the last valid state
  with a corrected reading. Measure diagnostic cost on success and failure.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Runtime numerical or status invariant. Audit Engine, FailureDiagnostic,
  compiled owner maps and public result consumers. Exercise host/JIT,
  flooding/scheduled where admitted, single/vmap, current/legacy readers if
  stored fields change.
- Scope the proof to exact trees and forests. cpr-k1ou covers variational
  failures. Preserve an explicit unknown where a proof or attribution is
  unavailable. Keep declarations and the reference local to CFFG.

## Notes

**2026-12-23T21:16:22Z**

What is missing? At bc4868af both examples reject correctly with INFEASIBLE and empty_support, but factor=None at initialization (one impossible channel) and propagation (conflicting copies). Reproduced on f32/f64. See Aelfrice aw-p8tf at 4d173ee, tests/test_topology.py. High confidence on these examples. No conclusion about all paths.

**2026-12-30T12:39:46Z**

Pre-code design check — Runtime numerical or status invariant. Extend the existing host tree traceback and RunResult finalizer with a failure-only check against declared factors and current DATA. Reuse support masks and reductions, keep ordinary success and device loops untouched. Single/Colony, eager/JIT and both schedules share finalization. Keep failure precedence and retry rollback. No new checkpoint state, objective, solver or domain adapter. Exercise direct vs joint contradictions, positive tails, missing/vacuous and invalid input, both dtypes, export/rebinding, and a 10× forest. Unsupported proof scopes stay unattributed.

**2026-12-30T12:49:24Z**

Attach a run-local support witness after exact categorical support loss. Distinguish a directly impossible observation, a joint conflict with named factors and bindings, and a feasible model whose messages lost support. Unknown proof scopes stay unassigned.

Shared the existing max-sum graph extraction and reused its forest walk and reductions without weights. No second solver, device loop, or pattern-specific owner map. The success path never calls the proof.

Against `wave2/01-cap-sflr`, `src/cffg/` has +104 / −13 lines (net +91). No file moves. Core totals 57868 nonblank, non-comment Python lines excluding Studio, below the 100k–120k soft ceiling.

Runtime numerical or status invariant. Single and Colony results share finalization after non-finite, mixture, variational and MAP precedence. RunStatus still describes the run. Read support_witness before claiming model infeasibility. Studio reports it, and no checkpoint schema changed.

Validation — 30 focused checks passed including both dtypes through 330 sensors, rollback, independent Colony members, stale messages, improper inputs, export and tiny likelihoods. Dashboard --run-suite passed 4,190 with 3 skips in 368 s. Docs and dependency checks passed. See notes/benchmarks/schedules-and-colony.md for timings.

Next is cwp-zxso. Compact kernels, commitments, cycles and mixed models are outside this forest proof.
