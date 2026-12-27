---
id: cff-sq28
status: closed
deps: []
links: [cwp-723z]
created: 2026-12-21T22:29:00Z
type: bug
priority: 1
assignee: coopwilliams
tags: [checkpoint, mu3, diagnostics]
---
# Persist FailureDiagnostic across functional mu3 checkpoint restarts

## Why / Capability

The functional mu3 planning cache drops result.failure on restore
(_agent_mu3.py, lines 453–503). Preserve whether outer sweeps, local
Newton stationarity or particle ESS failed. Gaussian held-command
checkpoints already retain this diagnostic. Verify the distinction again
when cwp-723z consolidates rolling restore.

## Acceptance Criteria

1. Persist optional `FailureDiagnostic` (`reason`, `factor`, `phase`, `iteration`)
   in `src/cffg/agents/_agent_mu3.py` (`_result_metadata`, `_load_result`, and
   `_RESULT_METADATA_FIELDS`), validating non-empty string `reason`/`phase`,
   `str | None` `factor`, non-negative `int` `iteration` (rejecting `bool`), and
   `RunStatus` consistency (`failure is None` when `status is RunStatus.CONVERGED`)
   atomically before replacing live agent state.
2. Accept legacy functional-`mu3` checkpoints written without a `"failure"`
   metadata key (restoring `failure=None` without inventing a synthetic cause),
   while rejecting malformed `"failure"` payloads (wrong keys, bad types,
   negative/boolean `iteration`, or `failure` attached to `CONVERGED`) atomically.
3. Update `tests/test_agent_mu3.py` (`assert_restored_result` at lines 124–127
   and restart tests) to verify exact equality with the complete pre-checkpoint
   `FailureDiagnostic` (`restored.failure == expected.failure`) across particle
   weight collapse (`functional_divergence`), low effective sample size
   (`functional_budget`), and outer sweep exhaustion (`outer_iteration_budget`,
   from `outer_diagnostic` in `src/cffg/vm/failure_diagnostics.py:77`), preserving
   keys, epoch, particles, and the next decision alongside a legacy
   missing-`"failure"` archive test and existing hybrid hold tests.
4. Narrow the two overbroad statements claiming checkpoints never persist failure
   diagnostics in `src/cffg/vm/runtime_types.py:80` and
   `docs/architecture/factor-kernels.md:137` (plus `src/cffg/agents/_agent_mu3.py:454`),
   and pass `uv run python tools/check_docs.py` and
   `uv run python tools/dashboard.py --run-suite`.

## Design & Guardrails

- Keep `RunStatus` authoritative; do not persist full device trace logs or alter
  `.cffgz` `Template` bundle schemas.
- Change-path rows: **Learnable or checkpoint feature** and **Runtime numerical
  or status invariant** (`docs/architecture/README.md`, `src/cffg/agents/_agent_mu3.py`,
  `src/cffg/vm/runtime_types.py`, `docs/architecture/factor-kernels.md`,
  `tests/test_agent_mu3.py`).
- Duplicated execution surfaces: `current/legacy checkpoint` (`_load_result`
  must decode both legacy metadata without `"failure"` and current metadata with
  `"failure"`); `host/JIT`, `flooding/scheduled`, and `single-instance/vmap` are
  `N/A`.

## Notes

**2026-12-27T07:24:02Z**

Pre-code design check — Learnable or checkpoint feature / Runtime numerical or status invariant. Extend the existing result metadata by one optional field and move Gaussian's private diagnostic decoder to vm/failure_diagnostics.py for both restore paths. Validate before publishing state. Legacy missing key maps to None. No new IR, Arena, device log or bundle schema. Current/legacy functional checkpoints and Gaussian held decisions are affected. Host/JIT, flood/scheduled and single/vmap solver math are unchanged (N/A). Test malformed payloads on a used agent plus exact particle, cursor and decision replay.

**2026-12-27T07:37:45Z**

The shared decoder restores optional provenance before state publication. Legacy omission stays unknown. Preserve it in cwp-723z. 34 diagnostic/functional checks, hybrid held-command tests and 23 slow restart/hold checks passed. Updated the old exclusion test and reran the dashboard, 3,968 passed in 326 s.
