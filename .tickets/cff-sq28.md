---
id: cff-sq28
status: open
deps: []
links: []
created: 2026-12-21T22:29:00Z
type: bug
priority: 1
assignee: coopwilliams
tags: [checkpoint, mu3, diagnostics]
---
# Persist FailureDiagnostic across functional mu3 checkpoint restarts

## Why / Capability

`docs/NORTH_STAR.md` treats exact failure provenance (`FailureDiagnostic(reason,
factor, phase, iteration)`) as first-class serializable diagnostic data so saved
runs record *why* inference stopped rather than only a bare `RunStatus`. While
Gaussian and hybrid held-command checkpoints
(`src/cffg/_gaussian_agent_checkpoint.py:95-103`) already persist and validate
`FailureDiagnostic`, discrete `RollingAgent` functional-`mu3` planning caches
(`src/cffg/_agent_mu3.py:453-503`) explicitly discard `result.failure`, returning
`failure=None` after `agent.checkpoint` -> `agent.restore` and losing whether
outer sweeps, local Newton stationarity, or `mu3` particle ESS failed.

## Acceptance Criteria

1. Persist optional `FailureDiagnostic` (`reason`, `factor`, `phase`, `iteration`)
   in `src/cffg/_agent_mu3.py` (`_result_metadata`, `_load_result`, and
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
   from `outer_diagnostic` in `src/cffg/failure_diagnostics.py:77`), preserving
   keys, epoch, particles, and the next decision alongside a legacy
   missing-`"failure"` archive test and existing hybrid hold tests.
4. Narrow the two overbroad statements claiming checkpoints never persist failure
   diagnostics in `src/cffg/runtime_types.py:80` and
   `docs/architecture/factor-kernels.md:137` (plus `src/cffg/_agent_mu3.py:454`),
   and pass `uv run python tools/check_docs.py` and
   `uv run python tools/dashboard.py --run-suite`.

## Design & Guardrails

- Keep `RunStatus` authoritative; do not persist full device trace logs or alter
  `.cffgz` `Template` bundle schemas.
- Change-path rows: **Learnable or checkpoint feature** and **Runtime numerical
  or status invariant** (`docs/architecture/README.md`, `src/cffg/_agent_mu3.py`,
  `src/cffg/runtime_types.py`, `docs/architecture/factor-kernels.md`,
  `tests/test_agent_mu3.py`).
- Duplicated execution surfaces: `current/legacy checkpoint` (`_load_result`
  must decode both legacy metadata without `"failure"` and current metadata with
  `"failure"`); `host/JIT`, `flooding/scheduled`, and `single-instance/vmap` are
  `N/A`.
