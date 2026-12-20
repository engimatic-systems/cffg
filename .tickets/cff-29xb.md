---
id: cff-29xb
status: closed
deps: []
links: []
created: 2026-12-20T03:11:40Z
type: chore
priority: 2
assignee: coopwilliams
tags: [docs, tooling]
---
# Remove GH_TOKEN prefix workaround from AGENTS.md Rule 5

gh is now persistently authenticated on the host, and the export GH_TOKEN=$(...) command-substitution prefix in AGENTS.md Rule 5 disabled prefix matching in agy command permission rules, causing repeated approval prompts.

## Design

- Architecture change-path row (docs/architecture/README.md): N/A (contributor workflow rule cleanup in AGENTS.md only).
- Duplicated execution surfaces (Host/JIT, Flooding/Scheduled, Single-instance/Batched, Current/Legacy Checkpoints): all N/A.

## Acceptance Criteria

1. AGENTS.md Rule 5 retains the authenticated gh fallback guidance for engimatic-systems/cffg while removing the obsolete git-credentials GH_TOKEN command-substitution prefix workaround.
2. uv run python tools/check_docs.py, uv run pytest tests/test_hygiene.py tests/test_readme.py, tk dep cycle, and git diff --check pass.


## Notes

**2026-12-20T03:13:00Z**

Removed the obsolete export GH_TOKEN=$(...) git-credentials prefix workaround from AGENTS.md Rule 5 now that gh is persistently authenticated on the host and prefix-matchable gh invocations are needed for agy permission rules. Ticket/documentation-only validation passed: uv run python tools/check_docs.py, uv run pytest tests/test_hygiene.py tests/test_readme.py (6 passed in 0.50s), tk dep cycle, and git diff --check.
