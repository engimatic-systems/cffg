---
id: cff-bjzq
status: closed
deps: []
links: []
created: 2026-12-30T03:28:00Z
type: chore
priority: 2
assignee: coopwilliams
---
# Update docs/NORTH_STAR.md from spouse draft with code guardrails section

Replace the vision essay body of docs/NORTH_STAR.md with Cooper's expanded hand-authored draft (north-star-for-spouse-draft.md) while keeping the existing '# North Star' heading and stitching the existing '## What this means for CFFG Code' section on at the end via CLI concatenation.

## Design

Change-path row (docs/architecture/README.md): N/A (doc-only vision update). Duplicated execution surfaces: N/A. Zero src/cffg/ changes.

## Acceptance Criteria

1. docs/NORTH_STAR.md is produced strictly via CLI tools from docs/NORTH_STAR.md ('# North Star' heading and '## What this means for CFFG Code' tail) and ~/agent-share/cffg/north-star-for-spouse-draft.md without LLM prose edits (trimming only trailing EOL whitespace for git diff --check).
2. uv run python tools/check_docs.py, uv run pytest tests/test_hygiene.py tests/test_readme.py, tk dep cycle, and git diff --check pass cleanly.


## Notes

**2026-12-30T03:29:14Z**

Assembled docs/NORTH_STAR.md strictly via CLI (head/sed/cp/awk) from existing '# North Star' heading, ~/agent-share/cffg/north-star-for-spouse-draft.md, and existing '## What this means for CFFG Code' section on wave15/26-north-star (chained on #386 / wave15/25-anderson-rank @ 46f6a437). Validation: uv run python tools/check_docs.py, uv run pytest tests/test_hygiene.py tests/test_readme.py (16 passed), tk dep cycle, and git diff --check all passed cleanly.
