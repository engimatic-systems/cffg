---
id: cgtc-t431
status: closed
deps: []
links: []
created: 2026-12-02T19:04:03Z
type: bug
priority: 1
assignee: coopwilliams
---
# Recognize real tk ticket IDs in design notes

## Background in Plain English — WHY

The design note merged in #279 links its actual ticket, cglr-jsl0. The repository hygiene check accepts only names beginning with cff-, even though tk generates prefixes from each worktree. This made a valid note fail validation.

## Outcomes / Acceptance Criteria — WHAT

1.1 Each note must mention an actual ticket in this checkout or explicitly state that none exists.
1.2 A real ticket with a different prefix satisfies the check. An invented cff- reference does not.
2.1 The repaired check passes on the merged design and on the current implementation branch.

## Methodological Suggestions — HOW

Compare candidate IDs with the stems of files in .tickets. The architecture's IR, execution, batching and checkpoint surfaces are N/A for this repository check.

## Future work

No related engineering work is deferred.

## Definitions

A ticket ID names the corresponding Markdown file in .tickets.

## Notes

**2026-12-02T19:18:48Z**

Qualified 14e9254 on the merged #278/#279 main base. All three hygiene cases and the existing-ticket versus invented-ticket witness passed. The full short suite passed 3,449 tests with two skips, dashboard wall 618.158 seconds. Implementation branch incorporates the same source fix and has its own full-suite receipt.
