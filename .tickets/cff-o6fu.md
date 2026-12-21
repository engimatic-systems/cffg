---
id: cff-o6fu
status: closed
deps: []
links: []
created: 2026-12-21T18:30:24Z
type: chore
priority: 2
assignee: coopwilliams
tags: [docs]
---
# Document when and how to deliver HTML reports

Cooper wants requested reports to be easy to find in browser tabs and easy to query from scripts. Routine tasks should produce no unsolicited reports.

## Design

Keep the guidance in AGENTS.md. Leave the existing test dashboard and runtime unchanged.
Architecture change path and duplicated execution surfaces are N/A for agent instructions.

## Acceptance Criteria

Create an HTML document in a subfolder of ~/agent-share/ if and only if the user requests a report.
Give each report a unique colored favicon.
Make each substantive entry individually parseable and queryable by named fields.


## Notes

**2026-12-21T18:30:54Z**

Added the HTML reports section to AGENTS.md. Embedded JSON is an example, so other structured formats remain usable. No report was requested or generated. The documentation checker, six hygiene and README tests, dependency cycle check, and whitespace check passed. Ready for review against main.
