---
id: cf-i7e2
status: in_progress
deps: []
links: []
created: 2026-12-09T18:06:27Z
type: task
priority: 2
assignee: coopwilliams
parent: cf-s1ir
tags: [tailnet-distribution]
---
# Build CFFG wheels with unique, traceable versions

## Background in Plain English — WHY

The project already defines a Python build, but it has no private publication contract. A version must identify exactly what ran, even when the source checkout has moved.

## Outcomes / Acceptance Criteria — WHAT

1. The release workflow assigns a unique installable version to each supported published build.
2. A manifest ties the version and package digest to the Git source commit and build inputs.
3. A fresh uv project installs the built wheel and runs a small public CFFG example.
4. The workflow rejects a conflicting reuse of a published version identity.

## Methodological Suggestions — HOW

Reuse uv build and the existing package metadata. Decide how tagged releases and optional development builds receive distinct versions. The change-path index in `docs/architecture/README.md` has no distribution row. Check project metadata, wheel identity, installed imports and the README install route. Host/JIT, synchronous/scheduled, single/vmap, and bundle/checkpoint paths are N/A for artifact-only changes. Recheck if code or shared dependencies change.

## Live validation

The tailnet index is live. After the workflow reaches `main`, dispatch a dev build and verify the exact pin from a macOS consumer. Publish a second version to verify that both pins remain installable.

## Definitions

- A wheel is an installable Python archive.
- A digest is a hash of the file bytes used to confirm identity.

## Notes

**2027-01-02T02:05:40Z**

Release tooling lives outside src/cffg with zero core LOC change. The architecture change-path index has no packaging row and the four paired execution surfaces are inapplicable. Local checks built and installed dev and tagged wheels, reproduced the dev wheel byte-for-byte on retry, rejected an off-main commit, and exercised the infra publisher over loopback for creation, replay, conflicts, unauthorized workflow and exact pins. Use the PR for review and keep this ticket in progress until the first live dispatch and consumer check.

**2027-01-02T02:39:17Z**

PR 415 review follow-up. The build command uses a pinned Python version and paths relative to the staged source. Dev versions default to the next patch of the source and reject a regressing override. Local attempts 1 and 2 produced identical wheels and differed only in the manifest attempt. The publisher returned 201, then 200 while retaining the original manifest, and 409 for a changed source. Action lint, docs, diagram checks and 16 focused tests passed. Live dispatch is pending review and merge.

**2027-01-02T03:29:15Z**

The public README documents checkout-based installs. The private release handoff already has the internal index and exact-pin configuration.
