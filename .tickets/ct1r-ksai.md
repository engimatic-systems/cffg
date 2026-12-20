---
id: ct1r-ksai
status: closed
deps: []
links: []
created: 2026-12-12T21:12:49Z
type: bug
priority: 1
assignee: coopwilliams
tags: [studio, learning]
---
# Prevent partial Studio resize replacements from resetting learned state

## Why / Capability

Tier 1 audit 6.3. A Studio resize under `policy="preserve"` can silently
discard statistics when the command supplies some of the affected learners.

Start with a two-regime rSLDS, latent dimension 2, learned dynamics ν=[15,15]
and recurrence η[0,0,0]=0.1. Certify and reopen. Send `resize_variable` for
x0 to size 3 with only the new emission prior and posterior in `learning`.
After reload, dynamics ν=[5,5] and recurrence η[0,0,0]=0 come from the
starter. An empty replacement correctly fails (cff-7piw, cff-x6c0).

## Acceptance Criteria

1. Preview and commit identify every affected owner, including tied consumers.
   Preserve/map must have complete valid priors and posteriors wherever state
   cannot be carried forward, unless an explicit supported reset is requested.
   A nonempty dictionary never authorizes resetting omitted owners.
2. Reject an empty or partial replacement, missing keys, unknown owners and
   invalid shapes or values with owner-specific diagnostics. Failure leaves
   the document, learning state, revision and history unchanged.
3. Complete replacements with distinct learned values survive export and
   reopen. Explicit reset shows which owners will change. Compare untouched
   priors and posteriors exactly in both cases. Exercise float32/64, 10× latent
   dimensions, exact-zero support where allowed and invalid covariances.

## Design & Guardrails

- **Studio model editing & experiments** and
  **Learnable or checkpoint feature** in `docs/architecture/README.md`. Check browser and command API through
  `studio/editing.py:resize`, compiler ownership, `Learnables.from_persistent_state`
  and CFFGZ reconstruction. Keep explicit bundle requirements for unsupported
  families and learned plate fragments.
- Host/JIT, flooding/scheduled, single/vmap and current/legacy checkpoint
  decoding are N/A for edit admission. No change to updates or archive formats.
- Extend `tests/test_studio.py`.

## Notes

**2026-12-20T04:32:57Z**

Staged resize now requires every affected owner, validates all state with compiled plans and preserves untouched owners. Explicit recipe resets remain available. Eight resize/permutation tests passed including invalid covariance, omitted owners and a 20-dimensional replacement.
