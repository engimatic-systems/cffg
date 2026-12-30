---
id: cw-52fv
status: closed
deps: [cwp-wdcz]
links: []
created: 2026-12-30T14:55:19Z
type: bug
priority: 2
assignee: coopwilliams
---
# Keep the D5 sampling check on valid held-out scores

The opt-in structure search test expects collapsed Gaussian mixtures to rank by Bethe evidence even after causal scoring correctly removed that guarantee.

## Design

Pre-code check — Runtime numerical or status invariant. Keep search_round refusal and use public compare_predictions on replayed edits. No new solver, IR or core lines. Use the same split and both dtypes on grouped paths. Restore and new host/JIT code N/A.

## Acceptance Criteria

Keep the D5 action and seeds, require no batch rank and verify both independent predictive totals versus the analytic Gaussian mixture, with the challenger winning in f32 and f64.


## Notes

**2026-12-30T14:55:48Z**

The unchanged D5 probe still wins. Both structures are rejected for unbounded mixture evidence. Replaying their accepted edit records on evaluation seed 202 agrees per reading with the independent log-sum density in both precisions, with the added regime winning. All four search tests including slow passed. Test-only delta, no changes to dispatch, inference or persistent data.
