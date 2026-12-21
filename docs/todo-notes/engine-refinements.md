# Engine refinements: known rough edges, none urgent

**Ticket:** cff-dft8, cff-16sy (bullets 1 & 3); cff-2hf1 tracks ticketing the remaining 3 bullets · **Status:** catalogued

- **GFE composite generality (`cff-dft8`).** Current composite = one z edge + fixed/
  Dirichlet A + categorical goal. Part II's general result allows multiple
  state/parameter edges on each side (their θ, w, φ sets). Needed for e.g.
  observation models with two parents. Mechanical extension of
  `GfePlan`/`gfe_update` (the Lemmas are already multi-edge); grow it when a
  model demands it, with a two-parent unit test vs. brute force.
- **Damping/schedule autotuning.** `damp=0.5` is folklore that works; the FE
  and message-delta traces expose limit cycles (including period-2
  oscillation), so `run()` could auto-engage damping on detection instead of
  requiring the caller to know the folklore. Cheap and kind.
- **Sparse/structured parameters (`cff-16sy`).** T-maze B's are 0/1-sparse; arenas store
  them dense. Fine at 8×8; the glucose factored state will want factored
  transitions (kron-structured `transition_mixture` variant) before dense
  K² bites. Pair with the resource estimator to know when.
- **Colony restacking.** `Colony.run` re-stacks states every call —
  correct, measurable overhead for many tiny ticks. Keep batches resident
  (invalidate on spawn/kill) when a workload actually shows the cost.
- **δ + BFE semantics.** The ledger currently reports plain BFE over
  δ-hardened messages; a pointmass form constraint formally changes the
  entropy accounting (H[δ]=0 is handled, but the constrained-BFE
  interpretation deserves a written derivation + test like the tree
  identity, before anyone leans on FE values from δ-hardened runs).
