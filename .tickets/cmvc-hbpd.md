---
id: cmvc-hbpd
status: in_progress
deps: []
links: []
created: 2026-11-28T16:37:13Z
type: task
priority: 2
assignee: coopwilliams
parent: cff-g7rc
---
# Combine host solver value checks into reusable device functions

## Background in Plain English

The host controller requests a separate array operation for almost every subtraction, absolute value, norm and division in its numerical checks. Each shape can trigger new compilation at the first certified solve. Two independent cold traces per fixture and controller on cc6b66b bound the removable host value spans at 181 ms for T-maze and 161 ms for dynamics curiosity. The corresponding compiled-controller ceilings are 166 and 163 ms. These spans include some essential arithmetic and synchronization. Saving the whole time is unrealistic. Reaching the full twofold target would require another 1.197 and .826 seconds.

## Outcomes / Acceptance Criteria

1. With five alternating fresh CPU/x64 processes per fixture/revision, the T-maze and D1 median default first calls both improve and their geometric-mean time ratio is at most .975. Under two separate matched instrumented cold samples per fixture, the measured value-check spans fall by at least 50 ms each. Publish timings and misses. The warm public geometric-mean ratio is at most 1.05.
2. The original masks, raw and chart residual, merit gradient, local checks, candidate and mapped BFE, iteration budgets and hardening are preserved. Every captured state digest and returned field must match on both retained fixtures, cold and changed/repeated input paths as supported. Host and compiled controllers keep exact report parity; timings primarily cover the host.
3. Preserve host field order, empty-field behavior, NaN comparison, f32/f64 numerical guards, sparse support, matrix-free derivatives and nonfinite diagnostic refusal. Calls pass current arrays at runtime. Check distinct shapes and repeated inputs, and retain a positive and negative certification test.
4. Run focused checks and one passing canonical short suite on the final runtime source before publishing it. Keep a candidate missing its preregistered targets out of production.

## Methodological Suggestions

Follow the Runtime numerical or status invariant change path. Package the original JAX primal arithmetic for field deltas, initial norms and terminal coordinate-distance calculations; transfer the original residual to NumPy once for its existing host scale calculation. Keep actual midpoint arithmetic, compiled candidate iterations, trust kernel, BFE and the VJP (transpose derivative) untouched. Host/JIT share the same incoming arrays. Flooding, vmap, legacy persistence, graph structure and default solver selection require no policy change.

## Future work

cff-g7rc retains its historical 2x and wider controls. A larger redesign or API change would need a separate decision.

## Definitions

A field delta is the largest absolute change across a message array. A residual is the discrepancy between the current coordinates and a complete model update. BFE is Bethe free energy. A JIT compiler translates an array operation at its first execution.

