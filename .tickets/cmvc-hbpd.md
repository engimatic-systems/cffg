---
id: cmvc-hbpd
status: closed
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


## Notes

**2026-11-28T16:49:21Z**

Qualified code 4e83264, registered beforehand at e74ecd3. Public host cold medians at cc6b66b and the candidate were T-maze 2.6447 to 2.5531 s and D1 2.0881 to 1.9981 s. Warm medians were 83.62 to 80.56 ms and 31.86 to 30.78 ms. The public geometric-mean reductions were 3.89% cold (required 2.5%) and 3.53% warm (maximum allowed regression 5%). Separately measured cold value spans fell by 97.70 and 88.39 ms (required 50 ms each). Remaining candidate spans are 66.61 and 62.89 ms, including arithmetic and possible upstream waits. Counts, masks, native status, solver fields, stationarity diagnostics, energies and state hashes match exactly across both revisions in all 24 main processes, host and compiled. Timing uses five interleaved fresh process pairs per host fixture and five synchronized warm calls; two additional instrumented cold pairs per fixture measure the source spans. Original trust derivative, BFE, actual map and midpoint calculation stay on their respective established paths. The broader 2x goals still need 1.042 s for T-maze and .696 s for D1. Changed-input reuse, singular/nonfinite diagnostics, support and formalism tests remain active. Focused checks: 63 passed with 9 slow deselected, and the explicit slow outer formalism selection passed 3. Canonical uv run python tools/dashboard.py --run-suite: 2847 passed, 0 failing, 426.417 s on the qualified source. Full receipts, exact harnesses, spans and output hashes: ~/agent-share/cffg-g7rc/values-4e83264/. Default behavior and public API require no decision for this bounded change. Further improvements toward the strict target must attack larger compilation components. The rejected disjoint-write trial is recorded separately in PR #258.
