---
id: clr-xtni
status: closed
deps: []
links: []
created: 2026-11-28T13:52:20Z
type: bug
priority: 2
assignee: coopwilliams
parent: cff-5edo
---
# Stabilize the local GFE certificate for a concentrated categorical cavity

## Background in plain English

In the frozen 60-state Hallway, the current planner withholds the first action at horizon 25 in both precisions. The local GFE solver subtracts two independently centered logit vectors. Its 64- and 256-step replays stop at the same residual just above the published threshold. See the actual obs21 float64 and obs14 float32 cavities in /Users/ravd/agent-share/cffg-5edo-envelope. At horizon 20 the same failure can affect a shifted initialization even when the cold plan certifies.

## Design

Use the Runtime numerical or status invariant row in the architecture change-path index and the existing fixed-support simplex solver. An algebraically equivalent diagnostic writes the logits as normalized cavity plus correction, then centers the difference between correction and potential. This avoids subtracting large cavity terms to recover a small residual. Check whether the same chart is valid at the implicit derivative and shared hybrid/functional callers. Reuse the current support, Newton globalization, finite budget and 512*dtype_eps residual gate. Keep true outer root and free-energy checks.

## Definitions

The cavity is the incoming log message before applying the local objective factor. A correction is the additive logit change to that cavity, up to an irrelevant common constant. GFE means generalized free energy. The active face consists of labels with finite semantic support, even when a returned low-precision probability underflows.

## Future work

cff-5edo owns rollout budgeting, action-equivalent shifted initialization and the prospective continuation. Local qualification alone cannot discharge those outcomes.

## Acceptance Criteria

1. Replay both saved cavities at the original precision, threshold and 64-step cap. Verify stable certified residuals against an independent log-space stationary reference. Preserve literal support, with extreme finite logits represented separately from exact exclusion.
2. Exercise binary and 60-state cases, vacuous and empty support, both supported dtypes, current globalization and implicit derivatives. Keep categorical and hybrid local callers covered. Nonfinite, budget and support failures remain explicit.
3. Check the public Engine H25 witness and document any subsequent bottleneck as independent of the local fix. A larger outer cap, an unqualified action or a looser tolerance cannot replace the witness. Leave the long campaign to the parent ticket.

## Notes

**2026-11-28T13:54:46Z**

The fix branch retains the exact published a774a54 solver bytes below the evidence-only commits. Change path: Runtime numerical or status invariant, specifically the shared local simplex solver. Discrete, learned-channel and hybrid GFE share the primal, while discrete and hybrid implicit derivatives have separate owners. Verify JIT and eager, current exact-support/failure status, both dtypes, and existing first-order/implicit-gradient oracles. Schedules, atomically admitted actions, objective reconstruction and checkpoint contracts still exercise the unchanged owners. Single/Colony behavior shares the local primitive. No new convergence rule, budget, support rule or workspace contract.

**2026-11-28T15:18:29Z**

Candidate 561ba37 changes only the primal coordinate to the additive cavity correction. The exact stationary equation and gauge are unchanged. The normalization, support-aware cavity guard, implicit derivative owners, Newton line search and local and outer certificates remain as on the published solver baseline.

Both captured H25 cavities passed the compiled composite and isolated production rule in one iteration at their original 64-step cap and 512*eps floor. Float64 residual was 6.217248937900877e-15 and float32 was 1.6689300537109375e-6. Their materialized log posteriors matched the previously qualified diagnostic. Float32 retained the original 57 semantic supports while 56 physical probabilities underflowed. The default focused selection across five GFE, hybrid, neural, dynamics-epistemic and outer solver files passed 41 cases; 13 opt-in cases were deselected.

The bounded public H25 test used the historical model at ec51aea, seed 0/start 47, unchanged Engine control path, cap 400 and requested tolerance 1e-10. Both solver certificates passed, both decisions actually applied forward, both received reading 2, and both left MAP RNG unchanged. Float64 used 194 iterations, outer residual 3.55e-11 and local residual 4.55e-14, taking 57.85 seconds in the first decision. Float32 used 166 iterations, outer residual 2.72e-6 and local residual 5.77e-5, taking 27.94 seconds. The float32 generic residual is a stored free-energy difference, separate from the certified outer root. Raw records under /Users/ravd/agent-share/cffg-5edo-envelope/production-correction include FE, timing, status and resource receipts. H20 warm parity and continuation cost remain with cff-5edo. No trajectory campaign was launched.

**2026-11-28T16:28:58Z**

Final canonical short suite at b9e4fd2 passed 2,840 tests with zero failures in 421.430 seconds measured wall time. Receipt: /Users/ravd/agent-share/gfe-cavity-final-vTYWDH. The gate integrates published #208 suite tooling and #249 evidence. The solver's source bytes match 561ba37, the head used for cavity and H25 qualification. Only the ticket and runtime receipt changed after this passing gate. cff-5edo remains in progress and owns decisions about changed-feedback warm equivalence and continuation resources.
