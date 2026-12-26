---
id: cwp-029k
status: closed
deps: []
links: [cap-hn8q]
created: 2026-12-23T20:54:11Z
type: task
priority: 1
assignee: coopwilliams
tags: [wave15, hybrid]
---
# Measure posterior and decision error on a shared hybrid regime by conditioning

## Why / Capability

A shared latent regime can link four continuous steps. A converged moment
projection can lose the dependence that makes a late measurement decisive.
Quantify the gap separately from storing more histories.

## Acceptance Criteria

- Build a public Template with a single binary context shared by four
  gaussian_mixture_linear steps. Use a late position reading, two candidate
  controls and a cost threshold. Sweep the reading across the switch in
  preferred action.
- Independently condition on each regime and use Gaussian elimination for the
  entire path, including conditional log evidence and moments. Normalize the
  mixture and check with low-dimensional quadrature. Compare probabilities,
  cross moments, per-owner FE, residuals, status and choices with the current
  projected and exact eligible paths.
- Freeze the public failing graph, enumeration, error surface and feasible
  separator size for cwp-b6s3. Demonstrate the admission boundary on
  Engine.run and plan_hybrid. Never put the reference loop in agent logic.
- Test zero prior mass, all missing, singular observation maps, improper
  cavities, f32/f64 and 10–100× steps. Measure complexity in the separator
  size. Give a budget failure before exponential expansion.

## Design & Guardrails

- Derived component coordinate and Runtime numerical or status invariant.
  Audit D03/D12, plan_hybrid and Engine.run separately. Host/JIT,
  flooding/scheduled and single/vmap where eligible. Current/legacy schema
  changes N/A for a probe.
- One static common cause is a separate issue from cap-hn8q history reduction.

## Notes

**2026-12-23T20:54:11Z**

Can Engine.run on the unrolled graph serve as the oracle? No. On bc4868af Neon observed convergence with P(regime) near .655 vs .986 from conditioning in a four-step example. Reproduced independently in f32/f64 on bc4868af. See downstream probe 34b39aa for inputs. High confidence for this case only. Use the independent conditional reference in cwp-rvqi.

**2026-12-23T20:59:51Z**

Reproducer from Neon. Prior P(s=1)=.2, x0 ~ N(0,.05), four unit-slope steps with independent variance .02 and drift [1,.25][s] times applied [1,1,1,.3]. Fan one s to all steps. Observe x3 with variance .04, leave x4 unobserved. Variances are not standard deviations. Compare y=.85,1.50,1.85,2.20 using auto and flood at damp=0 and .5 for 300 iterations. At 1.85 conditioned P(s=1)=.266727 but projected auto was near .465420, reversing a .35 threshold. Check both signs of score error and undamped exhaustion.

**2026-12-26T07:57:32Z**

Absorbed into cwp-b6s3 as its first independent verification check (shared-regime reproducer already verified in Aelfrice probes/shared_regime.py).
