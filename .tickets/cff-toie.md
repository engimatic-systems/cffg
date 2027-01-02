---
id: cff-toie
status: closed
deps: [cff-czln, cff-94mg, ct1r-ul0i, cwp-tw3w, cw-wzlp, cw-azak]
links: [cdr-d5zu, cwp-dd3u]
created: 2026-12-14T21:52:30Z
type: feature
priority: 2
assignee: coopwilliams
tags: [reduce-limitations, gfe, goals, hybrid]
---
# Define and qualify interior P-substitution beyond facing pairs

## Why / Capability

Allow downstream factors beyond the categorical facing pair while preserving
the meaning of P-substitution. Distinguish an admitted factorization from
ordinary conditioning on a sensor.

## Acceptance Criteria

- Extend D05 for matrix_cat, gaussian_mixture and gaussian_mixture_linear.
  Specify the admissible downstream region and consistency constraints. Charge
  its potential and the interior +H[q(y)] correction once. Verify directional
  derivatives, incoming feedback, marginal consistency and signed FE against
  independent optimization under the same factorization.
- With y marginal r, explicit sensor and factorized preference each
  include −H(r). The edge adds +H(r), leaving −H(r) overall. Never add
  this correction again to an absorbed composite. With a coupled preference
  the downstream −H(y,w) leaves −H(w|y) after cancellation. Use consistent
  entropy approximations in all three terms.
- Prove explicit and absorbed terminal parity **within each entropy
  approximation** for an equal `N(±2,1)` probe versus `N(0,1)` idle with
  `N(0,2/.66)` preference: retain both collapsed MI (rounded `0.80471896`,
  with `[0.52157084, 0.69314718]` rounded diagnostics) and the `cdr-d5zu`
  shared-covariance reference (`0.632720193736867` full / `0.63272019`
  rounded, required on the Wave 2B tip once `cdr-d5zu` lands). Keep exact,
  bounded, and surrogate rankings distinct.
- Test live Gaussian feedback with y predictive mean .5 and variance 1.75, w ~
  N(0,1), C=N(y|w,1). The factorized update gives w ~ N(.25,.5). Also vary a
  coupled parent, check selector odds and action by independent elimination
  where exact.
- Only divide on positive support. Recompute an excluded message where both
  terms vanish. Resolve conflicts by feasible restriction or a justified
  failure. Exercise vacuous, signed and rank-deficient cavities with proper
  combined integrals, improper combinations, f32/f64 and 10× dimensions.
- Require pure JAX, dtype-aware guarded solves, gauge projection,
  globalization, finite FE and undamped residual status. Reject incompatible
  factorizations before committing state.
- When composed with cff-6lri, exercise a permuted homogeneous bucket
  and verify batched execution without a per-member serial fallback.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest IR/Arena/Engine
  extension that passes the oracle and what code gets unified or deleted (`none`
  with evidence). No new goal type (`cwp-dd3u`: learned sensors; `cwp-rvqi`:
  shared context).
- New factor or rule family (`AGENTS.md` standing surfaces; `current/legacy`
  schema change N/A; rebuild existing bundles).

## Notes

**2026-12-30T19:02:01Z**

Pre-code design check — New factor or rule family. Extend the existing HybridGfePlan to absorb a gaussian_linear preference with a distinct live parent, using the declared MEAN_FIELD or the conditional Gibbs factorization. No new DSL, parameter arena, serialized state or solver. Use the existing predictive slot for the mean-field coordinate and the globalized outer residual for consistency. Reuse the active-support selector, D05 shared-covariance and collapsed entropy paths. Unify duplicate ledger and diagnostic dispatch. Preserve the explicit matrix_cat support contract and prove the interior cancellation there too. Check compiler ownership, packing, runtime transport and failures, ledger, overlay, schedules, lifecycle, estimator and readouts. Recompile existing serialized templates.
Verify signed FE and derivatives against independent elimination and optimization, factorization rejection, sparse/excluded supports, zero or signed cavities, rank loss, improper combined integrals, f32/f64, unequal dimensions and 10x scale. Exercise host/JIT, flood/scheduled, single/vmap and permuted compiled Colony execution. No automatic fallback. Current/legacy schema N/A.

**2026-12-30T19:02:01Z**

Side probes — (1) What cancels? With C=N(y|Bw+b,R^-1) and incoming w=(h,L), complete the square with S=(L+B'RB)^-1, K=SB'R. Under MEAN_FIELD the parent is Gaussian with mean Sh+K(m-b), covariance S. Coupled q(w|y) has the same marginal mean and covariance S+KPK'. Return moment information minus the incoming cavity. The absorbed cost charges -E log C-H(w|y), or -E log C-H(w), plus the sensor. Do not include cavity energy or another y entropy. Scalar .5/1.75 predicts .25 with variances .5 vs .9375. D05, kernels/{gauss,interior_gfe,hybrid_gfe}. High confidence by elimination.
(2) Which sites change? Exempt only the actual conditional goal in both Discovery checks. Gather w, keep y excluded, disambiguate schedule keys, slice packed sensor dims, expose goal input in viz. Share selector cost in the binary contrast and general solver, VM readout and signed ledger. Explicit compiled_trust_region can batch compatible charts, default Colony execution belongs to cff-6lri. compiler/specialized, vm/{schedule,ledger_terms,outer_batch}, agents/colony. High confidence by inspection.
(3) Signed stability? Whiten B into F, D=I-FK (whitened K). Effective curvature D'D+K'LK can be signed. Score contrasts centered and compute the residual covariance before tracing. Require combined SPD, never individual cavity SPD. At L=-.5,h=0,B=Q=1,b=0 the coupled w moments are (1,9), preference net 1.5-log(2)/2. kernels/{gauss,efrules}. High confidence by square completion.

**2026-12-30T21:15:50Z**

An interior predicted edge can now face a linear Gaussian preference with a live parent. The coupled and mean-field factorizations give the same mean .25 and different variances .9375 and .5. D05 derives the entropy cancellation and selector feedback. A signed site also reaches the upstream state when its joint integral is proper (cw-wzlp).

Share the existing substituted plan, active-support solver, entropy evaluation, readouts and signed ledger for fixed and live preferences. One joint guarded solve replaces duplicate mean and covariance solves. No new factor, solver, DSL, serialized fields or benchmark-specific code. The modules keep Gaussian elimination separate from packing and execution.

Against `wave2/15-cwp-h6o0`, `src/cffg/` has +389 / −289 lines (net +100). No file moves. Core totals 60583 nonblank, non-comment Python lines excluding Studio, within the 68,000-line limit through 2B.

New factor or rule family and runtime numerical invariant. Compiler, slots, transport, ordinary Gaussian bridge, diagnostics, execution, ledger and public rolling readouts share ownership. Constant and learned observation boundaries stay explicit. Existing bundles recompile. Host/JIT, scheduled/flood, single/vmap and permuted compiled Colony paths covered. As a separate measured tooling change (cw-azak), cache-enabled dashboard workers group files by stable path to reduce repeat compilation. Selection, worker count, cache limit and result attestation stay unchanged.

Validation — 173 related tests including slow and 32 final preference/rolling checks passed. Independent elimination, derivatives, exact 0.63272019 versus collapsed 0.80471896 MI, sparse support, signed and singular sites, concentrated priors, invalid integrals, f32/f64 and 10× cases. 415 related numerical tests including slow and 59 dashboard tests passed. `uv run python tools/dashboard.py --run-suite` passed 4,405 with 3 skips in 575 s first run and 421 s warm, versus 552 s warm before file grouping. `tools/check_docs.py`, hygiene/readme, dependency cycle and whitespace checks.

Next, cwp-rvqi will qualify one parent shared by the dynamics and preference. The local entropy bounds do not certify a global planning score.
