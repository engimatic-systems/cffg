---
id: cwp-huea
status: open
deps: [cff-dft8, cwp-jms4, cwp-wdcz, cff-03s5]
links: [cff-wgf9, cwp-7fyc, cap-toqt, cwp-wgcm]
created: 2026-12-23T20:58:43Z
type: epic
priority: 2
assignee: coopwilliams
tags: [wave4, transfer]
---
# Wave 4 · Diagnose hidden causes and revise a longer commitment under a limited interaction budget

## Why / Capability

Two latent causes can produce the same error. Use a scarce diagnostic action
to decide which to address, while retaining a slower commitment across gaps
and transient fatigue.

## Acceptance Criteria

- Build a synthetic factored model with multiple skills, a shared nuisance
  cause and an independent delayed outcome. Use a slow commitment and choose
  between a diagnostic, practice and rest with the same finite action and time
  budget. Explain a choice reversal by changing the cost or uncertainty.
- Compute information about the target variables by enumerating the joint on a
  small graph. Show that measuring a noisy nuisance can yield high entropy but
  low decision value. Compare compact multi-parent, contingent and independent
  component predictions without flattening the larger model.
- Preserve acquired evidence through unequal gaps and selective transient
  reset using existing static factors (absorbing `cwp-657c`: half-life decay
  `s=2^(-Δ/h)` with `h=2`, gaps `1+3==4` yielding `.2` from `.8`,
  identical-column reset keeping `P(X=1)=.8` without observing old `S`, zero
  incremental evidence cost under normalized propagation). On fixed traces
  inject a novel response, freeze predictions before disclosure, and check
  log loss and delayed outcome probabilities by enumeration. Test learner
  advantage in FGBench `FGB-c1g5`.
- Test sparse and conflicting data, all missing, f32/f64, 10× latent causes,
  100× sessions and restoration. Record approximation and failure status. Keep
  known channel parameters distinct from cwp-7fyc research.
- Qualify prediction and reset on fixed model cases. Scored learning
  experiments, even with synthetic learners, require all four tools.

## Design & Guardrails

- Runtime numerical or status invariant and Learnable or checkpoint feature.
  Verify host/JIT, flooding/scheduled, single/vmap and current/legacy restart
  on supported families.
- Generic graph and synthetic data only. Lesson design, human interaction and
  success criteria live downstream.
