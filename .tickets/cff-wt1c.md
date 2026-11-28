---
id: cff-wt1c
status: in_progress
deps: [cff-toqa, cff-iplr, cff-fl7h, cff-wdhj, cff-csmz, cff-4yr6, cff-qtub, cff-21vm, cff-qu2j, cff-3kdk, cff-wbhu, cff-c5qf, cff-d8jj, opt-ewtf, cfp-lsxw]
links: [cff-d63w, opt-ewtf, cpt-ydse, cpt-j81k, cpc-7tbv, cpcc-2dc3]
created: 2026-09-25T03:46:26Z
type: task
priority: 2
assignee: coopwilliams
parent: cff-xa6z
tags: [pcgym]
---
# Validate the PCGym follow-up chain with matched control and runtime comparisons

## Background in Plain English

PCGym results mix library behavior with information access, planner choices, model assumptions and concurrent CPU load. After the improvements land, a bounded comparison must show which capabilities and costs actually changed without treating every reward gap as a library defect.

Evidence comes from the PCGym report at `/Users/ravd/agent-share/PCGymCFFG/` and experiment code at `/Users/ravd/experiments/cffg-testing/pc-gym/00/cffg/`, reviewed against CFFG `fce60bd`. Copy only the minimal reproducible inputs into maintained fixtures; do not add external training artifacts or pickle dependencies.

The fixed-model reactor comparison is owned by cfp-lsxw and can be published when it finishes. Cite its recorded runs here. The other prerequisites govern the remaining comparison arms and final synthesis. Use cfp-okq2 evidence for any later claim about automatic production dispatch. Keep elapsed launch, warm executable reuse and reuse of a previous belief state separate.

## Outcomes / Acceptance Criteria

1. The comparison records exact revisions, hardware, seeds, model knowledge, setpoint preview, objective, horizon and compute budget.

2. Separate ablations isolate nonlinear planning, fixed/particle parameter uncertainty, bound-aware decisions and facade equivalence.

3. Runtime reporting separates setup, binding, inference, readouts, learning and total wall time with explicit synchronization and concurrency.

4. Numerical success includes status, posterior/energy oracle checks and failure counts, not reward alone.

5. Short deterministic smoke workloads run by default; long multi-trial experiments remain opt-in slow or external artifacts.

6. Results are summarized in this ticket and existing canonical documentation where capability claims change; no new repository session/report markdown is created.

## Methodological Suggestions

Reuse small retained fixtures before optional full PCGym seeds. Architecture: Runtime numerical or status invariant and Learnable or checkpoint feature consumer validation. Pairs host/JIT and flooding/scheduled where comparable; Engine/Colony/facade equivalence; current/resumed checkpoints. Include zero support, float32 and larger workload cases. Do not interpret PPO's end-to-end runtime as a matched inference microbenchmark.

These are suggestions; another method is acceptable if it satisfies the outcomes. Work branches continue from the preceding validated PR in the PCGym chain, whose initial base is `cff-ucvx-readme-capability-map` (PR #161). Update the intended base before branching. Code changes require focused tests and one passing final short suite; documentation-only work validates its changed artifacts.

## Future work

No additional future work is identified within this ticket; the completed outcome contributes to epic cff-xa6z.

## Definitions

Ablation: a comparison changing one component. Compute budget: allowed time or computational resources. Microbenchmark: timing one defined operation. Oracle: independent mathematical reference.

Shared terms: CFFG means constrained Forney-style factor graph; JAX is the numerical array/compiler library; dtype is a numeric storage type; free energy is the model's inference objective; host/JIT compares Python-side and compiled execution; single/vmap compares one instance with vectorized instances; N/A means not applicable.

## Notes

**2026-11-22T03:38:43Z**

Fixed-model reactor arm cfp-lsxw is complete. The paired deadline protocol favored the directed reference on all ten seeds (+0.353259 mean return); all fifty directed candidate replays passed stock checks. Startup accounted for much of the observed gap. See ~/agent-share/cffg-reactor-paired/index.html. Other arm prerequisites remain open.

**2026-11-22T20:53:49Z**

PCGym comparison inputs are available from the integrated directed and bounded implementation. For P4/H15 use Engine.run with the default schedule and explicit tolerance, read gaussian_marginal on the current action edge, and log termination_reason plus startup timing boundaries. For an H2 clipping-vs-box comparison use the same graph, data and directed solve with tools/cstr_bounded_comparison.py. Do not use separate scalar boxes as a proxy for the correlated 15-command box. Keep seed/noise/initial conditions/goals/horizon, physical actuator constraints, deadline start and fallback identical across libraries. Existing 599-window replay validates numeric parity; closed-loop return and cross-library performance remain to be measured.

**2026-11-22T21:21:40Z**

Four-library timing pilot cpt-ydse qualified CFFG directed Gaussian inference, native RxInfer streaming linearization, NumPyro joint Laplace, and sparse GTSAM LM on three common affine Gaussian windows apiece. Seed 0 completed all eight fixed-model control runs and 48 forecast origins. Use tools/pcgym_timing/ and ~/agent-share/pcgym-four-library-timing/index.html for the frozen pilot protocol, gate tolerances, native version locks, per-tick traces and projection. Both lengths plus twelve forecasts per arm on 30 seeds project to 51 min serial on the M2 Max under one warm deadline. The one-seed returns and 12 overlapping forecast origins do not establish a population ranking, calibration, or adaptation to parameter drift.

**2026-11-22T22:25:59Z**

Fixed-model four-library comparison cpt-j81k finished on 30 paired seeds. CFFG tied RxInfer on all 30 long runs and achieved +0.6245 mean return against each of NumPyro and GTSAM (95% paired-seed intervals +0.6141 to +0.6349). Short-run differences crossed zero. All 78,960 commands met the warmed one-second deadline and all 1,440 forecasts scored. The report and raw evidence are at ~/agent-share/pcgym-paired-30/. These arms vary sensor noise on a fixed reactor with fixed model parameters. Other model, bounds and learning comparisons under this parent retain their own prerequisites.

**2026-11-23T00:54:05Z**

The cpc-4ntg learner passed its fresh validation at the 1% stationary tracking allowance. For a changing-reactor comparison, carry forward the benchmark-side log-UA EKF q=0.003 and the original q=0.012 reference. On ten matched control seeds the stationary penalties were +0.103% and +2.338% and changed-period median RMSE reductions versus frozen were 58.114% and 57.304%. Same change schedule, noise and planner across arms. Full evidence and causal replay are in ~/agent-share/pcgym-one-percent/index.html. This supplies the CFFG baseline for the broader comparison.

**2026-11-23T01:34:03Z**

cpcc-2dc3 completed the matched changing-reactor comparison. CFFG and RxInfer produced matching changed-period concentration RMSE on ten fresh seeds using the shared q=0.003 estimator. Both had 1.16% lower mean error than NumPyro or GTSAM. RxInfer warmed decisions were about 15× faster than CFFG. All four learned conditions stayed within the 1% stationary allowance and held zero actions. ~/agent-share/pcgym-continual-comparison/index.html has the full results, including eight GTSAM holds in fixed/informed comparisons and startup cost. This is evidence about four planners consuming the same online estimates, with separate native learning algorithms outside this experiment.

**2026-11-28T14:09:49Z**

Pre-measurement review plan. Runtime numerical and status invariants and Learnable/checkpoint consumer validation apply. Isolated local integration a6466c5 combines published PR #251 7a4c171, #242 e706dec, #223 8ef879b, #217 00c2f7e and #218 94b8709; #212 17c6d51 is ancestral. Resolve only competing historical runtime tables (keep the particle receipt) and union the README catalogue and independent recipes. Host/scheduled affine results and Engine/Colony/facade controls share one declared contract. Reuse matched historical archives as separate comparisons. No fresh held-out seeds. Use one archived seed-1 tick-20 window reduced to H2 for adaptive vs fixed tangent with the same inputs and an independent affine Kalman oracle, fixed-versus-particle static UA using a five-reading named tape and 64-node Gaussian likelihood integration, one coupled H2 bounded readout vs clipping and independent rectangle mass, and an affine one-step public RollingAgent/Engine/Colony checkpoint smoke. Public adaptive inference still requires its same root, inner and energy certificate. Run deterministic f32/f64 smoke and record setup/bind/inference/readout/learning wall separately inside a reserved clock. No claims of closed-loop or library ranking from these component checks.

**2026-11-28T14:20:09Z**

Focused consumer checks passed together with all five README checks. A separate float32 correctness check passed the exact affine, static-grid/particle and restored facade controls. Its adaptive solve attempted the directed route once then reached the generic root (outer residual 1.7545e-6), so the bounded region reports unavailable and emits no command. The float64 route used the expected directed certificate and passed the correlated box oracle. This keeps the existing certificate boundary. The measured serial two-precision receipt and default suite are pending.
