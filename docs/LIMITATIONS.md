# Known Limitations & Composability

Start with the **Composability Matrix** to see which features compose in one graph. **Hard boundaries (`H1–H9`)** belong to Bethe/Generalised Free Energy math and never go away; **Practical Limitations (`L1–L17`)** list current approximations, workarounds, and tracked tickets; **Failure Codes** decode non-`CONVERGED` runs.

---

## 1. Composability Matrix

Legend: `✅ Supported / Exact` *(exact $-\log Z$ applies only to sum-product trees/conditioners)* · `🌀 Approx / Partial` *(declared; see link)* · `🚧 Planned` *(tracked ticket)* · `❌ Refused / Hard` · `🔮 Unverified` *(not yet qualified)*.
**No transitive claims across cells:** two `✅` cells in the same row do not guarantee that pair composes together unless directly qualified.

| Modeling Family | Exact / Bounded FE | GFE & Live Goals | Online `Learnables` | Compact Plates | Clocks & Holds | Edits & BMR | `Colony` `vmap` |
|---|---|---|---|---|---|---|---|
| **Discrete trees** (`categorical`, `matrix_cat`, `transition_mixture`) | ✅ Sum-product trees / 🌀 Loops, VMP ([H1](#2-hard-mathematical-boundaries-h1h9)) | ✅ ([D5](derivations/D05-hybrid-gfe-epistemics.md#d051a-categorical-prediction-with-a-live-preference-parent), [D6c](derivations/D06c-learned-goal-mu1.md)) | ✅ Dirichlet ([D6a](derivations/D06a-vmp-dirichlet-edges.md)) | ✅ ([L14](#3-practical-limitations-and-workarounds)) | ✅ N-level categorical commands ([L11](#3-practical-limitations-and-workarounds)) | ✅ ([L15](#3-practical-limitations-and-workarounds)) | ✅ BP / 🌀 GFE ([L16](#3-practical-limitations-and-workarounds), 🚧 `cff-6lri`) |
| **Multi-parent discrete** (`noisy_max`, `additive_logit`) | ✅ Max / 🌀 Logit ([D19](derivations/D19-multiparent-categorical.md)) | ✅ Joint obs ([D5](derivations/D05-hybrid-gfe-epistemics.md#joint-categorical-inputs)) | ❌ Fixed blobs | ✅ | ✅ | ✅ Incident edits ([L15](#3-practical-limitations-and-workarounds)) | ✅ BP / 🌀 GFE ([L16](#3-practical-limitations-and-workarounds), 🚧 `cff-6lri`) |
| **Discrete CSP & MAP** (`alldifferent`, `table`, `max`) | ✅ Sum / max `objective` ([D21](derivations/D21-tree-map.md#3-assignment-messages-across-a-row-cut), [L4](#3-practical-limitations-and-workarounds)) | ❌ Max/BFE only | ❌ | ✅ | ✅ Engine / ❌ Rolling | ❌ | ✅ Iterative sum / ❌ Max |
| **Linear & affine Gaussian** (`gaussian`, `gaussian_linear`, `gaussian_affine`) | ✅ Sum-product trees ([D20](derivations/D20-multiparent-gaussian-affine.md)) | ✅ BFE / ❌ GFE ([D5](derivations/D05-hybrid-gfe-epistemics.md)) | 🌀 NIW/MNIW ([L13](#3-practical-limitations-and-workarounds)) | ✅ | ✅ Nested Engine / 1–2 continuous levels ([L11](#3-practical-limitations-and-workarounds)) | 🌀 Input prune ([L15](#3-practical-limitations-and-workarounds)) | ✅ |
| **Hybrid mixtures** (`z → x`: `gaussian_mixture*`, `gaussian_switched_affine`) | ✅ [`condition_discrete`](derivations/D03-gaussian-mixtures.md#d037-bounded-discrete-conditioning) / 🌀 BP ([D3](derivations/D03-gaussian-mixtures.md)) | 🌀 Mix/lin only ([D5](derivations/D05-hybrid-gfe-epistemics.md#d051b-interior-predictions-with-a-live-gaussian-preference), [L10](#3-practical-limitations-and-workarounds)) | 🌀 Dir+MNIW ([D3.9](derivations/D03-gaussian-mixtures.md#d039-joint-transition-and-regression-credit), [L13](#3-practical-limitations-and-workarounds)) | ✅ Engine / ❌ Plated rolling ([L12](#3-practical-limitations-and-workarounds)) | ✅ Nested categorical / 1–2 continuous levels ([L11](#3-practical-limitations-and-workarounds)) | 🌀 Regime merge ([L15](#3-practical-limitations-and-workarounds)) | ✅ BP / 🌀 GFE ([L16](#3-practical-limitations-and-workarounds), 🚧 `cff-6lri`) |
| **Recurrent switching** (`x → z`: `recurrence_link`, rSLDS) | 🌀 JJ/PG ([D8](derivations/D08-polya-gamma-recurrence.md), [D9](derivations/D09-structured-categorical-recurrence.md)) | ❌ ([L8](#3-practical-limitations-and-workarounds)) | 🌀 PG / `fit_rslds` ([L8](#3-practical-limitations-and-workarounds)) | ✅ Plated PG ([L8](#3-practical-limitations-and-workarounds)) | ✅ Engine / ❌ Rolling ([L8](#3-practical-limitations-and-workarounds)) | ❌ | ✅ Iterative ([L16](#3-practical-limitations-and-workarounds)) |
| **Nonlinear, box & interval** (`gaussian_nonlinear`, `gaussian_interval`, `interval_*`) | ✅ `interval_*` ([D13a](derivations/D13a-exact-interval-activations.md)) / 🌀 EP, NL ([D13](derivations/D13-adaptive-nonlinear-gaussian.md), [D15a](derivations/D15a-gaussian-interval-ep.md)) | 🌀 BFE surrogate ([L9](#3-practical-limitations-and-workarounds)) | 🌀 Adam (`MeanTrainer`, [L9](#3-practical-limitations-and-workarounds)) | 🔮 Unverified | 🌀 NL/EP only ([L9](#3-practical-limitations-and-workarounds)) | ❌ | ✅ `interval_*` / ❌ NL, EP (🚧 `cff-6lri`) |
| **Scalar exponential family** (`gamma`, `beta`, `poisson_obs`, `bernoulli_obs`) | ✅ Sum-product trees ([D2](derivations/D02-exponential-family-contract.md)) | ❌ | ✅ Gamma/Beta | ✅ | ✅ Engine / ❌ Rolling | ❌ | ✅ |

---

## 2. Hard Mathematical Boundaries (`H1–H9`)

| ID | Boundary | Why | Impact | What to Do Instead |
|---|---|---|---|---|
| **H1** | **Loopy Bethe is approximate** | Sum-product BP equals exact marginals and $-\log Z$ only on trees. | Loopy graphs can oscillate, miss modes, or yield approximate marginals; `Engine.eig` accepts trees only. | Use damping (`damp=0.5`), inspect `fe_breakdown`, or isolate tree subgraphs. |
| **H2** | **Beads bound the posterior family** | `MEAN_FIELD` and single-Gaussian projections drop cross-edge correlations and multimodality. | Explaining-away across factorized edges or symmetric modes collapses into one unimodal belief. | Bundle coupled discrete states into one `JOINT` variable or use structured pairs (`recurrence_link`). |
| **H3** | **Fixed graph per solve** | A compiled `Arena` runs one static graph topology and state size. | Structural edits (adding states, rewiring) happen between solves, not mid-sweep. | Reserve capacity via `Engine.from_template(..., reserve=True)` and edit between trials. |
| **H4** | **Tabular state explosion** | Discrete joint states scale as $\prod K_i$; CPTs cannot ingest raw pixels, audio, or text. | Dense transition and joint-sensor tables blow up on wide feature sets. | Use `build_factored_rollout`, multi-parent `noisy_max`/`additive_logit`, or hybrid continuous/neural features. |
| **H5** | **Finite horizon & open-loop actions** | Standard LAIF factorizes control beliefs per step ($\prod_t q(u_t)$) over horizon $T$. | Rewards past step $T$ have zero pull; action marginals are tendencies, not conditional policy trees. | Replan each tick with `RollingAgent`, or solve explicit policy trees via `ContingentPlanner` ([D17](derivations/D17-contingent-policy-trees.md)). |
| **H6** | **GFE is non-convex** | Coupled GFE stationarity is a non-convex root problem (Part II §4.5, Fig. 9). | Trust-region globalization finds a local stationary point ([D7](derivations/D07-mixed-gfe-stationarity.md)), not a guaranteed global optimum. | Check initialization sensitivity on multimodal exploration tasks. |
| **H7** | **Conjugate priors assume stationarity** | Standard Dirichlet/NIW/MNIW posteriors accumulate counts forever. | Sudden world shifts fight old counts; `change_hazard` ([D1a](derivations/D01-dynamics-curiosity.md)) projects reset history per column. | Enable `change_hazard` on drifting transitions or monitor surprise with `ProposalTrigger`. |
| **H8** | **Factors need tractable expectations** | Every factor must compute local energy and entropy in closed form, quadrature, or low-variance IS. | Arbitrary black-box simulators cannot plug in directly without an explicit surrogate. | Wrap differentiable physics or MLPs in `gaussian_nonlinear`. |
| **H9** | **Latent labels permute freely** | Unanchored latent categories or subspaces are identifiable only up to permutation or affine rotation. | Learned `A` columns or `fit_rslds` regimes have arbitrary ordering. | Anchor semantics with structured priors, fixed emission slices, or post-fit alignment. |

---

## 3. Practical Limitations and Workarounds

| ID | When You Try To... | What Happens (Status) | Plain Why & Workaround |
|---|---|---|---|
| **L1** | Run tight numerical parity on JAX's default `float32` | Extreme variance ratios or large offsets lose precision. | Set `JAX_ENABLE_X64=1` before import, or use `SquareRootMNIW` on collinear predictors. |
| **L2** | Clamp a continuous variable with `ConstraintKind.DELTA` | Fails compilation (after validation succeeds; discrete-only). | Point masses diverge differential entropy; bind continuous values via `PortRole.DATA` or `observe_interior`. |
| **L3** | Run MAP on loops or VMP near zero probabilities | Local MAP modes can clash; VMP can hit `VARIATIONAL_COLLAPSE`. | `map_certificate` covers forests only; use `decimate(backtrack=True)` on loops and inspect `support_witness`. |
| **L4** | Solve `alldifferent` with row-cut width `> 12` | Returns `UNSUPPORTED` (`assignment_width`). | Exact `alldifferent` minors ([D21](derivations/D21-tree-map.md#3-assignment-messages-across-a-row-cut)) cap width at 12; reorder rows or narrow support (🚧 `cff-cupz`). |
| **L5** | Request exact conditioning or carry across wide cliques, Gaussian loops or `x → z` recurrence | Returns `BUDGET_EXHAUSTED` above `budget` (local solves or largest clique/query table) or `UNSUPPORTED` on continuous cycles and recurrence. | Preflight `separator_cost()` (`local_solves`, `table_work`, `peak_bytes`, `max_clique`, `bottleneck`) first ([D3.7](derivations/D03-gaussian-mixtures.md#d037-bounded-discrete-conditioning)). Refusals return no partial posterior. |
| **L6** | Run ordinary BP on Gaussian mixtures or call `Engine.eig` | Mixtures moment-match ([D3](derivations/D03-gaussian-mixtures.md), [D23](derivations/D23-mode-banks.md)); `eig` requires exact trees. | Use `condition_discrete`, `compare_predictions`, or [binary MI bounds](derivations/D05-hybrid-gfe-epistemics.md#d052b-held-binary-channel-and-selector); `eig` covers categorical or linear-Gaussian trees. |
| **L7** | Propagate partial Gaussian goals through conflicting switched regimes | `Engine.run` returns `UNSUPPORTED` (`dropped_information` / `unresolved_rank`). | Use `Engine.plan` (`allow_budget_fallback=True` opts in) or `Engine.plan_hybrid` (no fallback flag; 🚧 `chgr-jy7r`, `chgr-vm5m`). |
| **L8** | Control or plan online with state-dependent `recurrence_link` | `fit_rslds` fits sequences offline; recurrent rolling, direct P-substitution, and max-product stay unsupported. | Plated PG learns in `Engine` ([D8](derivations/D08-polya-gamma-recurrence.md), [D9](derivations/D09-structured-categorical-recurrence.md)); online recurrent switching is planned for Wave 2.5. |
| **L9** | Use nonlinear means, box events, or interval EP as exact evidence | Local surrogates ([D13](derivations/D13-adaptive-nonlinear-gaussian.md), [D15a](derivations/D15a-gaussian-interval-ep.md)) give no global bound. | Use `Engine.interval_command` for bounded controls; `interval_*` needs acyclic noise-free trees (Studio: 🚧 `cmw34-mxyy`). |
| **L10** | Use `epistemic_b`, `mu3`, or Gaussian P-substitution on arbitrary sensors | `epistemic_b` ignores observation noise and `mu3` needs fixed preferences. Direct `gaussian_switched_affine` P-substitution fails at every arity. | Gaussian P-substitution supports `gaussian_mixture*` with live `gaussian_linear` preferences ([D5](derivations/D05-hybrid-gfe-epistemics.md#d051b-interior-predictions-with-a-live-gaussian-preference), [D6b](derivations/D06b-functional-mu3.md)). |
| **L11** | Run nested continuous controllers, infer termination, or deliver late first readings | Paired windows and `OptionTable` use one option gate. Graph decisions read categorical edges. Late first readings fail. | [`RollingAgent.from_engine`](architecture/time.md#rolling-a-composed-graph) supports nested categorical choices. Exact categorical carry needs a sufficient [budget](architecture/time.md#exact-categorical-carry). Replay is 🚧 `cwp-9w2u`, latent endings 🚧 `cwp-7sud`. |
| **L12** | Merge two agents or physical action ports, carry a joint across regions, or plate Gaussian rolling | `compose.merge` permits one outer agent and one `action_port`. `_GaussianWindows` rejects plates and retains a specialized regime bank. | Join scoped clocks via `GLUE`. Use `Template.carries` with one `JOINT` variable or explicit `MEAN_FIELD` bindings for coupled blocks ([D3.9](derivations/D03-gaussian-mixtures.md#d039-joint-transition-and-regression-credit), 🚧 `cff-zqn3`, `cff-fqqd`). |
| **L13** | Propagate parameter uncertainty via `Learnables` or reuse Dirichlet blobs | `NIW`/`MNIW` pass inverse expected precision; unlinked blobs stay independent. | Sample joint parameters via `NIW.sample`/`MNIW.sample`; share Dirichlet priors via equality wires ([D6a](derivations/D06a-vmp-dirichlet-edges.md)). |
| **L14** | Resize plated `.cffgz` `Learnables` or freeze archive compatibility | Pre-1.0 loads schema `"2"` only; remapping needs explicit copy IDs. | Use `LoadedBundle.remap_learning` with retained IDs; compatibility floor is tracked in 🚧 `cff-1xig`. |
| **L15** | Merge regimes, split states, prune inputs, or run BMR | Splits partition mass by `f` and `1−f`; Gaussian merges match zero-input moments. | Affine input pruning, regime merging, and fixed-count Dirichlet BMR are separate; replay pruned or hazard-projected states. |
| **L16** | Vectorize exact two-pass, adaptive NL/EP, or `mu3` in `Colony` | Those modes run individually; custom `FactorKernel` is single-arena only. | `Colony` batches iterative BP, CSP sum, recurrence, `interval_*`, and `compiled_trust_region` GFE (🚧 `cff-6lri`). |
| **L17** | Run flooding sweeps on deep rollouts with fixed sweep budgets | Fixed 120-sweep budgets stall on deep corridors (~1 slice/sweep). | Scale `n_iters` with horizon depth and always check `result.require_converged()`. |

---

## 4. Run Statuses & Failure Codes

Always call `result.require_converged()` or inspect `result.status` and `result.failure` (`FailureDiagnostic(reason, factor, phase, iteration)`):

| `RunStatus` | Meaning | Common `FailureDiagnostic.reason` Codes |
|---|---|---|
| `CONVERGED` | Certificate passed (`failure=None`). | — |
| `UNSUPPORTED` | A stationary mixture or assignment cut cannot certify its backward message. | `dropped_information`, `unresolved_rank`, `assignment_width` |
| `BUDGET_EXHAUSTED` | Ran out of sweeps, path/assignment cap, or particle ESS before converging. | `iteration_budget`, `local_budget`, `functional_budget` |
| `DIVERGED` | Non-finite value, improper cavity/noise, capacity overflow, or failed startup. | `improper_cavity`, `improper_tilt`, `invalid_noise`, `nonfinite_state`, `undefined_objective`, `unrepresentable_sigma_points`, `functional_divergence`, `interval_capacity` |
| `VARIATIONAL_COLLAPSE` | Empty mean-field support without an independent proof of contradiction. | `empty_variational_support` |
| `INFEASIBLE` | Support is empty in the current run. Check `support_witness` before assuming model contradiction. | `empty_support` |

On tabular BP forests, inspect the optional run-local `result.support_witness` after `empty_support`: `local` (one named factor + DATA has zero support), `joint` (listed factors + observations conflict together, possibly nonminimal), `trajectory` (fresh check is feasible; only the run lost support), or `None` (unknown — cycles, commitments, compact kernels, or variational/mixed models). A disconnected `Template` returns one joint result; use independent solves for isolation.
