# Known Limitations & Composability

Start with the **Composability Matrix** to see which features work together in one graph. **Hard boundaries (`H1–H9`)** belong to Bethe/Generalised Free Energy math and never go away; **Practical Limitations (`L1–L16`)** list current approximations, workarounds, and tracked tickets; **Failure Codes** decode non-`CONVERGED` runs.

---

## 1. Composability Matrix

Legend: `✅ Exact` · `≈ Approx` *(declared; see link)* · `🚧 Planned` *(tracked ticket)* · `❌ Refused / Hard` · `❓ Unverified` *(not yet qualified)*.
**No transitive claims across cells:** two `✅` cells in the same row do not guarantee that pair composes together unless directly qualified.

| Modeling Family | Exact / Bounded FE | GFE & Live Goals | Online `Learnables` | Compact Plates | Clocks & Holds | Edits & BMR | `Colony` `vmap` |
|---|---|---|---|---|---|---|---|
| **Discrete trees** (`categorical`, `matrix_cat`, `transition_mixture`) | ✅ Trees / ≈ Loops ([H1](#2-hard-mathematical-boundaries-h1h9)) | ✅ ([D5](derivations/D05-hybrid-gfe-epistemics.md#d051a-categorical-prediction-with-a-live-preference-parent), [D6c](derivations/D06c-learned-goal-mu1.md)) | ✅ Dirichlet ([D6a](derivations/D06a-vmp-dirichlet-edges.md)) | ✅ ([L14](#3-practical-limitations-and-workarounds)) | ✅ 1–2 rates ([L11](#3-practical-limitations-and-workarounds)) | ✅ ([L15](#3-practical-limitations-and-workarounds)) | ✅ BP / ≈ GFE (🚧 `cff-6lri`) |
| **Multi-parent discrete** (`noisy_max`, `additive_logit`) | ✅ Max / ≈ Logit ([D19](derivations/D19-multiparent-categorical.md)) | ✅ Joint obs ([D5](derivations/D05-hybrid-gfe-epistemics.md#joint-categorical-inputs)) | ❌ Fixed blobs | ✅ | ✅ | ❓ Unverified | ✅ BP / 🚧 `cff-6lri` |
| **Discrete CSP & MAP** (`alldifferent`, `table`, `max`) | ✅ Cut ≤ 12 ([D21](derivations/D21-tree-map.md#3-assignment-messages-across-a-row-cut), [L4](#3-practical-limitations-and-workarounds)) | ❌ BFE/MAP only | ❌ | ✅ | ❌ | ❌ | ❌ Sum-only |
| **Linear & affine Gaussian** (`gaussian`, `gaussian_linear`, `gaussian_affine`) | ✅ Trees ([D20](derivations/D20-multiparent-gaussian-affine.md)) | ✅ BFE / ❌ GFE ([D5](derivations/D05-hybrid-gfe-epistemics.md)) | ✅ NIW/MNIW ([L13](#3-practical-limitations-and-workarounds)) | ✅ | ✅ 1–2 rates ([L11](#3-practical-limitations-and-workarounds)) | ≈ Zero-input ([L15](#3-practical-limitations-and-workarounds)) | ✅ |
| **Hybrid mixtures** (`z → x`: `gaussian_mixture*`, `gaussian_switched_affine`) | ✅ [`condition_discrete`](derivations/D03-gaussian-mixtures.md#d037-bounded-discrete-conditioning) / ≈ BP ([D3](derivations/D03-gaussian-mixtures.md)) | ≈ Leaf/linear ([D5](derivations/D05-hybrid-gfe-epistemics.md#d051b-interior-predictions-with-a-live-gaussian-preference), [L10](#3-practical-limitations-and-workarounds)) | ✅ Dir+MNIW ([D3.9](derivations/D03-gaussian-mixtures.md#d039-joint-transition-and-regression-credit)) | ✅ Engine / ❌ Rolling ([L12](#3-practical-limitations-and-workarounds)) | ✅ 1–2 rates ([L11](#3-practical-limitations-and-workarounds)) | ≈ Zero-input ([L15](#3-practical-limitations-and-workarounds)) | ✅ BP / 🚧 `cff-6lri` |
| **Recurrent switching** (`x → z`: `recurrence_link`, rSLDS) | ≈ JJ/PG ([D8](derivations/D08-polya-gamma-recurrence.md), [D9](derivations/D09-structured-categorical-recurrence.md)) | ❌ ([L8](#3-practical-limitations-and-workarounds)) | ≈ Offline `fit_rslds` ([L8](#3-practical-limitations-and-workarounds)) | ❓ Unverified | ❌ ([L8](#3-practical-limitations-and-workarounds)) | ❌ | ❓ Unverified |
| **Nonlinear, box & interval** (`gaussian_nonlinear`, `gaussian_interval`, `interval_*`) | ✅ `interval_*` ([D13a](derivations/D13a-exact-interval-activations.md)) / ≈ EP, NL ([D13](derivations/D13-adaptive-nonlinear-gaussian.md), [D15a](derivations/D15a-gaussian-interval-ep.md)) | ≈ BFE surrogate ([L9](#3-practical-limitations-and-workarounds)) | ≈ Adam (`MeanTrainer`) | ❓ Unverified | ✅ NL/EP rolling | ❌ | ❌ Serial (🚧 `cff-6lri`) |
| **Scalar exponential family** (`gamma`, `beta`, `poisson_obs`, `bernoulli_obs`) | ✅ Trees ([D2](derivations/D02-exponential-family-contract.md)) | ❌ | ✅ Gamma/Beta | ✅ | ❌ | ❌ | ✅ |

---

## 2. Hard Mathematical Boundaries (`H1–H9`)

| ID | Boundary | Why | Impact | What to Do Instead |
|---|---|---|---|---|
| **H1** | **Loopy Bethe is approximate** | Belief propagation matches exact marginals and $-\log Z$ only on trees. | Loopy graphs can oscillate, miss modes, or yield approximate marginals; `Engine.eig` accepts trees only. | Use damping (`damp=0.5`), inspect `fe_breakdown`, or isolate tree subgraphs. |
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
| **L2** | Clamp a continuous variable with `ConstraintKind.DELTA` | Rejected at validation (discrete-only). | Point masses diverge differential entropy; bind continuous values via `PortRole.DATA` or `observe_interior`. |
| **L3** | Run MAP on loops or VMP near zero probabilities | Local MAP modes can clash; VMP can hit `VARIATIONAL_COLLAPSE`. | Check `result.map_certificate`, enable backtracking on loopy constraints, and inspect `result.support_witness`. |
| **L4** | Solve `alldifferent` with cut width `> 12` | Returns `UNSUPPORTED` (`assignment_width`). | Exact minors ([D21](derivations/D21-tree-map.md#3-assignment-messages-across-a-row-cut)) cap cut width at 12; reorder rows or narrow support (🚧 `cff-cupz`). |
| **L5** | Call `condition_discrete` on many independent branches | Enumerates full flat product $2^N$; refuses over cap. | Inspect `separator_cost()` first ([D3.7](derivations/D03-gaussian-mixtures.md#d037-bounded-discrete-conditioning)); no partial posterior returns on cap refusal. |
| **L6** | Run ordinary BP on Gaussian mixtures or call `Engine.eig` | Mixtures moment-match ([D3](derivations/D03-gaussian-mixtures.md), [D23](derivations/D23-mode-banks.md)); `eig` rejects non-tree/hybrid graphs. | Use `condition_discrete`, `compare_predictions`, or [binary MI bounds](derivations/D05-hybrid-gfe-epistemics.md#d052b-held-binary-channel-and-selector); keep `eig` on linear-Gaussian trees. |
| **L7** | Propagate partial Gaussian goals through conflicting switched regimes | `Engine.run` returns `UNSUPPORTED` (`dropped_information` / `unresolved_rank`). | Use `Engine.plan` / `plan_hybrid` (or `planner="auto"`); opt into `allow_budget_fallback=True` explicitly (🚧 `chgr-jy7r`, `chgr-vm5m`). |
| **L8** | Learn or plan online with state-dependent `recurrence_link` | Offline `fit_rslds` only; no GFE, `max` mode, or partial masks. | Current runtime uses [D8](derivations/D08-polya-gamma-recurrence.md)/[D9](derivations/D09-structured-categorical-recurrence.md) batch fitting; rolling state-dependent switching is planned for Wave 2.5. |
| **L9** | Use nonlinear means, box events, or interval EP as exact evidence | Local surrogates ([D13](derivations/D13-adaptive-nonlinear-gaussian.md), [D15a](derivations/D15a-gaussian-interval-ep.md)) give no global bound. | Use `Engine.interval_command` for bounded controls; `interval_*` needs acyclic noise-free trees (Studio: 🚧 `cmw34-mxyy`). |
| **L10** | Expect exact epistemic value from `epistemic_b`, `mu3`, or interior GFE | `epistemic_b` ignores observation noise; `mu3` can hit `BUDGET_EXHAUSTED`. | See [D1](derivations/D01-dynamics-curiosity.md), [D6b](derivations/D06b-functional-mu3.md), and [D5](derivations/D05-hybrid-gfe-epistemics.md#d051b-interior-predictions-with-a-live-gaussian-preference); `mu3` requires fixed preferences. |
| **L11** | Nest `>= 3` option holds or deliver late first readings | One `TerminationGate` and `ClockSpec` per model; late readings rejected. | See [time.md](architecture/time.md) and [D26](derivations/D26-action-intervals.md); historical replay is 🚧 `cwp-9w2u`, latent endings 🚧 `cwp-7sud`. |
| **L12** | Compose two `RollingAgent`s or use plates in Gaussian rolling | `compose.merge` allows one `AgentSpec`; `_GaussianWindows` rejects plates. | IMM merges histories per tick ([D3.9](derivations/D03-gaussian-mixtures.md#d039-joint-transition-and-regression-credit)); multi-component carry is planned for Wave 2.5. |
| **L13** | Propagate full parameter uncertainty via `Learnables` or reuse Dirichlet blobs | `NIW`/`MNIW`/`PG` pass expected point parameters; unlinked blobs stay independent. | Draw joint parameter samples via `NIW.sample`/`MNIW.sample`; share Dirichlet priors via equality wires ([D6a](derivations/D06a-vmp-dirichlet-edges.md)). |
| **L14** | Resize plated `.cffgz` `Learnables` or freeze archive compatibility | Pre-1.0 loads schema `"2"` only; remapping needs explicit copy IDs. | Use `LoadedBundle.remap_learning` with retained IDs; compatibility floor is tracked in 🚧 `cff-1xig`. |
| **L15** | Split states, rewind hazards, or run `Engine` past horizon `> 20` | Splits match zero-input moments; fixed 120 sweeps stall on deep rollouts. | Scale `n_iters` with horizon; use `compare_predictions` for pre-update scoring; replay pruned or hazard-projected states. |
| **L16** | Vectorize exact/adaptive/mu3 runs in `Colony` or write multi-arena kernels | Those `Colony` modes run serially; custom `FactorKernel` is single-arena only. | Full `Colony` `vmap` is tracked in 🚧 `cff-6lri`; see [factor-kernels.md](architecture/factor-kernels.md) for extension boundaries. |

---

## 4. Run Statuses & Failure Codes

Always call `result.require_converged()` or inspect `result.status` and `result.failure` (`FailureDiagnostic(reason, factor, phase, iteration)`):

| `RunStatus` | Meaning | Common `FailureDiagnostic.reason` Codes |
|---|---|---|
| `CONVERGED` | Certificate passed (`failure=None`). | — |
| `UNSUPPORTED` | A stationary mixture or assignment cut cannot certify its backward message. | `dropped_information`, `unresolved_rank`, `assignment_width` |
| `BUDGET_EXHAUSTED` | Ran out of sweeps, path/assignment cap, or particle ESS before converging. | `iteration_budget`, `local_budget`, `functional_budget` |
| `DIVERGED` | Non-finite value, improper cavity/noise, or failed startup. | `improper_cavity`, `improper_tilt`, `invalid_noise`, `nonfinite_state`, `undefined_objective`, `unrepresentable_sigma_points`, `functional_divergence` |
| `VARIATIONAL_COLLAPSE` | Empty mean-field support without an independent proof of contradiction. | `empty_variational_support` |
| `INFEASIBLE` | Support is empty in the current run. Check `support_witness` before assuming model contradiction. | `empty_support`, `interval_capacity` |

On tabular BP forests, inspect the optional run-local `result.support_witness` after `empty_support`: `local` (one named factor + DATA has zero support), `joint` (listed factors + observations conflict together, possibly nonminimal), `trajectory` (fresh check is feasible; only the run lost support), or `None` (unknown — cycles, commitments, compact kernels, or variational/mixed models). A disconnected `Template` returns one joint result; use independent solves for isolation.
