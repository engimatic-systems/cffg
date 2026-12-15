# CFFG Engine Architecture

Living as-built record of the CFFG/LAIF engine. For product direction and active waves, see [NORTH_STAR.md](../NORTH_STAR.md) and [ROADMAP.md](../ROADMAP.md).

## Architecture Map

```mermaid
flowchart TB
    L5["5. Agent & Colony Runtime — RollingAgent, Hierarchy, Colony, ContingentPlanner"]
    L4["4. Inference VM — Exact two-pass, colored/mixed schedules, trust-region GFE, FE ledger"]
    L3["3. Rule & Kernel Library — BP / VMP / EP / P-substitution rules, Learnables, FactorKernel"]
    L2["2. Compiler & Arenas — Grounding, compact plates, specialized/registered lowering, Arena tables"]
    L1["1. Core IR (JAX-free) — Template, VariableSpec, FactorSpec, ConstraintSpec, .cffgz bundles"]
    L5 --> L4 --> L3 --> L2 --> L1
```

| Subsystem Document | Scope |
|---|---|
| [ir-and-compiler.md](ir-and-compiler.md) | `cffg.core` pure-Python IR, serialization, plates, edits, compiler stages, and `Arena` assembly |
| [arenas-and-hybrid.md](arenas-and-hybrid.md) | Gaussian information-form arena, exponential-family arena, hybrid mixtures/rSLDS, Dirichlet & goal parameter edges |
| [factor-kernels.md](factor-kernels.md) | `FactorKernel` single-arena registration, binding contracts, and bounded factor extension paths |
| [rules-and-learning.md](rules-and-learning.md) | Message rules, `Learnables` conjugate/PG registry, `AgentSpec` rolling boundaries, factored rollout lowering |
| [runtime-and-agents.md](runtime-and-agents.md) | Inference VM schedules, `RollingAgent`, two-clock `Hierarchy`, AXIOM boundary, `Colony`, actuator bounds, `ContingentPlanner` |
| [tooling-and-studio.md](tooling-and-studio.md) | Three-tier test suite, resource estimator, CFFG Studio architecture, `cffg.viz` pipeline, dependency policy |

## Change-Path Index

Start here before opening large compiler or engine modules. A ticket handoff names the applicable row, walks each derived surface, and marks non-applicable pairs (`N/A`).

| Ticket shape | Authority | Derived surfaces that must agree | Canonical focused tests | Durable documentation |
| --- | --- | --- | --- | --- |
| Derived component coordinate | Serialized region/constraint semantics; [D12](../derivations/D12-hybrid-separators.md) | IR validation/JSON/hash/scoping/edits/composition; topology & ownership; compiler slots/packing/resolution/assembly/`Arena`; schedule stages; host/JIT support/status; ledger ownership; readouts & `Learnables.replace`; bundle/checkpoint identity; estimator & exports | `tests/test_hybrid_separator_derivation.py`, affected IR, compiler, kernel, ledger, runtime, learnable, and bundle tests | Derivation in `docs/derivations/`; ownership in `docs/architecture/`; matrix row in [CAPABILITIES.md](../CAPABILITIES.md) & [LIMITATIONS.md](../LIMITATIONS.md) |
| New IR field | `src/cffg/core/ir.py` (`Template` or spec dataclass) | `validate.py`; `serialize.py` (`to_dict`, `from_dict`, `structure_hash`); `plates.py`; `compose.py` & `edits.py`; `topology.py`, `specialized/`, `registered/`, `resolution/`, `assembly.py`, `compiled.py`; bundle & agent checkpoints | `tests/test_ir.py`, `tests/test_serialize.py`, `tests/test_plates.py`, `tests/test_topology.py`, `tests/test_registered.py`, `tests/test_resolution.py`, `tests/test_assembly.py` (+ edit/bundle tests as affected) | Contract in [ir-and-compiler.md](ir-and-compiler.md); user guide in `docs/guides/`; limits in [LIMITATIONS.md](../LIMITATIONS.md) |
| New factor or rule family | `src/cffg/kernels.py:FactorKernel`, `kernel_bindings.py`, `FactorType`, family rule module | `topology.py`; `specialized/` or `registered/`; `array_requirements.py`; packing & `resolution/`; `assembly.py` & `Arena`; `execution/` & `kernel_runtime.py`; `ledger.py` & `ledger_terms.py`; `synchronous.py`, `transport.py`, `schedule_program.py`; `lifecycle.py`, `readouts/`, serialization manifest, estimator, exports | `tests/test_kernels.py`, `tests/test_execution.py`, `tests/test_registered.py`, `tests/test_ledger.py`, `tests/test_readout_owners.py`, `tests/test_schedule*.py`, plus sparse-support, float32, and scale tests | `docs/derivations/Dxx-*.md`; [factor-kernels.md](factor-kernels.md); vocabulary & surface row in [CAPABILITIES.md](../CAPABILITIES.md) |
| Studio model editing & experiments | Native template, bundle, learning-state, and engine contracts | Browser and agent CLI share compiler admission, revision checks, stable anchors, and Git history; inspector separates planned bytes from process RSS | `tests/test_studio.py`, `tests/test_estimate.py`, `tests/test_edit_codec.py`, `tests/test_viz_layout.py` | [tooling-and-studio.md](tooling-and-studio.md#studio-model-workstation) and [07-studio.md](../guides/07-studio.md) |
| Runtime numerical or status invariant | `AGENTS.md` numerical contract, `runtime_types.py`, `compiled_iteration.py`, `iteration.py`, `exact_strategy.py`, `outer_strategy.py`, `ledger*.py` | Flooding, colored/mixed, and exact schedules; `StateChecks` & `make_support_check`; `ScheduleProgram`; `StateLifecycle`/`Mu3Lifecycle`; `RollingAgent`, `Colony`, estimator, and dashboard consumers | `tests/test_runtime_status.py`, `tests/test_schedule*.py`, `tests/test_engine_contracts.py`, `tests/test_iteration*.py`, `tests/test_ledger.py`, `tests/test_run_strategies.py`, `tests/test_colony*.py` | [runtime-and-agents.md](runtime-and-agents.md) and [LIMITATIONS.md](../LIMITATIONS.md) |
| Learnable or checkpoint feature | `LearnableSpec`, `AgentSpec`, `BeliefBinding`, `src/cffg/learn.py`, `training.py`, `amortization.py` | Validation, JSON/hash, plate scoping, `resolve_learnables`, `Arena.learn_plans`, `StateLifecycle`, `Mu3Lifecycle`, `readouts/`, agent cadence, checkpoint encode/decode & legacy migration, `.cffgz` bundles | `tests/test_learnables.py`, `tests/test_readout_owners.py`, `tests/test_lifecycle.py`, `tests/test_agent*.py`, `tests/test_bundle.py` | [rules-and-learning.md](rules-and-learning.md), [04-learning-and-bundles.md](../guides/04-learning-and-bundles.md), [CAPABILITIES.md](../CAPABILITIES.md) |

For variadic registered categorical conditionals, `FactorType.resolved_roles`
orders the fixed output followed by the numbered parent edges. A discrete
binding may supply a compact local support test shared by host and compiled
execution. D19's families use that test and their own BP/energy callbacks.
Full joint readouts explicitly request the dense potential.

D20's `gaussian_affine` uses the same ordered continuous roles and the
registered Gaussian DATA contract. `core/affine_mixtures.py` expands the
source declaration into a central affine node and one ordinary D3 prior
mixture per selector before plate compilation. Existing parameter blobs,
external variable names and the source template are preserved. A cached
Colony structure resolves each member’s blobs against its lowered declarations.

Duplicated execution surfaces are deliberate review pairs: host/JIT,
flooding/scheduled, single-instance/`vmap`, and current/legacy checkpoint
decoding. A change that touches one side names the other in its ticket handoff,
even when the second side is checked and found not applicable.

Single-slice categorical goal authoring lives in `cffg.goals`. Domain and
utility checks reuse the JAX-free categorical probability compiler. Slice
lowering resolves named roles against the original template, combines weights
on each physical edge and returns a copy with ordinary categorical factors and
the requested native observation constraint. The template and point arrays
are the complete executable source. Compilation and bundle restore use the
existing factor paths.

Numeric goal declarations live in `goals/numeric*.py`. The host scorer uses
logical readings and returns relative log weights. Graph lowering selects a
construction by bound domain and role. Gaussian projections retain the
normalizer in the observed coordinates, interval cells carry their declared
piecewise-constant likelihood, and discrete predicates use a finite joint
relation. A derived verdict supplies one scoring factor. Inference reports
the objective and convergence behavior of the resulting native graph.

`goals/timing.py` separates committed evidence from forecast state. An
entry-count monitor retains attainable (count, previous truth) pairs through
missing observations. The discrete forecast constructs its own progress edges
from the committed boundary. The categorical and Gaussian rolling adapters
bind one tick of optional feedback before filtering and accumulating eligible
emission statistics. Checkpoints identify the binding and goal program along
with its progress. Gaussian pending commands retain their retry contract.
The unrolled planning model and filter are separate from host progress.

## What the papers give us (and what they don't)

The papers provide a general derivational language and complete updates for
specific submodels:

- **CFFG notation**: a factor graph (nodes = factors, edges = variables) *plus
  constraint annotations* ("beads") that fully specify the variational optimization
  problem — factorization constraints, form constraints (δ/pointmass, etc.),
  moment-matching constraints, and **P-substitution** (replace `q(x)` with
  `p(x|z,θ)` in a node-local expectation, turning that node's local VFE into a local
  **Generalised Free Energy** with an epistemic mutual-information term).
- **Hybrid message passing**: constraints are node/edge-local, so different
  algorithms (BP, VMP, EP, GFE-messages) coexist on one graph. Stationary points of
  the constrained Bethe Lagrangian = fixed points of message passing.
- **Closed-form GFE messages for the discrete goal-observation submodel**
  (Cat/Dirichlet): Part II Fig. 5 gives the message table. Two are nontrivial:
  the backward state message is found by solving `z̄ = σ(ρ(z̄) + log d)` with
  Newton's method (the naive fixed-point update can diverge — Part II §4.5), and
  the message to the observation matrix A is a non-standard log-message evaluated
  by importance sampling (making GFE evaluation stochastic; average after burn-in).
- **A validation target**: T-maze results (policy posteriors in Part I Fig. 28,
  learning curves in Part II §7) plus the biaslab/LAIF Julia reference code.

What they do *not* give: GFE messages for arbitrary node types. Each new
factor-type × constraint combination needs a derived update rule. The
implementation therefore uses an **extensible rule registry**, not a universal
solver.

### Paper constraint inventory

The execution class below is part of the release contract. "Exact" means the
named registered construction implements the paper's local constraint without
an added mathematical approximation; it does not make loopy Bethe inference
globally exact. A paper construction with no template syntax is unsupported,
while reserved syntax that round-trips but cannot execute is syntax only.

| Paper construction and source | Template/compiler representation | Execution class | Rule, ledger, direct authority, or guard |
| --- | --- | --- | --- |
| Normalization, Part I §2.1 Eqs. (9a–b), Fig. 4; Part II §2.3 Eq. (2a) | Implicit invariant, not a `ConstraintSpec`; compiler plans create normalized beliefs | Exact for every registered family | `_norm_pad` and natural-family normalizers; node energies in `ledger.make_belief_energy`; `test_fully_observed_marginals_and_bfe` and `test_bfe_equals_negative_loglikelihood` |
| Marginalization, Part I §2.1 Eq. (9c), Fig. 4; Part II §2.3 Eq. (2b) | Implicit paired edge slots, gather/scatter maps, fixed-point edge products, and interior-edge entropy corrections | Exact density consistency at a fixed point for ordinary registered BP/VMP rules | BP/VMP reductions plus `ledger.make_belief_energy`; HMM forward-backward and tree `-log Z` tests. The Gaussian-mixture projection below is a named exception, not exact density consistency. |
| Gaussian-mixture assumed-density projection, repository extension derived in `DERIVATIONS.md` D3 | `gaussian_mixture(_linear)` rules collapse each Gaussian-edge mixture message to the Gaussian with the same mean and covariance | Named assumed-density approximation; only the selected moments, not the full marginal density, agree | `mixg.py`; node terms are exact for held beliefs, while `ledger.make_belief_energy` uses the collapsed Gaussian edge entropy and reports the bounded ledger described in LIMITATIONS S1d; `test_mixg.py` and switching-KF enumeration tests |
| Joint node factorization, Part I §5.1 Figs. 5 and 7 | Absence of a factorization bead selects `GroupPlan.mode="bp"` | Exact registered BP on trees; named Bethe approximation on loopy graphs | `BP_UPDATES`, `NODE_ENERGIES`; exhaustive tree and HMM authorities in `test_engine_tree.py` and `test_engine_hmm.py` |
| Naive mean field, Part I §5.1 Eq. (26), Figs. 5 and 7; Part II §4.1 Eq. (7) | `ConstraintKind.MEAN_FIELD` targets one factor and selects a VMP or Dirichlet-VMP plan | Named mean-field/VMP approximation | `VMP_UPDATES`, `VMP_ENERGIES`, Dirichlet VMP rules, and `ledger.make_belief_energy`; `test_vmp_exact_in_conjugate_case`, `test_vmp_differs_from_bp_with_two_free_edges`; unsupported factor/family pairs are compile errors |
| Structured mean field, Part I §5.1 Eq. (27), Fig. 6; Part II §2.4 Fig. 1 | No role-partition syntax. `BoundaryFactorization` is rolling-state metadata, not this node constraint. | Unsupported | No rule or ledger. The enum cannot express the construction, so it cannot be mistaken for executable syntax. |
| Edge form constraint, Part I §5.2 Eq. (28), Fig. 8 | No generic variational-family bead. `VariableSpec` chooses a model domain/arena and is not a form constraint on `q`. | Unsupported in general; data and optimized δ are the exact special cases below | Unknown constraint kinds fail deserialization; no generic projection or ledger is advertised. |
| Node form constraint, Part I §5.2 Eq. (29), Fig. 9 | No node-belief family syntax. `FactorType` declares model factor `f`, not a constrained form for `q_a`. | Unsupported | No rule or ledger; the construction is absent from `ConstraintKind`. |
| Known data constraint, terminating form, Part I §5.3 Eq. (30), Fig. 10; Part II §3.3.1 Fig. 3 | `PortRole.DATA` on a degree-one variable; `Engine.bind_data` writes categorical one-hot evidence or conditioned Gaussian/EF observations | Exact at registered terminating placements | Port validation requires the exposed variable to have one factor endpoint. Ordinary node energy has no exterior-edge entropy correction; observed/missing tree, Kalman, and EF evidence tests are direct authorities. Unsupported continuous placements are compile errors. |
| Known data constraint, non-terminating form, Part I §5.3 Fig. 10 | No representation: degree-two variables cannot carry ports | Unsupported | `_check_degrees_and_ports` rejects a port on a fully connected variable. Supporting the paper's information-blocking bead on an interior edge requires separate IR and execution semantics. |
| Fixed model clamp, Part II §2.4 Fig. 1 | `FactorSpec.param_blobs` binds a fixed value to a factor parameter role | Exact for registered factor roles; this is part of the model, not observed data | Parameter packing and each registered rule consume the blob; `test_blob_bound_node_loses_default` and `test_wire_terminals` check the distinct black-square diagram terminal. |
| Optimized δ/point mass, Part I §5.3 Eq. (30), Fig. 11 and Fig. 29 application | `ConstraintKind.DELTA` on a discrete edge; compiler records `delta_pairs`; the hardening phase projects both slots to the marginal argmax | Exact discrete point-mass coordinate | Ordinary ledger evaluated on the point mass; `test_map_policy_variant`. Dirichlet-parameter, Gaussian, and EF edges are rejected with named compile errors. |
| Moment matching, Part I §5.4 Eq. (31), Fig. 12 | `MOMENT_MATCHING` names a factor and records `role` plus `projection` in its details. `gaussian_first_second` selects E[X] and E[XXᵀ]; each endpoint is independent. | Exact Gaussian prior/linear rules accept Gaussian moments; adaptive nonlinear conditionals use the named D13 Gaussian surrogate | `core/moment_matching.py` validates and explicitly migrates declarations; registered Gaussian capabilities gate execution. Figure 12 diagrams retain one E edge bead and dash only selected half-edges. Factor-only legacy payloads round-trip but cannot compile or draw. `test_moment_matching_schema.py` covers both endpoints, transport, admission, and diagrams. |
| P-substitution, Part I §4 Eqs. (20–25), §5.5 Eq. (32), Fig. 13; Part II §3.3.2 Eqs. (4–5), §4.1 Eqs. (6–8) | `ConstraintKind.P_SUBSTITUTION` plus `substituted_role`; compiler derives a discrete, transition-mixture, or hybrid GFE plan only for registered shapes | Exact local Fig. 5 fixed-A composite; named tentative-decision/analytic-moment approximation for uncertain A without functional `mu3`; separately named TM/hybrid extensions; unsupported otherwise | Specialized GFE update/energy functions own the substituted edge term in `ledger.make_belief_energy`. Compiler rejects unsupported roles, factors, goals, uncertainty modes, and evaluator names. Figure 5 authorities are inventoried below. |
| Trial-time planning bead → data bead, Part II §6.3 Fig. 7 (static contrast in §3.3 Fig. 3) | `RollingAgent` uses immutable planning and filtering templates plus a carried boundary belief; it does not mutate one growing trial graph | Exact window-transformation oracle for the fixed-A binary discrete joint-boundary case; named two-window realization outside that boundary | `test_literal_snapshots_record_the_constraint_change_without_rewriting_variables` checks the immutable before/after declarations. `test_two_window_agent_matches_two_step_enumerator_and_local_ledgers` checks both action posteriors, the filter posterior, boundary carry, local GFE, the derived boundary offset, and the two-structure bound against independent enumeration. Exact-zero and float32 cases are separate authorities in the same file. |

Normalization and marginalization are therefore always-on compiler/runtime
invariants, not optional beads in `ConstraintSpec`. General structured forms
and arbitrary facing-node calculations remain paper notation until a concrete
factor/constraint combination has a registered rule and objective owner.

### Part II Figure 5 message inventory

The table follows Figure 5 and Appendix C in source order. The fixed-A rows are
exact local categorical algebra. For uncertain A, Appendix C.1 separately uses
a tentative-decision approximation, replacing `q(A)` by a point mass at its
mean when forming the predictive `q(x)`. Learned goals remain conjugate. The
functional `mu3` evaluator then uses importance sampling for the nonconjugate
message; that sampling approximation is distinct from the tentative decision,
with exact finite-sample ledger identities and truthful stochastic statuses.

| Paper message and source → destination | Mathematical form and execution | Production rule and ledger owner | Independent oracle and hostile-input authority |
| --- | --- | --- | --- |
| `mu1(c)`, Fig. 5 and App. C.3: predicted `x` → goal parameter `c` | Closed-form `Dir(c | Abar zbar + 1)`; executable when the goal uncertainty is declared Dirichlet | `GoalParameterPlan` pools original GFE predictions across shape groups; `goal_parameters.shared_goal_energy` charges one `goal_dirichlet_energy` per serialized owner | `test_mu1_shared_goal_posterior_and_complete_fe_match_direct_algebra` checks the same-shape oracle; `test_shared_goals.py` covers cross-shape posterior, off-coordinate energy, tied trust-region coordinates, and 32 sparse float32 contributors |
| Direct `mu2(z)`, Fig. 5 and App. C.4: goal-observation composite → state `z` | Closed-form categorical `softmax(rho(zbar))` for held moments; recursive direct iteration is not scheduled independently because Part II §4.5 warns it can diverge | `_gfe_rho`; `gfe_update[_stats]` emits normalized `rho` after the stationary solve; `gfe_energy[_stats]` owns `-zbar·rho-H[zbar]` | `test_raw_mu2_and_local_energy_match_independent_formula` checks the raw outgoing message, predictive message, and isolated energy before edge normalization can compensate |
| Indirect `mu2(z)`, Fig. 5, App. C.5 Eq. (25): same composite → state with incoming `Cat(z|d)` | Nonlinear stationary coordinate: solve `zbar=softmax(rho(zbar)+log d)`, then emit `log zbar-log d` (the production `rho` form is gauge-equivalent) | Gauge-projected globalized `_gfe_solve_result`, `gfe_stationary_stats`, and `gfe_update[_stats]`; failures have converged/budget-exhausted/diverged inner status | Simplex enumeration and objective parity in `test_newton_matches_brute_force_argmin` and `test_bfe_equals_local_objective_minimum`; vacuous input, literal zero support, float32, and 40–80-state cases in `test_gfe.py` |
| `mu3(A)`, Fig. 5, App. C.6 Eq. (26): future `(x,z,c)` composite → observation matrix `A` | Functional log-density `zbar·xi(A)`, whose predictive term follows Appendix C.1's tentative-decision approximation; it is not Dirichlet-closed, so `cffg.mu3_is.v1` separately uses fixed-particle self-normalized importance sampling | `mu3_log_message`, `mu3_importance_update`, `Engine.prepare_mu3`, and `_update_mu3`; slice structural terms use `gfe_energy_stats`, and one shared KL leaves the parameter contribution `-log Z` | Expanded-form and binary quadrature oracles in `test_mu3_derivation.py`; multi-slice ledger in `test_multiple_slices_add_functional_weights_and_parameter_ledger_once`; exact support, float32, scale, and Engine divergence authorities named in the runtime section below |

Figure 5's average energy is `U_x = -zbar·rho`. Production's composite
ledger adds the state negative entropy and surrounding edge/factor terms.
For uncertain A, the analytic agent path feeds closed-form Dirichlet moments
into `rho` but does not apply the functional density. Only an explicitly
declared `cffg.mu3_is.v1` evaluator carries the Figure 5 `mu3(A)` update.
`RollingAgent` executes it only when its serialized planning template compiles
to that evaluator; `learn_a=True` alone retains the analytic-moment
approximation.
