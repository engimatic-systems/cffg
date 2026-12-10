# CFFG Engine — Architecture

Status: living as-built record, updated 2026-08-31. Unless a section says
otherwise, every statement before **Target design** describes behavior in the
current repository. Tickets, not the target section, are the source of truth for
planned work.

Sources: Koudahl et al. Part I (arXiv:2306.08014), van de Laar et al. Part II,
and the project brief in Obsidian `agents/CFFG/0.0.md`.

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



## Implemented layers

```
┌─────────────────────────────────────────────────────────┐
│ 5. Agent runtime   perception-action loop, rolling      │
│                    horizon, continual learning, ckpts   │
├─────────────────────────────────────────────────────────┤
│ 4. Inference VM    schedules, damping, FE accounting,   │
│                    convergence monitoring               │
├─────────────────────────────────────────────────────────┤
│ 3. Rule library    per (factor-type, constraint-config) │
│                    message updates: BP / VMP / GFE      │
├─────────────────────────────────────────────────────────┤
│ 2. Compiler        template → grounded graph → arenas   │
│                    groups, plans, and index tables      │
├─────────────────────────────────────────────────────────┤
│ 1. Core IR         typed CFFG graph + constraints +     │
│                    ports; serialization; edit actions   │
└─────────────────────────────────────────────────────────┘
```

### Change-path index

Start here before opening the large compiler and engine modules. This is a
contributor checklist: the authority owns a decision, while the derived surfaces
transport or execute it. A ticket handoff names the applicable row, walks each
surface, and marks non-applicable items explicitly; that keeps repository scans
and review context proportional to the change.

| Ticket shape | Authority | Derived surfaces that must agree | Canonical focused tests | Durable documentation |
| --- | --- | --- | --- | --- |
| Derived component coordinate | Serialized explicit region/constraint semantics and approximation identity; D12 equations in `docs/DERIVATIONS.md` (production protocol deferred) | New IR field validation/JSON/hash/scoping/edits/composition; topology and specialized/registered ownership; compiler grouping, slots, parameter packing, resolution, assembly, `Arena` and `member_of`; component/boundary indexes and schedule stages; synchronous and scheduled local/batch/scan execution; lifecycle and host/JIT support/status checks; ledger region/separator/adapter ownership; readouts and `Learnables.replace`; learnable/executable/checkpoint/CFFGZ semantic identity and legacy rejection/migration; estimator and public exports | `tests/test_hybrid_separator_derivation.py` mathematical oracle; affected IR/serialize/plates/edits/topology/resolution/assembly, kernel/ledger/runtime/schedule, learnable/readout/checkpoint/bundle tests from the rows below; public composition fixtures and host/JIT, synchronous/scheduled, single/vmap, current/legacy parity | D12 derivation and anchors; ownership here; construction/migration in README; approximation and unsupported compositions in LIMITATIONS |
| New IR field | `src/cffg/core/ir.py` (`Template` or its spec dataclass) | `src/cffg/core/validate.py`; `src/cffg/core/serialize.py` (`to_dict`, `from_dict`, `structure_hash`); `src/cffg/core/plates.py` scoping; `src/cffg/core/compose.py` and `src/cffg/core/edits.py` when editable; `src/cffg/topology.py` declaration snapshots/layout, `src/cffg/specialized/` semantic claims/drafts, `src/cffg/registered/` same-arena drafts, `src/cffg/resolution/` arrays/addresses, `src/cffg/assembly.py` arena assembly, and `src/cffg/compiled.py` values when executable; bundle and agent state when persisted | `tests/test_ir.py`, `tests/test_serialize.py`, `tests/test_plates.py`, `tests/test_topology.py`, `tests/test_registered.py`, `tests/test_resolution.py`, `tests/test_assembly.py`; add `tests/test_edit_codec.py`, `tests/test_edits.py`, `tests/test_agent_spec.py`, or `tests/test_bundle.py` only for the affected boundary | Contract in this document; public construction and migration in `README.md`; unsupported cases in `LIMITATIONS.md` |
| New factor or rule family | `src/cffg/kernels.py:FactorKernel`, `kernel_bindings.py`, its `src/cffg/core/ir.py:FactorType`, and the family rule module; formal equations are authoritative in code docstrings and `DERIVATIONS.md` | `topology.py` declared role/slot facts; `specialized/` named family discovery/completion; `registered/` binding capabilities and same-arena structural lowering; common declarations in `array_requirements.py`; `registered/packing.py` and `specialized/packing.py` family adapters; `resolution/` parameter/observation resolution; `assembly.py`, `Arena`, and `member_of`; typed local updates in `execution/` and `ExecutionDelta`; registered mathematics/readouts/energy in `kernel_runtime.py`; objective assembly in `ledger.py` and specialized local terms in `ledger_terms.py`; `execution/synchronous.py:make_sweep`; `execution/transport.py` and `schedule_program.py` batch/registerized/flat scans; `lifecycle.py` observation binding and `mu3_lifecycle.py` functional state; `ledger.make_belief_energy`; support checks, assignment scoring, `readouts/` posterior/statistic adapters, schedule classification, serialization manifest, estimator, and public exports as applicable | `tests/test_kernels.py`, `tests/test_execution.py`, `tests/test_registered.py`, `tests/test_resolution.py`, `tests/test_assembly.py`, `tests/test_discrete_kernels.py`, `tests/test_gaussian_kernels.py`, `tests/test_gaussian_kernel_schedules.py`; `tests/test_ledger.py`, `tests/test_readout_owners.py`; family rule and engine-oracle tests; `tests/test_schedule.py`, `tests/test_schedule_program.py`; sparse-support, float32, and uncomfortable-scale cases | Derivation in `DERIVATIONS.md`; integration contract here; approximations in `LIMITATIONS.md`; public modeling API in `README.md` |
| Studio model editing and experiments | Native template, bundle, learning-state and engine contracts | Browser and agent commands share compiler admission, revision checks, stable anchors and Git history. File imports and runs bind exact snapshots. The inspector distinguishes planned resources from process measurements. | `tests/test_studio.py`, `tests/test_estimate.py`, `tests/test_edit_codec.py`, `tests/test_viz_layout.py` | [Studio model workstation](#studio-model-workstation), README workstation and host guide |
| Runtime numerical or status invariant | `AGENTS.md` numerical contract and `src/cffg/runtime_types.py` (state/result/status values) and `src/cffg/compiled_iteration.py` (deterministic iteration) and `iteration.py` (functional updates and host reference), `exact_strategy.py` and `outer_strategy.py` (distinct run control), and `run_results.py` (public results), plus `ledger.py` and `ledger_terms.py` (objectives) and `readouts/` (posteriors/statistics) | Flooding, colored/mixed, and exact schedules; host `runtime_checks.StateChecks` and `schedule_program.make_support_check`; `execution.synchronous.make_sweep`, `ScheduleProgram`, `make_exact_unit`, `make_propagate`, and `ledger.make_belief_energy`; `StateLifecycle`/`Mu3Lifecycle` initialization, preparation and status forwarding; inner-solver status; `RollingAgent`, `Colony`, estimator, benchmark, and dashboard consumers | `tests/test_runtime_status.py`, `tests/test_schedule.py`, `tests/test_schedule_program.py`, `tests/test_engine_contracts.py`, `tests/test_lifecycle.py`, `tests/test_iteration.py`, `tests/test_compiled_iteration.py`, `tests/test_iteration_checks.py`, `tests/test_iteration_tolerance.py`, `tests/test_ledger.py`, `tests/test_readout_owners.py`, `tests/test_run_strategies.py`, `tests/test_colony.py`, `tests/test_colony_failures.py`, `tests/test_colony_mu3.py`, `tests/test_constraint_data.py`, `tests/test_constraint_reconstruction.py`, plus the changed rule family's hostile-input tests | Runtime contract here and in `README.md`; any accepted failure mode or approximation in `LIMITATIONS.md` |
| Learnable or checkpoint feature | `src/cffg/core/ir.py` (`LearnableSpec`, `AgentSpec`, `BeliefBinding`) and `src/cffg/learn.py` (`Family`, `Learnables`); neural point training in `training.py` and recognition in `amortization.py` | Validation, JSON/hash, plate scoping, specialized parameter/objective ownership, `resolution/addresses.py:resolve_learnables` and declared member/parameter requirements, `Arena.learn_plans`, `member_of`, `StateLifecycle` initial arrays and binding, `Mu3Lifecycle` functional parameter state, `readouts/` adapters and `StateLifecycle.with_goal_priors`, agent cadence, checkpoint encode/decode and legacy migration, and bundles | `tests/test_learnables.py`, `tests/test_readout_owners.py`, `tests/test_lifecycle.py`, `tests/test_constraint_reconstruction.py`, `tests/test_resolution.py`, `tests/test_assembly.py`, `tests/test_agent_spec.py`, `tests/test_agent.py`, and `tests/test_bundle.py`; add the contributing factor family's statistic test | Conjugate contract here; statistics beyond the papers in `DERIVATIONS.md`; public cadence/checkpoint API in `README.md`; remaining family gaps in `LIMITATIONS.md` |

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

### 1. Core IR and serialization (`cffg.core`)

A pure-Python (dataclass) representation, independent of JAX:

- `VariableSpec` supports discrete cardinalities, Gaussian dimensions, and
  scalar exponential-family tags. `FactorSpec` holds a type plus parameter
  references. Default normalization and marginalization are implicit;
  `ConstraintSpec` holds discrete δ, naive mean-field, endpoint moment-matching,
  and P-substitution beads. GFE composites are derived
  compiler plans detected from factors and constraints; they are not a separate
  serialized IR node. `moment_matching(factor, role, projection)` identifies
  one structural endpoint; Gaussian projection selects first and second
  moments. Role names remain local when templates are scoped, composed or
  expanded into plates. `migrate_moment_matching` requires the caller to
  supply the missing role and projection for a legacy factor-only payload;
  compilation and diagram generation continue to reject that legacy syntax.
  Gaussian bindings declare their supported `moment_projections`. For the
  analytic Gaussian prior and linear conditional, first/second-moment
  consistency is equivalent to full Gaussian density consistency, so their
  existing messages and node energies remain exact. Nonlinear projected
  messages and their objective still require their own numerical contract.
- **P-substitution declaration consistency.** `core/constraint_details.py`
  checks every declaration and every raw detail key before dictionary conversion
  can discard a conflicting value. Core validation preserves existing target/
  role diagnostics and then appends one sorted conflict report per target as
  `ModelError`. Serialization uses the same targeted check and raises
  `ValueError` before detail conversion or sorting; it does not perform general
  model validation. Bundle structure-hash checks also reach that guard.
  Identical repeated declarations and detail keys remain accepted and are not
  removed from the template. Equality means identical canonical JSON metadata,
  ignoring mapping-key order but preserving numeric representations such as
  `1` versus `1.0`; a missing key differs from an explicit value. Unknown fields
  participate so another declaration cannot silently discard future meaning.
  The schema and valid-model hashes are unchanged. Tests live in
  `tests/test_constraint_details.py`, alongside core/serialization/compiler and
  current bundle and current/legacy agent checks. This does not change other constraint families
  or the JSON parser's general duplicate-object-key behavior.
- **Templates with ports.** A template is a CFFG fragment whose boundary edges are
  declared **ports** with roles: `data` (sensor clamp), `goal` (goal prior),
  `prior` (parameter prior), `glue` (connects to the next unrolled slice). A model
  is valid iff every port is terminated by data, a prior/goal, or a glue bond.
  This is the single mechanism behind unrolling, rollouts, "no dangling edges,"
  and composing templates — one invariant instead of four features.
- **Serialized agent bindings (cff-nhxf).** A complete rolling model may carry
  one `AgentSpec`: the planning action readout, perception action/observation
  DATA ports, and one or more persistent `BeliefBinding`s. Each belief names
  its stable state blocks, categorical prior factor, filtering posterior
  variable, boundary factorization, and optional episode-scale learnable.
  These names are model structure, round-trip through JSON/`.cffgz`, and
  participate in the structure hash; the compiled arena remains derived.
- **Structure proposal replay.** `cffg.structure_proposals` verifies the
  retained source and fragment models, applies ordered edit bundles and
  typed-port compositions on host copies, and scopes the arrays with their
  owning factors. Its versioned JSON record identifies the parent candidate,
  proposal producer, model artifacts, input blobs and result. The candidate
  ID hashes the whole recipe, including the order of operations. Each model
  has a structure hash and a separate digest over its named blob shapes,
  dtypes and exact C-order bytes. This permits relocating saved bundles.
  Added and rebound blobs require explicit values, so replay never depends
  on a file that happens to exist at execution time. Numerical admission
  and scoring use the resulting Template and arrays through the usual
  compiler and inference APIs.
  The local operators in `structure_operators.py` identify the owner of a
  hidden selector, resize its categorical or Gaussian emission parameters
  alongside the selector, and compile both sides of the edit. Deleting a
  Gaussian predictor removes its input prior and retires unreferenced blobs.
  A rejected edit returns its reason before the incumbent model changes.
  Fitting and held-out evaluation consume independent replayed models.
- **Fragment archives.** `cffg.structure_fragments` stores the canonical
  Template document alongside source, declared observation meanings, typed
  ports and a numeric content digest in a versioned NPZ. Numbered array
  members address sorted logical blob names. The fragment ID covers the
  manifest, including category order. The loader re-derives the port
  inventory and verifies exact array contents. A fragment attaches through
  the existing proposal composition step, preserving all DATA ports.
  Contact and agency inputs are recorded external conditions. Their
  exogenous frequencies are supplied by the application.
- **Serialization**: versioned JSON is the canonical structure and constraint
  schema. Array data (A matrices, Dirichlet counts, goal statistics) stays
  outside JSON and is referenced by relative `.npy` or `.safetensors` paths.
  `.npz` is a ZIP container and cannot memory-map its individual arrays through
  ordinary `np.load`, so it is reserved for `RollingAgent` runtime checkpoints,
  whose many small state arrays benefit from one container but do not need
  memory mapping. The agent envelope records its version, exact field manifest,
  planning/filtering structure and static-parameter hashes, runtime
  planning/action configuration and construction-time JAX execution precision,
  named belief shapes, cadence, NumPy RNG, learnables, and learned-goal state.
  Restore rejects duplicate physical members and validates all fields into
  temporary values before committing; legacy unversioned analytic checkpoints
  retain an explicit migration path.
  The structural content hash ignores blob paths and groups compatible Colony
  instances.
- **Init templates (cff-wx28)**: a `BlobRef` may carry a canonical-initializer
  spec (`cffg.inits`: uniform/one-hot/sticky/banded/shift/seeded-random plus
  Gaussian eye/SPD), so warm-start parameters need no external file; any
  probability template takes a `strength` knob that turns it into Dirichlet
  counts (confidence-weighted priors for learn_a/learn_b). Resolution order:
  explicit arrays > existing blob file > init spec — a persisted blob overrides
  its warm start on reload. Init specs, like paths, are erased from the
  structure hash (parameter data, not structure).
- **Portable bundle**: schema `"2"` is a ZIP (`.cffgz`) containing `model.json`,
  `blobs/`, `learning/`, and `manifest.json`. Template JSON keeps its independent
  schema version. The manifest owns the complete point inventory, NPY hashes,
  exact array shape/dtype/value digests, and the family-independent learning
  inventory. Each learning member uses
  `learning/<percent-encoded-owner>/<prior|posterior>/<percent-encoded-key>.npy`;
  owner and key are encoded independently, including scoped slash characters.
  Blob members use reversible per-segment encoding under `blobs/`, a separate
  namespace. Plate fragments stay compact in `model.json`; grounding resolves
  per-level index markers in nested bundle paths and enumerates every concrete
  learnable and point array. Compiler plans reconstruct logical ownership;
  no arena address or executable callback is serialized.
  `load_bundle` returns a `LoadedBundle` with template, point arrays, manifest,
  and reconstructed `Learnables`. The learner owns read-only immutable priors
  and current posteriors; the caller owns the supplied point arrays. An empty
  declared-learning inventory is explicit. Loading verifies unique safe ZIP
  members, exhaustive inventories, all hashes, compiler shapes and both family
  states before returning. Saving copies state under the learner's update lock,
  validates the exact archive bytes, then fsyncs a sibling and replaces the
  destination atomically. Direct edits to caller-owned mappings require caller
  synchronization. This is a committed learning boundary, not executing state.
  A fit result retains the original template and an independent complete
  `Learnables` snapshot of its returned coordinate. Its `save_bundle` method
  combines fixed initialization arrays with fitted point arrays. On resume,
  `Learnables.write` installs the posterior's inference parameters in a fresh
  State; these packed parameters remain derived values, not ZIP blob keys.
  Reporting arrays and inference rollover values have distinct owners in the
  family API. `test_bundle_resume.py` compares both plus the next posterior
  and installed state against uninterrupted learning for all registered
  families, accumulation/replacement, float32, tied sources, sparse statistics,
  and 64 scoped plate owners. `test_bundle.py` regenerates the representative
  rSLDS archive with the complete 22-array learning inventory.
  The supported inference path remains `load_bundle` → `compile_template` →
  `Engine`; extracted point blobs also work with `root=extracted_directory`.
  During alpha only the current bundle schema is accepted. Older versions
  fail explicitly; no point estimate supplies missing posterior provenance.
  The first stable bundle writer establishes the compatibility floor. Its
  release identifies the producer and pins representative archives from that
  writer. Subsequent stable readers load those models directly or through a
  versioned migration in the bundle loader. Public-loader checks compare
  model structure, named point arrays, learning identities and owners,
  immutable priors and posterior values with their original shapes and
  dtypes. Alpha imports are best effort. Agent checkpoint versioning is
  governed by its own loader.
- **Edit actions**: `check_edits` validates a sequence of typed actions and
  `apply_edits` commits it atomically to a copy. `AddVariable`, `AddFactor`,
  `RemoveFactor`, `RemoveVariable`, `ReplaceFactor`, `AddConstraint`,
  `RemoveConstraint`, `DeclarePort`, `RemovePort`, `AddBlob`,
  `RebindBlobPath`, and `SetPlateDims` are the executable action vocabulary;
  `bundle_to_json` / `bundle_from_json` serialize the sequence. `compose`
  remains the separate complete-template composition operation. No public
  `add_slice` or template-level `bind_data` function is advertised.
- **Supported facade**: top-level `cffg` re-exports only `CorridorEnv`, `Engine`,
  `RollingAgent`, `RunStatus`, `build_gridworld`, `compile_template`,
  `load_bundle`, `save_bundle`, and the existing `set_params` compatibility
  helper. Their focused modules remain canonical owners. Before 1.0, rule
  tables, compiled arenas/group plans, kernel registration objects, and private
  helpers are internal-unstable; serialized schemas retain their explicit
  version contracts. The facade resolves exports on first access, so importing
  `cffg.core` does not import JAX or Equinox. Fresh-process tests forbid those
  runtime imports while validating and round-tripping a template.

**Exact interval forests.** the bounded interval operations in `cffg.intervals` use disjoint half-open
cells on each independent coordinate. Each live cell carries its absolute
log height. The unit likelihood has one whole-line cell, and zero support
has none. Every operation retains all supported cells or returns an
explicit failure for the whole message. Structural zeros live between
cells. A pushforward across a bend can add one cell; pulling back a
constant-height likelihood moves only its endpoints. Multiplication of
two nonempty lists of lengths $n,m$ yields at most $n+m-1$ intersections.
Infinite normalizers, zero-volume evidence, transformed-endpoint collapse
and exhausted storage have distinct results. See D13a for the unit-mass
conditional and its graph measure.

`IntervalForest` is the compiled owner for a declared interval-only model.
Its directed message dependencies determine admissible forests and a
topological two-pass order. Its immutable source geometry and parameters
remain separate from per-instance state. `Engine` selects the interval
execution owner at construction, and `Colony` stacks states of a matching
structure and numerical layout. The ordinary discrete, Gaussian and EF
arenas keep their existing state layout. Each DATA boundary owns the unary
term for its likelihood. Each edge owns one positive entropy correction,
and each deterministic activation owns minus its input entropy in the
graph chart. Complete propagation checks these signed terms against one
normalizer per connected component.

### 2. Compiler (`cffg.compiler`)

`cffg.compiled` owns compiled plan/address records, `Arena`, and the unchanged
log-space sentinel. Compiler orchestration constructs these values; runtime,
scheduling, learning, and parameter consumers import them from that lower-level
owner. The old `cffg.compiler` imports remain compatibility re-exports. The
compiled-value owner imports neither compiler orchestration nor runtime code;
its dependencies are NumPy and the host-side kernel declarations.

Published arenas and plans are immutable shared blueprints. Their constructors
snapshot mutable input arrays, mappings, and sequences without changing the
caller's objects. Stored mappings are read-only, sequences are tuples, and
numeric fields use the internal `FrozenArray` value. Field names, numeric
dtypes, shapes, element order, and serialized identities are unchanged; the
container representation intentionally differs from the characterization
baseline. Kernel binding declarations follow the same publication policy.

`FrozenArray` owns private numeric storage. Its shape and dtype cannot be
reassigned, and its NumPy conversions return detached working arrays; requesting
a zero-copy NumPy export is rejected. This separation is necessary because
NumPy's `ufunc.at` can bypass the read-only flag, including through NumPy views
of CPU JAX arrays. JAX conversion explicitly copies as well. Reusing a published
value in another plan, arena, or `dataclasses.replace` reuses its stored payload;
it does not republish a copy. Indexing selects from private storage before any
conversion, so reading a slot does not copy the complete graph's prefix table.
The value owner does not import JAX at module load; conversion imports it lazily.

Runtime consumers explicitly convert index values at the JAX boundary. Numerical
message updates and free-energy evaluation remain JAX computations; compiler
construction and host address calculations remain NumPy operations. There is no
per-iteration arena freezing. Host array exports have a copy cost, and initial
publication adds allocation and construction work; immutability itself is not an
inference speedup. The benefit is that captured JIT metadata, schedules,
readouts, and parallel instances cannot accidentally observe different versions
of a shared plan.

Mutable compiler builders remain private. Structure changes require a new
template/compilation; observations, messages, and learned parameters still update
through per-instance `State`. `Arena.log_params` contains initial parameter
values, not a prohibition on learning. Kernel handles preserve registered
identity, including when copied; arbitrary callback closure state is trusted,
not recursively frozen. This ownership contract is not a security sandbox.
`dataclasses.asdict` supports inspection but retains read-only mapping/array
leaves; it is not a model or checkpoint serializer. Templates plus data remain
the reconstruction authority. `tests/test_compiled.py` covers publication,
alias isolation, copy behavior, import direction, and distinct vmapped states.

`cffg.topology.build_topology` accepts the expanded, core-validated template
and returns one immutable `TopologyLayout`. It snapshots variable, factor-role,
constraint, and port declarations; records ordered endpoints, degrees,
ports-by-variable, raw edges, own/opposite slots and DATA candidates; and
records discrete/Gaussian segment lengths. Factor role mappings use the
read-only `FactorDeclaration` snapshot, not mutable core `FactorSpec` mappings.
The three logical slot domains
retain independent numbering. Endpoint order sorts factor/role names, while
declared message-role order and numeric hard-constraint role order remain
separate conventions in lowering.

Topology does not classify registered or specialized factors, infer a parameter
edge's table shape/axis, decide legal observation conditioning, or assign
observation rows. Parameter carriers already declare their flat cardinality;
semantic discovery produces new tagged edge records without changing topology.
Observation rows follow lowered group/member order, not DATA-candidate order.
Resolution converts these lengths into int64 prefixes at the existing late gate,
after array validation and before learning validation, so out-of-range declarations
retain their original error precedence. It also resolves observation prefixes;
assembly consumes the prefixes and specialized entropy exclusions. The
module's `prefix_offsets` helper calculates offsets from supplied segment lengths;
it does not choose observation assignments or interpret factors.

`compile_template` still owns semiring argument checking, plate expansion, and
core `validate`. Core malformed-incidence failures remain `ModelError`.
Topology returns executable-port diagnostics in declaration order, and compiler
orchestration appends them after factor-admission errors at the existing
`CompileError` gate. Conditioning errors retain their later gate after array
resolution and Dirichlet discovery. Moving structural work does not change the
error owner or precedence. `tests/test_topology.py` directly protects these
boundaries and the immutable declaration snapshot.

#### Specialized structural lowering

`src/cffg/specialized/` owns factor semantics that do not fit the ordinary
same-arena registered-kernel contract. It is an explicit set of lowerers, not a
fallback for unrecognized factor types. Its two operations are:

1. `discover_specialized(Template, TopologyLayout, semiring, RegistrySnapshot)` returns immutable
   `SpecializedClaims`: parameter-edge shape/axis tags, composite membership,
   absorbed factors, equality routes, specialized conditioning restrictions,
   and deferred diagnostics. It never reads a blob. Raw constraint details are
   used transiently for the existing diagnostic text; mutable template objects
   are not retained.
2. `complete_specialized(claims, OrdinaryMembership)` returns immutable
   `SpecializedPlanDrafts`. Ordinary categorical BP membership, including
   structural equalities, completes recurrence components without classifying
   their factors again. Registered lowering supplies this membership after
   consuming the specialized claims.

The specialized owners are:

| Responsibility | Owner |
| --- | --- |
| Admission traversal, parameter-edge tags, composite claims, domain routing, specialized initializer shapes | `specialized/discovery.py`; registered capability checks delegate to `registered/capabilities.py` at their original per-factor positions |
| Dirichlet parameter paths, categorical and transition GFE, hybrid GFE, functional μ3 metadata | Named `lower_*` functions in `specialized/composites.py` |
| Mixture, recurrence, and Gaussian precision plans | Named `lower_*` functions in `specialized/mixed.py`; recurrence incidence classification consumes immutable variable/endpoint mappings in `recurrence_topology.py` |
| Hard-constraint drafts and family-owned k/table validation | `specialized/constraints.py` |
| Equality plans, edge DELTA meaning, final semiring restrictions | `specialized/structural.py` |
| Global learned-goal parameter plan | Completion delegates to `goal_parameters.build_goal_parameter_plans`; runtime count pooling and energy remain in `goal_parameters.py` |
| Family array validation and representation changes | Named packers in `specialized/packing.py`; hard-constraint payloads remain in `specialized/constraints.py` |
| Cross-family completion and original-factor/objective ownership map | `specialized/__init__.py`; value contracts in `specialized/contracts.py` |

Drafts reuse existing immutable compiled records when every field is structural.
They are the same objects passed into `Arena`, without republishing their array
payloads. `ArrayRequirement` declares ordered factor/role/blob inputs, initializer
shapes, a named family recipe, and parameter-key or constraint-payload
destinations. Recipes are identifiers, not serialized callables. Compatibility
packers consume these declared inputs and destinations. A `ConstraintDraft`
deliberately has no k/table value until its family validator resolves the payload.
Generic array resolution does not choose a factor's mathematical meaning.
Specialized composite shapes come from their family declarations, not an ordinary
kernel's shape callback. Replacing a built-in kernel must not cause its callback
to run earlier; registered shape providers retain their initializer/packing gates.

`CompositeOwnership` connects original factors and constraints to their plan,
absorbed members, ordinary-entropy exclusions, parameter edges, and shared
parameter/objective owners. Fixed categorical goals remain explicit in this map
even though the existing `GfePlan.goal_members` compatibility field is empty.
μ3 and global learned-goal owners are overlays, not duplicate factor execution.
Transition GFE absorbs no facing factor and retains its output edge entropy;
categorical/hybrid observation GFE excludes only the substituted output.
Dirichlet carriers are excluded through their parameter tags, separately from
GFE output exclusions. Specialized claimed factors and ordinary registered
factors form a disjoint, exhaustive partition.

Discovery/completion happen before blob resolution, but error publication keeps
the existing checkpoints: admission, parameter layout, conditioning and prior
arrays, composite declarations/arrays, remaining-factor grouping, family arrays,
hard constraints, semiring, DELTA, and assembly. Invalid concentrations still
produce the original orphan-prior diagnostic. Explicit constraint diagnostics
become `CompileError`; incidental array-library exceptions retain their original
class. Numerical packer mathematics now lives beside its family owners;
`resolution/` sequences source loading, validation, observation/member addresses,
and learning. Final assembly lives in `assembly.py`. No numerical update, approximation,
saved-model schema, supported combination, or public compiled-plan field changes.

`tests/test_specialized.py` protects these boundaries, ownership distinctions,
immutable snapshots, unresolved constraint payloads, registered `any`-domain
routing, diagnostic timing, and 32 specialized shape groups under float32 and
serialized reconstruction. Existing family tests remain the mathematical
authorities. The explicit corrected behavior baseline is `ad028f0`, following
the global learned-goal and conflicting-declaration fixes.

#### Registered structural lowering

`registered/lowering.py:lower_registered` accepts the expanded `Template`,
`TopologyLayout`, `SpecializedClaims`, semiring, and a `RegistrySnapshot`.
It returns immutable `RegisteredPlanDrafts`: ordered discrete, Gaussian, and
EF group drafts, ordinary BP membership, discrete DATA slot intent, and deferred
conditioning/grouping diagnostics. This stage reads declarations, never blobs.
`registered/capabilities.py` captures the binding map once per compilation and
owns registered constraint-mode and conditioned-output admission checks. Discovery
and registered lowering share that snapshot; trusted callbacks retain identity,
not frozen closure state, and are not serialized into templates.

Discrete drafts reuse complete `GroupPlan` records. Gaussian and EF drafts carry
roles, dimensions/family, member order, gather/scatter arrays, and the frozen
kernel handle containing message/energy/readout and implementation identity.
Observation intent records an observed role and member-ordered source references,
not row IDs. Unobserved is distinct from observed-but-unresolved; an invalid
conditioning source retains a missing port until its existing diagnostic or
row-resolution gate. It cannot publish a row under a missing port key.
`resolution/observations.py` assigns the independent Gaussian and EF row counters and
publishes final plans without copying already immutable address arrays.

Specialized claims are authoritative exclusions. Equality is not reinterpreted:
opaque equality references stay interleaved in original group-key order, and
specialized completion supplies the plans. Discrete equality members contribute
to BP membership for recurrence completion. Numeric shape keys, not displayed
group-name strings, determine ordering. Existing `family="any"` declared-domain
routing is retained for non-equality registered extensions.

`array_requirements.py` is the shared declaration contract. Registered inputs
record factor/parameter-role/blob identity and an unevaluated `ShapeRequirement`
(trusted `ParameterSpec` plus shared immutable role sizes); destinations record
the existing packed parameter paths. `SourceRequirement` records source roles
for every referenced factor, including absorbed members, in original traversal
order; covariance checks and historical initializer fallbacks remain distinct
from canonical packing shapes. `MemberRequirement` and `ParameterRuntime`
declare row/write eligibility, transforms, and learning form/layout without
interpreting runtime key suffixes in the learning resolver. Specialized drafts
also retain prior claims, deferred diagnostics, edge tags and initializer fallback
facts needed after discovery. `resolution/addresses.py` materializes the declared
addresses and binds learning sources/targets; `resolution/resolve.py` owns
the integrated numeric/address checkpoints. `compiler_errors.py` supplies their
shared `CompileError`, reexported by the public compiler facade.

External shape callbacks still execute only
at initializer or packing checkpoints. Registered packers retain their complete
resolved-blob mapping and original callback/key-validation behavior, including
the legacy EF adapter. Requirements do not narrow this callback input contract.
`registered/packing.py` owns the adapters that invoke these callbacks and the
existing abstract-shape checks in `kernel_runtime.py`.

`tests/test_registered.py` checks draft reuse, opaque equality routes, observation
intent, snapshot isolation, shared registry input, callback timing/input mappings,
ordered admission and late conditioning errors, and 32 ordered groups with
float32 source arrays and JSON reconstruction. Existing registered-factor
enumeration and Gaussian covariance oracles remain the mathematical authorities.

#### Array and learning resolution

`resolution/resolve.py:resolve_compile_data` accepts the expanded `Template`,
array overrides/root, `TopologyLayout`, and complete registered/specialized
drafts. It returns one immutable `ResolvedCompileData`, not an `Arena` or a
schedule. This value contains parameter arrays, final ordinary plans,
observation/member addresses, writable-member facts, validated hard constraints,
prefix arrays, learning plans, and the unchanged functional μ3/global-goal plans.
The compiler facade reuses its published maps, arrays, and plans by identity.

`resolution/sources.py` owns override → existing file → initializer precedence.
It consumes the ordered source catalog, invokes declared shape providers only
when an initializer needs them, and checks covariance in the source dtype before
float64 host packing. Canonical composite packing shapes do not replace the
historical first-role initializer fallback. Registered packers see every resolved
model blob; specialized packers consume their declared inputs. Family owners
retain probability-to-log conversion, concentration interpretation, covariance
inversion, and constraint-payload meaning; the resolver chooses none of these
from factor names or runtime key suffixes.

Private builders remain mutable through the ordered validation pass. Existing
checkpoints run from source loading through conditioning/prior checks, composite
packing, registered and mixed-domain groups, constraints, semiring/DELTA checks,
observation lengths, and global-goal validation. Prefix conversion precedes
learning validation; immutable numeric publication follows it. This preserves
both overflow-versus-learning failures and the legacy EF callback's late
object-array rejection. `resolution/addresses.py` consumes declared write and
statistic-source eligibility plus parameter transforms and learning layouts.
No learning cadence, inference rule, or serialized schema changes here.

Final edge tagging, interior entropy-ledger tables, and arena construction
live in `assembly.py`. Assembly consumes the resolved prefixes without
calculating them again. `tests/test_resolution.py` checks complete data/address
parity across the compiler characterization models, failure ordering, and reuse
without mutable aliases; existing family and learning tests remain the numerical
authorities.

#### Final arena assembly

`assembly.py:assemble_arena` accepts topology, registered and specialized drafts,
resolved compile data, and the chosen semiring. It joins the declared parameter
edge tags with raw topology, groups Gaussian/EF interior-edge pairs for the
entropy ledger, and constructs the immutable `Arena`. It needs no `Template`,
source files, initializer, numerical packer, or registry lookup. Published
parameters, prefixes, and plans are reused, not copied. Discrete interior groups
and schedule fingerprints remain derived by their existing consumers.

`assembly_checks.py` checks the cross-stage joins before publication. Every
original factor must have exactly one execution owner, either ordinary or
specialized, including absorbed goals and priors. Equality references bind to
specialized plans without counting those factors twice. Ownership is joined by
original member identity, not a globally unique plan name. Declared entropy
exclusions, parameter-edge tags, and attached constraints must agree with their
owners. Resolved plan addresses and functional/shared-goal owners must retain
their published references; prefix lengths must match their logical slot counts.

Parameter-message/objective owners are separate from factor execution. Shared
goal contributor rows and carrier slots must agree with the completed GFE plans,
and each original contribution appears once; several groups may reference the
same shared owner. Functional μ3 rows must match their declared members. These
checks inspect completed declarations, never choose a factor's rule, rederive
its energy, or compare numeric parameter values to infer sharing. Mismatches
raise `CompileError`. Indexes are built once per assembly; no whole-template
scan is repeated for each plan or member.

The JAX-free `core/goals.py` translates outcome utilities into ordinary fixed
categorical parameter blobs. Lint in `core/model_lint.py` reads validated factor
roles, parameter edges, DATA ports and constraints. With numeric sources it
also audits the scale and support of fixed categorical preferences on
P-substituted channels. Compilation can emit findings after assembly.
The disabled-DELTA-hardening warning belongs to `Engine.run`, which knows the resolved sweep count.

`compiler.py:compile_template` checks its public semiring argument, expands
plates, runs core validation, captures one registry, and sequences topology,
specialized discovery/admission, registered lowering, specialized completion,
data resolution, and assembly. `specialized.validate_admission` publishes the
existing admission/layout errors at their original checkpoint. Lower-level
owners import compiled values and `CompileError` directly; none imports this
public facade. Its compiled-value exports and used private compatibility
helpers remain available.

`tests/test_assembly.py` checks direct assembly after caller templates/arrays are
discarded, rejects accidental source/packing/prefix callbacks, verifies storage
reuse, and confirms the facade delegates final construction once. Plan names may
repeat across execution-family namespaces; they are not globally unique IDs.
Negative cases remove or duplicate owners and corrupt exclusions, parameter
references, shared-goal carriers, μ3 rows, prefixes, and resolved group membership.

The compiler characterization baseline is `bf6bbe9527b5e1eea9172a30b8c7c214a08ed9ee`,
the completed discrete/Gaussian registration foundation. Compiler extraction
preserves its public plans, parameter addresses, slot order, diagnostics, and
serialized identities. The baseline's ownership is concentrated in these blocks
of `src/cffg/compiler.py` (line numbers refer to that commit):

| Responsibility | Baseline owner | Interpretation to consolidate during extraction |
| --- | --- | --- |
| Public entry | `compile_template`, 646–665 | Semiring argument, plate expansion, and core validation stay at the public boundary. |
| Topology and slot layout | `compile_template`, 666–681, 801–886, 1898–1936 | Degree, incidence, endpoint order, and prefix offsets describe declared structure; conditioning and parameter-edge semantic tags currently enter the same pass. |
| Registered lowering | Remaining-factor classification, 1417–1547 and 1703–1778; `_stack_params`, `_stack_gauss_params` | Registry roles, shapes, conditioning, packing, and same-arena classification recur in admission checks, grouping, and array-shape inference. |
| Specialized lowering | Constraint admission and parameter tags, 677–799; composite discovery/construction, 894–1415; mixed/recurrence/precision plans, 1548–1701; hard constraints, 1780–1854 | Composite claims must precede ordinary grouping. Goal and prior absorption, inferred parameter-edge meaning, and objective ownership cannot be independently rediscovered by each stage. |
| Learning addresses | `_set_member_address`, `_resolve_learnables` | Group construction records parameter roles and transforms; learning resolution interprets those addresses and rejects unsupported source/target pairings. |
| Array resolution | `_resolve_arrays`, `_blob_shape`, `_load_blob`, `_stack_*` | Override/file/init precedence belongs to resolution. Registered shape declarations and specialized shape rules must agree with their lowering owners. |
| Final assembly | `compile_template`, 1856–1972 | Semiring restrictions, delta checks, entropy-edge membership, and array offsets currently finish beside `Arena` construction; assembly must eventually consume validated results, not repeat semantic decisions. |

Schedule construction is a consumer in `cffg.schedule`, not another compiler.
Flooding, scheduled stages, and batched execution use the same arena addresses.
Model JSON and bundles reconstruct the declared template before compilation.
Current and supported legacy agent checkpoints restore runtime data against an
already compiled, builder-defined model. There is no separate host/JIT compiler
pair.
`tests/test_compiler_contracts.py` pins these addresses and identities with
small existing model builders, exact diagnostics at their owning boundary,
float32/float64 source comparisons, and 32 distinct shape groups. The existing
schedule, kernel, learning, AgentSpec, and checkpoint tests retain the runtime
and compatibility proofs; characterization does not replace them.

Compilation has two phases, mirroring PGMax:

1. **Grounding and validation**: plate fragments expand, the complete Template
   validates, arrays resolve, and edges and constraints are classified. Template
   composition, horizon construction, and past/future constraint selection have
   already happened in model builders; observations remain runtime inputs.
2. **Arena layout**: group factors and edges by (type, shape) into dense arrays;
   messages live in one flat log-space tensor per direction with gather/scatter
   index maps. One synchronous sweep and the BFE ledger are jitted. Exact
   two-pass schedules fuse propagation, certification, support checks, and the
   ledger. Periodic scheduled stages use `jax.lax.scan`. Ordinary iterative
   runs use a compiled convergence loop. Structure edits rebuild the host
   arena and its numeric addressing tables. Matching table layouts reuse
   compiled executables.

Grounding derives variable degree and port incidence in linear passes over the
factor endpoints and ports. Validation owns the port invariant; arena layout
derives the same transient indexes for conditioned-output checks and dangling
edge binding. Neither pass serializes those indexes or rescans the complete
template for each variable. The incidence work is therefore `O(V + I + P)` in
variables, factor endpoints, and ports.

The generative destination tree lives on `FactorSpec.recurrence_tree` and the
source-regime by preorder-gate map on `FactorSpec.recurrence_owners`. Schema
1.3 stores each gate's identity and ordered children, every destination label,
and every owner index. Schema 1.2 restores its declared tree with independent
source-specific coefficients. Earlier recurrence documents restore an ordered
decision list with the same independent owners. The bundle verifies its stored
source document hash before migration. Topology- and owner-aware edit tags
preserve both declarations through scoping, plate grounding and edits.

Each recurrence parameter bank resolves a role and point shape to a stack of
distinct named blobs. Two readers of a shared blob address the same stack row.
A factor gathers the coefficient row for each use from its ordered map.
Numerical equality never establishes parameter sharing. Learning reduces
signed gate counts and curvature by owner before forming outer products.
The generic learner adds factor contributions in float64 and installs each
owner's posterior mean. The learning descriptor binds the tree and ordered
owner map to the named readers and stored prior/posterior arrays.
Recurrence groups share their ordered child indices across factors with the
same regime size, drive dimension and branch map. A preorder pass accumulates
bounded log scores at each leaf. A reverse pass sums the joint regime mass in
each subtree to recover gate exposure and signed success. Both passes use
quadratic scratch in the number of regimes. The table adds two 32-bit node
indices per gate to the compiled plan. Decision lists use the original prefix
sums. Internal gates add no message slots, parameters beyond the supplied
coefficients, or Bethe edge entropies. The resource estimator counts the
resulting state and parameter buffers. The child table is static plan data.
The categorical component classification around a recurrence is separate
from this within-factor tree.

The repeated rSLDS slice has no private IR or rule path. Ordinary arena grouping
lowers its `recurrence_link`, `gaussian_mixture_linear`, `gaussian_linear`, and
equality members into a constant number of shape-batched operation bodies as
the horizon grows. The historical cold-cost defect was quadratic host incidence
lookup before that lowering, not one JAX operation body per slice. Removing the
rescans leaves the grouped plans, schedule, message rules, ledger, and runtime
statuses unchanged.

Executable reuse stops at the structural boundary. Template structure selects
the arena and auto schedule; schedule content is fingerprinted against that
arena. Horizon, factor dimensions/cardinalities, and schedule therefore select
different static programs, while JAX specializes those programs by input shape
and dtype. Observations and every named parameter family live in `State` and
remain dynamic executable inputs, so same-shape values reuse the engine without
changing serialized model meaning. The rSLDS cold benchmark compares the
pre-index and indexed commits in fresh processes and requires exact equality of
support and statuses plus dtype-scaled parity of messages, marginals, Gaussian
moments, and Bethe free energy.

### 2b. Domain families and the Gaussian arena (cff-4e5z)

Variables carry a domain family: discrete (`cardinality: k`, one-hot) or
Gaussian (`dim: d`, a point in R^d). The two families get *separate arenas*
in one State pytree. Persistent storage is shape-segmented: discrete messages
are one flat `sum_slot K` log array, while Gaussian information-form messages
use flat `eta` (`sum_slot d`) and flattened `Lambda` (`sum_slot d²`) arrays.
Compiler prefix-offset tables map logical slots into each array, so one outlier
domain cannot pad every other edge. Products still add and the vacuous
Gaussian message is exactly zeros (half-edges and initialization are free).
Gaussian and scalar exponential-family equality cavities use the shared
`_cavities.sum_other_legs` exclusive prefix/suffix sums. They never add the
recipient's input before excluding it: total-minus-self would erase weak
information next to a strong recipient. Storage grows linearly with the
number of legs, with no regularization or change to the message equations.
Direct exclusion, exact vacuous inputs, float32/float64, 300-leg batching and
analytic Jacobians are checked in `tests/test_equality_cavities.py`.
The retained first-order controller in `tests/test_first_order_precision.py`
also checks exact-pass certification separately from posterior/energy accuracy.
Replacing only exclusive equality sums with total-minus-recipient recreates
the historical float32 failure: reverse-message rounding must not change its
outgoing cavity. Certificate thresholds remain unchanged. Independent dense
conditioning accounts for source covariance inversion before runtime casting;
the retained precision limits are recorded in `LIMITATIONS.md`.
Factor groups key on their full cardinality/dimension signature (`equality` is
polymorphic and routes by family); the VM gathers transient dense blocks only
to that group's local maximum and scatters exact segments back. Thus rule calls
retain static shapes without persistent model-wide padding. Design decisions
worth remembering:

- **Never invert an incoming precision.** All linear-Gaussian rules are
  derived (docstring of `cffg.gauss`) in forms whose only inversions are
  `noise + incoming` combinations — improper/partially-informative messages
  propagate exactly rather than through a lossy moment conversion.
- **Observations condition, they don't clamp.** A continuous δ-clamp has
  −∞ differential entropy and diverges the Bethe ledger, so a Gaussian DATA
  port compiles the likelihood node into an *observed* group taking the
  value (and a missing-mask) as runtime inputs. This keeps the continuous
  tree identity exact: BFE = −log p(bound observations), the Kalman tier's
  pinned test. Missing data contributes −H[mu_in], mirroring the discrete
  missing-data cancellation.
- **Interior Gaussian observations.** A DATA port on a Gaussian equality
  identifies one observed vector across the connected equality factors.
  Each adjacent built-in prior or affine conditional substitutes that value.
  Given `x=c`, the affine factor on `y` becomes `N(y; A c + b, V)`.
  Given both endpoints, its ledger contribution is the negative log density
  of `y` under that Gaussian. Priors retain the density of an observed point.
  Fixed coordinates drop out of local and edge entropy. The compiler shares
  one observation row among all incident roles. Clearing its mask restores
  ordinary messages. Flooding and the scheduled executors use the same local
  substitution, and the host marginal returns the point on every captured leg.
- **One damp knob.** Linear damping on (eta, Lambda) *is* log-space damping
  for Gaussians, so the engine's damp parameter acts uniformly across
  families.
- For resolved proper inputs, square invertible affine maps use QR of
  covariance roots for prediction. Partial inputs use the Gaussian likelihood
  on its supported directions. The affine node ledger evaluates
  `−H[q(x)] + E_x KL(q(y|x) || p(y|x))`, which gives the same local Bethe
  term while avoiding cancellation between state and process-noise moments.
- The Kalman test tier (`tests/test_kalman.py`) mirrors the HMM tier
  exactly: smoother parity, tree-identity FE, missing data, vmap batching.

### 2c. The exponential-family arena (cff-8s6a)

The third domain family (`ef: <family name>`) generalizes the pattern:
scalar EF edges carry natural-parameter messages in `ef_eta [n_efslots, 2]`,
where — as in the other two arenas — products add and vacuous is zeros.
DERIVATIONS.md D2 states the contract; `cffg/ef.py` is the NumPy table
(compile time, tests), `cffg/efrules.py` the jnp mirror (jitted step/BFE).
Adding a distribution is a table entry, not an engine change. Family names
come in two kinds: *message* families (gamma, beta) whose edges carry
beliefs, and *observation* families (poisson, bernoulli) whose edges are
conditioned DATA ports only — their unobserved predictives leave the
exponential family, so `poisson_obs`/`bernoulli_obs` compile exactly like
observed Gaussian nodes (constant conjugate increment + closed-form energy;
missing data drops the node). Conjugate BP is exact on EF subgraphs, so
beads (mean-field, P-substitution) on EF nodes are compile errors, and the
tree identity BFE = −log evidence is pinned to 1e-12 in
`tests/test_ef_engine.py`. Improper beliefs (e.g. the vacuous Gamma point)
make every ledger term +inf — loud by construction, never NaN.

Categorical, Dirichlet, and Gaussian now share this algebra through
`NATURAL_FAMILIES` / `JNATURAL_FAMILIES`: products route through natural
addition, moments come from log-partition gradients, and family methods own
the corresponding entropy/energy algebra. Their shape-specialized storage is
deliberately unchanged: categorical log vectors and Dirichlet
concentration/count segments remain in the discrete arena, while Gaussian
`(eta, Lambda)` pairs remain in the Gaussian arena. `rules.py`, `learn.py`,
and `gauss.py` are adapters onto the family entries, so structure hashes,
schedules, and serialized layouts do not move.

### 2d. Hybrid discrete-continuous nodes (cff-pksr)

`gaussian_mixture(_linear)` factors straddle two arenas: Gaussian out/in
edges, a discrete selector edge (`MixGroupPlan` carries slot tables into
both). Inference is assumed-density: mixture messages on Gaussian edges are
collapsed by moment matching with the direction-dependent weights derived
in DERIVATIONS.md D3 (backward collapse must rebuild the per-component
scales the scale-free message convention drops); selector messages and node
energies are exact for the held beliefs. The reported BFE is a documented
lower bound (LIMITATIONS S1d). The switching-KF test tier holds the engine
to an *independent* numpy implementation of the same rules (tight) and to
exhaustive regime-sequence enumeration (measured gap with headroom — never
pretending assumed-density equals exact). Observed mixture outputs are a
compile error in v1; emissions route through plain `gaussian_linear` nodes.

`Engine.plan_hybrid(state)` reads one supported chain from live parameters
and bound Gaussian DATA via `hybrid_goal_chain`. Both ordinary Engine
schedules use this host planning API. The serialized template supplies the
factors, selectors and observation roles. The automatic dispatcher counts supported paths from the live
selector priors and stops counting once the enumeration cap is exceeded.
It enumerates up to 64 paths when they fit the budget. Above this threshold
it uses the paired solver for shared dynamics and exact enumeration for
switching dynamics within the path budget (default 4,096). Dispatch and
paired admission use the same live-label comparison of A and Q.

For shared per-stage transition matrices and covariances, `hybrid_goal_innovations`
prepares Gaussian innovation terms and `hybrid_goal_paired` minimizes the
D3.6 variational objective with a first-order Markov distribution over actions
by default. For clique widths three and four, `hybrid_goal_cliques` conditions
the innovation moments and backward costs on the suffix of live action labels.
Successive cliques share their separator marginal.
It returns named marginals, adjacent pairs, an absolute variational score and
a convergence status. Work per sweep is linear in horizon at fixed dimensions.
Paired admission rejects action-dependent A or Q within a stage. The exact
method also handles those dynamics. `hybrid_goal_likelihood` carries square-root
residuals and their log scales through normalized transitions. `hybrid_goal_planning` sums supported
path weights under an explicit cap and returns exact marginals and log evidence.
Both methods produce detached host readouts. Engine state and its iterative
message ledger are separate from these planning results.
[Paired derivation](DERIVATIONS.md#d36-adjacent-action-pairs-for-shared-affine-dynamics)
and [exact derivation](DERIVATIONS.md#d34-exact-backward-likelihoods-for-switching-affine-chains).

`mixg._collapse` owns an internal `CollapseResult` with numerical validity.
It checks supported weights, actual computed component moments, the collapsed
covariance and the final information-form output. Exact-zero components are
masked before moment arithmetic, not after a potentially overflowing product.
All three mixture-message directions consume checked outputs. Known
non-normalizable components retain the vacuous initialization fallback;
arithmetic failure after admission emits nonfinite messages so ordinary
execution diagnostics identify the factor. Safe inverse placeholders inside
moment collapse are never accepted messages. `gaussian_components.py` owns
linear-mixture component admission: retained Schur eigenvalues certify forward
rank, a cancellation-aware generating-factor test certifies backward rank
before Gram reconstruction, and actual computed covariance/precision
intermediates carry separate validity. It does not tighten the shared Gaussian
propriety predicate or regularize the model. Independent moment, rank and
derivative anchors are in `tests/test_mixture_collapse.py` and
`tests/test_mixture_rank.py`.

`mixture_evidence.py` owns relative component scores shared by both Gaussian
mixture selector updates, node-energy responsibilities and learning statistics.
Proper inputs use centered predictive integration; improper inputs retain the
integrable-joint formula, including its component-dependent Jacobians. Absolute
partitions remain separate for backward mass reconstruction. D3 derives the
centering and its nondifferentiated common anchor; `tests/test_mixture_evidence.py`
checks overlap oracles and gradients. This does not change forward/predictive
weights or the normalized-component envelope of backward collapse.

The public learning boundary reads the same D3 local belief, not separately
reported endpoint marginals. `Engine.gaussian_node_stats` exposes each soft
selector responsibility and responsibility-weighted component moments; for a
linear mixture these are augmented `(Syy, Syx, Sxx)` statistics ready for one
MNIW update. Exact selector zeros therefore produce exact zero weighted
statistics. For a prior mixture, `centered_mixtures=True` selects the
responsibility, unweighted posterior mean and within-component covariance.
It has the same output shapes and byte count as the raw representation.
This choice is local to the readout. Both use the same cavities and selector
evidence. A zero-weight component with valid Gaussian parameters retains its
conditional moments and contributes zero evidence to learning.
The separate `Engine.gaussian_mixture_predictives` boundary reads
the factor-to-`out` cavity: selector plus Gaussian input for a linear mixture,
but never the message facing `out`. It reports component moments and their
moment-matched collapse. Both boundaries are derived reads of `State`, store
nothing in the arena, and return `proper=False` with shape-preserving NaNs when
the required local Gaussian belief is not normalized.

A P-substitution bead on the hybrid node's `out` role changes that boundary:
when the output faces a fixed Gaussian goal, the compiler absorbs both factors
into `HybridGfePlan`. `cffg.hybrid_gfe` solves the D5 fixed point over the
selector with the shared gauge-reduced/backtracked simplex Newton core, writes
the moment-matched predictive on the substituted Gaussian edge, and leaves the
Gaussian state edge on the existing D3 BP/collapse rule. Its direct `G-hat`
ledger term lower-bounds the exact substituted objective. The O(K²)
Hershey–Olsen sandwich and H(rho) cap are computed only by
`Engine.hybrid_gfe_diagnostics`, not during ordinary inference or scoring.

`recurrence_link(out, in, drive)` is the recurrent hybrid primitive used on
the rSLDS path. For each previous regime it stores `K - 1` source-specific
stick logits, with `weights[K,K-1,d]` and `offsets[K,K-1]`, rather than a
dense transition tensor over a discretized continuous state. A dedicated
`RecurrencePlan` carries the two categorical slot tables and Gaussian slot
table into both arenas. The compiler also derives connected ordinary
categorical components around recurrence factors and records whether each is
acyclic. This metadata authorizes an exact structured-chain claim only for an
acyclic component; a loop retains ordinary local Bethe semantics.

`cffg.recurrence` applies D9's hybrid rule. The current Gaussian moments give
one bounded expected-log pair potential through the coordinate-optimal
Pólya–Gamma/Jaakkola–Jordan auxiliary. Log-space sum-product sends messages
through both categorical roles and owns one source/destination pair belief.
That same pair supplies the at-risk and signed-success masses for the Gaussian
drive message. The recurrence node energy uses the pair entropy, the expected
bounded potential, and the Gaussian entropy; ordinary categorical and
Gaussian edge corrections retain their existing ledger ownership. With a
fixed drive, the categorical result is exact on an acyclic component. With an
uncertain drive, the JJ potential remains a lower bound and the node energy
remains a conservative upper bound. Exact categorical zeros remain exact,
improper Gaussian beliefs are loud, and one unfused categorical pass costs
`O(P K²)` work and transient pair memory for `P` factors without allocating a
`K³` transition tensor. Flooding batches that pass synchronously. The mixed
schedule runs the same recurrence coordinate before conditionally refreshing
ordinary BP islands; recurrence fusion is an optional execution optimization,
not a second pair or energy owner. The sweep, BFE, and public readout
deterministically rematerialize the pair from current cavities and drive
moments; no pair array is independently persisted.

`Engine.recurrence_pair_beliefs` exposes the normalized factor-local pair with
source rows and destination columns, both marginals, literal support, direct
Gaussian drive moments, and propriety. `gaussian_node_stats` includes the same
record. The direct covariance prevents recurrence learning from recovering a
small covariance by subtracting two large, nearly equal moments.
`Engine.recurrence_weight_stats` derives its at-risk, signed-success, linear,
and quadratic rows from that pair: it checks factor-local probability,
covariance, parameter, logit-second, and finite-output predicates and emits
additive Gaussian natural statistics for augmented `[R; r]`. The Gaussian
message and coefficient learning therefore share D9.12's masses without a
singleton-product fallback. Its diagnostic scalars identify the failed
predicate and its dtype-scaled bound. The generic
`pg_weights/recurrence_link` learning pairing pools those statistics into
`conj.PGWeights` outside JIT and rolls its posterior mean into the next trial.
The default coefficient arrays have source, gate and augmented drive-coordinate
axes. A shared or permuted owner layout stores one vector per owner. The
serialized mapping assigns each source and gate to its coefficient vector.
Role-bearing addresses write separate weights and offsets.

The public `rslds` builder passes its declared `RecurrenceTree` and
`RecurrenceOwners` to the recurrence factors. `fit_rslds` checks this layout
against the initializer and prior. JSON preserves signed branch roles and leaf
labels, and the learned bundle restores the same parameter owners and state.
`test_rslds_topology_workflow.py` exercises the public fixed model, serialized
models and observation-only fit. The independent benchmark scorer replays
training observations with the fitted point parameters in a particle filter,
then scores each new observation before conditioning on it.

`cffg.models.rslds` is the end-to-end composition boundary. Its serialized
template uses one `recurrence_link(z[t+1], z[t], x[t])`, a
`gaussian_mixture_linear` dynamics node selected by `z[t+1]`, and a shared
`gaussian_linear` emission per slice. Four serialized `LearnableSpec`s own the
initial-regime Dirichlet, component-MNIW dynamics, PG recurrence block, and
tied emission MNIW. Their statistic suppliers come from explicit `sources` or
shared blob references. Factor spelling and sorted factor order have no
learning meaning; the factor-renaming regression changes every name and
retains all four posterior values. The continuous initial-state mean and
covariance are deliberately not learnable: they remain fixed outputs of the
initializer.

Two host cadences deliberately share that assembly through `Learnables`.
`RSLDSLearning` remains a compatibility facade for the historical
initial-regime, dynamics, and recurrence boundary; its distinct-trial
`update`, checkpoint, and installation operations delegate to a restricted
runtime and leave the historical fixed emission unchanged. A freshly
constructed facade labels its recurrence block as an unlearned prior;
`update`, fitted posteriors, and checkpoint restore carry the current D9
structured-pair statistic identity. `fit_rslds` owns a
single observed sequence: `PCAARHMMInitializer` fixes an observation-derived
PCA coordinate system and an initial regime order; each outer coordinate
constructs all four posteriors from immutable priors, calls
`Learnables.replace`, and writes them atomically. Thus an outer iteration
cannot count the same sequence as a new trial or expose a partly replaced
coordinate.

Both cadences install point rollovers through role-bearing addresses into a
fresh observation-bound state. The compiled engine and every runtime shape
stay fixed. A finite inner `budget_exhausted` result may trigger a bounded
restart from that same fresh state. Each retry doubles the update fraction
while it remains a convex natural-parameter blend; this changes the route but
not the fixed point, support, schedule, tolerance, or FE certificate. A
non-finite, infeasible, or diverged attempt never retries. After the last
parameter write on an exhausted cadence, the same bounded schedule runs a
terminal hidden-state solve, so the returned state and point parameters agree.
On convergence, the second qualifying map instead returns the coordinate it
just evaluated: its hidden-state beliefs, installed runtime parameters, and
learned posteriors already agree, and the map's unchecked proposal is not
installed. The cadence rejects an engine with functional `mu3` groups before
running: it has no explicit key and particle-reuse contract with which to make
two stochastic attempts comparable.

`RSLDSFitResult.phases` is the evidence boundary for this host schedule. It
records each attempt's damping, public and recurrence status, iteration count,
FE and message-delta tails, Gaussian-belief propriety, finite-state check, and
parameter scales before and after replacement. Every phase explicitly names
its evaluated, proposed, installed, certified, and returned coordinates; it
also retains proposed scales when a converged phase discards an unchecked
proposal. Inner Bethe free energy remains the engine convergence signal. The
outer loop's status authority is the maximum scale-normalized residual over the
normalized initial-regime potential and the dynamics, recurrence, and emission
values proposed by one complete runtime map. It requires two consecutive maps
at or below the configured tolerance for `converged`. The first installs its
proposal; the second certifies and returns its evaluated coordinate. A rebound
resets the consecutive-hit count. Exhaustion terminal-solves the last installed
coordinate, while inner and non-finite failures propagate their status without
installing a malformed proposal. Each map also retains the historical mixed
posterior/reporting residual and a transition-probability residual on fixed
latent probes derived from the observations and their initializer. Those two
views diagnose representation or functional disagreement but do not select
status. None of the three views makes a scalar outer-objective claim.

The fit boundary remains deliberately small and model-owned:

| Responsibility | Owner | Classification and evidence |
| --- | --- | --- |
| Serialized topology, tied blobs, statistic sources | `cffg.models.rslds` | rSLDS-specific: it names recurrence, mixture dynamics, emissions, and data ports. |
| PCA/ARHMM initialization and continuous initial-state prior | `cffg.models.rslds_init` | rSLDS-specific: it fixes latent coordinates and regime labels from observation pairs. |
| Posterior accumulation/replacement, rollover, atomic writes, checkpoints | `cffg.learn.Learnables` | Reusable: ordinary Gaussian declared-learning fixtures and rSLDS exercise the same public operations. |
| Observation-port binding and result construction | `cffg.models.rslds_fit` | rSLDS-specific: the public result separates recurrence status, inner FE, and outer residual. |
| Attempt evidence | `cffg.models.rslds_fit` | rSLDS-specific: it inspects recurrence status and Gaussian/mixture belief propriety through an explicit wrapper. |
| Named coordinate residual and certification decision | `cffg.models.coordinate_fit` | Reusable evidence and identity primitives: they compare model-owned named blocks, apply the consecutive-hit rule, and keep an unchecked proposal distinct from its evaluated parent. |
| Runtime and transition-function coordinate views | `cffg.models.rslds_coordinate` | rSLDS-specific: it projects learned values into installed semantics and evaluates a truth-free observation-derived transition probe. |
| Status-gated run, identical-state retry, runtime-map certificate, terminal solve | `cffg.models.rslds_fit` | The model-owned loop supplies rSLDS parameter views and returns the coordinate selected by the shared decision primitive. The remaining retry and terminal-solve policy stays here until a non-switching production fitter proves the same interface and parity. |

No shared fitting framework is introduced on that last row merely from one
client. Ordinary non-switching Gaussian models already prove the shared
declared-learning operations directly; they do not yet prove rSLDS phase or
retry policy as a reusable abstraction.

D11's singleton-boundary candidate fails to convey externally inferred
regime/state association. D12 accepts the explicitly approximate
`hybrid-regime-ec-v1` mathematical contract: alternating recurrence/dynamics
regions share hybrid regime-conditioned moments, with an equivalent grouped
Gaussian evaluator and explicit identity adapters for ordinary ports. Each
region owns its labeled entropy and factor energies; hybrid and ordinary
separator corrections follow actual declared incidences. Signed quotient
messages require proper aggregate and tilted beliefs. The temporal
counterexample in D12.7 limits the exactness claim even at zero EC residual.

Production remains D9. `experiments/hybrid_separator.py` is an unbound NumPy
derivation anchor, not a second runtime route. The Derived component coordinate
row inventories the implementation: cff-k6g5 owns serialized declarations and
identity; cff-ffsg owns local JAX mathematics; cff-7sw5 owns bounded compiler
plans; cff-f3jz owns execution, joint solver status, and the ledger; cff-czdq owns
learning/readout/persistence semantics; cff-kul2 owns public composition and
execution parity. cff-ulbz supplies the explicitly selected D11.14 EC binding
where exterior mixture ports remain; internal affine switching dynamics uses
D12.3's elimination and does not need a D3 port. Existing D3 collapse-first
messages are not assumed stationary for EC. No production selection, API,
learned-statistic meaning, or checkpoint version changed in this derivation.

### 2e. Executable factor registration (`cffg.kernels`)

A `FactorKernel` declares everything the compiler, VM, ledger, and
serialization need to run one factor type: the structural `FactorType`,
per-role edge-family pins, parameter schema and packing, message update,
node energy, observation conditioning (tag plus validator), applicable
constraint modes, and optional readouts. The compiler and engine dispatch
from the registry — a kernel-backed factor type has no type-string branch in
either module, and `tests/test_kernels.py` proves it by registering a new
conjugate observation factor (exponential draws of a gamma rate) from test
code, running it against a hand-computed evidence oracle, and asserting the
central sources never name the type.

Registration is loud and demanding by design. `register_kernel` refuses a
kernel without a `HostileInputs` declaration (the numerical-robustness
checklist: sparse support, improper messages, float32, uncomfortable scale),
a namespaced impl id, or a MAJOR.MINOR.PATCH version. Serialized templates
record `(impl, version)` for external kernels, so loading a template whose
implementation is absent fails at load time and names what to install;
a registered kernel with the wrong identity or MAJOR version is refused too.

Each kernel contains exactly one typed arena binding in `kernel_bindings.py`.
`EFBinding` preserves the original scalar natural-parameter contract and its
legacy constructor. `DiscreteBinding` owns ordinary `categorical`,
`matrix_cat`, and `transition_mixture` execution, including mean-field rules.
Its ordered roles get cardinalities from the template. BP consumes padded
opposite-side cavities; VMP consumes normalized `(q, log_q)` per role from
both facing messages. Mode-specific message, node-energy and optional
readout callbacks use the same inputs and named parameter snapshot.

`GaussianBinding` owns Gaussian priors and ordinary/conditioned linear
factors. Callbacks receive local information-form blocks, named parameters,
ordered dimensions, and the optional observed-role index/value/mask. Every
structural role is retained, including the cavity predictive on a DATA
role. `GaussianConditioning` declares the legal role and its host validator;
the internal `gaussian_linear_obs` label is only a lowering of the serialized
`gaussian_linear` identity. External conditioning may use any declared role,
not necessarily the first. For missing data, callbacks marginalize that role:
the linear likelihood retains its negative input-belief entropy term, while
a joint Gaussian can retain a nonconstant marginal factor.

Gaussian `statistics` callbacks feed `gaussian_node_stats`; optional `readout`
callbacks feed `kernel_readouts`. Host sufficient-statistic evaluation keeps
its existing operation order and learning schemas, including cross-covariance,
propriety and missing-row masks. It is separate from JAX message/energy
callbacks; registration does not imply a new conjugate-learning family.

`FactorSpec.function` is an optional, immutable `FunctionSpec`: a namespaced
mean implementation, required semantic version, JSON configuration, and
`linearization` or `sigma_point` method. It contains no arrays or executable
objects. Core validation, editing, JSON, hashing, scoping, and plates preserve
it without importing JAX. `mean_functions.py` resolves its host registration;
the installed version must share its major version and meet its minimum
version. Missing implementations fail on loading. Numeric parameters and
positive noise covariance retain ordinary blob ownership and bundle storage.

`GaussianBinding.configure` specializes a binding from this declaration and
incident dimensions before source-shape inference. Registry snapshots retain
the resulting binding by factor name. Grouping includes the canonical function
declaration; members with equal configuration share a group while their
`theta` and noise precision `W` retain separate leading rows. Configuration
changes therefore cannot alias parameter addresses. Named writes use existing
parameter ownership and covariance validation. `nonlinear.py` owns both local
approximations, tilted moments, replacement sites, and normalized node energy
(DERIVATIONS D13); `nonlinear_kernels.py` owns configured shape/packing and
batched callbacks. The nonlinear factor's structural roles are `out,in` and
its numeric parameter roles are `parameters,cov`. No conjugate-learning family
is implied by the statistic callback.

`neural_schema.py` declares `cffg.mean.mlp` through the same mean registry.
Layer widths include input and output; hidden activation is `tanh` or
`identity`, and the output is affine. Every layer packs its row-major matrix
then bias. The architecture validator and shape/work declarations import no
JAX. `neural.py` evaluates dynamic flat weights and initializes them from an
explicit JAX key. No Equinox module or Python callable is serialized.
The compiled nonlinear binding therefore retains ordinary `member_of` blob
tying, covariance guards, objective labels and both scheduling routes.
`Estimate.declared_work` carries per-member network counts plus member count,
separately from exact persistent bytes and backend cost analysis.

An iterative Gaussian binding is excluded from directed exact nodes in
`schedule.py`. Its neighbors may still form exact batch/scan islands; the
mixed synchronous phase executes the adaptive group through the same
`execute_gaussian` callback used by flooding. `ExecutionDelta` carries local
residual/status facts through that route. `Engine.run` and `Colony.run` select
the existing matrix-free outer trust solver for any such binding. Approximation
coefficients are rebuilt inside its complete residual map, including JVP/VJP
derivatives.
`fixed_point.RootProgram` owns the shared chart decoding, forest
reconstruction, complete update, residual and raw energy composition. Its
typed `RootContext` keeps parameters, observations, masks and hard values
dynamic. `OuterKernelProvider` builds its cached trust and diagnostic kernels
from this program, so training uses the same equations.
`implicit.py` differentiates the complete root and raw energy with a matrix-free
transposed solve (DERIVATIONS D14). Its result exposes a gradient only after
fresh root and original-adjoint residual certificates. A `MeanImplementation`
advertises differentiable point parameters with `point_trainable=True`. The
configured Gaussian binding carries this declaration into factor selection.
`trainable.py` owns one coordinate per parameter blob element and differentiable
injection into all tied readers. Each packed parameter group receives its tied
rows in one operation. The forward solver builds the current Gaussian chart
metrics in equal-dimension batches, preserving the edge and slot order.
`MeanTrainer` and its compatible
`NeuralTrainer` name share the version 1 optimizer checkpoint.
`FixedPointDifferentiator` reuses a fixed coordinate metric across training
updates while passing all numerical context dynamically. `training.py` owns
full-batch Adam state and applies only certified gradients. Its versioned
`neural_artifacts.py` checkpoint binds the original model/initialization, data,
settings, dtype, target layout, moments and step count before publishing a
restored immutable state. It has no owned stochastic/data-position state.
Point exports use the ordinary bundle owner; conjugate learning is separate.
`amortization.py` learns an affine map of declared polynomial observation
features into selected Gaussian coordinates. One certified reference fixes
the chart for every target and proposal. It preserves all other message
arenas, parameters, observations and masks, checks proper candidate beliefs
and local updates, and delegates final root certification to `Engine.run`.
Its versioned artifact contains the feature and coordinate schemas,
normalizers, trained output layer and numeric reference. Host proposal
admission wraps a JAX/vmap-compatible recognition map. No particles or
importance-weight semantics are implied.
The dimensionless Gaussian chart uses unit residual weights;
initially satisfied equations do not acquire artificially large weights.
Failed auxiliary proposals clear their acceleration history before any
least-squares solve. The solver certifies finite surrogate change and full
fixed-point residual, and reports rejected trials and exhausted budgets.

`ObjectiveLedger.metadata`, exposed through `Engine.objective_metadata`, labels
each Gaussian node's energy convention; `Engine.objective_contract` labels
the whole energy as approximate when adaptive terms are present. These terms claim only
frozen-coefficient stationarity and no established nonlinear evidence bound.
Node readouts carry `proper`, method-independent moment fields, and local
failure codes. The estimator counts persistent `theta` and `W` alongside all
Gaussian arena arrays; coefficients and solver workspace are temporary.
Persistent storage is linear in factor count and quadratic in incident
Gaussian dimension, plus the declared mean parameter vectors. Existing XLA
cost-analysis/calibration limitations remain separate from exact byte counts.
`test_nonlinear_rules`, `test_nonlinear_schema`, and `test_nonlinear_engine`
cover the local, transport, and solver contracts. See DERIVATIONS D13.

`examples/cstr_planning.py` owns the shared reconstructed reactor mean and
source-model builder; the investigation wrapper keeps the original wide-prior
inputs. The builder returns a `Template`, external arrays and separate DATA
bindings. Its `FunctionSpec` names a locally installed trusted implementation;
`install_mean()` must precede `load_bundle()`, which resolves and compiles it.
No callback or compiled arena is serialized. The explicitly declared narrow
prior, current observations and two-step topology are a new finite-physics
candidate, not a reconstruction of missing incident settings. Integration
tests use the solver's frozen chart and actual reconstructed update/energy,
independent dense affine conditioning and DOP853 integration of solved cavity
point clouds. `test_cstr_envelope.py` carries the declared dtype/schedule/noise
checks; long grids and warm-start solves are opt-in slow tests. Approximation,
clipping and tested inputs belong to the nonlinear scope entry in LIMITATIONS.

`ParameterSpec` supplies serialized shape inference and optional writable
packed-row metadata. The packer declares every output key; the compiler
checks keys, shapes and member axes. Existing built-ins keep their bare
group-name parameter addresses and transition-table axis order. External
keys normally occupy `group:key` addresses. Nonlinear/joint packs can omit
direct-write addresses and reconstruct through compilation. Internal plan
aliases and duplicate parameter addresses are rejected before runtime values
can be overwritten. Declared covariance parameters use the named-write
validator in their source dtype before the compiler widens them for packing.
The declared
log-potential accessor owns ordinary discrete support checks, BP joint
beliefs and decoded assignment scoring. Max-product does not report BFE.

`runtime_types.py` owns pure State, result and termination-code declarations.
`engine.py` preserves its existing public type exports, and `outer.py`
re-exports the same `OuterTerminationReason` enum. This leaf imports no engine
or numerical solver. Field schemas, enum values and the top-level facade's
export list are unchanged; checkpoint data remains arrays and explicit metadata,
not serialized Python classes.

`iteration_types.py` defines the internal `IterationOutcome`, a typed reason
and fixed-shape `StepFacts`/`TerminationFacts` array records. An unchecked
finite/support predicate is distinct from a false predicate. Outcome traces
are immutable host arrays that retain Python-float precision even when JAX
x64 is disabled; the public boundary converts them to Python tuples.

`compiled_iteration.py` runs deterministic flooding, colored and mixed
schedules on device. Engine supplies the scheduled sweep, optional forest
prime and belief-energy kernel. Each soft or hard phase uses a `lax.while_loop`.
Its carry records the current messages, performed count, last defined energy,
residual, local failure and bounded delta/energy traces. The initial finite
and exact-support checks precede priming. Hardening begins with a fresh energy
comparison. At max-product stationarity, the public decoded-assignment objective
certifies each stationary phase on the host. This preserves NumPy's tie handling
when a rounded probability decides feasibility. `iteration.py` handles functional
updates and supplies the host reference used in parity tests.

`run_results.py` is the public status/result authority for all three run
strategies. Its `finalize_iteration`, `finalize_exact` and `finalize_outer`
functions validate their distinct terminal evidence and construct `RunResult`.
Ordinary initial rejection retains `NOT_RUN`, including in explicit
legacy-Picard GFE calls; valid zero-budget and later Picard results retain
their `LEGACY_PICARD` tag.
`test_iteration.py` protects the owner boundary, immutable/precision-preserving
traces, transformable facts and shared finalization; existing family and
failure tests remain the numerical authorities.

`exact_strategy.py:ExactRunStrategy` consumes only the fused exact schedule
unit, objective mode, finite-state predicate and objective callback. It returns
`ExactOutcome`: a logical execution count, immutable host traces and certificate
facts. Exact support rejection after propagation counts one execution even
though its delta trace is empty. A structural certificate can prove convergence
with `tol=None`; outer control intentionally retains its different meaning.

`outer_strategy.py:OuterTrustRegionStrategy` owns soft/hard phase budgets,
functional-coordinate cadence and accumulated solve diagnostics. It receives
`OuterStructure` (edges, shared-goal plans and segment offsets, without arena
parameters), hardening rows, eliminated slots, current schedule handles and
check/ledger/functional callbacks. It returns `OuterOutcome`, not a public
status. `outer.py` owns host trust-region control; `outer_chart.py` owns chart
geometry, `outer_coordinates.py` owns grouped compiled coordinate conversion,
and `outer_trust.py` owns compiled trust steps and root diagnostics.
For sum-product graphs with fixed categorical sensors, registered BP bindings
provide fixed-support sensitivity bounds. Exact Gaussian forest bindings can
participate when their slots have been eliminated. The certificate checks sensor parameters,
support and numerical bounds described in D7.6. Both controllers can then
return a candidate root without requesting an outer derivative kernel.
Other charts continue through the matrix-free root diagnostic.

The optional `compiled_trust_region` controller yields at fixed-chart phase
boundaries. `outer_batch.py` groups requests for the same kernel and returns
each reply to its originating solve. `outer_candidate.py` advances bounded
damped candidates. `outer_fixed.py` carries each member's accepted point,
radius, six-point acceleration history and work counters through a device
loop using the same matrix-free trust steps. Feasibility is invariant while
all reconstructed discrete supports and parameters stay fixed. A change
hands control back to the existing host policy, along with the last accepted
state and history. Support discovery, hardening and terminal certification
stay with that policy. The host rechecks the undamped map and ledger before
reporting a root. Group width and trace-buffer shape specialize JAX compilation.

`outer_kernels.py:OuterKernelProvider` owns a per-engine lazy derivative cache.
Its keys retain chart support, dtype, coordinate layout/aliases, hard-message
index dtypes/shapes/bytes, and numerical callback identity. Reference metrics
are dynamic `RootContext` leaves, fixed throughout one solve but replaceable
between solves without rebuilding a structural kernel. Chart bases,
observations, masks, current parameters and hard values are also passed afresh.
Coordinate programs group compatible vector/precision transforms and retain
only host NumPy metrics on charts, so first-use JIT cannot cache a tracer. The provider
does not capture an Engine; its schedule handles are refreshed through the
facade's existing instrumentation aliases. Cache creation timing and reported
compilation counts measure provider misses, not every JAX executable variant;
the runtime benchmark records both. These trusted process-local callables are
derived runtime artifacts, never serialized model or checkpoint data.

For default `Engine.run`, `directed_chain_plan.py` follows compiled Gaussian
role addresses from the prior to the terminal linear DATA emission. Each
intermediate equality must join exactly one prediction, one linear emission
and one outgoing Taylor transition. Positive noise, a proper prior and finite
local evaluations are runtime conditions. A registered mean supplies the
Jacobian and value at each current filtered input. `directed_chain.py` writes
forward predictions, backward likelihoods, equality cavities and predictive
DATA slots into the ordinary state. A partially observed state can carry
singular likelihood information on the backward pass.

`directed_chain_certificate.py` recomputes a synchronous map from the
candidate's actual slots, checks local joint propriety, and assembles all
node energies and interior-edge entropies at both the candidate and its raw
successor. It also checks the independent sequential Gaussian innovation
cost. Before reporting convergence the engine applies its compiled public
step to the same candidate, measures the scaled natural-coordinate residual,
and evaluates the production ledger on the candidate and that successor.
Both ledger values must agree with the innovation cost within tolerance and
with each other. The reported residual and energy come from this execution
check. A rejected numerical certificate costs one iteration. With budget
remaining, the coupled solver starts from the caller's original state.
`RunResult.directed_attempts` counts the attempt even after fallback.
`Engine.step`, explicit schedules and the fixed-point derivative use their
existing JAX programs. Colony applies the public host run separately to
each adaptive instance. No derived schedule data enters model serialization.

After budgeted startup on the coupled route, `adaptive_proposals.py` compiles bounded
Anderson proposals for Gaussian-only adaptive plans without functional updates.
Every map refreshes nonlinear coefficients in one fixed chart. Least-squares
rank guards affect proposal directions only, never message precisions. Invalid
trials backtrack toward a retained admissible point and never enter history.
Both raw and canonical successor energies must pass the full certificate;
`adaptive_runtime.py` repeats the original host residual/energy/domain checks
before acceptance. Otherwise the retained point enters trust inference with
the remaining budget. Proposal rounds, rejections, traces and map evaluations
are accounted for; at least eight budget units (or one eighth of the budget)
are reserved. Startup failures cannot enter this phase. This is an acceleration
heuristic, not a global convergence or same-basin guarantee.

Trust derivatives reuse the transpose of the linearized residual map. Collinear
candidate families share Jacobian products, and certified roots use diagnostic
gradients without an unnecessary Krylov solve. The objective, stopping criteria
and Gaussian factor formulas are unchanged. Training uses the same dynamic
metric `RootProgram`; its certificate retains canonical successor decoding.

`Engine.fe_breakdown(state)` traces the belief ledger with collection of
per-member terms enabled. Each row carries the owner kind, the compiled
factor/edge name or shared parameter identity, and its contribution in nats.
Rows follow ledger traversal and compiled member order. Scalar scoring and
the readout call the same mathematical kernels. The ordinary scalar route
keeps the original group reduction order. The optional readout compiles on
first use and returns immutable host records for one instance. Goal
Dirichlet parameters and prepared importance-sampled parameters contribute
once per shared owner. Discrete VMP combines the local Dirichlet parameter,
likelihood and parameter-edge terms in one stable region. A proven empty
support short-circuits both routes and appears as a single infinite support
row. Other nonfinite contributions retain their owner. The diagnostic
explains the existing objective. Predicting the value of a new observation
would require a separate calculation for each candidate DATA port.

`ledger.py:ObjectiveLedger` owns the two distinct objective operations.
`free_energy` retains the host checks in their original order: reject
max-product mode, require prepared functional state, reject proven empty
support with infinite FE, then evaluate the raw belief kernel. Engine supplies
its current check/readiness/evaluator handles, preserving instrumentation.
`assignment_energy` receives an already decoded discrete assignment and current
parameters; it neither decodes beliefs nor performs message updates.

`ledger.py:make_belief_energy` supplies the same raw BFE/GFE computation to
fused exact schedules, ordinary and outer convergence checks, and direct JAX
evaluation. `engine._make_bfe` remains a compatibility alias. The raw kernel
does not replace the host support/readiness checks; exact schedules retain
their fused support classification. `ledger_terms.py` gives each existing
specialized local-energy family an explicit adapter. Registered same-arena
terms still use their declared energy callbacks; legacy EF callback lookup
retains its trace-time behavior.

Local additions retain their order. The local GFE adapter recomputes predictive
statistics at the evaluated state, adds one term per shared learned-goal owner,
and adds one KL contribution per fixed functional parameter group. Interior
entropy corrections and P-substituted exclusions keep their compiled ownership
and multiplicity. Discrete delta hardening changes those beliefs; this move
does not add a separate delta energy. Mixture and recurrence approximation
labels, current-instance parameter/observation inputs, and objective formulas
are unchanged. Neither ledger module imports run-control or public agent code.

`readouts/` owns posterior and statistic adapters over current State and typed
read-only structural views. These protocols expose only the needed compiled
plans and addressing methods; Arena implements them without per-call copies.
The shared transport helpers accept the same message, Gaussian and observation
layout protocols, so readouts do not duplicate segment-index arithmetic.

| Readout surface | Owner |
| --- | --- |
| Categorical edge marginals, BP/VMP node beliefs and decoding | `readouts/discrete.py` |
| Predictive information between a categorical query and missing DATA ports | `readouts/sensing.py` |
| Dirichlet parameter/goal beliefs and next-trial prior readout | `readouts/parameters.py` |
| Gaussian marginals, node statistics and mixture predictives | `readouts/gaussian.py` |
| Recurrence pair beliefs and coefficient-learning statistics | `readouts/recurrence.py`, using the existing `cffg.recurrence` algebra |
| Exponential-family edge marginals | `readouts/exponential_family.py` |
| Hybrid GFE diagnostic channels | `readouts/hybrid.py`, using the existing D5 diagnostic rules |
| Optional declared kernel readouts | `readouts/registered.py` |
| Public readout value records and named readout dependencies | `readouts/types.py` |

The sensing readout uses the compiled incidence and port maps to find each
unique path from the query to a sensor. Each factor contributes its potential
and incoming messages from side branches. The two end messages complete the
joint. Summing over the internal categories in log space counts each factor
once. An equality factor carries one shared category across the path. A
component-wide support check accounts for conflicting observations on side
branches even when a failed solver has returned locally uniform messages.
The normalized joint gives the expected reduction in query entropy in nats.

Engine retains its public signatures, docstrings and value-type import aliases.
Its readout methods are delegates, with current public readout callbacks passed
where one readout depends on another. Goal readouts still use
`dirichlet_marginals`; Gaussian/recurrence learning statistics still use
`recurrence_pair_beliefs`; decoding still uses `marginals`. This preserves call
order and instrumentation without capturing an Engine inside a readout owner.
Categorical and Gaussian readout owners accept an ordered subset of names.
They validate the selection before reading numerical state and group work
by cardinality or dimension. Engine and Colony expose the same selection.
The full readout remains the default. Runtime DATA binding precomputes
observation slices per compiled structure, checks the partial input mapping
on the host and batches its updates to the immutable numerical state.

`with_goal_priors` is a state replacement, not a readout. Its implementation now
lives in `StateLifecycle`, retaining the fresh-trial count guard, prior-shape
and positivity checks, dtype conversion and atomic parameter replacement.
Functional diagnostics and epoch coordination remain in `Mu3Lifecycle`; they
are not duplicated by the readout extraction. Engine now only constructs and
connects owners, validates public controls, selects a run strategy and forwards
results. It implements no family rule, schedule algorithm, solver loop or
local objective/readout calculation. Compatibility exports for existing
transport helpers remain available alongside `_make_bfe`.

`lifecycle.py:StateLifecycle` owns initial array construction and DATA-port
binding over the immutable arena. It converts defaults at each call, so the
active JAX precision setting still determines newly initialized dtypes.
Binding returns a replacement State only after every observation succeeds;
`None` keeps the existing categorical-uniform or continuous-mask behavior.
Gaussian validators come from compiled bindings, while EF validator lookup
retains its existing bind-time behavior.

`mu3_lifecycle.py:Mu3Lifecycle` separately owns functional parameter defaults,
particle preparation, readiness checks, moment installation and diagnostics.
It receives immutable functional plans and latent-message indices, not the
arena. Its numerical State view contains only messages and parameters, and
current particle-budget/ESS settings are supplied at each call. Ordinary
models have no functional lifecycle instance. Epoch scoring carries complete
States opaquely through supplied preparation and run callbacks; the run
controller remains the authority for convergence. `Engine` preserves the
public methods as delegates. PRNG split order, parameter keys, observation
masks and checkpoint schemas are unchanged. `test_lifecycle.py` protects these
boundaries, precision/settings timing, atomic binding and epoch failure forwarding.

`execution/registered.py` owns the typed local-update boundary for registered
discrete, Gaussian and exponential-family plans. Flooding, batch stages,
generic registerized scans and fallback scans use these owners, including the
exponential-family equality and observed-message calls. Inputs are local
blocks and selected numeric parameters/observations, never a whole arena or
Engine. Transport retains its existing gather, prefetched carry and scatter.
`ExecutionDelta` is a JAX-compatible immutable record of outgoing blocks and
optional numerical solver facts; absent facts are not a convergence claim.
Exact support stays encoded in the outgoing blocks for downstream checks.
Nonlinear Gaussian updates additionally retain a per-member structured
`failure_reason` beside their existing residual/status. `failure_facts.py`
owns the run-local integer reason/phase record and deterministic reduction
helpers: chronology wins between updates, and stable model-local factor rank
breaks simultaneous failures. Structured reasons require a failed status;
vacuous successful updates are not failures. Non-finite output checks allow
categorical negative infinity as exact zero support, but not as a Gaussian
information coordinate. These auxiliary facts do not change convergence or
derivative calculations.

`gaussian_readiness.py` owns internal, nondifferentiated input-admission metadata:
existing proper Gaussian information, numerically compatible partial information,
or invalid/unresolved information. It never creates moments, changes messages,
or admits an invalid physical function. D13 defines its coordinate scaling,
range checks and numerical-resolution limit; `test_gaussian_readiness.py` checks
the contract. `execution/startup.py` consumes this metadata only through a
binding's optional `admission` capability. It freezes eligibility from every
outgoing site coordinate, carries run-local admission latches and guards each
member's callback with scalar control flow. Sequential batching of the complete
startup step keeps those guards effective under an outer vmap. Ordinary sweep,
energy and differentiated residual semantics stay strict.

`ScheduleProgram.startup` composes this guarded sweep with the ordinary flood
transport or mixed phase/island order. `outer_startup.py` controls one bounded
phase before `OuterTrustRegionStrategy`'s hard/soft trust solves. Every startup
sweep consumes the requested budget; no ledger evaluation or convergence claim
is made while an adaptive input or chart reference is pending. Startup never
reopens in ordinary trust maps or support restarts. Eligibility/latches are not
State fields or checkpoint data: a new run uses the explicit neutral-at-entry
convention, and established outgoing sites cannot be silently replaced.

`execution/failures.py` assigns ranks from all executing plans' serialized
member/prior names, not just parameter-bearing factors. Sweeps, propagation
and exact units append one `FailureFact` to their numerical outputs. Checks
inspect actual outgoing blocks in their destination dtype before scatter,
ignore categorical padding
and distinguish natural-parameter counts from log support. Separately owned
prior blocks retain their own factor names; a non-finite pooled shared-goal
count reports unknown ownership rather than inventing one contributor.
Flooding reduces simultaneous failures by rank, while ordered stages and
scan steps retain their first cause. Exact units distinguish propagation
from certification. Root/adjoint programs exclude these auxiliary facts from
differentiated message coordinates.

Ordinary iteration and Colony retain the first cause plus its logical
iteration in a fixed-shape `FailureAt`, without reading factor-level facts
back to the host each sweep. Exact control retains propagation/certification
facts. Public finalization decodes the record against the Engine's cached
name table once, producing an immutable `RunResult.failure` diagnostic.
Successful results omit it; unsuccessful global checks use explicit generic
reason codes and unknown factor ownership. Initialization and priming use
iteration zero; soft/hard message attempts share one-based numbering, and
functional failure can precede its numbered message attempt. Exact propagation
and certification both belong to iteration one.

Adaptive outer maps return auxiliary facts alongside numerical arrays, residual
and status. `outer_evidence.py` supports legacy numerical triples and translates
terminal attempt numbers through recursive support restarts and phase budgets.
Only terminal host decisions retain a map's evidence. Discovery advancement
expires priming evidence even when it consumes no logical iteration. A failed
current-map evaluation belongs to the next logical attempt; map-call counts
include derivative probes and are never diagnostic iteration numbers.
Reconstruction precedes soft/hard updates and retains its own phase. A failed
shadow or rejected trial cannot contaminate a recovered solve or an ordinary
iteration-budget result. Trust-region collapse retains the selected trial's
fact only if every trial at that step was invalid; otherwise ownership remains
unknown. Controller retries replace the preceding solve's evidence, and public
converged results always omit it. Derivative programs still consume only the
numerical message coordinates, with no provenance latch in traced functions.

Diagnostics are run-local rather than persisted inference state. Functional
agent checkpoint field whitelists and current/legacy versions are unchanged;
restored cached results have `failure=None`, including unsuccessful results.
Their statuses and saved numerical diagnostics remain authoritative. Fresh
runs regain provenance; restore never recomputes it or forces a cached rerun.

`execution/synchronous.py:make_sweep` owns the global synchronous transport.
It gathers every local input from the pre-sweep arrays, collects cross-domain
writes, pools shared-goal predictions once, and applies the existing damping,
log-zero flooring and delta hardening. The full and restricted mixed-phase
sweeps use the same constructor. Local factor calculations and parameter
selection remain with their existing execution owners; current constraint
values still come from `State.params`. `Engine` injects this factory into the
schedule program and contains no synchronous transport implementation.

`schedule.py` derives the deterministic declarative schedule. The independent
`schedule_program.py` owner validates the selected schedule and builds a
frozen `ScheduleProgram` record: flooding/iterative updates, optional priming and
forest reconstruction, directed propagation, and exact certification. The
program consumes the typed `ScheduledExecutors` collection plus the existing
`execution.synchronous.make_sweep` factory and free-energy callback. It owns ordering, damping
composition and transport, not parameter meanings, factor rules, ledger
formulas, outer elimination policy or public termination decisions.
`schedule_contracts.py` names those callable inputs and outputs. They are
trusted host handles, never serialized model or runtime-State data.

For an auto-colored graph, a hard categorical DATA binding can separate a tree
of structural equality nodes from the remaining factors. If removing the
observed hubs leaves a forest, the exact schedule sends evidence outward,
solves that forest, then returns likelihoods to each hub. Each run selects its
schedule from the external slots in the supplied state. Clearing a binding
restores the ordinary schedule. The full sweep still certifies the result.

The host arena owns variable names, member names and readout addresses.
`ArenaTables` packs numerical addresses and failure ranks into a device buffer.
The tight executor uses physical offsets for discrete messages. Its stage
operand contains the selected rows for each batch and the initial register
slots for chain scans. Array shapes, rule bindings and stage widths select
the scheduled program. Flooding and the scalar ledger each use their own
schedule-independent entry point. Scalar and batched iteration pass the same
tables through the loop. The outer solver also receives the chart indices,
support face, hardening indices and current metrics as operands.

With capacity reservation, assembly retains the host's original domains and
member addresses for learning, readout, and serialization. It groups compatible
dense log potentials and fixed GFE channels in domain buckets up to 16 states.
The parameter mapping presents active slices and passes capacity-sized banks
to JAX. Padded factor rows read valid parameters and carry negative failure
ranks. Their writes use discard addresses and the ledger masks their energies.
The GFE simplex solver excludes padded states from its normalization and pins
the gauge on the last real state in both the Newton solve and its derivative.
The outer chart masks unused coordinates and uses the active dimension for
numerical stopping scales.

Reserved directed schedules store a bounded stream of group selectors and
row indices. An instruction fires part of an independent depth or color
class. Tile width accounts for the size of the local dense potential.
`stage_unroll_limit` controls folding of consecutive equal-width batches
in tight execution. Numeric source selectors route chain inputs to a
prefetched message or the appropriate current or previous register.

`execution/transport.py` supplies shared shape-local gathers and scatters.
`execution/scans.py` owns registerized and flat scan execution.
`execution/hmm_scan.py` specializes sum-product stages with one shipped square
matrix group (transition plus DATA emission) and one ternary equality per slice.
It verifies both stage order and the source, role, column and delay of every
input. The recurrence calls the same role-wise matrix reductions and categorical
normalization as ordinary BP. It carries one state vector and writes seven
directed vectors per slice. Failures retain the first step, then the first
element and its lowest failing factor rank. Explicitly supplied executors,
replacement kernels and unsupported wiring use the generic scans.
Registerized scans still prefetch inputs, carry only cross-step local blocks
plus three scalar integer failure fields,
and scatter once after the scan; flat scans remain the fallback. EF parameter
prefetch uses the same selector as flooding. The execution support owner
evaluates factor support from local inputs; the schedule support check combines
it with edge support. Exact certification calls the supplied objective only
where the ledger is defined and returns residual/support facts for run control
to classify. Schedule kinds, fingerprints, numerical formulas and checkpoint
representations are unchanged. The boundary is exercised in
`test_schedule_program.py`; existing chain oracles, trace-reuse and local-carry
checks remain in `test_schedule.py` and the registered-kernel schedule tests.

`execution/cross_domain.py` owns mixture, structured-recurrence and precision
updates; `execution/composites.py` owns Dirichlet parameter edges and fixed,
transition and hybrid GFE composites. Named output records distinguish
categorical, Gaussian, parameter-count and predictive blocks. Parameter
selection lives in `execution/parameters.py`; categorical cavities remain
cavities, while recurrence-drive and precision VMP beliefs are assembled by
their local owners from the supplied edge sides.

The constraint owner accepts explicit numerical threshold/table arguments
selected from `State.params`. Family validation publishes their initial integer
arrays in `Arena.log_params`; `ConstraintPlan` retains only structural metadata
and a family-prefixed `parameter_key`. Updates, free energy, host feasibility
and decoded-assignment scoring all read the current instance's values. No
runtime consumer falls back to another instance's compiled defaults.

`execution/functional.py` separates the existing stationary and fixed-particle
importance calculations. Readiness, base-posterior checks, low-ESS policy and
moment installation belong to `Mu3Lifecycle`; `Engine` installs the returned
parameters in the complete State. Shared-goal contributors are
still pooled once after all local GFE updates and before damping. Objective
terms and their once-only parameter accounting are unchanged. The exact JAX
log-zero predicate lives in `execution/support.py`. Host finiteness and exact
edge/factor support checks live in `runtime_checks.py:StateChecks` and
`state_is_finite`. The checker keeps immutable edge-cardinality buckets and
reads each instance's current parameters; it never uses compiled constraint
defaults in place of runtime values. Public termination classification remains
outside these numerical checks.

`test_execution.py` checks registered local outputs with distinct runtime
inputs under jitted batching and the synchronous owner's dependency boundary.
`test_execution_specialized.py` checks the
explicit owners, preservation of numerical failure facts, and runtime
threshold/table arguments. Existing family tests remain the mathematical
authorities; these tests protect the execution boundary, not a new inference
approximation.

The owners delegate existing discrete/Gaussian mathematics to
`kernel_runtime.py`, which also retains the node-ledger/readout calls. It never
regathers the global arena; scan carry and persistent flat layout remain unchanged.
Outgoing-message, node-energy and potential shapes are checked by abstract
JAX evaluation during `compile_template`, after host grouping and packing;
no callback receives concrete values in this check. Structural registration
and serialization do not import numerical rules. External implementation
fixtures and independent enumeration live in `test_discrete_kernels.py`.
The Gaussian extension fixture uses three unequal roles and a conditioned
middle role; covariance-conditioning/KL oracles and custom conditioned scan
tests live in `test_gaussian_kernels.py` and `test_gaussian_kernel_schedules.py`.

Structural equality, Dirichlet parameter-edge plans, hard constraints and
GFE composites retain their separate plans. Multi-arena hybrid registration
remains outside the registration foundation, as do new nonlinear Gaussian
rules. The compiler and execution extractions preserve those explicit owners.

Compatibility policy (AC6, pre-1.0): the Python registration API
(`register_kernel`, the `FactorKernel` field set) is internal-unstable and
may change in minor releases while built-ins migrate. The serialized surface
— factor type names, the `kernels` manifest keys, and the loud-failure
guarantee — is stable from the first release that writes it. External
kernels must use their own impl-id namespace (`cffg.` is reserved) and bump
MAJOR whenever message/energy semantics or the parameter schema change.

#### Bounded factor extension paths

The public compiler and Engine are orchestration boundaries, not places to add
factor-type branches. A new ordinary factor using an existing discrete, Gaussian
or EF representation registers its declaration and callbacks in its own module.
Registration is a supported extension *path*, not a stable pre-1.0 Python API and
not permission to substitute a different variational rule for the same storage.

The matrix below names semantic owners. Shared source loading, assembly and
transport consume their declarations; those consumers do not rediscover which
factor a plan represents. A specialized plan is an explicit representation of
cross-domain, composite or structural semantics, never a fallback for an unknown
type. Unknown types fail admission.

| Extension class | Classification and structural lowering | Local execution | Objective and public readout |
| --- | --- | --- | --- |
| Ordinary discrete | `registered/capabilities.py` admits the declared modes; `registered/lowering.py` builds groups from `DiscreteBinding` | `execution/registered.execute_discrete` → `kernel_runtime.discrete_message` → selected BP/VMP callback | `kernel_runtime.discrete_energy` and the declared potential, assembled by `ledger`; `readouts/discrete.py` and `readouts/registered.py` |
| Ordinary Gaussian | Same registered owners, using `GaussianBinding` and its declared conditioned role | `execution/registered.execute_gaussian` → `kernel_runtime.gaussian_message` → binding callback | `kernel_runtime.gaussian_energy`, assembled by `ledger_terms.gaussian_energy`; binding statistics/readout through `readouts/gaussian.py` and `readouts/registered.py` |
| Scalar EF | Same registered owners, using `EFBinding` and edge-family pins | `execution/registered.execute_ef` → registered message callback; the legacy EF lookup timing is retained | Registered energy through `ledger_terms.ef_energy`; `readouts/exponential_family.py` and `readouts/registered.py` |
| Multi-arena `recurrence_link` | `specialized/discovery.py` claims the factor; `specialized/mixed.lower_recurrence` completes it with ordinary BP membership | `execution/cross_domain.execute_recurrence` → existing structured-recurrence rule | `ledger_terms.recurrence_energy`; `readouts/recurrence.py` uses the existing pair/statistic mathematics |
| Hybrid P-substitution composite | `specialized/discovery.py` claims mixture + facing goal; `specialized/composites.lower_hybrid_gfe` builds the composite | `execution/composites.execute_hybrid_gfe` → existing prior/linear hybrid-GFE rule | `ledger_terms.hybrid_gfe_energy`; `readouts/hybrid.py` reports the existing diagnostics |
| Hard constraint (`exactly_k` representative) | `specialized/discovery.py` admits the structural family; `specialized/constraints.lower_constraints` owns its draft and `resolve_constraint` validates its payload | `execution/constraints.execute_constraint` selects the existing combinatorial message rule | `ledger_terms.add_constraint_terms` selects the BFE term; `ledger.constraint_satisfied` scores a decoded assignment. Ordinary discrete posterior/decode needs no separate constraint readout. |

For specialized rows, classification and lowering are two explicit stages with
one owner each. `specialized/__init__.py` joins them into `CompositeOwnership`;
`assembly_checks.py` verifies this declaration instead of repeating classification.
Runtime parameter selection belongs to `execution/parameters.py`; flat and mixed
sweeps transport its values through `execution/synchronous.py`. Registered
directed schedules use the same local executors through `ScheduledExecutors`.

| Extension class | Accepted inference meaning; what the representation does **not** enable |
| --- | --- |
| Discrete | BP cavities with declared sum/max semirings; optional mean-field VMP consumes both-sided beliefs and supports sum mode only. Max uses the declared potential for assignment scoring, not BFE. No automatic P-substitution or moment matching. |
| Gaussian | Ordinary information-form BP, optionally conditioning one declared DATA role; sum mode. Declared Gaussian first/second-moment endpoints are exact for prior/linear bindings. No Gaussian mean-field, arbitrary nonlinear projection, or P-substitution supplied by registration. |
| EF | Declared conjugate natural-parameter messages and observation contract; shipped adapters use sum-mode BP. Capability admission uses the binding's declared constraints; adding a declaration alone cannot supply a missing rule or projection. |
| Recurrence | Existing categorical source/destination pair region and Gaussian drive belief, in sum mode; the D9 structured recurrence approximation and supported topology boundaries remain in force. No P-substitution on the recurrence factor. |
| Hybrid P-substitution | Existing fixed-goal exterior mixture prior/linear composite with an explicitly substituted output, in sum mode. Interior, arbitrary nonlinear and Gaussian-only variants are unsupported. |
| Hard constraint | Existing finite-domain support factor with sum/max reductions; no registered VMP/GFE callback is inferred. Delta hardening is a separate form-constraint mechanism, not this factor's energy. |

The following are review surfaces, not a demand to edit every listed consumer.
For an extension staying within an existing contract, verify the consumer and
reuse it. Change it only when the new declaration actually requires new behavior.

| Surface | Same-arena registration | Recurrence / hybrid composite / hard constraint |
| --- | --- | --- |
| Declarations and validation | External `FactorType` + binding; registry capability/role validation. No new entry in central type-name maps. | Explicit specialized discovery/lowering; change core declarations only for genuinely new serialized structure. |
| Initializer shape | `ParameterSpec` receives role sizes; `registered/requirements.py` declares source shapes. EF retains its existing scalar-prior fallback. | Family-owned shape intent in `specialized/discovery.py`; payload recipes in the lowerer. Hard-constraint threshold/table validation remains with `specialized/constraints.py`. |
| Arrays, files and precedence | `resolution/sources.py`: explicit array override → existing file → initializer; registered packer sees the complete resolved mapping. | Same source owner and precedence; `specialized/packing.py` or constraint validator interprets the family payload. No resolver factor-name branch. |
| Named parameter writes | `ParameterSpec` key/transform declarations → `registered/requirements.py` → `resolution/addresses.py` → `params.py`. A nonlinear pack without a direct-write declaration must recompile raw blobs. | Family declarations supply the same address resolver. Constraint numerical payloads live in each `State.params`; specialized learning-only carriers are not ordinary writable factor rows. |
| Learning addresses and statistics | Existing learning-family compatibility still applies; binding statistics do not create a new learning family. EF conjugate adapters are distinct from declared `LearnableSpec` families. | Recurrence uses its existing Pólya–Gamma weight statistics/addresses. The fixed-goal hybrid representative and hard-constraint representative have no learned parameter owner; new learning behavior needs its own derivation and address contract. |
| Objectives and ownership | One registered factor term, plus existing edge-entropy correction. Assignment potential is a distinct max capability. | Recurrence owns its pair-region term; hybrid absorbs its goal and excludes the substituted output entropy; constraint contributes once. The ownership map below identifies shared-parameter overlays. |
| Flooding and scheduling | Shared registered executors; `schedule.py` classifies topology and `schedule_program.py` transports local blocks. Keep direct/flat/registerized paths on one callback. | Explicit synchronous owners also serve the iterative phase of mixed schedules. These representatives are not automatically directed BP scan nodes. |
| Colony | Deterministic distinct-input instances share compiled structure; current arrays and active masks remain per instance. Exercise invalid/stopped-neighbor isolation. | The same deterministic batching contract applies. Functional mu3 uses an explicit key and fixed particles per instance; the host runs each stochastic solve and records its own status. |
| Persistent bytes and traces | Exact flat slots and declared parameter arrays; estimator counts State leaves. Existing discrete/Gaussian scan tests check bounded local carry, one final scatter and unchanged-shape trace reuse. | Multi-arena shapes remain explicit; constraint values are dynamic State leaves. No speedup or corrected XLA cost-analysis claim follows from this matrix; resource-estimator work remains separate. |
| Manifest and reconstruction | `kernels.manifest` stores external `(impl, version)` identities; trusted Python callbacks are installed locally, never serialized. JSON/CFFGZ reconstruct through sources and packers. | Shipped specialized plans reconstruct from the template and data, not a serialized callback or arena. A new serialized feature requires the IR/codec change path; there is no general multi-arena plugin ABI. |
| Checkpoint consumers | Existing runtime-State schemas and `_agent_checkpoint.py` remain the boundary. No schema change is required just for an additional factor under an existing binding; new state/learning fields do require one. | Existing recurrence/hybrid/constraint restoration and supported legacy decoders remain required evidence. `_constraint_checkpoint.py` owns the narrow legacy constraint-data reconstruction; general learning-resume support remains a separate roadmap. |
| Hostile inputs | Required declaration and executable sparse-support, improper-input, float32 and uncomfortable-scale cases. Representation alone never establishes robustness. | Preserve the existing family tests and loud failure statuses. Source ownership checks are numerical N/A: they add no message rule, solver, floor or inference loop. |

Composite ownership remains tied to original graph identities, not equal numeric
values or group names. These are the preservation authorities, not new scientific
validation:

| Plan/overlay | Original factors, exclusions and shared terms | Existing executable authority |
| --- | --- | --- |
| Recurrence | Executes the recurrence factor once; no facing prior/goal absorption and no GFE output exclusion. The pair-region objective remains D9. | `test_structured_recurrence_engine.py`, including fixed-drive chain, schedule parity, support and topology boundaries |
| Hybrid GFE | Executes the emission composite, absorbs its facing Gaussian goal, and excludes the substituted output from ordinary edge entropy. No second mixture plan is published. | `test_specialized.test_hybrid_and_dirichlet_exclusions_keep_their_distinct_meaning`; existing `test_hybrid_gfe.py` rule/engine authorities (D5) |
| Fixed categorical GFE | Absorbs the categorical goal and excludes only the substituted output; transition GFE instead keeps its facing factor and output entropy. | `test_specialized.test_fixed_goals_and_mu3_overlays_have_distinct_ownership` and `test_transition_gfe_retains_facing_factors_and_output_entropy` |
| Dirichlet parameter edge | Absorbs its prior; the carrier is a parameter edge, not a categorical entropy contribution. | `test_compiler_contracts.test_parameter_edges_have_count_slots_not_categorical_entropy` and parameter-edge analytic tests |
| Shared learned goal | One owner per serialized prior blob across shape groups; every contributor appears once. Equal arrays under different blob names stay independent. | `test_shared_goals.py` (D6c), `test_assembly.py` negative ownership cases |
| Functional mu3 | Overlay on GFE factors, not another factor execution. Tied future slices pool functional weights and contribute one shared KL term per parameter group. | `test_mu3.test_multiple_slices_add_functional_weights_and_parameter_ledger_once` (D6b); `test_ledger.py` off-coordinate KL case |
| Hard constraint | One execution and one local constraint energy; current threshold/table values feed updates, feasibility and assignment scoring. | `test_constraint_data.py`, `test_constraint_reconstruction.py`, existing combinatorial enumeration tests |

`test_extension_ownership.py` protects the cross-module boundaries: external
fixture names never appear in production sources, ordinary built-ins do not gain
a second type-selected numerical adapter, specialized rule/energy calls keep their
declared owners, and extracted owners neither import the facades nor form a cycle.
These are targeted regression checks, not a proof against every possible future
implementation. Existing external factor oracles, compiler/engine characterization,
Colony failure-isolation tests, and current/legacy reconstruction tests remain the
behavioral authority. The gate adds no new factor family, inference method,
performance threshold, paper-faithfulness claim or release-readiness promise.

### 2f. In-graph Dirichlet parameter edges (cff-fr5c)

`FactorSpec.param_edges` is executable for `categorical`, `matrix_cat`, and
`transition_mixture` likelihoods under an explicit mean-field constraint.
The parameter edge faces one `dirichlet` prior factor; its schema-1
`VariableSpec.cardinality` is the flattened table size, while the likelihood's
structural cardinalities recover the canonical concentration shape `[K]`,
`[K_out,K_in]`, or `[U,K_out,K_in]`. A missing/improper prior, a shape mismatch,
or an unconstrained latent use is a compile error. Exact BP is intentionally
not approximated: its likelihood-to-table message is a mixture, not
Dirichlet-closed (DERIVATIONS D6a).

The derived `DirichletGroupPlan` reuses flat message storage but keeps
parameter slots out of categorical normalization, support, decoding, and the
ordinary edge-entropy ledger. The two parameter slots pack positive prior
concentrations and nonnegative fractional counts, not `alpha-1`; summing them
recovers the posterior without losing sparse float32 concentrations to
cancellation at one. Structural messages consume `E[log theta]`. Runtime
counts remain derived state, so JSON and `.cffgz` reconstruct the arena solely
from template constraints, `param_edges`, and prior blobs.
`Engine.dirichlet_marginals` exposes concentrations, means, expected logs, and
propriety.

The VFE implementation combines the prior node, likelihood node, and
parameter-edge entropy correction algebraically before evaluating hostile
sparse inputs. At the coordinate update this is the stable beta-function
ratio from D6a; a literal decomposition remains tested on small models. This
conjugate path is the proper base posterior for `mu3(A)`, not a representation
of `mu3` itself.

### 2g. Learned goal parameter edges (cff-gjjk)

A P-substituted goal-observation composite may replace its fixed categorical
goal blob with a `statistic` parameter edge facing a proper Dirichlet prior.
The mean-field bead on the goal and
`goal_uncertainty=dirichlet` on the P-substitution make that coordinate
explicit in serialized structure. `GfePlan` owns each local predictive update
because the categorical goal node and substituted observation edge are absorbed
into one composite; it is not also compiled as an ordinary
`DirichletGroupPlan`. An immutable `GoalParameterPlan` owns the shared goal
coordinate independently of those shape-batched composites.

Each future member emits `n_t=Abar_t zbar_t`. Members whose priors read the
same blob name form one owner across all compatible shape groups and use
`alpha=alpha0+sum_t n_t`; their state message consumes `E[log c]`. Equal numeric
priors with different blob names remain independent. The owner records original
group rows, carrier edges, and prior/count slots; existing `GfePlan.goal_*`
metadata remains a per-group compatibility view, not the pooling authority.
`goal_parameters.py` derives these owners without moving addresses or adding
runtime state. The sweep computes all predictions from pre-sweep counts, pools
each original member once, and copies the result to all carrier slots before
damping. The outer solver charts each shared message side once and broadcasts
trial coordinates to its aliases; aliases are included in the chart cache key.

The complete stable ledger charges the shared parameter term once, not once
per member or shape group. Away from a fixed point it retains the D6c.5
expected-log correction using freshly recomputed predictions, not stored
predictive messages. Global owners enter the schedule fingerprint. No template,
bundle, or checkpoint schema changes are needed: recompilation reconstructs the
owners from existing references. Runtime rollover is
explicit: `goal_prior_updates` reads a converged trial, and
`with_goal_priors` accepts it only on a fresh state. `RollingAgent` stages
planning output and commits it once at `reset_episode`, with current/pending
hyperparameters checkpointed separately.

### 3. Message rule library (`cffg.rules`)

Discrete BP/VMP and EF factors use `FactorKernel` bindings. The discrete
built-in adapters reuse the numerical update and energy functions in this
module; the engine does not dispatch their type-name tables. Specialized
GFE composites have explicit update and ledger functions. The compiled plan
selects among these surfaces:

- **Standard rules**: sum-product (BP) and VMP for `Cat`, `Dir`, `TransitionMixture`
  (the TM node from Part I Appendix C), equality nodes, δ.
- **GFE rules** for the P-substituted goal-observation composite (Part II Fig. 5):
  conjugate Dirichlet message to learned goal statistics,
  softmax/Newton backward state message
  (Corollary 1 form, with a gauge-projected globalized Newton solve), and the
  optional importance-sampled functional log-message to A. The serialized
  `parameter_message=mu3_is_v1` constraint compiles to evaluator identity
  `cffg.mu3_is.v1`; the proper Dirichlet base posterior comes from the
  perception/VMP path. All weights are evaluated in log-space and sampling
  takes an explicit PRNG key.
- **GFE-TM rules** (cff-fk2u, beyond the papers): P-substitution on the
  transition node gives dynamics curiosity — the same Corollary-1 fixed point
  over the joint (state, action) simplex, with the downstream message in the
  goal prior's role. Its substituted interior edge emits the predictive
  cavity (so the two facing messages reconstruct q_w), while its ledger uses
  the node-local objective without the downstream Lagrange coupling. Formal
  derivation + plain-English companion in docs/DERIVATIONS.md D1.
- **Hybrid GFE rules** (D5): P-substitution on a
  `gaussian_mixture(_linear)` output facing a Gaussian goal solves the
  regime-selector fixed point, preserves D3 continuous messages, and reports
  the collapse-entropy optimistic bound plus its exact-channel sandwich.
- **Recurrent hybrid rules** (D9): source-specific stick-breaking transitions
  couple a structured source/destination pair to a Gaussian drive.
  Pólya–Gamma/JJ potentials feed log-space sum-product and pair-derived
  Gaussian information messages under flooding or the mixed schedule. The
  matching pair-region ledger records its conservative VFE bound direction;
  compiler component metadata limits exact-chain claims to acyclic ordinary
  categorical components.
- Every update path has a matching **local free-energy contribution** (average
  energy plus the appropriate entropy terms). `ledger.make_belief_energy` adds those node terms
  and the arena-derived edge-entropy corrections, so the global BFE/GFE follows
  the constrained Bethe ledger rather than a scoring shortcut.

#### 3b. Declared learnables and parameter addresses (`cffg.learn`, cff-x0sv, cff-6tek)

Parameter learning is a declaration, not agent code. A model names its
conjugate posteriors in `Template.learnables`; the compiler resolves each one
against the arena; `cffg.learn.Learnables` holds the hyperparameters and moves
them. Four rules define the contract:

1. **The unit of learning is a blob set, not a factor.** Blobs are how the IR
   already ties parameters — `build_rollout` names one `Bs` on every slice's
   transition, plates name one blob across every copy — so counts from every
   instance sharing a blob accumulate into one posterior. Parameter tying is
   what makes learning transfer across states, so the learnable has to be
   addressed at the thing that is tied. A learnable spans several blobs when
   one parameter is read in several forms (`A`/`Ac`) or when the family is
   joint over several (MNIW over a `gaussian_linear`'s matrix, offset, and
   covariance).

   The compiled form is `Arena.member_of[factor_name] -> MemberAddress`.
   Each frozen member address carries the serialized factor type and one
   frozen `ParameterAddress` per blob-backed role: `(role, blob, key, index,
   transform)`. The transform is `identity`, `probability_to_log`, or
   `covariance_to_precision`. This is a derived runtime index, never serialized.
   It covers the discrete factors, Gaussian priors and linear conditionals,
   Gaussian mixtures, recurrence links, and `gaussian_prec`. Plate expansion
   needs no special case because every grounded factor receives an address.
   `cffg.set_params` validates values in serialized form, fans one blob/role
   write out to every tied runtime row, and updates each stacked array once.
   Synthetic GFE members retain internal learning targets but are not public
   named-write entry points.

2. **Factor type fixes the sufficient statistic; family fixes the update.**
   The registry `cffg.learn.FAMILIES` maps a family name to a `Family`:
   `check` (compile-time admissibility), `stats` (engine readout → statistic),
   `fold` (statistic into hyperparameters), `rollover` (hyperparameters →
   what the rules consume), `raw` (→ what a counts target consumes), `mean`
   (→ the reporting readout), `semantic_identity`, `parameter_forms`, and
   `persistent_parameters` (checked target-role shapes → named persistent
   array schemas). `Dirichlet` serves the discrete vocabulary:
   `categorical` over `[K]`, `matrix_cat` over `[K_out, K_in]`,
   `transition_mixture` over `[U, K', K]`. `NIW` serves only
   `niw/gaussian`; ordinary `MNIW` serves `mniw/gaussian_linear`, including the
   conditioned runtime group used by observed outputs. The rSLDS declares its
   shared emission this way and pools every tied time slice.
   The public `cffg.NIW` and `cffg.MNIW` value objects can also draw joint
   parameters on the host. Each call uses its explicit JAX key to seed a local
   NumPy PCG64 generator and uses the same sampled covariance factor to
   generate its paired conditional mean or regression coefficients. The caller
   owns the keys and the sampled values. D4.2 gives the factorization.
   `component_mniw/gaussian_mixture_linear` adds one MNIW posterior per
   selector state, and `pg_weights/recurrence_link` adds one Gaussian natural-
   parameter posterior per source regime and stick. Precision and EF factors
   have named addresses but no generic conjugate adapter yet.

   Hyperparameters, statistics and rollover outputs are keyed dicts, and a
   family names which engine readout it draws from (`cffg.learn.READOUTS`),
   because a conjugate posterior is not always one array read off one
   readout. An MNIW over a `gaussian_linear` carries four hyperparameters,
   reads conditional means and covariances from `Engine.gaussian_node_stats`,
   and rolls over into three blobs at different shapes. Component MNIW
   receives the same conditional statistics with leading selector axes.
   Each component contributes its soft responsibility exactly once. PG weights instead draw additive `linear` and
   `quadratic` records from `Engine.recurrence_weight_stats`. A `LearnTarget`
   names both the blob it writes and the parameter role that blob fills, which
   routes every multi-parameter write. `Dirichlet` is the degenerate case of
   that contract: one hyperparameter, one statistic, one role.

3. **Sources are perception, targets are everywhere.** Statistics come from
   the readout named by the family: discrete families use
   `Engine.node_beliefs`, while NIW/MNIW and component MNIW use
   `Engine.gaussian_node_stats`; PG weights use
   `Engine.recurrence_weight_stats`. Every eligible tied factor contributes
   one local record; the family pools those records and performs one posterior
   update. A masked conditioned Gaussian-linear output contributes zero
   evidence. An exactly unsupported mixture component likewise contributes
   exact zeros and retains its prior coordinate. GFE composites are write
   targets but never sources: a planning
   graph with parameter uncertainty therefore has zero sources for `A` and
   writes the raw counts α that its novelty term differentiates; the perception
   graph supplies the statistics and writes
   `E[log θ] = ψ(α) − ψ(α₀)`.

   Declared Gaussian NIW updates request the mean and covariance directly with
   `Engine.gaussian_node_stats(state, centered=True)`. The prior binding computes
   these moments before any raw second moment is formed. The default readout
   still supplies raw statistics to callers that request that representation.
   Declared MNIW uses the joint (output, input) mean and the three distinct
   covariance blocks. Conditioned outputs supply only the input covariance.
   The host solves for a coefficient increment relative to the stored prior
   using QR and accumulates squared residuals as derived in D4.2.

   For component MNIW, a float32 coefficient, column-precision or noise-scale
   array keeps its dtype when rounding changes each evidence increment by at
   most √ε relative to that increment (ε is float32 machine epsilon).
   Matrix increments must satisfy the bound in every direction, and the
   stored matrix must remain resolvably positive definite. If the check
   fails, the affected array keeps the float64 result. Counts stay in the
   host update precision. Saving and loading preserve each stored dtype
   and value exactly.

   The `component_niw` family reads centered per-component moments from
   `gaussian_mixture`. It shares the existing declared-learning transaction,
   rollover and bundle machinery. The batched mixed-data API in
   `mixed_learning.py` performs a caller-driven update between observations.
   Its Gaussian block and categorical heads share one responsibility matrix.
   A component with zero mass keeps its parameters. The update returns the
   input bank on numerical failure. Versioned host snapshots preserve the
   component axis, categorical head order, precision and occupancy mask.
   These arrays describe a finite bank whose semantic fields and category
   order are supplied by the model. Compact mixed snapshots save the rounded
   parameters; exact snapshots also save the corrections carried into the
   next update. Public mixed scoring and updating select arithmetic from the
   bank pytree's type at trace time. `MixedBank.as_rounded()` projects to the
   seven primary fields of `RoundedBank`. Its update follows the single-word
   weighted NIW and categorical operations, with the same masking and validity
   checks on those fields. `RoundedBank.as_compensated()` allocates zero
   residuals. The v2 snapshot represents every bit of a rounded bank, and
   the caller selects the arithmetic by choosing the bank class at restore.
   The component lifecycle v2 envelope holds compact v2 mixed
   records for its reset prior and posterior. The optional exact lifecycle v1
   envelope retains the original pair of v3 mixed records. Both codecs validate
   identity metadata and require dormant parameters to match the reset prior.
   Device-to-host conversion uses the exact codec. Compiled component merges
   subtract the donor's reset statistics in receiver-centered coordinates.
   When both donor mean words equal their prior words, the shared Gaussian
   moments use the excess count directly. A host-boundary retry on
   `NUMERICAL_RANGE` transfers three selected rows for rational arithmetic,
   validates the rounded posterior, and updates the two slots on device.
   The caller scores the resulting candidate before adopting it.

   `finite_hypotheses.FiniteHypotheses` updates a categorical distribution
   over fixed parameter vectors. Its conditional template attaches a DATA
   equality tap to a Gaussian prediction. Given a reading, only the
   normalized Gaussian point density contributes to that template's ledger.
   The facade evaluates that same node energy across candidates and readings.
   With previous normalized log weights `w` and a row of log likelihoods
   `l`, the increment is `z = logsumexp(w + l)` and the new log weights are
   `w + l - z`. Removing common offsets before addition preserves prior odds.
   A missing row contributes zero log evidence. The host commits the whole
   batch after validation. A versioned numeric checkpoint binds the conditional
   template, candidate order, covariance, reset prior, posterior, support,
   number of observed readings and accumulated log evidence.

   `static_parameter_particles.StaticParameterParticles` owns the bounded
   continuous beta–Gaussian target in D6d. A compiled vectorized call
   evaluates the registered mean with each physical parameter and uses the
   same observed Gaussian density as the finite bank. The host owns the
   normalized log weights, evidence, stratified ancestry, and transaction.
   The fixed Metropolis kernel runs on both ESS branches and replays applied
   inputs and readings in chronological order. The replay uses dynamic length
   inside a geometrically growing history buffer so each new reading can
   reuse the compiled kernel. The versioned numeric checkpoint binds the
   registered implementation and exact version, prior, covariance, precision,
   policy, history, and transformed carry. The callback and compiled kernel
   are reconstructed locally.

   Frame-local appearance regression is owned by `frame_regression.py`.
   `score_pixels` evaluates the expected log likelihood for each pixel
   under each occupied slot. `fit_frame` takes one immutable regression prior,
   one Gaussian design belief per slot and fractional pixel assignments.
   The caller owns slot growth, coordinate iteration and reuse of the prior.

   The spatial experiment in `experiments/axiom_spatial.py` alternates a
   per-pixel assignment with the Gaussian position update from all pixels
   assigned to a slot. The motion prediction can initialize the iterate;
   its separately supplied Gaussian prior appears once per coordinate fit.
   Absolute likelihood and assignment probability have distinct outputs.
   `experiments/axiom_slots.py` owns the raw-frame encoding, seeded
   appearance and position initialization, and worst-pixel growth. On each
   attempted birth it records the forced pixel and previously unoccupied
   slot. Accepted frames return their assignments and inferred positions.
   The tracker reads the appearance transform at the position mean and the
   inverse expected observation precision for each output channel.

   In the AXIOM experiment, `axiom_evidence.release_view` derives the
   scale used by the release to score Gaussian evidence. Its explicit
   normalized diagonal and off-diagonal cutoffs can change a birth decision.
   Updates and resets use the original sufficient statistics. Unmasked
   reduction queries may separately expose seeded virgin components. Scoring
   uses a shared covariance repair across the full bank. Synthetic observation
   draws use the unshifted projection and repair their sampled covariance.

   Every 500 real actions, the experiment can call
   `experiments.axiom_reduction.reduce_interactions` to draw synthetic
   records and append them to its retained sample. It evaluates proposed
   merges sequentially on that same sample. Context selects a component
   across the whole bank. Exposure determines whether its predicted reward
   and motion switch contribute to the score. A change in the shared
   covariance repair triggers rescoring of the untouched components too.
   Restarting reduction requires its retained sample, random key and action
   count alongside the learned bank.

   `experiments/axiom_observation.py` consumes an RGB frame, the action
   actually applied and its reward. Identity updates receive previous
   appearance from eligible foreground slots. The interaction learner sees
   that previous scene with its freshly inferred identities and the motion
   switch observed in the transition. A reset frame can update perception
   while retaining learned dynamics and the real action count. An invalid
   observation keeps the previous scene and clears the learning receipts.

   `rollout_planning.sample_action_sequences` executes an immutable parameter
   snapshot on action sequences. Each policy, sample and time index gets a
   stable random key. The AXIOM experiment owns its independent object
   prediction kernel, proposal refit and scoring function. Its reward and
   count-based novelty are reported separately. This path advances imagined
   states and leaves the learned posterior available for real observations.

   The AXIOM experiment uses `experiments/axiom_tracking.py` to carry observed
   slot descriptors and their covariances between frames. Pixel winners determine
   visibility. Summed soft assignments determine foreground. The identity write
   mask selects previously visible slots using the current foreground mask.
   Motion and interaction writes use the current tracking mask. An observation
   with learning disabled advances the carry and closes both write masks. The
   scene integrator owns the learned banks and checkpoint envelope.
   `Scene.identity_beliefs()` recomputes a probability for each observed
   slot and type from the carried appearance and identity bank. Hidden slots
   use their last stored appearance. All unused types share equal probability
   when the bank is empty. Invalid evidence yields zero rows and a false
   validity flag. Reading the probabilities takes no learning step.

   Reading is not evidence, so a learnable may restrict which instances
   supply statistics: `LearnableSpec.sources` is `None` for every reader, a
   tuple for exactly those, and an empty tuple for none. Habits are the case
   that needs all three. The prior applies at every step of the horizon, so
   every planning slice reads it, and none of them is evidence — the planning
   window declares an empty restriction and learns nothing from what it
   merely considered. The perception slice branches its control edge through
   an equality node so the habit prior sits beside the clamped action, which
   makes the node belief there a one-hot on the executed control.

4. **Exactness is documented per family, because the FE ledger depends on it.**
   Dirichlet on a BP group is exact conjugacy: the node belief at a discrete
   factor on a tree is the exact posterior over that factor's variables. On a
   VMP (mean-field) group it is the standard mean-field conjugate update, not
   an exact one — the belief is a product of edge marginals, so the update
   integrates against a factorized measure. Rollover always writes
   E[log θ], the mean-field-consistent point (Part II §5), never log E[θ].

   NIW/MNIW and component MNIW integrate the converged Gaussian node belief
   against the conjugate sufficient statistics in DERIVATIONS D4. Their
   inference rollover writes inverse expected precision, `Psi / nu`, not the
   posterior-mean covariance used by the reporting API. PG weights integrate
   the factor-local D9 pair's Pólya–Gamma statistics and roll their Gaussian
   posterior mean into point weights and offsets. Every posterior remains
   outside JIT; inference in the next run consumes point parameters rather
   than joint parameter uncertainty.

   Declared `sqrt_mniw` and `component_sqrt_mniw` use the same centered
   Gaussian readouts and point rollovers. Each has its own family identity
   and stores the canonical upper QR root under `lam_root` with the same
   square shape as a dense column precision. Root validation equilibrates
   the columns and checks numerical rank at the root's stored dtype. The
   centered fold fits in float64 and retains a float64 root. Dense readout
   checks the rounded Gram in correlation units and tests its Cholesky
   factor against the original root. The relative quadratic-form error
   budget is the square root of the stored dtype epsilon. Joint sampling
   solves with that root. The standard rSLDS model uses its original dense
   families.

Cadence is deliberately not part of `LearnableSpec`. `Learnables` keeps a
read-only validated copy of every initial prior. `accumulate(engine, result)`
starts from the current posterior and adds a distinct trial;
`replace(engine, result)` starts from that immutable prior and recomputes one
sequence coordinate. Both require a status-bearing, converged `RunResult`,
accept an `only` name filter, pool tied sources, validate all selected
posteriors in temporary storage, and commit atomically. `write` is likewise
atomic across selected role-bearing targets.

`LearnableSpec.semantic_identity` is serialized under learning schema `1`
and participates in the structure hash. It identifies both the posterior
update and sufficient-statistic meaning. Built-in identities are
`cffg.learning.dirichlet/1.0.0`, `cffg.learning.niw/1.0.0`,
`cffg.learning.mniw/1.0.0`, `cffg.learning.component-mniw/1.0.0`, and
`cffg.recurrence.d9-structured-pair/1.0.0`. New Python declarations select
these defaults. An unknown identity is rejected on JSON loading, validation,
or compilation; numeric prior, posterior, and point values remain outside
the structure hash. Scoping transports the identity unchanged, and compiling
reconstructs its resolved descriptor from the scoped declarations.
Plate expansion uses row-major copy numbers, with the last coordinate varying
fastest. `PlateGrid` computes a coordinate, copy number or chain neighbor
from the dimensions and integer strides. Expansion and per-copy parameter
binding stream coordinates in that same order. The shape must fit a signed
64-bit copy count before expansion or compilation begins.

The serialized `PlateSpec` declares the dimensions, fragment and wiring.
After validating that source, the compiler resolves the inner fragment’s
Chain aliases and Broadcast equality addresses once, then binds them in each
enclosing copy. It lays out slots in the same lexical order as the public
expansion and checks the generated addresses against the slot tables before
packing numerical parameters and assembling the arena. Loading the model
rebuilds these tables from its declarations. Copies share their fragment's
domain and constraint declarations until the compiler assigns concrete
addresses. Priming, energy accounting, status and learning use the existing
compiled factor groups. A cached Colony spawn reuses these addresses and
resolves the caller's current blob values and paths. A registered third-party
packer or configuration callback can inspect concrete `Template` and
`FactorSpec` objects. The compiler reconstructs those callback arguments
when the model uses such an extension.

Within a nested plate, an inner tied blob and its posterior belong to
the enclosing copy. A direct declaration of that blob on the enclosing
fragment applies the enclosing plate's tying rule. A private inner owner
has all enclosing plate names and coordinates in its identity. On disk,
`{index}` addresses the full numeric coordinate of a private source file.
A nested bundle records `{index:0}`, `{index:1}`, and subsequent levels
separately so that plate names can appear between coordinates.

The preallocation estimator counts the host once and each fragment by its grid
multiplicity. On an axis of length L and offset k, a Chain makes
`(N // L) * max(L - k, 0)` connections, each consuming two ports and one edge.
Broadcast ties N copies to a hub with N−1 ternary equality factors and N−1
additional edges, replacing N exposed ports with one. N=1 is a rename.
Enclosing copy counts multiply these topology changes. An outer bond to a
generated child port resolves through its explicit coordinates to the leaf's
domain. If it consumes a Gaussian DATA port, only the affected members move
from the conditioned parameter group to the ordinary group.

Logical source shapes and ownership determine the source inventory.
Each source name moves outward through its enclosing plate scopes. Private
owners use the indexed namespace and multiply the owner count. A source
introduced by a child also becomes private to each enclosing copy unless it
matches a direct enclosing declaration. Shared sources are deduplicated
after scoping. The
compiled parameter inventory uses the native packer's per-member row shape
and its actual group address. Its keys and arena names match
`resource_analysis.state_storage`. The estimator refuses a replacement
registration even if it reuses a native factor name. Size-dependent packers
can legally change trailing dimensions after reading the numerical sources.

Scoping prefixes the plate key and records the enclosing `PlateSpec.shared_scope`.
Fragment names, wiring rules, initializer specs, file paths and per-copy source
restrictions stay local. Grounding puts tied blobs and their posterior owners
under the shared scope, private owners under the plate key and copy index, and
Broadcast hubs under the plate key. A disjoint merge preserves each declaration.
When another operand declares names under a plate prefix, merge checks generated
names by grounding the union before returning the compact result.

Template JSON uses version `1.1` when a plate carries a nonempty shared scope.
Schema-1 readers reject that version before loading it. Unscoped declarations
retain their schema-1 bytes and hashes. Serialize `expand_plates(model)` to
give an older reader the equivalent flat model. Bundle schema 2 includes the
compact template and encodes each expanded owner in its own archive path.

`cffg.learning_schema.PersistentStateDescriptor`, returned by
`Learnables.persistent_descriptors()`, binds each learnable's name, family,
factor type, semantic identity, statistic sources, and logical parameter
targets (factor, blob, role, consumption form, layout, transform). Each named
immutable-prior and current-posterior array has a hyperparameter key, shape,
canonical NumPy dtype spelling (`dtype.str`), and SHA-256 of C-order bytes.
Array names encode each scoped owner and key independently; empty, dot,
parent, backslash, and control-character scopes are rejected. Group keys and
arena indices are derived addresses and never enter this descriptor.
The family owns required keys and shapes; generic validation checks complete
schemas, duplicate keys, compatible roles/forms, and floating dtypes without
casting. All five registered families implement the contract.
`resolution/addresses.py:resolve_learnables` checks this schema after parameter
addresses are resolved and before arena assembly. It retains the logical reader
name and semantic identity in `LearnTarget` and `LearnPlan`; the compiler facade
does not duplicate learning resolution.

`state_dict()` keeps the independently encoded `v2:` posterior keys and adds
`__cffg_learning_manifest__`, a scalar Unicode JSON inventory with schema
`1.0.0`. Restoration checks semantic identity, ownership, completeness, exact
dtype/value digests, and family admissibility before mutation. The manifest
describes priors, but this flat checkpoint API still restores only posteriors;
immutable priors remain those supplied by the destination caller. Schema-2
CFFGZ archives instead store and restore both complete states through
`Learnables.from_persistent_state`, preserving source dtypes without coercion.
With `load_state_dict(exact=False)`, the manifest may name a subset of the
destination owners; every supplied descriptor and posterior must still be
complete. `exact=True` additionally requires all destination owners. Arrays
without a supplied descriptor are rejected, and untouched owners retain their
current posteriors. Both modes stage validation before committing any changes.

Unversioned declarations and bare/slash/v2 checkpoints for the four unchanged
nonrecurrence families migrate deterministically. Complete multi-array state
is required. Historical agent structure hashes are accepted only for those
unchanged identities. Alpha CFFGZ loading accepts only the current bundle
schema, including its complete learning descriptors and arrays. Older bundle
versions are rejected; checkpoint migration has its own version contract.
Standalone unversioned recurrence JSON remains rejected. Legacy recurrence-only
checkpoint manifests retain their D9 identity/ownership/digest checks; D8 and
unidentified recurrence posteriors cannot migrate. `hyperparameter_snapshot()`
is numeric diagnostic output, not a recurrence checkpoint. The
model/runtime interface still declares which boundary learnable is
episode-scale because that choice determines rollover semantics, not merely
update frequency.

`RollingAgent.checkpoint` namespaces every entry from `Learnables.state_dict`,
including the generic manifest. Its inventory decoder also accepts historical
envelopes without that field, then delegates learning migration and complete
state validation to `Learnables` before committing any agent state.

#### 3c. Rolling boundary contract (`AgentSpec`, cff-nhxf)

`RollingAgent` consumes only the serialized interface; graph-local conventions
such as `prior`, `u1`, `act1`, `obs1`, `zm1`, `d`, and `e` have no runtime
meaning. Planning and perception templates may use different local names as
long as their bindings agree on logical belief names, state blocks, domains,
factorization, and episode learnables. Core validation resolves every named
variable, factor, port, constraint, blob owner, and learnable before
compilation. Cross-window validation then checks action and rollover domains.

A `BeliefBinding` carries either:

- one categorical joint over all of its named blocks, preserving correlations
  through filtering, checkpointing, and next-window prior injection; or
- one marginal under `factorization=mean_field`, with the binding naming the
  actual `MEAN_FIELD` node constraints in that Template.

This makes boundary approximation part of the CFFG variational family. A
runtime cannot silently replace a correlated `q(z₁,…,zₙ)` by a product of
marginals. Independent blocks may remain separate joint bindings; coupled
blocks use one joint binding or explicit mean-field bindings. Multi-boundary
checkpoints store every belief by its binding name. The legacy `belief` key and
`RollingAgent.belief` view remain exact only for a one-block model.

For the fixed-A binary discrete reference in `test_constraint_flip.py`, replacing
the first slice's planning/P-substitution declaration with action and
observation DATA bindings leaves the named trial variables and generative
factors unchanged. Independent simplex enumeration gives the first action
posterior, exact filtering posterior, carried boundary, and second action
posterior. For each rolled one-step plan, the ordinary tree ledger outside the
goal-observation composite reduces to `-Σ_z q(z) log d_pred(z)`; adding the
local GFE term gives the enumerated planning objective. The paper-shaped mixed
history retains the conditioned past slice, so its whole-graph free energy
exceeds the rolled plan by exactly `-log p(x₁ | u₁, d₀)`. The test checks
that derived offset rather than asserting raw scalar equality. This establishes
the window transformation for that registered matrix-categorical,
joint-boundary case. It does not turn the two immutable templates into a
literal mutable graph or establish the transformation for mean-field,
continuous, hybrid, or hierarchical boundaries.

##### Continuous and hybrid rolling boundaries

`RollingAgent.from_gaussian_bundles` carries **one joint Gaussian** between
a planning template and a one-transition perception template.
`GaussianPlanSpec` and `GaussianFilterSpec` declare affine vector commands
with deterministic mean selection. `HybridPlanSpec` and `HybridFilterSpec`
declare a categorical command that selects a Gaussian transition. The
controller owns its selection RNG and the configured failure policy.

**Model declaration.** Opt in with `agent.version = 2`. Both templates name
the same logical state coordinates in the same order and units. Each binds
them to a single vector-valued `gaussian` prior with named mean and covariance
roles. Perception also names the posterior edge. A committed belief is its
finite mean `(d,)` and full, proper covariance `(d,d)` at the execution
precision. Read the joint with `Engine.gaussian_marginal` and inject both
moments with validated member writes. A state and an inferred disturbance in
the same vector retain their cross-covariance. Reject an improper readout,
overlapping parameter owners or a proposed joint assembled from separate
edges. A missing observation masks the likelihood and carries the proper
prediction. A singular prior or a partly missing vector needs a different
declaration.

| Window | Continuous action | Categorical action selecting Gaussian dynamics |
|---|---|---|
| Plan | Read the posterior mean at declared, ordered indices of one Gaussian edge. The indices can select the current control from an augmented state. Return the raw vector in the declared action coordinates. | Read the normalized first-selector marginal. Use the existing MAP tie rule or seeded categorical sampling. Preserve zero support. |
| Perceive | Declare a controlled affine transition with offset `b + B @ applied`. Name the transition, its fixed base offset and control-matrix blob. Check dimensions and write the effective offset for that transition from the base on every tick. | Bind the executed index to the selector DATA port in the one-step filter. The selected transition acts on the carried Gaussian. The plan's action preferences belong only to the plan. |

The hybrid case models a **known executed switch**. Competing actions in the
plan use the declared Gaussian-mixture moment approximation. A persistent
*hidden* regime would also need its probabilities and conditional state
moments, or a declared approximation across the boundary. For example, two
equiprobable regimes with opposite state means can have the same marginal
Gaussian after interchanging their labels and yield different next
predictions. The first extension rejects such a boundary. Gaussian sampling,
an integrated box-constrained action solve and arbitrary nonlinear command
transforms are outside its scope. A caller can bound or replace the proposal
and pass the physical command back in the model's units.

**One transition.** The v2 public operations are a planning call with a
preview and a separate observation call with the decision tick and applied
command. Start tick `t` with a filtered boundary, including any initial
observation the caller used to construct it. Plan from a copy, with
the declared goal DATA ports bound only to the preview available at `t`.
On success, return a proposal tagged with the tick, inference status and
objective. The caller selects a failure policy. A failed solve or invalid
readout raises with the diagnostic or returns a marked hold of the last
*applied* command. Holding requires an initial command for the first tick.
Planning can advance a selection key and stage a pending decision. Repeating
the call with the same tick and preview returns that decision. A different preview
for an outstanding decision is an error.

Commit `(t, applied, observation_at_t_plus_1)` once. Bind the actual command
and new sensor value, check convergence and the complete boundary, and stage
the declared per-transition learning from that filter result. Planning goals
and model-generated observations supply no learning statistics. A fully
missing sensor tick advances the prediction and skips the learning update.
The filter's bundle supplies the starting learner. A shared planning
declaration must have the same immutable prior and compatible learned parameter
roles and shapes. Affine command injection owns the effective transition offset.
A sensor with independent parameters can learn from the filtered state. In the
hybrid case the transition itself can teach component MNIW because its actual
selector is bound before filtering.
Advance belief, learning, last applied command and tick together. Reject
duplicate or out-of-order feedback. A filter or learning failure leaves the
transition pending for retry with the same evidence. Reset an episode after
resolving any outstanding decision. Reset restores the initial belief and
clears the previous command while retaining the learning history. The legacy categorical episode and learned-goal cadence
continue to use their existing rules.

**Reconstruction and restart.** Store each template and its numeric blobs in
its own `.cffgz`. Each bundle uses that window's learning descriptors, which
can name different sources. Bind the controller checkpoint to both structure
hashes, fixed numeric inputs (including `B`, base and reset priors), immutable
learning priors and execution settings. Use a version-2 controller envelope
with a checked inventory of typed arrays. It stores the joint moments,
current learning state, global and episode ticks, last applied command and
owned RNG state. Between proposal and feedback it also stores the pending
tick, preview identity, proposed command, status and objective/diagnostic.
If the filter or learner failed after valid feedback arrived, the pending
record also binds that feedback to the same tick. The base fixed-affine v2
inventory remains readable and is used for default fixed-affine checkpoints
unless a submitted feedback needs to be saved. The extended v2 inventory
contains a controller mode, typed action and belief arrays, selection RNG,
and versioned learner state.
Resuming this phase returns the recorded decision without drawing again or
repeating an external action. The caller owns the plant, observation stream
and the record of whether a physical command actually ran. Restore validates
the complete record before replacing live state. Compiled arenas and messages
are reconstructed. Unversioned categorical declarations retain their current
encoding and structure hashes, and use the existing checkpoint decoder.
Reading an old checkpoint as a continuous boundary is an error.

**Qualification boundary.** Compare the facade to manually driven Engines
on the same rolled windows, including each window's free energy, and to a
Kalman calculation on the linear case. Use a two-state correlated Gaussian,
a sensor observing only the first coordinate, and an overridden command.
In the hybrid case use two different affine branches, an exact-zero planning
weight and feedback selecting a different branch. Restart in a fresh process
from both windows and the controller checkpoint before and after feedback.
Check the next action, filter, objective, learning update and key progression.
The detailed acceptance cases are in `cff-wdhj`.

An AXIOM agent also needs object identities, visibility and motion history,
generation-tagged component banks, model-reduction samples, and a planning
proposal and previous best action sequence. These affect future decisions
even when the Gaussian moments agree. Their owners need typed, exact
snapshots at the same committed tick, including their own random streams.
An AXIOM episode can compose these records in its own checkpoint. A generic
custom-state extension to `RollingAgent` would need a separate API decision.

#### 3d. Factored rollout lowering (`cffg.models.factored`, cff-b47g)

`build_factored_rollout` is a topology-generic front end over the existing IR,
not a new graph vocabulary. `StateBlockSpec` declares each categorical prior,
transition table, selector coupling, and optional initial/transition
learnable. `CouplingSpec` declares an ordered Cartesian product of block
names; `ObservationSpec` reads one block or one such product. Product
coordinates follow NumPy/C order, with the rightmost declared component
fastest. A product-selected transition's public tensor shape is
`[P₁,...,Pₙ,U,K′,K]`; its stored derived blob flattens only
`[P₁,...,Pₙ,U]` into the ordinary selector axis.

Lowering uses no `FactorType` or compiler special case:

1. each binary product is a deterministic, exact-zero
   `transition_mixture` implementing `out = left * K_right + right`;
2. products of more components form a left-deep chain of those nodes; and
3. every logical net with more than two endpoints becomes the minimum
   balanced tree of ternary equality factors, keeping every materialized
   FFG edge at degree two.

Each block shares its transition parameters across time. For a block selected by
`epistemic_b` and `transition_counts`, future slices read raw Dirichlet counts
via the existing P-substituted transition composite. Perception slices read the
expected-parameter form. Both blobs belong to one declared learnable, and `LearnableSpec.sources` names only past/data-bearing
members. A filter statistic can therefore update the posterior once and the
next planning window writes that update to every tied slice without manual
accumulation.

With a declared `LearnableSpec.change_hazard`, compilation checks the positive
support of every consumed raw-count and probability blob. The two windows
must agree on that face and the hazard. Named parameter writes preserve
the declared face. D1a's bounded carry holds one
concentration per allowed outcome, plus the immutable reset prior.
`changing_learning.py` applies the hazard once per physical update of the
block, including columns with no observed mass. `transition_change.py`
implements the same mean and total-variance projection on host arrays and on
JAX columns. A planning window reads the zero-count forecast from committed
carry. Hypothetical actions supply no statistics. The learned GFE-TM rule and
its node-local energy consume those forecast concentrations through the
existing raw-count address. Checkpoints bind the hazard and immutable reset
prior digest to the owner. Resuming a changing posterior requires that metadata.

The complete host Template, never a fragment or plate, owns `AgentSpec`.
Several block marginals are an explicit mean-field rolling boundary. Each
binding cites a neutral boundary marker: a normalized `matrix_cat` of shape
`[1,K]` facing a singleton categorical. That two-node branch integrates to
one, contributes zero net FE, and changes no marginal; its degenerate VMP bead
is the concrete Template anchor for the serialized boundary projection. It
does not factorize extra within-window beliefs. At rollover, the runtime
therefore carries the declared product of block marginals rather than silently
discarding a joint correlation. Exact joint rollover remains the separate
`BoundaryFactorization.JOINT` representation from §3c.

### 4. Inference VM (`cffg.engine`)

- Schedules (cff-d56d, `cffg.schedule`): the engine builds a schedule from
  the compiled arena instead of always flooding. The factor graph over the
  schedulable arenas (discrete BP, Gaussian, EF conjugate-BP) is
  partitioned into islands, and each model gets the strongest schedule its
  topology admits:
  - two_pass (everything schedulable, all islands forests): factors fire by
    decreasing BFS depth (rooted at a diameter endpoint per component),
    then in reverse. Each directed message is updated O(1) times, so a
    chain costs O(E) instead of flooding's O(E × diameter). One execution
    reaches the BP fixed point; the warm status-bearing run is a single
    fused XLA dispatch (propagation + certification sweep + support flags +
    FE ledger). The certification sweep re-derives every message and its
    elementwise mixed absolute/relative change gates `converged` at a
    dtype-derived threshold. No unrelated block or graph depth can widen
    the certificate, so a stale message can only surface as a non-converged
    status, never as silently wrong marginals.
  - colored (pure BP with cycles): forest islands still run their exact
    pass once; cyclic islands iterate greedy-colored Gauss–Seidel sweeps
    (no two adjacent factors share a color) under the ordinary convergence
    loop — same fixed points as flooding, information travels further per
    sweep.
  - mixed (iterative structures present — vmp beads, GFE composites, hard
    constraints, hybrid mixtures, recurrence links, gaussian_prec): each
    undamped outer map updates the iterative phase synchronously, then
    refreshes the BP islands.
    Forest messages whose conditional solution is unique are eliminated from
    the outer chart and reconstructed by an exact full two-pass; cyclic BP
    messages remain coordinates and advance one colored sweep per map.
    Plans containing GFE composites solve the resulting fixed-point residual
    with the D7 fixed-support, gauge-reduced trust-region method. A bounded
    damped sequence first proposes a common-case root, but can return only
    after the same undamped residual, exact-support, inner-solver, feasibility,
    and FE certificates pass; otherwise the trust controller takes over. Mu3
    skips this phase so its total budget remains available for outer-root and
    particle-moment block alternation.
    Derivative kernels are cached by exact chart support, dtype, layout and
    hardening phase, with solve-fixed continuous metrics, parameters and
    observations as dynamic inputs. Gaussian-only adaptive plans also use
    the bounded, certificate-gated compiled proposal phase described above.
    Other mixed plans retain the ordinary sweep loop and its
    optional damping.
  - flood: retained as an explicit option, and the fallback for δ form
    constraints (whose per-sweep hardening is defined against flooding) and
    models with nothing schedulable. `Schedule.reason` names what forced it.
  Periodic runs of forest rounds compile to a single `lax.scan` whose carry
  holds only the message blocks that cross steps (registerized; chains
  classify automatically), so compile cost is O(1) in chain length and the
  warm kernel has no per-step dispatch. The schedule is a pure function of
  the arena (which is a pure function of the template), so it reconstructs
  deterministically from a serialized bundle; `Schedule.describe()` is the
  stable textual form, and its fingerprint (arena structure hash + content)
  lets the engine reject stale or doctored prebuilt schedules.
- The runtime records a `RunResult` with converged / budget-exhausted /
  diverged / infeasible status, iteration count, FE and message-delta
  traces, and final residual. Mixed-GFE results additionally expose the
  accepted outer residual/merit, merit-gradient norm, trust radius,
  accepted/rejected counts, outer-map/trial/Krylov operation counts, solver
  compilation count, and a machine-readable termination reason. The merit is
  numerical step-acceptance machinery and never enters `ledger.make_belief_energy` or policy
  scoring. GFE convergence requires a root of the complete
  undamped outer map, converged local solves, unchanged exact support, and a
  finite stationary FE ledger; a nonzero stationary merit is exhaustion.
  Max mode uses its message fixed-point residual and validates the decoded
  objective. Non-finite arenas/residuals are divergence, while proven empty
  exact support is infeasible with FE = +∞.
  Ordinary sum-mode Gaussian/EF initialization may start with an undefined ledger while
  proper information propagates, provided state and local updates stay valid.
  This consumes the caller's existing sweep budget. Two finite energies and a
  small message delta are required for convergence; a positive budget ending
  without any finite energy reports `undefined_objective`/divergence. Once the
  ledger becomes finite, a later nonfinite value fails immediately. Zero budget
  remains budget exhaustion. Engine and iterative Colony share this policy;
  no hidden damping/retry loop is layered over hardening, functional updates,
  recurrence fitting, or the separate adaptive/GFE controller. The retained
  hybrid planning fixture pins initialization and the declared approximation's
  partial-goal limitation in `tests/test_hybrid_planning.py`.
  Ordinary Engine and Colony delta reductions preserve NaN from any message
  representation; a finite change in another block cannot hide it. Their
  failed-run traces therefore retain the non-finite change as well as reporting
  divergence. Finite deltas and successful-run stopping rules are unchanged.
  "Proven empty" is decided in log space by exact comparison with the
  reserved `NEG` sentinel, never by exponentiating or applying a magnitude
  threshold. `exp` underflows below about -745, while a threshold merely
  moves the same false-zero boundary: a proper sparse Dirichlet can produce
  any finite negative E[log θ], including values below `NEG`. Edge support
  intersects the two facing messages' support masks before doing log-space
  arithmetic, so one actual `NEG` term remains distinguishable from two
  legitimate small terms. Dirichlet rollover reserves the sentinel bit
  pattern too: if a dtype cast makes a proper E[log θ] exactly equal `NEG`,
  that one value moves one ULP toward zero rather than becoming false
  zero-support.
  On a two-pass schedule there is no sweep budget: one execution either
  certifies (converged, also with `tol=None`) or reports honestly that it
  did not.
- The D7 chart packs supported categorical messages as log ratios, Gaussian
  messages in a fixed initial whitening, and other minimal EF messages in a
  fixed Fisher metric. Exact zeros are absent coordinates. Its residual scale
  is dtype-derived and frozen for one trust solve; a support or hardening
  change rebuilds the chart, while a finite nonroot termination may begin a
  new solve with a newly frozen scale. Hard δ support is selected once per
  hard phase rather than changing inside a trust model; multiple δ variables
  activate in deterministic sequential phases so later decisions condition
  on earlier commitments. Successful candidate, trust and auxiliary paths
  return the point whose residual and energy change were certified, not its
  unchecked successor. Eliminated slots are reconstructed at that point;
  the final solve energy entry belongs to it. The compiled matrix-free JVP/VJP
  and Steihaug kernels accept per-instance coordinates, scales, and radii under `vmap`;
  the host controller owns active-set and status transitions until cff-wbhu
  moves that carry into a compiled scan.
  A bounded shadow Anderson/Picard sequence may supply candidates, but a
  nonroot shadow point still needs the trust model's Cauchy and reduction
  safeguards. The only bypass is a shadow state that independently passes
  the complete raw-root, support, inner-status, and FE certificate.
- Ordinary and analytic learned-parameter GFE nodes are deterministic. A
  `mu3_is_v1` node fixes its sampled A matrices for the whole inference
  attempt, making every sweep and its FE trace deterministic conditional on
  the explicit key. Shared-A future slices add their functional scores before
  one normalization; the weighted `E[A]` and `E[h(A)]` feed the Fig. 5
  composite without moment-matching back to a Dirichlet. `RunResult` exposes
  ESS, log-normalizer, and converged/budget-exhausted/diverged stochastic
  status. Each fixed particle must be finite and nonnegative, with outcome
  columns summing to one within 128 eps of the particle dtype. A malformed
  table fails its entire bank in both direct and batched importance updates
  (`test_malformed_particle_fails_only_its_own_bank`). Exact-zero sampled
  mass is inert, goal-excluded positive mass has
  zero weight, and positive sampled mass over a zero marginal predictive is an
  incoherent cavity reported as divergence; the independent D6b formula and
  Engine propagation are pinned in
  `test_mu3_hostile_support_weight_collapse_float32_and_scale` and
  `test_incoherent_predictive_support_diverges_through_engine`.
  `Engine.score_mu3_epochs` refreshes independent particle sets, accepts only
  converged epochs, and applies burn-in solely to the final policy-score
  average.
- Inference *modes* are just constraint presets on the same grounded model:
  filtering/smoothing (data on past), planning (goals on future, P-substitution
  on), what-if (clamp hypothetical δs), backward inference (goals only, no data).

### 5. Agent runtime (`cffg.agent`)

- **Receding-horizon loop**: at each tick, bind new observation (the logical
  constraint changes from planning to observed data), re-anchor each declared
  planning prior on its latest filtering posterior, re-infer, and read the
  declared control marginal (or its MAP under a δ-constraint). The runtime
  realizes that lifecycle with separate immutable planning and filtering
  templates; it does not mutate the paper's literal graph. Two compiled windows
  cover an unbounded episode without graph growth or recompilation. The exact
  two-step oracle in §3c validates this transformation for a fixed-A binary
  discrete joint boundary; other boundary families retain the named
  fixed-memory realization claim only.
- **Continual learning**: driven entirely by declared learnables (§3b). The
  agent contributes cadence, while `AgentSpec` supplies all addressing.
  Observation, transition and habit posteriors update every tick from the
  perception graph's node beliefs. Each boundary's optional episode learnable
  accumulates on the first tick and re-anchors that boundary at
  `reset_episode()`.
  `act()` is read-only: planning an action is not evidence that it was taken.
  `learn_a` / `learn_b` remain as the older spelling of `learn=("A",)` /
  `learn=("B",)`. Checkpoints carry every learnable's hyperparameters, the
  named beliefs and episode cadence, so a resumed agent does not re-fire the
  episode-start statistic. The versioned envelope also binds the payload to
  both serialized window structure hashes, the non-checkpointed static
  parameter values, and the horizon, solver, damping, action-selection, and JAX
  precision configuration; it inventories every logical and physical field,
  checks normalized beliefs and learned-state shapes, restores the NumPy action
  RNG, and commits only after complete validation. Unknown versions,
  structures, parameterizations, configurations, shapes, fields, and duplicate
  archive members fail specifically. Legacy single `belief` and `counts` /
  `b_counts` spellings are complete and unambiguous or refused, never silently
  dropped.
- **Functional A-message lifecycle**: `mu3=True` asks the planning builder to
  serialize `parameter_message=mu3_is_v1`; the compiled arena declaration,
  not `learn_a` or a factor name, decides whether the runtime is stochastic.
  The filter is built with `mu3=False`. Before an epoch, `Learnables.write`
  installs the current raw A posterior and `Engine.prepare_mu3` consumes the
  explicit key. One particle set remains fixed through the attempt. Repeated
  unchanged `act()` calls reuse the result; observation/reset invalidates it,
  and exact comparison with `base_alpha` prevents stale-posterior reuse.
  `trial` refreshes on every invalidated trial, while `posterior` can rerun a
  context-only change with the same particles. An action requires the ordinary
  and all evaluator statuses to be converged, leaving ESS exhaustion distinct
  from inference-budget exhaustion. The typed planning runtime retains the
  status-bearing result and next-key cursor separately from NumPy action RNG.
  For a prepared functional epoch, that envelope additionally stores the full
  `State`, result trace, evaluator and schedule identity, particle
  configuration, refresh flags, and JAX key representation. Restore validates
  prepared-state array shapes and dtypes, base-posterior identity, solver
  diagnostics, and the derived `mu3` particles, weights, moments, ESS,
  log-normalizer, ledger, and status before atomically mutating the live agent;
  analytic legacy checkpoints remain supported, while a functional legacy
  restore is loud.
  Legacy analytic envelopes that lack fixed-parameter hashes cannot detect a
  change to supplied fixed model data. Their initial runtime parameters still
  come from the supplied template and arrays; strict identity checks belong to
  the current envelope.
  Prepared functional caches with the exact older parameter layout, before
  constraints were stored in State, reconstruct only those fixed arrays from
  the supplied model data. Their other parameter fields, physical inventory,
  shapes, dtypes and cached-result checks remain mandatory. The migration lives
  in `_constraint_checkpoint.py`. New checkpoints use the existing parameter-
  array encoding for these values; no new envelope version or model field is
  introduced.
- Sensor/actuator adapters are plain Python callbacks mapping env observations to
  one-hot data bindings and control marginals to env actions.

### Two-clock categorical filtering

`cffg.hierarchy.Hierarchy` executes a categorical slow transition and a
regime-selected fast transition with an observed categorical emission. Both
levels have a serialized template and parameter arrays. The declared binding
selects the regime axis of the fast transition. Compiling the templates gives
the registered numerical parameters to a dedicated exact elimination schedule.

For each fast tick the schedule predicts the fast state separately in each
regime and multiplies by the observation likelihood. It returns the normalized
joint regime/state posterior and the child log likelihood for each regime. At
the declared period boundary the slow transition acts on that joint, preserving
the correlation needed for the next period. The runtime commits inference
statistics and clocks after a successful joint certificate. A supplied budget
of zero returns the corresponding unfinished stage. See DERIVATIONS D16 for
the region entropy correction and its path-enumeration oracle.

### AXIOM observation and restart boundary

`cffg.axiom_agent.AxiomAgent` owns the observed scene, sampled proposal,
pending action, planning key and scheduled reduction history. A proposed
action carries its tick and key. The feedback boundary validates that token
and stages both the actual transition and optional reset before publication.
The executable Gameworld tools delegate to this installed implementation.

`cffg.axiom_checkpoint` binds the version-2 actor file to an independent
trace prefix, selected scene settings, planner and key configuration, and a
digest of the fixed priors reconstructed at initialization. Exact is the
default. Compact saves use the factory's zero-remainder priors and omit
only posterior low words in the two component banks. Both modes validate
complete inventory, layout, lifecycle IDs, numeric state, keys, clock and
reduction tape before replacing live state. The original version-1 evaluation
reader and writer preserve the historical exact format. The simulator has
its own restart contract.

### Held-out comparison of explicit candidates

`structure_scoring.compare_candidates` fits declared conjugate parameters in
training artifact order through `Learnables.accumulate` and `write`. It then
reuses the fitted parameters and fresh message state for each independent
held-out binding. Each candidate receives the same observations. The report
retains partition and artifact IDs, template and fitted parameter hashes,
the schedule, and the native status and raw energy sequence for each run.
The grouped path uses Colony. The single path uses Engine with the same
schedule and hardening budget. Both preserve the underlying ledger. Only
complete, finite ordinary Bethe results enter the ranking. Loops carry an
explicit approximation notice. Template and checkpoint formats are unchanged.

`structure_search.search_round` checks that each child names the current
incumbent and starts from its retained graph and numeric values. Built-in
operations and external edit records enter the same replay and scoring path.
Selection reads the ranks produced by the ordinary scorer. A failed edit
retains its proposal index and reason. A failed model run retains its status.
`ProposalTrigger` counts consecutive completed monitoring totals above a
caller-supplied threshold and fires once per streak. An acting D5 composite
may select the measurement before a round. Its policy score belongs to the
acting graph. Each candidate scores the recorded measurement through its
own ordinary observation model.

### 5b. Colony execution (many small graphs, one machine)

`Colony` keeps each member's `State` separate and caches the Engine and
lowered compiler plan for compatible declarations, executable registry
bindings and the active JAX precision setting. Each spawn resolves the
incoming template's current blob sources, validates and packs the arrays,
and binds that member's observations. The cached plan supplies wiring,
parameter addresses and observation rows. The compile-time abstract kernel
checks run again when a packed parameter layout changes. A new learning
schema uses its own Engine.

Ordinary iterative instances are grouped by executable plan, State pytree
layout, array shapes and dtypes before stacking. Each compatible batch
vectorizes the compiled controller with `jax.vmap`. Different allowed-tuple
table lengths therefore use separate batches. Same-shaped tables with
different contents retain vectorized execution.
Exact-eligible instances reuse `Engine.run` propagation and certification
individually, including initial failure checks. Engine and Colony share the
exact-dispatch predicate. A valid hardening request has no effect when there
are no delta constraints; actual Colony delta constraints still harden for
the whole requested budget. Damping and zero budgets retain their ordinary
iteration behavior. Exact-member vectorization is separate performance work;
`tests/test_exact_colony.py` checks exact results and failed-member isolation.
Mixed-GFE instances reuse the same compiled
trust kernels but currently run one host controller per instance so each keeps
its own trust radius, active support, and termination reason. Inter-instance
coupling happens through host-side data binding and marginal reads, never by
merging graphs.

Initial non-finite and proven empty-support states are classified before
schedule priming. Rejected members retain their input values and report zero
iterations. Non-finite input reports both overall and inner divergence, with
an infinite inner residual, matching standalone `Engine.run`. Healthy peers
continue through the vmapped updates; a fully rejected group skips priming and
updates. `tests/test_colony_failures.py` checks complete result/state parity
across both float precisions, zero/positive budgets and mixed/flood schedules.
Later divergence or infeasibility reports an infinite public residual, even
when earlier updates produced a finite residual. Inner-solver facts and FE
trace entries are retained; a budget stop with a defined ledger keeps its
existing residual. Controlled-failure tests compare every public result field
with standalone execution and verify that healthy batch members continue.
`tests/test_constraint_data.py` additionally checks distinct per-instance limits
and tables, both spawn orders, all four numeric consumers, and actual batching
of mixed float precisions and table lengths. `test_constraint_reconstruction.py`
checks bundles, current and supported legacy agent reconstruction, and strict
fixed-data mismatch rejection.

Ordinary Colony runs use the same compiled iteration and public result
finalization as Engine. Each member's reason and performed count freeze its
state and trace independently inside the vectorized loop. At exit the host
truncates the trace buffers to each member’s recorded counts. Trace storage scales
with batch width times sweep budget. `tools/benchmark_ordinary_iteration.py`
compares the two public entry points on 32 distinct Hallway priors and 60
ordinary sweeps, including synchronized wall time and device submissions.

The ordinary CPU sum-product controller can index the supported atoms of a large
built-in transition table when a batch of at least eight members shares that
table. This applies to fixed-sweep flooding, including damped runs of a
two-pass graph. Each table keeps its original potential and role order. The
controller checks live parameter arrays before reusing a table and caches the
check for each immutable array. The three outgoing contractions, exact local
support test and atom-level Bethe term consume the same indexed support.
Only the indexed path uses the admission limits for minimum table size and
work reduction.

The indexed message rule retains the rounding behavior of the finite log-zero
sentinel when an outgoing category has no supported contribution. Its range
checks cover nonpositive log messages and require a supported joint score that
forces omitted weights to underflow. The objective keeps the ordinary
per-atom cutoff. Near the cutoff or outside the range of the indexed rule,
the controller replays the batch through the dense rule from the original
states before returning any trace or status. The scalar Engine and other
schedules continue to use their existing rules. The matched public runtime
probe is `tools/probe_sparse_transition.py`.

For functional `mu3`, Colony initializes each member from its own resolved
parameters and calls `Engine.prepare_mu3` with its explicit key. The member
holds the returned cursor and the particles in its runtime state. Only an
explicit refresh consumes more randomness. The host controller returns each
member's FE trace, ESS, log normalizers and evaluator statuses. The compiled
trust-region controller accepts deterministic mixed GFE only. PRNG cursors,
particle draws and weighted moments are runtime values outside the serialized
template. `PortRole.GLUE` retains its domain-neutral composition semantics.
Per-instance structure changes also fragment
batching because each distinct hash owns a compiled engine.

### Closed Gaussian actuator planning

`cffg.bounded_actions.BoundedGaussianPlan` represents an unnormalized hard
indicator on an ordered vector of actions. The versioned declaration stores
finite endpoints and independent marginal block widths. The numerical inputs
are the baseline energy and frozen Gaussian supplied at decision time. The
dense constructor path in `solve_joint` forms the state conditional by solving
against the action covariance. The factorized path in `solve` takes the
independent action covariances and shared state conditional directly. It never
selects a partition by thresholding observed correlations.

The graph-backed `BoundedChainRegion` transports the complete source template
and an ordered edge/coordinate selection. Compilation checks directed
recognition for the whole source and resolves equality leg aliases to unique
nonterminal trajectory coordinates. Its engine records result identity for
the lifetime of each result. Evaluation reconstructs the full trajectory from
the returned state's live prior, normalized linear observations and registered
Taylor evaluations at the directed plan's transition-input cavity slots.
Appending the joint cross-covariance and conditioning all past states on each
present observation gives the smoothed Gaussian. Summing innovation costs
gives its normalized evidence. The directed certificate rechecks that evidence
and both ledgers on the supplied state before box conditioning. Output order
lists the selected actions first, followed by remaining time-major coordinates.
Missing DATA outputs integrate to one. This readout is host-driven and stages
the final box solve.

The same box kernel runs eagerly, under JIT and under vmap. It batches
equal-width integrals and checks two quadrature orders for agreement before
lifting centered moments. A non-success status masks every decision readout.
The region owns its full objective, including the single log-mass adjustment.
It executes outside template compilation, engine sweeps and their ledger.
The local unit-message integral is available separately in
`unit_interval_belief`. Equations and independent references are in D15.

## Test suite (three tiers, per the brief)

1. **Undirected / CSP**: small Ising or Potts grids and a mini-Sudoku; check BP
   marginals against exhaustive enumeration, and PGMax parity where applicable.
2. **Sequential prediction**: HMM with known parameters; engine's smoothed
   marginals must match exact forward-backward to numerical tolerance; then
   Dirichlet learning of the transition matrix converging to the true one.
3. **Epistemic action**: the T-maze, three variants from the papers —
   (a) known A, direct policy inference: reproduce Part I Fig. 28 posteriors
   (≈[.20 .30 .30 .20] then [.25 .13 .35 .26]) and the cue-first behavior;
   (b) learning A over trials: win-rate curve shape vs Part II Fig. 9, GFE agent
   beats BFE-ablation agent (flip one constraint bead — great ablation test);
   (c) δ-constrained MAP policy variant.
   Golden numbers cross-checked against biaslab/LAIF via a sub-agent.
   The adversarial costly-cue tier then leaves the paper fixture: a binary
   Bayes decision independently checks relevance against a random distractor,
   post-observation satiation, sensor-quality and sensing-cost monotonicity,
   preference calibration, realized information gain, return/regret, and
   truthful convergence status (`tests/test_behavioral_epistemics.py`).

Property tests throughout: FE never counted twice (edge entropy correction),
messages normalized, VMP monotonically decreases BFE on tree graphs, BP exact on
trees.

## Evaluation at scale: what consumer harnesses taught us (2026-07-09)

One round of library-consumer evaluation (three independent harnesses in
sibling experiment folders, engine consumed as an editable dependency,
nothing committed here) — the durable engine-level findings:

**Confirmed at scale.**
- *Exactness survives real graphs*: a two-level 784-leaf plate classifier's
  decisions matched the closed-form posterior on 100% of items; a hybrid
  switching filter matched its independent numpy reference to 3e-12 *in
  situ*, not just in unit fixtures.
- *The compile boundary is the killer feature*: compile-once/swap-params
  turns trial loops from ~90 s to ~2 s; streaming filters hold literally
  flat memory over 10⁵ steps at ~455 steps/s (all growth is one-time JIT
  warmup). This is what "parameters are inputs" was for.
- *Epistemic value is real and cheap*: information-gain-driven observation
  selection reached ~84% of full-observation accuracy from a quarter of the
  input, +27 points over random selection at the same budget — computed
  from engine beliefs with a page of numpy (cff-gul8 promotes it inward).
- *Conjugate continual learning behaves*: online hard-EM recovered
  switching dynamics to 0.009 Frobenius error; the no-transition-curiosity
  Dirichlet count-learning arm recovered planning performance to 0.80 success
  over 200 episodes. GFE-TM behavioral calibration is tracked separately in
  LIMITATIONS S1c and cff-2gev.
- *Long-horizon GFE planning beat a QMDP baseline* (0.79 vs 0.64 success)
  through H=20 — with a measured degradation at H=25 (LIMITATIONS S1g,
  cff-5edo).

**Bottlenecks found (each a ticket, in priority order).**
- The historical 49-patch classifier used a linear equality chain to connect
  the patches. `cffg.core.equality_tree.plan_equality_tree` now generates the
  balanced tree used by Broadcast expansion and structural branch edits.
  For `N` leaves the hub-to-leaf bound is `ceil(log2(N))` equality factors.
  Synchronous whole-model convergence also depends on paths inside the
  patches. On the frozen 49-patch classifier this cut the longest outer path
  from 48 to 11 equality factors and the full-model sweep count from 80–81 to
  43–44. On the Apple M2 Max CPU, single/batched throughput rose from
  20.4/28.2 to 36.2/47.7 images/s. The maximum difference from independently
  contracted posterior probabilities was below 5e-13. Both 784-leaf topology
  variants held 401,648 bytes of numerical state. The inputs, timing boundaries
  and separate size fixture are specified in
  `tools/hierarchy/broadcast_protocol.json`.
- Hybrid nodes originally lacked soft sufficient statistics and predictive
  readouts; cff-lquu resolved that consumer boundary.
- Long rollouts re-solve cold every step and degrade past ~20 slices
  (cff-5edo). The structural edit API now provides `fan_out` and
  `observe_interior`. Role-bearing non-discrete writes use the `set_params`
  contract in §3b.

**Method note.** The evaluation discipline that made this productive:
every harness declares numeric pass/fail standards *before* running,
misses require a one-line diagnosis phrased in engine terms (those lines
became the tickets above verbatim), and oracle baselines are implemented
independently in numpy so the engine is never graded on its own homework.
Consumer-harness conventions live in README ("Consume the engine from an
experiment harness").

## Canonical rSLDS consumer validation (2026-07-31)

A fresh consumer used CFFG commit `6c01812` as a pinned Git dependency and
reconstructed the current stick-breaking Linderman NASCAR generator without
editing this repository. At the canonical `T=10,000`, `K=4`, latent `d=2`,
observed `dy=10` scale, fixed-generating-parameter inference converged in 248
sweeps: latent-state RMSE `0.001264`, MAP regime accuracy `99.95%`, mean
true-regime probability `0.999106`, and regime NLL `0.001223`. This validates
the assembled recurrence, switching-dynamics, emission, mixed-schedule, and
ledger path at scale. The separate experiment and provenance artifacts live in
`../experiments/cffg-nascar-validation` at commit `0543683`.

That run did **not** validate the paper-style learned model or an rSLDS
advantage over an SLDS, because it supplied generating emission, dynamics, and
recurrence parameters. cff-l7y4 added the separate observed-only path described
in §2d and evaluated it in the same sibling experiment. Statistical authority
stayed phase-separated: fitting received observations, configuration, priors,
and keys; generating states and parameters entered only the later affine/label
alignment and diagnostics. Each rSLDS/SLDS arm compiled one engine, used the
same 8,000/2,000 split and two-coordinate budget, and compared K=4 structure
parity plus the formula-selected K=5 closest parameter budget.

At the preregistered `T=10,000`, seed-0 final, every inner and post-write final
inference converged; every fit truthfully retained outer
`budget_exhausted`. The rSLDS versus same-K SLDS held-out mean log-likelihood
margin was `+0.313296`, passing the registered `+0.005` claim. Its aligned
latent RMSE was `0.001583` versus `0.001559`, and aligned regime accuracy was
`86.325%` versus `88.8875%`; both registered recovery claims missed and no
recovery advantage is asserted. The K=5 control scored `31.762280` held-out
mean log likelihood and `99.6375%` regime accuracy; no comparison claim against
it was registered. Only the rSLDS rollout passed the boundedness gate, with
periodicity `0.517638`, but that was not a preregistered advantage claim.

The learned-result artifact pins package commit `4b82b07`, experiment-code
commit `1350e72`, final artifact commit `f4e7b0f`, and SHA-256
`99d02c92315357e1d778146c7b7ca74cd20aa2390f4ad165ed17515fba29548e`.
Whole-command time was 2,063 seconds with 5.16 GB peak RSS. Cold lowering is
measured separately by the fresh-process cff-r6bl benchmark. On the same Apple
M2 Max CPU/x64 environment, three workers per path gave `T=10,000` median setup
of `741.361` seconds before incidence indexing and `24.060` seconds after, a
`30.81x` speedup. Median converged inference was `27.342` versus `27.020`
seconds. Messages, exact support, categorical and Gaussian readouts, BFE, and
statuses were identical at `T=100`, `1,000`, and `10,000`; both paths retained
seven shape-batched operation bodies. Indexed peak RSS was `1.948` GiB.

The evidence lives in `../experiments/cffg-nascar-validation` at commit
`1b1b714`; `results.json` SHA-256 is
`5432c42ba6795850898e878ebdfad39ef82f8cc7dbf83ddc6f98c8ed3d4651db`
and the environment/profile/raw-artifact manifest SHA-256 is
`515bd5e2dc05741953e225912f62c8d7b0136a3d1d6b9855938b117bcd7f033b`.

## Resource estimator

The initialized State pytree owns persistent storage. `resource_analysis.state_storage`
counts each named arena and parameter leaf in its actual dtype. A requested
batch size scales integer byte counts with overflow checks before allocation.
`executable_reports` lowers the full arguments for the flooding step, active
two-pass/colored/mixed units and any priming executable. Backend cost and memory
reports identify their units and availability. Planned device and host peak
buffers use argument + output − alias + temporary bytes. `estimate` times
completed, synchronized calls and distinguishes exact runs from iterative work.
Empirical profiles and planned buffers answer separate resource questions.

## Studio model workstation

`cffg.studio.library.Library` publishes a fully staged Git tree using a
conditional update of the central bare repository's main ref. Models occupy
`models/<id>/`. A revision is the latest commit touching that model. Source
JSON, array and learner members reconstruct a current-format bundle. Persistent
identity covers model data and learning. The Studio sidecar owns stable
selection anchors, annotations, review threads, recipe hints, guided tours and
grid offsets. A tour stop can frame its whole scope, a single anchor, or an
ordered group of anchors from one model or plate fragment. The browser measures
the surviving targets' SVG geometry, including offscreen marks and labels,
then fits and highlights them together. During animated playback the camera
sizes the pullback to include the departure and destination, pans at that scale
and zooms into the destination. A plate box connects the parent and fragment
coordinate systems. Motion is a viewer preference stored in the browser.
Paging cancels pending camera movement and plate loads from the previous stop.
Native bundles retain the numerical model while Studio project
exchange and revision history carry its tours.
Agents and the browser issue the same revision-checked commands. Metadata edits
retain the accepted model bytes. Model edits serialize, reload and pass compiler
admission before publication. Workspace archives contain the native bundle and a
digest-bound sidecar. Git LFS hydrates large arrays on export.

The server owns model snapshots, revision events and role-based local tokens.
Tailscale Serve supplies the owner identity to a loopback listener. The file
index is a rebuildable SQLite FTS5 projection of explicitly selected roots.
Host search, subprocess jobs and solver execution run independently of browser
drawing. The browser renders domain-colored `cffg.viz` scene items, culls large
viewports, and uses the same element references in its outline and inspector.
The scene places identifiable unrolled recurrences in chronological columns.
Spring forces relax vertical lanes, then orthogonal corridors keep wires clear
of unrelated boxes. Existing hand-positioned diagrams keep their offsets on the chronological
grid, with the original grid available when those positions would collide. Hover uses the topology of equality factors and shared blobs
to find related marks in the visible scope.

Outside the canvas, controls and measurement readouts reference stable help IDs
in `static/tooltips.json`. Each entry keeps its factual draft, Gemini Carbon's
wording and its review decision. The browser loads the catalog once and displays
approved entries on Option-hover or keyboard focus with Option held. The
controller also reads Option from pointer events when the page missed the
initial key press. The footer toggle keeps help available across controls and
dialogs. Studio gives the shell's asset URLs a content-derived version and
revalidates them on navigation. Model names, values and observations stay
out of tooltip authoring.

Each experiment directory pins a bundle, input contract and observations.
Append-only events and job results survive browser disconnections. Fresh workers
report JAX compilation durations, exact schedule status, backend-planned buffers,
process peak RSS and synchronized warm samples. Budget traces replay the same
input for each budget, keeping the engine's normal solver boundary. Generated
simulators execute in a separate network-free, read-only, resource-limited OCI
container. Their outputs must match declared DATA ports and pass engine binding.

## Diagram rendering (`cffg.viz`)

Templates render in the papers' own visual algebra (Part I §5) through a
four-stage pipeline, each stage importable on its own:

1. **`diagram.derive`** — semantic model: the default variational spec made
   explicit (joint bead per node, normalisation bead per internal edge), then
   perturbed by constraints/ports/blobs exactly as the notation prescribes
   (mean-field splits, P-substitution squares, δ symbols, pointmass
   terminals, glue-port ellipses, GFE composite boxes mirroring the
   compiler's detection).
2. **`compress.present`** — Part I p.19's four compression passes as
   *presentation directives* (level 0 = Fig 14, level 4 = Fig 19); passes
   change what is drawn, never what the diagram means. A node with a
   pointmass edge keeps its beads at every level (the f_d case).
3. **`layout.layout`** — deterministic rectilinear grid: glue-anchored rail
   left→right (time), selector branches above, obs/goal stacks below,
   with chronological columns for indexed recurrence chains. Factor-to-factor
   wires claim facing sides along the dominant grid axis (horizontal on a tie).
   Ports take free sides next, then blob terminals. Shared sides space their
   anchors evenly in far-end coordinate order, with natural wire names breaking
   ties. External wires leave each anchor perpendicularly and follow clear grid
   lanes around factor interiors. The renderer limits bend rounding to the lane
   clearance. Internal bead and dome leaders meet the same boundary anchors.
   Disconnected components use the same independent rail layout, ordered by
   natural factor name and stacked using their framed scene extents (including
   terminals and composite boxes). Component growth can move later components
   down; it does not change their internal layout. Empty diagrams produce an
   empty margin-sized scene.
4. **`scene` / `svg`** — the layout emits a typed scene graph whose
   primitives carry template refs (`factor:`/`var:`/`port:`/`blob:`/`gfe:`)
   for GUI hit-testing; `svg.to_svg` serialises it dependency-free. PNG goes
   through the optional `viz` extra (cairosvg). Golden SVGs pin the pipeline
   for the canonical models. Each variable wire owns its name and each
   point-mass terminal owns its parameter name. The layout reserves structural
   captions first. Terminals on one side receive successive extensions sized
   from their caption widths and clearance. Where a box blocks an extension,
   the terminal wire follows an open grid corridor. Captions move across the
   wire direction to resolve collisions while retaining their position along
   the extension. `Scene.labels()` exposes the same baseline, anchor, font
   role and conservative text extent used to place and frame the captions.

`VariableSpec.dim` supplies Gaussian wire dimensions. The semantic diagram
keeps the variable name and dimension distinct. Layout places a second
`ℝᵈ` caption outside the wire stroke and factor boxes, and forwards the
dimension to DATA and OPEN terminals. SVG and the Studio scene show an outer
ring around these terminals. The dimension caption describes the variable's
domain. Part I's Gaussian form-constraint bead describes a constraint on
its marginal distribution.

An optional `derive_schedule_overlay(template, engine)` bridges the sealed
arena and schedule to the diagram. It checks each compiled scatter slot
against the template incidence in its own arena. Ordered `MessageEvent`s
expand staged batches and scans, identify one-time priming, and include the
simultaneous writes of a flooding sweep or a mixed iteration before its island
refresh. A DATA binding or hardening step supplies no factor-owned write.
The full scene coalesces repeated writes into one `MessageArrow` per
direction, retaining their step numbers. `select_step(i)` restricts the scene
to one batch. GFE color and titles follow the compiled composite that writes
the slot. The Figure 23 companion selects actual forward prediction writes with a
fixed control prior. Figure 24 shows the synchronous GFE step with one past
and one future slice. Figure 27 shows the full T-maze plan. EFE policy
comparison, convergence and alternative solver dispatch require separate
runtime evidence.

## Dependency policy

The library's direct runtime dependencies are:

- **`numpy`** for host-side compilation, serialization, and readouts;
- **`jax`** for numerical rules and compiled execution;
- **`equinox`** for State pytrees plus filtered JIT and `vmap`; and
- **`safetensors`** for safe external parameter-blob loading.

Pytest and SciPy are development dependencies; SciPy is an independent
distribution/property oracle. CairoSVG is an optional visualization dependency.
Dynamax and simglucose are isolated to benchmark/development groups. Portable
`.cffgz` bundles use `.npy` members even though the compiler also accepts
external safetensors.

The engine does not directly depend on Flax/NNX, NumPyro, BlackJAX,
Distrax/TFP, PGMax, inferactively-pymdp, Optax, or JAXopt. In particular,
Distrax/TFP remain deliberately unadopted: the EF implementation needs only
`jax.scipy.special` primitives, and third-party log-probability APIs do not
provide the node/edge decomposition required by the Bethe ledger. PGMax and
pymdp are reference material only; no source package is imported or vendored.
`jaxtyping`, Chex, and Hypothesis are likewise not direct project dependencies.

One structural rule: **`cffg.core` (IR + serialization) imports neither JAX nor
Equinox.** Templates must be loadable, validatable, and editable on a machine
with no accelerator stack; JAX enters at the compiler boundary.

## Target design

Everything above this heading describes the repository as built. This section
preserves intended directions and the original roadmap; it is not an
implementation claim. The `tk` dependency graph and individual tickets are the
source of truth for readiness, scope, and status.

### Near-term architectural targets

- **Colony runtime (cff-wbhu, cff-rqqc).** Measure throughput across grouped
  controllers and extend stochastic evaluators with per-instance PRNG streams
  and particle state.
- **Visualization clients (cff-jude).** Use the edit API as the model-editor
  boundary and add message-schedule overlays to the scene graph's wire
  references.

### Hierarchical and sophisticated inference

- A fixed two-level categorical hierarchy is implemented in §5. Extending the
  binding to continuous states, additional levels or learned transition
  parameters requires corresponding message and ledger rules.
- `cffg.contingent_search.ContingentSearch` enumerates reachable causal branches
  directly from normalized transition and sensor tables. Its budget counts
  action evaluations and its results own the beliefs needed for a conditional
  replan. D17 derives the loss bounds and commitment.
- `cffg.models.contingent.build_contingent` expands one or two categorical
  observation layers into action-prefix variables. Copy-and-append transitions
  share the pre-observation actions. Balanced equality trees connect each
  prefix to its children, a DATA tap and its preference and response factors.
  `build_contingent_rollout` obtains the same inputs by causal forward filtering
  of a categorical controlled state model. The stored template and CPT blobs
  suffice to compile both native traversals.
- `cffg.contingent.ContingentPlanner` checks source layout, uniform action
  priors and physical history masses. For MAP it integrates the passive
  response leaves and runs an exact max-product tree. For scores and
  conditional branch distributions it clamps earlier decisions on the
  sum-product tree. Execution after commitment is a history lookup. D17
  derives the two ledgers and the fixed-policy expected loss. S4 gives
  the bounded domain and resource limits.

### Long-term positions from the brief

- **Interchange format (brief item 8)**: decided — no ONNX. ONNX encodes directed
  computational graphs of NN operators and cannot represent factor-graph
  structure, variational constraints, or P-substitution. The canonical format is
  our own schema, and the deployable model is the self-contained `.cffgz` ZIP
  bundle described above.
- **Existing probabilistic libraries**: borrow layout and oracle ideas without
  adding PGMax, Distrax, or TFP as engine dependencies. FE accounting and message
  rules remain native because the node/edge ledger decomposition is the engine's
  defining contract.
- **Scheduling**: preserve the current schedule abstraction while removing host
  dispatch from general iteration and fusing common chain slices. Hybrid GFE
  selector messages use the existing mixed schedule; arbitrary
  Gaussian-only/nonlinear GFE messages remain research rather than scheduling
  work.

### Original milestone plan

This is the sequence from the project brief, retained for design context rather
than current status:

- **M0** — scaffolding: uv project, tk epics, CI (pytest + ruff), this doc.
- **M1** — core IR: graph + constraints + ports, serialization round-trip,
  edit-action API with port-invariant validation.
- **M2** — discrete BP/VMP engine on arenas: CSP + HMM tiers green.
- **M3** — GFE composite node: message table of Part II Fig. 5, Newton solver,
  importance-sampled A-message; unit tests against hand-computed values.
- **M4** — T-maze parity: all three variants, BFE ablation, golden tests vs LAIF.
- **M5** — agent runtime: receding horizon, continual learning, checkpointing;
  a live gridworld demo driven through the sensor/actuator adapters.
- **M6** — resource estimator; `.cffgz` bundle export/import round-trip; GUI-facing
  edit-action hardening.
- **M7** — hierarchical couplings: inter-level message rules, nested schedules,
  goal hyperpriors as the validation case; shallow contingent-planning template
  spike.
- **M8** — plotting facility: paper-faithful CFFG diagrams (landed, cff-ql2n).

### Factor-library roadmap (epic cff-ahps)

The long game is a general factor-graph engine: all useful probability
distributions (continuous, discrete, hybrid), constraint-satisfaction factors
for optimization under uncertainty, and neural-network factors with backprop.
Ordered by dependency, one ticket each — derivations happen at top level and
land as docstrings; delegation guidance lives in the epic:

- **M9 — Gaussian core** (cff-4e5z, landed): domain families, information-form
  arena, linear-Gaussian BP, Kalman parity (§2b above).
- **M10 — Gaussian VMP + conjugate learning** (cff-7c5o): NIW/Gamma priors,
  the continuous analog of Dirichlet count rollover.
- **M11 — Hybrid discrete–continuous** (cff-pksr): conditional-Gaussian
  factors, moment-matched mixture collapse, switching-KF tier. The epistemic
  path: GFE stays on discrete regime variables while Gaussians carry
  perception (what the glucose agent needs).
- **Recurrent stick-breaking link** (cff-k9ws, landed): consecutive regimes
  are coupled to a Gaussian drive with source-specific logistic sticks and a
  Pólya–Gamma/JJ VMP update, supplying the transition primitive needed by the
  rSLDS graph without materializing a state-dependent transition tensor.
- **M12 — Nonlinear factors** (cff-o7hs, implemented): Jacobian linearization and
  sigma-point moment matching; builds on the endpoint- and projection-aware
  `MOMENT_MATCHING` schema and explicit legacy migration.
- **M13 — Exponential-family abstraction** (cff-8s6a, cff-l6i5, landed):
  natural parameters + log-partitions as the message contract;
  Gamma/Beta/Poisson/Wishart as table entries. Cat/Dir/Gaussian re-expressed
  with zero test regressions.
- **M14 — Constraint/optimization factors** (cff-e8zk): min-sum semiring mode
  on the existing arenas + combinatorial hard-constraint messages
  (alldifferent, cardinality, linear inequalities); the ledger API must
  distinguish FE (sum-product) from objective value (min-sum).
- **M15 — Neural factors** (cff-1o72, implemented): portable dense neural
  Gaussian means, total approximate-energy gradients through certified
  inference roots, versioned Adam continuation and deterministic recognition
  of Gaussian starting messages.
- **Hybrid GFE epistemics** (cff-dfpi/cff-izjd, landed): continuous curiosity
  is channelled through discrete regime variables with a declared
  collapse-entropy bound; arbitrary Gaussian-only/nonlinear GFE remains open.
