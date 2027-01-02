# CFFG Engine Architecture

This directory is the living as-built specification of the CFFG/LAIF inference, learning,
and agent engine. For product direction and active execution waves, see
[NORTH_STAR.md](../NORTH_STAR.md) and [ROADMAP.md](../ROADMAP.md).

## Architecture Map

```mermaid
flowchart TB
    A["agents · RollingAgent, Hierarchy, Colony"] --> VM
    A --> M["models · model builders"] --> VM
    A --> G["goals · host authoring"] --> C
    G --> K
    VM["vm · Engine, Learnables, objective ledger"] --> B
    B["compiler · topology, lowering, Arena"] --> K
    K["kernels · rule families and registration"] --> C["core · IR, metadata, serialization"]
    V["viz · diagrams"] --> VM
    S["studio · optional workstation"] --> V
    S --> A
```

Arrows point to prerequisites. A layer may also use lower layers directly.
`core` has no JAX dependencies. `goals` reads only registration metadata from
`kernels`. Importing `cffg`, `core`, `goals` or `viz` keeps the runtime unloaded.
`studio` consumes public names from the library. No library layer imports
Studio. [Hygiene tests](../../tests/test_hygiene.py) enforce these boundaries
including local imports inside functions.

| Subsystem Document | Scope |
|---|---|
| [ir-and-compiler.md](ir-and-compiler.md) | `cffg.core` pure-Python IR, edits, proposals, `.cffgz` bundles, multi-stage compiler pipeline, `IntervalForest`, and immutable `Arena` assembly |
| [arenas-and-hybrid.md](arenas-and-hybrid.md) | Discrete, Gaussian information-form, and scalar EF arenas; hybrid mixtures, `recurrence_link`, rSLDS coordinate fitting, and Dirichlet/goal parameter edges |
| [factor-kernels.md](factor-kernels.md) | `FactorKernel` bindings, nonlinear `FunctionSpec` & interval and binary box EP sites (D15a), implicit differentiation, modular execution/ledger/readout owners, and extension matrix |
| [rules-and-learning.md](rules-and-learning.md) | Message & energy rules, blob-addressed `Learnables`, non-conjugate parameter learners, compact plates, `AgentSpec` / v2 rolling boundaries, and factored rollouts |
| [runtime-and-agents.md](runtime-and-agents.md) | Topology-driven schedules, D7 chart & `mu3` runtime, `RollingAgent`, scheduled two-rate windows, D16 `Hierarchy` reference, candidate search, `Colony`, bounded actions, and `ContingentPlanner` |
| [tooling-and-studio.md](tooling-and-studio.md) | Three-tier verification suite, `resource_analysis` estimator, CFFG Studio architecture, `cffg.viz` diagram pipeline, and dependency policy |
| [time.md](time.md) | Time glossary by call and ticket, including solver work, committed ticks, windows and planned clocks |

## Change-Path Index

Start here before opening large compiler or runtime modules. Every architectural change
has one authoritative declaration and a fixed set of derived surfaces and focused tests
that must stay aligned.

| Change shape | Authority | Derived surfaces that must agree | Canonical focused tests | Durable documentation |
|---|---|---|---|---|
| Derived component coordinate | Serialized region/constraint semantics; [D12](../derivations/D12-hybrid-separators.md) | IR validation/JSON/hash/scoping/edits/composition; topology & ownership; compiler slots/packing/resolution/assembly/`Arena`; schedule stages; host/JIT support & status; ledger ownership; readouts & `Learnables.replace`; bundle/checkpoint identity; estimator & exports | `tests/test_hybrid_separator_derivation.py`, plus affected IR, compiler, kernel, ledger, runtime, learnable, and bundle suites | `docs/derivations/`; ownership in `docs/architecture/`; matrix rows in [CAPABILITIES.md](../CAPABILITIES.md) & [LIMITATIONS.md](../LIMITATIONS.md) |
| New IR field | `src/cffg/core/ir.py` (`Template` or spec dataclass) | `validate.py`; `serialize.py` (`to_dict`, `from_dict`, `structure_hash`); `plates.py`; `compose.py` & `edits.py`; `compiler/topology.py`, `specialized/`, `registered/`, `resolution/`, `compiler/assembly.py`, `compiler/compiled.py`; bundle & agent checkpoints | `tests/test_ir.py`, `tests/test_serialize.py`, `tests/test_plates.py`, `tests/test_topology.py`, `tests/test_registered.py`, `tests/test_resolution.py`, `tests/test_assembly.py` | [ir-and-compiler.md](ir-and-compiler.md); `docs/guides/`; [LIMITATIONS.md](../LIMITATIONS.md) |
| New factor or rule family | `src/cffg/kernels/registry.py:FactorKernel`, `kernels/bindings.py`, `FactorType`, family rule module | `compiler/topology.py`; `specialized/` or `registered/`; `compiler/array_requirements.py`; packing & `resolution/`; `compiler/assembly.py` & `Arena`; `execution/` & `kernels/runtime.py`; `vm/ledger.py` & `vm/ledger_terms.py`; `synchronous.py`, `transport.py`, `vm/schedule_program.py`; `vm/lifecycle.py`, `readouts/`, manifest, estimator, exports | `tests/test_kernels.py`, `tests/test_execution.py`, `tests/test_registered.py`, `tests/test_ledger.py`, `tests/test_readout_owners.py`, `tests/test_schedule*.py`, plus sparse-support, float32, and scale tests | `docs/derivations/Dxx-*.md`; [factor-kernels.md](factor-kernels.md); [CAPABILITIES.md](../CAPABILITIES.md) |
| Studio model editing & experiments | Native template, bundle, learning-state, and engine contracts | Browser and agent CLI share compiler admission, revision checks, stable anchors, and Git history; inspector separates planned bytes from process RSS | `tests/test_studio.py`, `tests/test_estimate.py`, `tests/test_edit_codec.py`, `tests/test_viz_layout.py` | [tooling-and-studio.md](tooling-and-studio.md#studio-model-workstation) and [07-studio.md](../guides/07-studio.md) |
| Runtime numerical or status invariant | Numerical robustness contract, `vm/runtime_types.py`, `vm/compiled_iteration.py`, `vm/iteration.py`, `vm/exact_strategy.py`, `vm/outer_strategy.py`, `ledger*.py` | Flooding, colored/mixed, and exact schedules; `StateChecks` & `make_support_check`; `ScheduleProgram`; `StateLifecycle` / `Mu3Lifecycle`; `RollingAgent`, `Colony`, estimator, and dashboard consumers | `tests/test_runtime_status.py`, `tests/test_schedule*.py`, `tests/test_engine_contracts.py`, `tests/test_iteration*.py`, `tests/test_ledger.py`, `tests/test_run_strategies.py`, `tests/test_colony*.py` | [runtime-and-agents.md](runtime-and-agents.md) and [LIMITATIONS.md](../LIMITATIONS.md) |
| Learnable or checkpoint feature | `LearnableSpec`, `AgentSpec`, `BeliefBinding`, `src/cffg/vm/learn.py`, `vm/training.py`, `vm/amortization.py` | Validation, JSON/hash, plate scoping, `resolve_learnables`, `Arena.learn_plans`, `StateLifecycle`, `Mu3Lifecycle`, `readouts/`, agent cadence, checkpoint encode/decode & legacy migration, `.cffgz` bundles | `tests/test_learnables.py`, `tests/test_readout_owners.py`, `tests/test_lifecycle.py`, `tests/test_agent*.py`, `tests/test_bundle.py` | [rules-and-learning.md](rules-and-learning.md), [04-learning-and-bundles.md](../guides/04-learning-and-bundles.md), [CAPABILITIES.md](../CAPABILITIES.md) |

### Duplicated Execution Surfaces

Four paired execution surfaces are reviewed together whenever either side changes:

1. **Host vs. JIT**: `vm/iteration.py` and host checks vs. `vm/compiled_iteration.py` and XLA device loops.
2. **Flooding vs. Scheduled**: `vm/execution/synchronous.py` vs. `ScheduleProgram` stages and `lax.scan` chains.
3. **Single-instance vs. Batched**: `Engine.run` vs. `Colony` `jax.vmap` and grouped controllers.
4. **Current vs. Legacy Checkpoints**: schema-versioned `.npz` / learning manifests vs. migration decoders.

### Source-Level Lowering Front Ends

Domain-specific authoring helpers lower into registered factors and native constraints
before plate expansion or arena assembly, keeping the inference VM free of bespoke opcodes:

| Front end | Module | Lowering contract |
|---|---|---|
| Variadic discrete conditionals (D19) | `FactorType.resolved_roles`, `DiscreteBinding` | Orders fixed output followed by numbered parent roles. Shares a compact local support test across host and JIT alongside custom BP/energy callbacks; explicit joint readouts expand the physical potential or the fitted variational belief. |
| Multi-parent `gaussian_affine` & affine mixtures (D20) | `core/affine_mixtures.py`, `GaussianBinding` | Uses ordered continuous roles and the registered Gaussian `DATA` contract. Expands affine-mixture declarations into a central affine factor plus one D3 prior mixture per selector before plate compilation, preserving source templates, variable names, and parameter blobs (`Colony` resolves member blobs against lowered declarations). |
| Single-slice categorical goals | `cffg.goals` | Validates domains and utilities via the JAX-free categorical probability compiler, resolves named roles, combines weights per physical edge, and returns a template copy with ordinary categorical factors and native observation constraints. |
| Numeric & interval goals | `goals/numeric*.py` | Host scorer maps logical readings to relative log weights. Graph lowering selects by bound domain: Gaussian projections retain observed-coordinate normalizers, interval cells carry piecewise-constant likelihoods, and discrete predicates emit finite joint relations feeding one verdict scoring factor. |
| Timed & entry-count goals | `goals/timing.py` | Separates committed evidence (entry-count monitor retaining attainable `(count, previous_truth)` pairs across missing observations) from discrete forecast progress edges. Both rolling window families use `agents/_feedback.py` and `agents/_rolling.py` to bind optional tick feedback and checkpoint goal progress with pending command retries. |

## Paper Foundations and Constraint Inventory

Koudahl, van de Laar, and de Vries (*Realising Synthetic Active Inference Agents*,
Parts I & II) establish the mathematical language implemented here:

- **CFFG bead notation**: a Forney-style factor graph (nodes = factors, edges = variables)
  annotated with variational constraints—factorization splits, δ/point-mass constraints,
  moment matching, and **P-substitution** (replacing $q(x)$ with $p(x \mid z, \theta)$ in
  a local expectation so node-local VFE becomes **Generalised Free Energy** with an
  epistemic mutual-information term).
- **Hybrid message passing**: constraints are node- and edge-local, allowing BP, VMP,
  EP/moment-matching, and GFE messages to coexist on one graph whose message-passing fixed
  points correspond to stationary points of the constrained Bethe Lagrangian.
- **Discrete goal-observation GFE rules** (Part II Fig. 5): closed-form Cat/Dirichlet
  updates, including the backward state solve $\bar{z} = \sigma(\rho(\bar{z}) + \log d)$
  via Newton's method (Part II §4.5) and importance-sampled functional log-messages to the
  observation matrix $A$, validated against T-maze results (Part I Fig. 28, Part II §7)
  and `biaslab/LAIF`.

Because the papers do not provide a universal GFE rule for arbitrary factor families, each
factor-type $\times$ constraint pair requires an explicit derivation and registered rule.
Normalization and marginalization are always-on compiler/runtime invariants rather than
optional `ConstraintSpec` beads.

### Paper Constraint Inventory

"Exact" below means the registered rule implements the paper's local constraint without an
added mathematical approximation (loopy Bethe inference remains globally approximate on
cyclic graphs).

| Paper construction | Template / compiler representation | Execution class | Rule, ledger owner, and test authority |
|---|---|---|---|
| Normalization (Part I §2.1, Part II Eq. 2a) | Implicit invariant; all plans emit normalized beliefs | Exact for all registered families | `_norm_pad` & `NATURAL_FAMILIES` normalizers; `ledger.make_belief_energy`; `test_fully_observed_marginals_and_bfe`, `test_bfe_equals_negative_loglikelihood` |
| Marginalization (Part I Eq. 9c, Part II Eq. 2b) | Implicit paired edge slots, gather/scatter maps, and interior-edge entropy corrections | Exact density consistency at fixed points (except D3 mixtures) | BP/VMP reductions + `ledger.make_belief_energy`; `tests/test_engine_hmm.py`, `tests/test_engine_tree.py` |
| Gaussian-mixture projection ([D3](../derivations/D03-gaussian-mixtures.md)) | `gaussian_mixture(_linear)` collapses Gaussian-edge mixtures to matching mean/covariance | Moment matching gives an approximate BFE with no general evidence bound | `kernels/mixg.py`, `ledger.make_belief_energy` (collapsed Gaussian edge entropy); `tests/test_mixg.py` |
| Joint node factorization (Part I §5.1) | Default (`GroupPlan.mode="bp"` when no factorization bead is attached) | Exact BP on trees; Bethe approximation on loopy graphs | `BP_UPDATES`, `NODE_ENERGIES`; `tests/test_engine_tree.py`, `tests/test_engine_hmm.py` |
| Naive mean field (Part I Eq. 26, Part II Eq. 7) | `ConstraintKind.MEAN_FIELD` on a factor selects VMP or Dirichlet-VMP | Mean-field / VMP approximation | `VMP_UPDATES`, `VMP_ENERGIES`, Dirichlet VMP rules; `test_vmp_exact_in_conjugate_case`, `test_vmp_differs_from_bp_with_two_free_edges` |
| Structured mean field (Part I Eq. 27) | No role-partition bead (`BoundaryFactorization` is rolling-window metadata only) | Unsupported | Absent from `ConstraintKind` |
| Edge / node form constraints (Part I Eqs. 28–29) | No generic variational-family bead (`VariableSpec` and `FactorType` define the generative model) | Unsupported in general (see terminating `DATA` and `DELTA` below) | Unknown constraint kinds fail deserialization |
| Known data, terminating (Part I Eq. 30, Part II Fig. 3) | `PortRole.DATA` on degree-1 variable; `Engine.bind_data` writes one-hot or conditioned continuous evidence | Exact at registered terminating placements | Port validation requires degree 1; no exterior-edge entropy correction; `tests/test_kalman.py`, `tests/test_ef_engine.py` |
| Known data, non-terminating (Part I Fig. 10) | Degree-2 interior variables cannot carry ports | Unsupported | Rejected by `_check_degrees_and_ports` |
| Fixed model clamp (Part II Fig. 1) | `FactorSpec.param_blobs` binds fixed arrays to parameter roles | Exact model parameter binding | Consumed by packers and rules; `test_blob_bound_node_loses_default`, `test_wire_terminals` |
| Optimized δ / point mass (Part I Eq. 30, Fig. 11) | `ConstraintKind.DELTA` on discrete edge (`delta_pairs`); hardening projects both slots to marginal argmax | Exact discrete point-mass coordinate | Evaluated by ordinary ledger on point mass (`test_map_policy_variant`); continuous and Dirichlet edges fail compile |
| Moment matching (Part I Eq. 31, Fig. 12) | `MOMENT_MATCHING` with `(role, projection="gaussian_first_second")` selecting $\mathbb{E}[X], \mathbb{E}[XX^\top]$ per endpoint | Exact for Gaussian prior/linear; D13 surrogate for nonlinear conditionals | `core/moment_matching.py` validates/migrates; gated by `GaussianBinding` capabilities; `tests/test_moment_matching_schema.py` |
| P-substitution (Part I §4, §5.5; Part II §§3.3–4.1) | `ConstraintKind.P_SUBSTITUTION` + `substituted_role` derives discrete, TM, or hybrid GFE plans | Exact local Fig. 5 fixed-$A$; tentative-decision / `mu3` IS for uncertain $A$; D1 TM & D5 hybrid extensions | Specialized GFE update/energy owns substituted edge in `ledger.make_belief_energy`; unsupported combinations fail compile |
| Trial-time planning → data bead (Part II Fig. 7) | `RollingAgent` pairs immutable planning and filtering templates across carried boundary beliefs | Exact window-transformation oracle on fixed-$A$ discrete joint boundaries; fixed-memory two-window realization elsewhere | `tests/test_constraint_flip.py` (`test_literal_snapshots_record_the_constraint_change_without_rewriting_variables`, `test_two_window_agent_matches_two_step_enumerator_and_local_ledgers`) |

### Part II Figure 5 Message Inventory

Fixed-$A$ messages execute exact local categorical algebra ($U_x = -\bar{z}\cdot\rho$,
combined with state negative entropy and surrounding terms in the composite ledger). Under
uncertain $A$, Appendix C.1's tentative-decision approximation forms predictive $q(x)$ at
$\mathbb{E}[A]$: `learn_a=True` feeds closed-form Dirichlet moments into $\rho$, whereas
explicitly declaring `cffg.mu3_is.v1` enables the importance-sampled functional update
$\mu_3(A)$.

| Paper message | Mathematical form | Production owner & ledger | Test authorities |
|---|---|---|---|
| $\mu_1(c)$ (Fig. 5, App. C.3): predicted $x \to$ goal $c$ | Closed-form $\mathrm{Dir}(c \mid \bar{A}\bar{z} + 1)$ under `goal_uncertainty=dirichlet` | `GoalParameterPlan` pools predictions across shape groups; `goal_parameters.shared_goal_energy` charges once per blob owner | `tests/test_shared_goals.py` (`test_mu1_shared_goal_posterior_and_complete_fe_match_direct_algebra`, 32 sparse float32 contributors) |
| Live categorical preference | `P_SUBSTITUTION` on the sensor output and `MEAN_FIELD` on the facing `matrix_cat` | `GfePlan` absorbs the shared edge once and returns an extrinsic message to each input | [D05.1a](../derivations/D05-hybrid-gfe-epistemics.md#d051a-categorical-prediction-with-a-live-preference-parent), `tests/test_interior_gfe.py`, `tests/test_multiparent_gfe.py` |
| Direct $\mu_2(z)$ (Fig. 5, App. C.4): composite $\to$ state $z$ | Closed-form $\mathrm{softmax}(\rho(\bar{z}))$ at held moments (not iterated standalone per Part II §4.5 divergence warning) | `_gfe_rho`, `gfe_update[_stats]`, `gfe_energy[_stats]` ($-\bar{z}\cdot\rho - H[\bar{z}]$) | `tests/test_gfe.py` (`test_raw_mu2_and_local_energy_match_independent_formula`) |
| Indirect $\mu_2(z)$ (Fig. 5, App. C.5 Eq. 25): composite $\to$ state $z$ with incoming $\mathrm{Cat}(z \mid d)$ | Solve $\bar{z} = \mathrm{softmax}(\rho(\bar{z}) + \log d)$, emit gauge-equivalent $\rho(\bar{z})$ | Gauge-projected globalized Newton `_gfe_solve_result` and `gfe_stationary_stats` with explicit inner status | `tests/test_gfe.py` (`test_newton_matches_brute_force_argmin`, `test_bfe_equals_local_objective_minimum`, vacuous/zero/f32/80-state scale) |
| $\mu_3(A)$ (Fig. 5, App. C.6 Eq. 26): future $(x, z, c) \to$ matrix $A$ | Non-conjugate functional log-density $\bar{z}\cdot\xi(A)$ evaluated via fixed-particle self-normalized IS (`cffg.mu3_is.v1`) | `mu3_log_message`, `mu3_importance_update`, `Engine.prepare_mu3`, `_update_mu3`; one shared KL leaves parameter contribution $-\log Z$ | `tests/test_mu3_derivation.py`, `tests/test_mu3.py` (`test_multiple_slices_add_functional_weights_and_parameter_ledger_once`) |
