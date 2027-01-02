"""Public inference facade over immutable plans and focused runtime owners.

State is pure data (an Equinox pytree of flat, shape-segmented message arrays
plus per-group log-parameters); the step is a pure function of it. Prefix
offsets and logical-slot tables from the Arena are captured as numpy constants
inside the jitted step, so instances sharing a structure batch under
`eqx.filter_vmap` (colony contract).

Free energy: `bfe` evaluates F = Σ_a F[q_a] + Σ_{interior edges} H[q_i]
exactly — node terms from the rule registry, plus the Bethe edge-entropy
correction (interior edges have degree 2, hence counting number d_i − 1 = 1).
On tree graphs at the BP fixed point, F = −log Z.

Module map:
- ``runtime_types`` defines public State and status values.
- ``lifecycle`` and ``mu3_lifecycle`` own state/data and functional preparation.
- ``iteration``, ``exact_strategy`` and ``outer_strategy`` own run control;
  ``run_results`` constructs their public results.
- ``outer_kernels`` owns lazy derivative plans and dynamic runtime context.
- ``ledger`` owns belief and assignment objectives; ``ledger_terms`` owns local terms.
- ``readouts`` owns representation and plan-specific posterior/statistic adapters.
- ``Engine`` composes these owners behind the existing public API.
- ``execution.synchronous`` gathers, combines and damps local factor updates.
- ``schedule_program`` owns stage construction and exact certification units;
  ``execution.transport`` owns shared segmented gathers and scatters.
- ``_make_bfe`` is a compatibility alias for the raw ledger factory.

Paired paths:
- ``Engine.step`` calls the shared sweep; ``Engine.run`` delegates ordinary
  iterations, while ``_run_exact`` consumes the program's exact unit.
- Host ``StateChecks`` and the program's JIT support check share exact-support
  semantics; public ``Engine.bfe`` delegates to ``ObjectiveLedger``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace
from functools import cached_property
from math import isfinite
from typing import Literal

import equinox as eqx
import jax
import numpy as np

from cffg.vm import hybrid_goal_planning as _hybrid_goal_planning, run_results
from cffg.compiler.compiled import NEG as NEG  # noqa: PLC0414
from cffg.compiler.compiled import Arena
from cffg.vm.directed_chain import DirectedChain, after_directed_attempt
from cffg.compiler.directed_chain_plan import recognize_directed_chain
from cffg.vm.exact_strategy import ExactRunStrategy
from cffg.vm.execution import (
    parameters as _parameters,
)
from cffg.vm.execution.clamps import sweep_parameters
from cffg.vm.execution.owners import SCHEDULED_EXECUTORS
from cffg.vm.arena_tables import ArenaTables
from cffg.vm.reserved_parameters import ReservedParameters, numeric_parameters
from cffg.vm.execution.shared import belief_energy
from cffg.vm.execution.synchronous import make_sweep
from cffg.vm.execution.transport import _disc_both as _disc_both  # noqa: PLC0414
from cffg.vm.execution.transport import _disc_rows as _disc_rows  # noqa: PLC0414
from cffg.vm.execution.transport import _gauss_rows as _gauss_rows  # noqa: PLC0414
from cffg.vm.execution.transport import _obs_rows as _obs_rows  # noqa: PLC0414
from cffg.vm.compiled_iteration import controller_for
from cffg.vm.iteration_tolerance import resolve_hardening, validate_damping
from cffg.vm.iteration import (
    IterationPolicy, IterationServices, allows_initial_undefined_energy, run_iterations,
)
from cffg.vm.execution.failures import FailureIndex
from cffg.vm.readouts import energy as _energy_readout
from cffg.vm.ledger import AssignmentScore, ObjectiveLedger, constraint_satisfied
from cffg.vm.ledger import make_belief_energy as _make_bfe
from cffg.vm.lifecycle import StateLifecycle
from cffg.vm.mu3_lifecycle import Mu3Lifecycle, Mu3PlanView, Mu3StateView
from cffg.vm.outer import (
    OuterChart,
    OuterKernelPlan,
)
from cffg.vm.outer import OuterTerminationReason as OuterTerminationReason  # noqa: PLC0414
from cffg.vm.outer_certificate import CategoricalRootCertificate
from cffg.vm.outer_kernels import OuterKernelProvider
from cffg.vm.outer_strategy import OuterServices, OuterTrustRegionStrategy
from cffg.vm.outer_structure import OuterStructure
from cffg.vm.readouts import discrete as _discrete_readouts
from cffg.vm.readouts import exponential_family as _exponential_family_readouts
from cffg.vm.readouts import gaussian as _gaussian_readouts
from cffg.vm.readouts import hybrid as _hybrid_readouts
from cffg.vm.readouts import parameters as _parameters_readouts
from cffg.vm.readouts import recurrence as _recurrence_readouts, regions as _regions
from cffg.vm.readouts import registered as _registered_readouts
from cffg.vm.readouts import sensing as _sensing_readouts
from cffg.vm.readouts.selection import EdgeSelection
from cffg.vm.readouts.types import DirichletMarginal as DirichletMarginal  # noqa: PLC0414
from cffg.vm.readouts.types import EfMarginal as EfMarginal  # noqa: PLC0414
from cffg.vm.runtime_checks import state_is_finite
from cffg.core.clock import TickCursor
from cffg.vm import assignment, ticks
from cffg.vm.runtime_types import TickResult
from cffg.vm.runtime_types import (
    InferenceError as InferenceError,  # noqa: PLC0414
)
from cffg.vm.runtime_types import (
    Mu3ScoreResult as Mu3ScoreResult,  # noqa: PLC0414
)
from cffg.vm.runtime_types import (
    RunResult as RunResult,  # noqa: PLC0414
)
from cffg.vm.runtime_types import (
    RunStatus as RunStatus,  # noqa: PLC0414
)
from cffg.vm.runtime_types import (
    State as State,  # noqa: PLC0414
)
from cffg.vm.runtime_types import (
    _replace as _replace,  # noqa: PLC0414
)
from cffg.vm.schedule import Schedule, eliminated_slot_sets
from cffg.vm.observed_hubs import ObservedHubs
from cffg.vm.schedule_program import ScheduleProgram, build_schedule_program, iteration_support


class Engine:
    """Compiled, executable model. Construction is cheap; `step` is jitted.

    ``schedule`` selects the message-passing schedule (cff-d56d): "auto"
    builds the strongest schedule the topology admits — exact two-pass for
    acyclic BP over the discrete/Gaussian/EF arenas, colored sweeps for
    loopy pure BP, block-phased mixed scheduling when iterative structures
    (vmp/GFE/constraints/hybrid/prec) are present — and floods otherwise.
    "flood" forces flooding; "two_pass" requires the exact schedule and
    raises when the model is outside its contract. A prebuilt
    :class:`~cffg.vm.schedule.Schedule` is validated against this arena's
    structure fingerprint and rejected on mismatch."""

    _observed_hubs = None
    has_gfe = False

    def __new__(cls, *args, **kwargs):
        from cffg.compiler.interval_plan import IntervalForest

        arena = args[0] if args else kwargs.get("arena")
        if cls is Engine and isinstance(arena, IntervalForest):
            from cffg.vm.interval_engine import IntervalEngine

            cls = IntervalEngine
        return super().__new__(cls)

    def __init__(
        self,
        arena: Arena,
        schedule: str | Schedule = "auto",
        *,
        cut_observed_data: bool = True,
        stage_unroll_limit: int = 4,
        mu3_samples: int = 256,
        mu3_min_ess_fraction: float = 0.1,
    ):
        if mu3_samples <= 0:
            raise ValueError("mu3_samples must be positive")
        if not 0.0 < mu3_min_ess_fraction <= 1.0:
            raise ValueError("mu3_min_ess_fraction must be in (0, 1]")
        self.arena = arena
        self._schedule_selection = schedule
        self._alternate_engines = {}
        if stage_unroll_limit < 0:
            raise ValueError("stage_unroll_limit must be nonnegative")
        self.stage_unroll_limit = stage_unroll_limit
        self.cut_observed_data = cut_observed_data
        self._failure_names = FailureIndex(arena).names
        self._state_lifecycle = StateLifecycle(arena)
        self._has_mean_field = (any(group.mode == "vmp" for group in arena.groups)
                                 or any(g.parent_card or g.channel_keys or (g.learned and not (g.goal_learned or g.mu3))
                                        for g in arena.gfe_groups))
        for group in arena.groups:
            if group.kernel is not None and arena.semiring not in group.kernel.binding.semirings:
                raise ValueError(f"kernel {group.kernel.impl_id!r} does not support {arena.semiring!r}")
        self.mu3_samples = int(mu3_samples)
        self.mu3_min_ess_fraction = float(mu3_min_ess_fraction)
        self._mu3_lifecycle = None
        if arena.mu3_groups:
            groups = {g.name: g for g in arena.gfe_groups if g.mu3}
            self._mu3_lifecycle = Mu3Lifecycle(
                Mu3PlanView(
                    plans=arena.mu3_groups,
                    moment_groups=tuple(groups),
                    latent_indices={
                        plan.name: arena.message_indices(
                            groups[plan.gfe_name].gather_z[plan.rows], plan.cards[1]
                        )
                        for plan in arena.mu3_groups
                    },
                )
            )
        self.tables = ArenaTables.from_arena(arena)
        self._hybrid = None
        if arena.hybrid_regions:
            from cffg.vm.hybrid import HybridProgram

            if self.has_adaptive_gaussian or arena.gfe_groups or arena.gfe_tm_groups or arena.hybrid_gfe_groups:
                raise ValueError(f"{arena.hybrid_regions[0].gates[0]}: no joint EC and outer trust-region solve")
            self._hybrid = HybridProgram(arena)
        self._bfe = (eqx.filter_jit(self._hybrid.ledger()) if self._hybrid
                     else jax.tree_util.Partial(belief_energy, self.tables))
        self._ledger = ObjectiveLedger(arena, self._bfe)
        program = build_schedule_program(
            arena, schedule, SCHEDULED_EXECUTORS,
            make_sweep=self._hybrid.sweep if self._hybrid else make_sweep, free_energy=self._bfe,
            tables=self.tables, stage_unroll_limit=stage_unroll_limit,
        )
        self._schedule_program = program
        self.schedule = program.schedule
        self.has_gfe = bool(arena.gfe_groups or arena.gfe_tm_groups or arena.hybrid_gfe_groups)
        if cut_observed_data and schedule == "auto" and self.schedule.kind == "colored" and arena.data_slots:
            hubs = ObservedHubs(arena, self.tables, program.step, self._bfe, stage_unroll_limit)
            if hubs.ports:
                self._observed_hubs = hubs
        self._step = program.step
        self._iter_step = program.iter_step
        self._propagate = program.propagate
        self._prime = program.prime
        self._ordinary_hooks = (program.iter_step, program.prime, self._bfe)
        self._reconstruct = program.reconstruct
        self._exact_unit = program.exact_unit
        self.scan_registerized = program.scan_registerized
        self._outer_eliminated: dict[str, frozenset[int]] = (
            eliminated_slot_sets(arena) if self.schedule.kind == "mixed" else {}
        )
        self._outer_kernels = OuterKernelProvider()
        self._outer_kernel_cache = self._outer_kernels.cache
        self.directed_chain_plan = recognize_directed_chain(arena) if schedule == "auto" else None
        self._directed = (DirectedChain(arena, self.directed_chain_plan)
                          if self.directed_chain_plan is not None else None)

    # -- state construction ---------------------------------------------

    def init_state(self) -> State:
        return self._init_state_with_params(self._state_lifecycle.initial_parameters())

    def _init_state_with_params(self, params: dict[str, jax.Array]) -> State:
        """Initialize a member from its own resolved parameters, including functional overlays."""
        if self._mu3_lifecycle is not None:
            params = self._mu3_lifecycle.initialize_parameters(
                params, samples=self.mu3_samples
            )
        if self.arena.reservation is not None:
            params = ReservedParameters.pack(params, self._state_lifecycle.parameter_rows)
        return self._state_lifecycle.init_state(params)

    def _prepared_state(self, state):
        if self.arena.reservation is not None and not isinstance(state.params, ReservedParameters):
            return _replace(state, params=ReservedParameters.pack(state.params, self._state_lifecycle.parameter_rows))
        return state

    @classmethod
    def from_template(cls, template, *, arrays=None, root=None, semiring="sum", reserve=False, **options):
        from cffg.compiler import compile_template
        return cls(compile_template(template, arrays=arrays, root=root, semiring=semiring, reserve=reserve), **options)

    def _uniform_messages(self) -> jax.Array:
        return self._state_lifecycle.uniform_messages()

    def prepare_mu3(self, state: State, key: jax.Array) -> tuple[State, jax.Array]:
        """Draw one fixed particle set per functional parameter group.

        The supplied key is split exactly once per group and the returned key
        is the only key callers should use for a later refresh. A proposal is
        refused unless every Dirichlet concentration is finite and strictly
        positive, and tied slices must expose the same base posterior.
        """
        if self._mu3_lifecycle is None:
            return state, key
        prepared, next_key = self._mu3_lifecycle.prepare(
            Mu3StateView(state.messages, state.params), key, samples=self.mu3_samples
        )
        return _replace(state, params=prepared.params), next_key

    def _require_mu3_ready(self, state: State) -> None:
        if self._mu3_lifecycle is not None:
            self._mu3_lifecycle.require_ready(Mu3StateView(state.messages, state.params))

    def _update_mu3(self, state: State) -> tuple[State, float, int, float]:
        if self._mu3_lifecycle is None:
            return state, 0.0, 0, 0.0
        updated, delta, code, residual = self._mu3_lifecycle.update(
            Mu3StateView(state.messages, state.params),
            samples=self.mu3_samples,
            min_ess_fraction=self.mu3_min_ess_fraction,
        )
        return _replace(state, params=updated.params), delta, code, residual

    @property
    def has_adaptive_gaussian(self) -> bool:
        return any(
            g.kernel is not None and g.kernel.binding.iterative
            for g in self.arena.gauss_groups
        )

    @property
    def requires_outer(self):
        """Whether default inference needs a globalized outer solve."""
        return self.has_gfe or self.has_adaptive_gaussian

    def _solver_options(self, solver, damp, alternatives):
        """Check solver names and explicit fallback consent before using any state."""
        from cffg.vm.runtime_types import fallback

        validate_damping(damp)
        if alternatives:
            return fallback(self, solver, alternatives)
        if solver not in ("auto", "trust_region", "compiled_trust_region", "picard"):
            raise ValueError(
                "outer_solver must be 'auto', 'trust_region', 'compiled_trust_region', or 'picard'"
            )
        return None

    def _use_trust_region(self, solver, damp):
        if solver == "compiled_trust_region" and (
                not self.has_gfe or self.has_adaptive_gaussian or self.arena.mu3_groups):
            raise ValueError("compiled_trust_region requires deterministic GFE without adaptive Gaussian updates")
        if solver == "picard" and self.has_adaptive_gaussian:
            raise ValueError("adaptive Gaussian inference requires residual globalization")
        if solver == "trust_region" and not self.requires_outer:
            raise ValueError("outer_solver='trust_region' requires a GFE or adaptive Gaussian plan")
        enabled = solver != "picard" and self.requires_outer
        if enabled and damp:
            raise ValueError("damp does not apply to mixed-GFE or adaptive trust-region inference")
        return enabled

    @property
    def objective_metadata(self):
        """Per-Gaussian-factor energy conventions, including adaptive surrogates."""
        return self._ledger.metadata

    @property
    def objective_contract(self):
        """Describe the semiring's score. Max-product scores its decoded assignment exactly."""
        return self._ledger.contract

    def plan(
        self, state: State, *, action_edges, candidates=None, mode="auto", max_paths=None,
        max_sweeps=None, clique_width=2, n_iters=100, tol=1e-7,
        allow_budget_fallback=False, **run_options,
    ):
        """Read named actions using chain planning or ordinary message passing.

        Auto chooses BP for non-chain models. Exceeding the live path budget
        raises PathLimitExceeded unless allow_budget_fallback is explicitly set.
        Gaussian marginals return (mean, covariance). To optimize a shared
        command instead, supply finite candidates [choice, coordinate] on
        Gaussian DATA input edges. Each row binds all these actions before
        inference. Supply cursor, optional keyed options and scheduled learner
        to preview the next clocked action with its carried prior. Check status
        before using the winning command and scores.
        """
        from cffg.vm.planning import plan

        return plan(self, state, action_edges, mode, max_paths, max_sweeps,
                    clique_width, n_iters, tol, allow_budget_fallback, run_options, candidates)

    @cached_property
    def _separator(self):
        from cffg.vm.separator import SeparatorPlan

        return SeparatorPlan(getattr(self, "_ledger", None))

    def separator_cost(self):
        """Preflight local solves, clique width, table work and numeric storage."""
        return self._separator.cost

    def condition_discrete(self, state: State, *, budget):
        """Compute exact evidence on discrete models and conditional Gaussian forests.

        An integer bounds local solves and largest table size separately.
        SeparatorBudget specifies independent solve, work and byte limits.
        This explicit readout never runs or replaces ordinary BP.
        """
        return self._separator.condition(state, budget)

    def plan_hybrid(
        self, state: State, *, mode: Literal["auto", "paired", "exact"] = "auto",
        max_paths: int | None = None,
        max_sweeps: int | None = None,
        clique_width: int = 2,
    ) -> _hybrid_goal_planning.HybridGoalPlan | _hybrid_goal_planning.PairedHybridGoalPlan:
        """Condition a switching chain on DATA and normalized Gaussian BFE goals.

        Read current point parameters, including Learnables.write updates.
        Planning neither changes sufficient statistics nor advances the state.

        Auto enumerates up to 64 supported action sequences. Above that cutoff
        it uses paired inference when live actions share A and Q at every step.
        The variational law couples clique_width consecutive actions (2, 3, or 4).
        Switching A or Q requires exact enumeration. max_paths caps enumeration
        (default 4096). max_sweeps caps paired inference (default 128). A lower
        path budget also lowers the exact-first cutoff. Explicit modes select
        their solver directly. Numerical range failures raise FloatingPointError.
        """
        return _hybrid_goal_planning.plan_hybrid(
            self.arena, state, mode=mode, max_paths=max_paths, max_sweeps=max_sweeps,
            clique_width=clique_width,
        )

    def hybrid_gfe_diagnostics(
        self, state: State
    ) -> dict[str, dict[str, np.ndarray | float | str | None]]:
        """D5 objective channels and exact-mixture entropy bounds by factor."""
        return _hybrid_readouts.hybrid_gfe_diagnostics(
            self.arena, state,
        )

    def mu3_diagnostics(self, state: State) -> dict[str, dict[str, np.ndarray | float | str]]:
        """Per-group weighted moments and stochastic diagnostics."""
        if self._mu3_lifecycle is None:
            return {}
        return self._mu3_lifecycle.diagnostics(Mu3StateView(state.messages, state.params))

    def _mu3_result_diagnostics(
        self, state: State
    ) -> tuple[tuple[float, ...], tuple[float, ...], tuple[RunStatus, ...]]:
        if self._mu3_lifecycle is None:
            return (), (), ()
        return self._mu3_lifecycle.result_diagnostics(
            Mu3StateView(state.messages, state.params)
        )

    def score_mu3_epochs(
        self,
        state: State,
        *,
        key: jax.Array,
        epochs: int,
        burn_in: int,
        n_iters: int,
        tol: float,
        damp: float = 0.0,
    ) -> Mu3ScoreResult:
        """Average complete FE over independently refreshed particle epochs.

        Every retained epoch must itself converge. Burn-in only chooses which
        converged epoch scores enter the mean; it never certifies convergence.
        """
        if self._mu3_lifecycle is None:
            raise ValueError("score_mu3_epochs requires a compiled mu3 evaluator")
        return self._mu3_lifecycle.score_epochs(
            state,
            prepare=self.prepare_mu3,
            run=self.run,
            key=key,
            epochs=epochs,
            burn_in=burn_in,
            n_iters=n_iters,
            tol=tol,
            damp=damp,
        )

    def bind_data(self, state: State, observations: dict) -> State:
        """Return a new state with a partial DATA update. Omitted ports keep their values.

        Categorical integers clamp a label. None restores a uniform message.
        Gaussian vectors and exponential-family scalars bind numeric observations.
        None clears their masks while retaining the cached values. Invalid input
        leaves the supplied state intact.
        """
        bound = self._state_lifecycle.bind_data(state, observations)
        if self._observed_hubs is not None:
            return self._observed_hubs.reset_changed_evidence(state, bound, observations, self._state_lifecycle)
        return bound

    @cached_property
    def _factor_components(self):
        return ticks.factor_components(self.arena.endpoints)

    @cached_property
    def _observation_sources(self):
        return ticks.observation_sources(self.arena)

    def boundary(self, state, cursor=None, *, learner=None):
        """Read a TickResult or a committed state, cursor and optional learner."""
        from cffg.vm.boundary import boundary

        return boundary(self, state, cursor, learner=learner)

    def run_tick(self, state, cursor: TickCursor, n_iters: int, *, events=(), execution=None,
                 elapsed=1, learner=None, tol=1e-6, expected=None, carry_budget=None, **options) -> TickResult:
        """Publish one simultaneous solve, cursor and optional learner atomically.

        Retain the returned state, cursor and learner together. Command readouts
        renew on the right boundary. Failed attempts return the original boundary
        alongside their diagnostic RunResult. Retries spend no solver budget.
        A carry_budget requests exact conditioning for categorical JOINT
        carry only. The ordinary solve still owns its ledger and commands.
        """
        if expected is not None:
            from cffg.vm.boundary import check

            check(expected, self.boundary(state, cursor, learner=learner))
        return ticks.run_tick(self, state, cursor, n_iters, events, execution, elapsed, learner,
                              dict(tol=tol, **options), carry_budget=carry_budget)

    def _scheduled(self, schedule):
        if schedule is not None and schedule != self._schedule_selection:
            if schedule not in ("auto", "flood", "two_pass"):
                raise ValueError(f"unknown schedule {schedule!r}")
            if schedule not in self._alternate_engines:
                self._alternate_engines[schedule] = Engine(
                    self.arena, schedule, cut_observed_data=self.cut_observed_data,
                    stage_unroll_limit=self.stage_unroll_limit, mu3_samples=self.mu3_samples,
                    mu3_min_ess_fraction=self.mu3_min_ess_fraction,
                )
            return self._alternate_engines[schedule]
        return self

    def _conditioned_exact(self, state):
        if self._observed_hubs is not None:
            return self._observed_hubs.for_mask(self._observed_hubs.mask(state))
        return None

    def schedule_for(self, state):
        """Return the auto schedule applicable to the current external observations."""
        selected = self._conditioned_exact(state)
        return self.schedule if selected is None else selected[0]

    # -- execution --------------------------------------------------------

    def step(self, state: State, damp: float = 0.0, harden: bool = True) -> State:
        validate_damping(damp)
        state, _, mu3_code, _ = self._update_mu3(self._prepared_state(state))
        if mu3_code:
            outcome = "budget exhausted" if mu3_code == 1 else "diverged"
            raise RuntimeError(f"mu3 importance update {outcome}; use Engine.run for status")
        state = self._state_lifecycle.refresh_assignments(state)
        assignment.check_width(self.arena, state)
        updated, inner_code = self._step_with_status(state, damp, harden)
        if inner_code:
            raise RuntimeError(
                "factor-local inference diverged; use Engine.run for status"
            )
        return updated

    def _step_with_status(self, state, damp, harden):
        msgs, g_eta, g_lam, ef_eta, _, inner_code, *_ = self._step(
            state.messages, state.g_eta, state.g_lam, state.g_obs, state.g_mask,
            state.ef_eta, state.ef_obs, state.ef_mask, sweep_parameters(state), damp, harden,
        )
        return _replace(state, messages=msgs, g_eta=g_eta, g_lam=g_lam, ef_eta=ef_eta), int(inner_code)

    def _certify_directed(self, state, evidence, tolerance):
        from cffg.vm.directed_chain_certificate import ChainCertificate, certify

        check = certify(self.arena, state, self._directed.linearize, evidence, tolerance)
        if not check.passed:
            return check
        # The compiled rule can round differently from the independent host reference.
        successor, code = self._step_with_status(state, 0., True)
        if code:
            raise FloatingPointError("directed candidate failed the engine update")
        return ChainCertificate.measure(
            (state.g_eta, state.g_lam),
            (successor.g_eta, successor.g_lam),
            self.bfe(state), self.bfe(successor), evidence, tolerance,
        )

    def _can_run_exact(self, n_iters: int, damp: float, harden_last: int) -> bool:
        return (
            self._propagate is not None
            and n_iters >= 1
            and damp == 0.0
            and (harden_last == 0 or not len(self.arena.delta_pairs))
        )

    def run(
        self,
        state: State,
        n_iters: int,
        *,
        tol: float | None = None,
        damp: float = 0.0,
        harden_last: int | None = None,
        outer_solver: str = "auto",
        fallback_solvers: tuple[str, ...] = (),
        compute_root_gradient: bool = False,
        lint: bool = False,
        schedule: str | None = None,
    ) -> RunResult:
        """Flood up to ``n_iters`` sweeps and return explicit termination data.

        Ordinary iteration validates a candidate with an undamped sweep,
        requiring normalized messages, exact support and free energy to
        remain stationary. The verification sweep leaves the candidate and
        its traces unchanged. Max-product checks the decoded objective
        instead of free energy. On forests, map_certificate also compares
        the returned labels with the independent inward optimum. Damping must satisfy ``0 <= damp < 1``.

        With ``tol=None`` the requested fixed sweep budget is always consumed
        and the status is ``budget_exhausted`` unless the run fails earlier.
        Callers that require actionable beliefs should use
        ``result.require_converged()``.

        Sum-mode Gaussian/EF initialization can consume several sweeps before the
        ledger is finite. A positive budget ending without any finite energy
        reports divergence with ``undefined_objective``. No hidden restart or
        automatic damping extends the requested work budget.

        Eligible Gaussian Taylor chains on CPU can use a checked directional
        solve in auto mode when a tolerance is supplied. A rejected candidate
        spends one iteration before the coupled solver uses the remaining
        budget. ``outer_solver="trust_region"`` selects the coupled reference.

        On adaptive Gaussian graphs, supplying ``fallback_solvers=("trust_region",)``
        allows an explicit compiled or Picard request to switch before iteration.
        The switch emits a warning and records ``solver_dispatch`` on the result.
        The graph, bound data, objective and budget remain unchanged.

        Mixed-GFE plans use the proof-backed trust-region residual solver by
        default. ``damp`` remains a Picard/flooding parameter and is rejected
        for that path; select ``outer_solver="picard"`` explicitly to retain
        the legacy fixed-damping iteration as a diagnostic. Set
        ``compute_root_gradient=True`` to request the exact merit gradient
        when a smooth categorical candidate already meets primal tolerance. For deterministic
        GFE, ``outer_solver="compiled_trust_region"`` runs fixed-support phases
        on device. It trades extra first-call compilation and memory for reuse.

        δ form-constraints must not fire while beliefs are still garbage — a
        premature pointmass locks in its own arbitrary argmax. With
        `harden_last=k` (default: k = n_iters // 2 when δ edges exist), the
        first phase runs soft to coherence, then δ edges harden for the final
        k sweeps so decisions commit sequentially. Without delta constraints,
        a valid ``harden_last`` request has no effect. Set ``lint=True`` to
        warn if this run disables hardening on a DELTA-constrained arena.

        Two-pass schedules (cff-d56d): when the engine compiled an exact
        directed schedule and the call keeps its contract (``damp=0``, no
        hardening phase, at least one iteration), the run executes the
        schedule once instead of flooding: each directed message is updated
        O(1) times, a certification sweep measures the true fixed-point
        residual, and the status is ``converged`` when that residual passes
        the elementwise dtype-scaled mixed absolute/relative certificate
        (also with ``tol=None`` — the schedule proves the fixed point, so no
        sweep budget applies)."""
        dispatch = self._solver_options(outer_solver, damp, fallback_solvers)
        if dispatch is not None:
            import warnings

            warnings.warn(
                f"{dispatch.requested_mode} switched to {dispatch.effective_mode} "
                f"for {dispatch.approximation} because {dispatch.reason}",
                RuntimeWarning, stacklevel=2,
            )
            result = self.run(state, n_iters, tol=tol, damp=damp, harden_last=harden_last,
                              outer_solver=dispatch.effective_mode, schedule=schedule,
                              compute_root_gradient=compute_root_gradient, lint=lint)
            return replace(result, solver_dispatch=dispatch)
        selected = self._scheduled(schedule)
        if selected is not self:
            return selected.run(
                state, n_iters, tol=tol, damp=damp, harden_last=harden_last,
                outer_solver=outer_solver, compute_root_gradient=compute_root_gradient, lint=lint,
            )

        state = self._prepared_state(state)
        if n_iters < 0:
            raise ValueError("n_iters must be non-negative")
        self._require_mu3_ready(state)
        harden_last = resolve_hardening(n_iters, harden_last, len(self.arena.delta_pairs) > 0)
        if lint and harden_last == 0 and len(self.arena.delta_pairs):
            import warnings

            warnings.warn(
                f"[delta_hardening_disabled] Run on {self.arena.template_name!r} disables "
                f"hardening for {len(self.arena.delta_pairs)} DELTA-constrained edge(s).",
                UserWarning, stacklevel=2,
            )
        state = self._prepare_message_support(state, n_iters)
        if self._can_run_exact(n_iters, damp, harden_last):
            return self._run_exact(state, tol)
        if n_iters and damp == 0 and not harden_last:
            selected = self._conditioned_exact(state)
            if selected is not None:
                return self._run_exact(state, tol, unit=selected[1])
        if self._use_trust_region(outer_solver, damp):
            if (self._directed is not None and outer_solver == "auto" and n_iters > 0
                    and tol is not None and isfinite(tol) and tol >= 0
                    and self._directed.admits(state)):
                proposal = self._directed.run(state, tol, self._certify_directed)
                if (proposal.termination_reason is not OuterTerminationReason.DIRECTED_CHAIN_UNCERTIFIED
                        or n_iters == 1):
                    return proposal
                return after_directed_attempt(self._run_outer_trust_region(
                    state, n_iters - 1, tol=tol, harden_last=0,
                    compute_root_gradient=compute_root_gradient))
            if outer_solver == "compiled_trust_region":
                return self._run_outer_batch([state], n_iters, tol=tol, harden_last=harden_last,
                                             compute_root_gradient=compute_root_gradient)[0]
            return self._run_outer_trust_region(
                state, n_iters, tol=tol, harden_last=harden_last,
                compute_root_gradient=compute_root_gradient,
            )

        if self._mu3_lifecycle is not None or "_update_mu3" in vars(self):
            outcome = run_iterations(
                state, self._iteration_program(), services=self._iteration_services(),
                policy=self._iteration_policy(state, tol), n_iters=n_iters,
                damp=damp, harden_last=harden_last,
            )
        else:
            outcome = controller_for(self).run_single(
                state, n_iters=n_iters, damp=damp, harden_last=harden_last, tol=tol,
            )
        ess, log_normalizers, mu3_statuses = self._mu3_result_diagnostics(outcome.state)
        result = run_results.finalize_iteration(
            outcome,
            factor_names=self._failure_names,
            legacy_picard=self.has_gfe,
            mu3_ess=ess,
            mu3_log_normalizers=log_normalizers,
            mu3_statuses=mu3_statuses,
        )
        return self._finalize_messages(result, zero_budget=n_iters == 0)

    def _prepare_message_support(self, state, n_iters):
        if n_iters:
            state = self._state_lifecycle.refresh_assignments(state)
            if self._hybrid:
                state = self._state_lifecycle.refresh_hybrid_support(state)
        if n_iters and self.arena.semiring == "max" and self._has_zero_support(state):
            from cffg.vm.tree_map import refresh_support

            return refresh_support(self, state)
        return state

    def _variational_collapse(self, state):
        # An expectation of log zero can kill every label of a live factor.
        # Only a fresh contradiction is evidence against the bound model.
        return self._has_mean_field and not self._has_zero_support(
            self._state_lifecycle.evidence_only(state), model_only=True
        )

    def _finalize_messages(self, result, *, zero_budget=False):
        result = assignment.width_failure(self.arena, result)
        if result.status is RunStatus.UNSUPPORTED:
            return result
        if self.arena.semiring == "max":
            from cffg.vm.tree_map import certify_result

            result = certify_result(self, result, zero_budget=zero_budget)
        else:
            if self._hybrid:
                state = result.state
                view = _replace(state, params=self._hybrid.restrict(state.params))
                checked = run_results.check_mixtures(self._hybrid.exterior, replace(result, state=view))
                result = replace(checked, state=state)
            else:
                result = run_results.check_mixtures(self.arena, result)
            if result.status is RunStatus.INFEASIBLE and self._variational_collapse(result.state):
                return run_results.variational_collapse(result)
        if result.status is RunStatus.INFEASIBLE:
            from cffg.vm.tree_map import explain_support

            return explain_support(self.arena, result)
        return result

    def _checked_objective(self, state):
        """Reject an inferior or inconsistent assignment at a stationary point."""
        from cffg.vm.tree_map import checked_objective

        return checked_objective(self, state)

    def _iteration_services(self) -> IterationServices:
        return IterationServices(
            self._state_is_finite,
            self._has_zero_support,
            self.bfe,
            self._checked_objective,
            self._update_mu3,
            self.tables,
        )

    def _iteration_policy(self, state: State, tol: float | None) -> IterationPolicy:
        return IterationPolicy.from_dtype(
            state.messages.dtype,
            semiring=self.arena.semiring,
            allow_initial_undefined_energy=allows_initial_undefined_energy(self.arena),
            tol=tol,
        )

    def _iteration_program(self) -> ScheduleProgram:
        return replace(
            self._schedule_program, iter_step=self._iter_step, prime=self._prime
        )

    def _outer_kernel_plan(
        self,
        chart: OuterChart,
        state: State,
        hard_blocks: list[tuple[np.ndarray, np.ndarray, jax.Array]],
    ) -> OuterKernelPlan:
        return self._outer_kernels.plan(
            chart, state, hard_blocks,
            iter_step=self._iter_step, reconstruct=self._reconstruct,
            belief_kernel=self._bfe,
        )

    def _run_outer_trust_region(
        self,
        state: State,
        n_iters: int,
        *,
        tol: float | None,
        harden_last: int,
        compute_root_gradient: bool = False,
    ) -> RunResult:
        return self._run_outer_batch(
            [state], n_iters, tol=tol, harden_last=harden_last, compiled=False,
            compute_root_gradient=compute_root_gradient,
        )[0]

    def _run_outer_batch(self, states, n_iters, *, tol, harden_last, compiled=True, compute_root_gradient=False):
        from cffg.vm.outer_batch import run_phases
        if n_iters and self._state_lifecycle.assignments:
            states = [self._state_lifecycle.refresh_assignments(s) for s in states]
        strategy = OuterTrustRegionStrategy(
            structure=OuterStructure.from_arena(self.arena),
            hardening=tuple(self.arena.delta_slot_groups),
            eliminated=self._outer_eliminated,
            root_certificate=None if compute_root_gradient else CategoricalRootCertificate.from_engine(self),
            kernel_provider=self._outer_kernel_plan,
            stage_kernel=self._outer_kernels.stage if compiled else None, ledger=self._bfe,
            iter_step=self._iter_step,
            prime=self._prime,
            reconstruct=self._reconstruct,
            adaptive_gaussian=self.has_adaptive_gaussian,
            startup=self._schedule_program.startup,
            services=OuterServices(
                self._state_is_finite,
                self._has_zero_support,
                self.bfe,
                self._update_mu3 if self.arena.mu3_groups else None,
            ),
        )

        def member(state):
            if not any(g.obs_rows is not None for g in self.arena.mix_groups):
                return strategy
            return replace(strategy, structure=OuterStructure.from_arena(self.arena, state.g_mask))

        outcomes = run_phases([member(state).phases(state, n_iters, tol=tol, harden_last=harden_last)
                               for state in states])
        return [self._outer_result(outcome) for outcome in outcomes]

    def _outer_result(self, outcome):
        ess, log_normalizers, mu3_statuses = self._mu3_result_diagnostics(outcome.state)
        result = run_results.finalize_outer(
            outcome,
            factor_names=self._failure_names,
            mu3_ess=ess,
            mu3_log_normalizers=log_normalizers,
            mu3_statuses=mu3_statuses,
        )
        return self._finalize_messages(result)

    def _run_exact(self, state: State, tol: float | None, *, unit=None) -> RunResult:
        outcome = ExactRunStrategy(
            self._exact_unit if unit is None else unit, self.arena.semiring, self._state_is_finite, self._checked_objective
        ).run(state, tol)
        result = run_results.finalize_exact(outcome, factor_names=self._failure_names)
        return self._finalize_messages(result)

    @staticmethod
    def _state_is_finite(state: State) -> bool:
        return state_is_finite(state)

    def _has_zero_support(self, state: State, *, model_only=False) -> bool:
        intervals = self._state_lifecycle.intervals
        if intervals and intervals.empty(self.arena, state):
            return True
        if isinstance(state.params, ReservedParameters):
            state = _replace(state, params=numeric_parameters(state.params))
        return bool(iteration_support(self.tables, state, model_only=model_only))

    # -- readouts ---------------------------------------------------------

    def marginals(self, state: State, edges: EdgeSelection = None) -> dict[str, np.ndarray]:
        """Categorical probabilities for all edges or the named subset, in first-occurrence order."""
        return _discrete_readouts.marginals(self.arena, state, edges=edges)

    def eig(self, state: State, query_edge: str, ports: Iterable[str] | str) -> dict[str, float]:
        """Mutual information in nats on categorical or linear Gaussian trees, per missing DATA port."""
        return _sensing_readouts.information_gain(self.arena, state, query_edge, ports)

    def interval_marginals(self, state, edges: EdgeSelection = None):
        """Normalized cells on interval edges, in their declared coordinates."""
        from cffg.vm.readouts.selection import selected_edges

        selected_edges(self.arena, edges, "interval", lambda _: 0)
        return {}

    def node_beliefs(self, state: State) -> dict[str, np.ndarray]:
        """Factor name -> the node belief q_a, the object conjugate updates
        integrate against (cff-cd1i): e.g. a transition_mixture's q_a(z', z, u)
        is the smoothed pairwise marginal whose slices are Dirichlet count
        increments for B-learning.

        BP groups: exact q_a ∝ f_a · Π incoming, shaped [*cards]. VMP groups:
        the mean-field belief (outer product of edge marginals) — the correct
        expectation measure under that bead. Equality nodes report the shared
        marginal [k] (their joint lives on the diagonal). GFE composites and
        Gaussian groups are not included: composites own their update path
        (agent A-learning), Gaussian sufficient stats land with cff-7c5o."""
        return _discrete_readouts.node_beliefs(
            self.arena, state,
        )

    def dirichlet_marginals(
        self, state: State
    ) -> dict[str, "DirichletMarginal"]:
        """Parameter-edge name -> proper Dirichlet posterior readout.

        Concentrations are reconstructed from the two packed edge messages:
        the prior's positive ``alpha0`` plus the likelihood's nonnegative
        fractional counts.  Improper pre-sweep state is reported with
        ``proper=False`` and NaN moments rather than resembling a posterior.
        """
        return _parameters_readouts.dirichlet_marginals(
            self.arena, state,
        )

    def goal_marginals(
        self, state: State
    ) -> dict[str, "DirichletMarginal"]:
        """Learned goal-factor name -> its Dirichlet posterior."""
        return _parameters_readouts.goal_marginals(
            self.arena, state, parameter_beliefs=self.dirichlet_marginals,
        )

    def goal_prior_updates(self, state: State) -> dict[str, np.ndarray]:
        """Return converged goal posteriors keyed by serialized prior blob.

        This dictionary is the explicit trial-rollover/checkpoint boundary.
        Reading it does not mutate this state or a future trial's prior.
        """
        return _parameters_readouts.goal_prior_updates(
            self.arena, state, parameter_beliefs=self.dirichlet_marginals,
        )

    def with_goal_priors(
        self, state: State, priors: dict[str, np.ndarray]
    ) -> State:
        """Install trial priors on a fresh state without accumulating sweeps.

        Counts already present on a goal parameter edge prove that the state
        has participated in inference. Callers must start the next trial from
        ``init_state`` rather than add a posterior to an old count message.
        """
        return self._state_lifecycle.with_goal_priors(state, priors)

    @property
    def has_interval_sites(self) -> bool:
        """Whether the ordinary Gaussian ledger contains interval EP sites."""
        return self._state_lifecycle.intervals is not None

    def interval_command(self, result: RunResult, edge: str, indices) -> np.ndarray:
        """Read bounded means after convergence, masking invalid commands with NaNs."""
        intervals = self._state_lifecycle.intervals
        if intervals is None:
            raise ValueError("interval_command requires an interval site")
        indices = tuple(indices)
        dimension = self.arena.edges[edge].dim
        if not indices or len(set(indices)) != len(indices) or any(
            type(i) is not int or not 0 <= i < dimension for i in indices
        ):
            raise ValueError("expected distinct Gaussian coordinate indices")
        return intervals.command(self, result, edge, indices)

    def gaussian_marginal(self, state: State, edge: str) -> tuple[np.ndarray, np.ndarray]:
        """Read one named Gaussian mean and covariance on the host."""
        return _gaussian_readouts.gaussian_marginal(self.arena, state, edge)

    def gaussian_marginals(
        self, state: State, edges: EdgeSelection = None,
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Gaussian moments for all edges or the named subset, in first-occurrence order.

        Improper or unresolved beliefs return shape-preserving NaN means and covariances.
        """
        return _gaussian_readouts.gaussian_marginals(self.arena, state, edges=edges)

    def recurrence_pair_beliefs(
        self, state: State
    ) -> dict[str, dict[str, np.ndarray]]:
        """Factor name -> normalized structured recurrence pair belief.

        Pair rows are source regimes (the ``in`` role) and columns are
        destination regimes (the ``out`` role). ``pair_support`` records
        literal categorical support independently of floating-point
        probability underflow. The readout also exposes the direct Gaussian
        drive moments and D9.12 masses shared by inference and learning.
        Improper inputs preserve support but return shape-correct NaNs and
        ``proper=False`` for numeric fields.
        """
        if self._hybrid:
            rows = _recurrence_readouts.recurrence_pair_beliefs(*_regions.exterior(self._hybrid, state))
            return rows | _regions.rows(self._hybrid, state)[0]
        return _recurrence_readouts.recurrence_pair_beliefs(self.arena, state)

    def gaussian_node_stats(
        self, state: State, *, centered_mixtures: bool = False, centered: bool = False
    ) -> dict[str, dict[str, np.ndarray]]:
        """Factor name -> expected sufficient statistics of the node belief
        (cff-7c5o, D4): the continuous analog of node_beliefs, feeding the
        NIW/MNIW conjugate updates in cffg.kernels.conj.

        gaussian:            {"mean" E[x], "second" E[xxᵀ]}, or mean and
                             covariance with `centered=True`.
        gaussian_linear:     {"Syy" E[yyᵀ], "Syx" E[yx̃ᵀ], "Sxx" E[x̃x̃ᵀ]}
                             with x̃ = [x; 1] (offset column absorbed)
        gaussian_linear_obs: same keys with y fixed at the bound observation,
                             plus "mask" (0.0 = missing: skip the occurrence).
        gaussian_mixture_linear: soft ``responsibility`` plus responsibility-
                             weighted ``Syy``, ``Syx``, and ``Sxx``.
        Linear factors with ``centered=True`` give a joint (out, in) mean,
        cov_xx, and (when out is latent) cov_yy and cov_yx. Mixtures keep
        the component axis and return unweighted conditional moments.
        gaussian_mixture: soft ``responsibility``, ``weighted_mean``, and
                             ``weighted_second``. With ``centered_mixtures=True``
                             return unweighted ``component_mean`` and
                             ``component_covariance`` alongside responsibility.
        recurrence_link: normalized source/destination pair, its marginals and
                             literal support, plus shared D9 masses and direct
                             continuous drive moments.
        Every record includes ``proper``. Improper beliefs or mutated non-PD
        node precisions return ``proper=False`` with NaN sufficient statistics;
        equality nodes are skipped."""
        if self._hybrid:
            pairs, _, nodes, _ = _regions.rows(self._hybrid, state, centered=centered,
                                               centered_mixtures=centered_mixtures)
            arena, view = _regions.exterior(self._hybrid, state)
            pairs.update(_recurrence_readouts.recurrence_pair_beliefs(arena, view))
            return nodes | _gaussian_readouts.gaussian_node_stats(
                arena, view, pair_beliefs=lambda _: pairs,
                centered_mixtures=centered_mixtures, centered=centered)
        return _gaussian_readouts.gaussian_node_stats(
            self.arena, state, pair_beliefs=self.recurrence_pair_beliefs,
            centered_mixtures=centered_mixtures, centered=centered,
        )

    def recurrence_weight_stats(
        self, state: State
    ) -> dict[str, dict[str, np.ndarray]]:
        """Factor-local PG statistics for between-trial recurrence learning.

        The result is keyed by ``recurrence_link`` factor name. ``linear``
        and ``quadratic`` are pair-derived natural-parameter increments for
        independent Gaussian posteriors over each augmented coefficient
        ``[R_il; r_il]``. Scalar predicate and tolerance fields explain an
        improper row.
        """
        if self._hybrid:
            arena, view = _regions.exterior(self._hybrid, state)
            rows = _recurrence_readouts.recurrence_weight_stats(
                arena, view, pair_beliefs=lambda s: _recurrence_readouts.recurrence_pair_beliefs(arena, s))
            return rows | _regions.rows(self._hybrid, state)[1]
        return _recurrence_readouts.recurrence_weight_stats(
            self.arena, state, pair_beliefs=self.recurrence_pair_beliefs,
        )

    def gaussian_mixture_predictives(
        self, state: State, *, entropy: bool = False
    ) -> dict[str, dict[str, np.ndarray]]:
        """Factor-to-output cavity predictives for Gaussian-mixture nodes.

        Each record exposes selector weights, component moments, collapsed
        moments, and ``proper``. The readout deliberately excludes the
        output-facing message and therefore remains suitable for one-step
        prediction after an observation has updated that edge. Request entropy
        bounds on the retained modes with ``entropy=True``. Check
        ``entropy_enclosed`` before using the lower and upper endpoints.
        """
        if self._hybrid:
            return _regions.predictives(self._hybrid, state, entropy)
        return _gaussian_readouts.gaussian_mixture_predictives(
            self.arena, state, entropy=entropy,
        )

    def ef_marginals(self, state: State) -> dict[str, "EfMarginal"]:
        """Edge name -> EF marginal in standard parameters. Observation-family
        edges (poisson/bernoulli DATA ports) carry no messages and are
        skipped. An improper combined belief (e.g. before any sweep) reports
        proper=False with NaN moments — check it before trusting `mean`."""
        return _exponential_family_readouts.ef_marginals(
            self.arena, state,
        )

    def kernel_readouts(self, state: State) -> dict[str, dict[str, np.ndarray]]:
        """Factor name -> the optional readout its FactorKernel declares
        (cff-ri8m): posterior summaries beyond the generic edge marginals,
        computed from the same (inc, params, obs, mask) contract as the
        message/energy callables. Kernels without a readout are skipped."""
        return _registered_readouts.kernel_readouts(
            self.arena, state,
        )

    def bfe(self, state: State) -> float:
        assignment.check_width(self.arena, state)
        return self._ledger.free_energy(
            self._prepared_state(state),
            evaluate=self._bfe,
            zero_support=self._has_zero_support,
            require_ready=self._require_mu3_ready,
        )

    @cached_property
    def _breakdown_kernel(self):
        kernel = self._hybrid.ledger(True) if self._hybrid else _make_bfe(self.arena, detailed=True)
        return eqx.filter_jit(kernel)

    def fe_breakdown(self, state: State) -> _energy_readout.FreeEnergyBreakdown:
        """Signed factor, composite, parameter and interior-edge contributions in nats."""
        if self.arena.semiring == "max":
            raise RuntimeError("min-sum uses Engine.objective, not a free-energy breakdown")
        try:
            self._require_mu3_ready(state)
        except ValueError as exc:
            raise RuntimeError(str(exc)) from exc
        if self._has_zero_support(state):
            return _energy_readout.empty_support(variational=self._variational_collapse(state))
        assignment.check_width(self.arena, state)
        total, blocks = self._breakdown_kernel(
            state.messages, state.g_eta, state.g_lam, state.g_obs, state.g_mask,
            state.ef_eta, state.ef_obs, state.ef_mask, state.params,
        )
        return _energy_readout.unpack(total, blocks)

    def decode(self, state: State) -> dict[str, int]:
        """Return one joint MAP tuple on a max-product forest (D21).

        Conditional ties prefer lexicographically first labels in compiled
        factor role order. Sum-product, loops and DELTA use per-edge modes.
        """
        if self.arena.semiring == "max":
            from cffg.vm.tree_map import traceback

            trace = traceback(self.arena, state)
            if trace is not None and trace.energy is not None:
                return trace.assignment
        return _discrete_readouts.decode(state, marginals=self.marginals)

    def score_assignment(self, state: State, assignment: Mapping[str, int]) -> AssignmentScore:
        """Score one discrete tuple against live parameters and bound DATA."""
        return self._ledger.score_assignment(assignment, state.params, state=state)

    def objective(self, state: State) -> float:
        """Decoded energy. An impossible tuple alone cannot prove empty support."""
        return self.score_assignment(state, self.decode(state)).energy

    @staticmethod
    def _constraint_ok(c, v: list[int], parameters: _parameters.ConstraintParameters) -> bool:
        return constraint_satisfied(c, v, parameters)
