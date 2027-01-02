"""Two-window control with one carried joint Gaussian belief."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from hashlib import sha256
import json

import jax
import numpy as np

from cffg.agents.agent import RollingAgent
from cffg.agents._rolling import RollingDecision, _Pending, _copy, _synchronized

from cffg.agents._feedback import Bindings, _array, _reading, declarations
from cffg.compiler import compile_template
from cffg.core import FactorAxisMap, GaussianFilterSpec, GaussianPlanSpec, HybridFilterSpec, HybridPlanSpec
from cffg.core.clock import Execution
from cffg.core.ir import ConstraintKind, GAUSSIAN_INTERVAL_TYPES, carry_bindings
from cffg.kernels.ef import resolved_correlation
from cffg.vm.carry import initial_belief, posteriors, with_beliefs
from cffg.vm.engine import Engine
from cffg.kernels.neural_artifacts import array_digest
from cffg.vm.params import set_params, with_log_priors
from cffg.vm.conditional import condition_bank
from cffg.vm.ticks import stage_learning, unobserved
from cffg.vm.runtime_types import SolverDispatch, fallback, validate_budget_fallback
from cffg.vm.runtime_types import FailureDiagnostic, InferenceError, RunResult, RunStatus, _replace


def _moments(mean, cov, dim, dtype, *, exact=False):
    mean = _array(mean, (dim,), dtype, "Gaussian mean", exact=exact)
    cov = _array(cov, (dim, dim), dtype, "Gaussian covariance", exact=exact)
    try:
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            resolved_correlation(cov)
    except (np.linalg.LinAlgError, FloatingPointError) as error:
        raise ValueError("Gaussian covariance is unresolved at the execution precision") from error
    return mean, cov


def _prior_digest(priors):
    return array_digest({
        json.dumps([name, field]): value
        for name, values in priors.items()
        for field, value in values.items()
    })


def _control_order(plan, filt):
    """Only an affine DATA port has its own named command axis."""
    if plan.coordinates != filt.coordinates:
        raise ValueError("planning and filter coordinate names and order must agree")
    if isinstance(filt, GaussianFilterSpec) and filt.control_port is not None:
        positions = {name: i for i, name in enumerate(plan.commands)}
        if positions.keys() != set(filt.commands):
            raise ValueError("planning and filter command names must agree")
        return [positions[name] for name in filt.commands]
    if plan.commands != filt.commands:
        raise ValueError("planning and filter command names and order must agree")


def _validate_learning(plan, filt):
    p, f = plan.template.agent, filt.template.agent
    if isinstance(f, GaussianFilterSpec) and f.control_port is not None and plan.template.learnables:
        # Shared posterior arrays are written in physical order, even for symmetric priors.
        physical = tuple(p.commands[i] for i in np.argsort(p.indices))
        if physical != f.commands:
            owners = FactorAxisMap(plan.template).affected_learnables(p.action)
            if owners:
                raise ValueError(f"shared learnables {sorted(owners)} require the same physical command order")
    prior = filt.learnables.initial_params
    for name, values in plan.learnables.initial_params.items():
        if name not in prior or _prior_digest({name: values}) != _prior_digest({name: prior[name]}):
            raise ValueError(f"plan learnable {name!r} requires the same immutable filter prior")
    if any(not p.sources for p in filt.learnables.plans.values()):
        raise ValueError("each filter learnable requires an observation-source factor")


class _GaussianWindows(RollingAgent):
    """Carry a proper Gaussian across affine or commanded hybrid windows.

    Selector chains re-evaluate their live path count and shared dynamics
    every tick. Exact and paired proposals carry their own score provenance.
    Explicit planner="bp" retains ordinary inference and legacy checkpoints.

    Interval observations take ordered finite pairs or None. Interval plans
    return the checked first tilted mean only on convergence, without clipping.
    Named bindings connect optional filter readings to independently compiled
    planning goals and real-feedback monitors. A proposal stays pending until
    the feedback for its actual command has been filtered successfully.
    """

    _legacy_draw = False

    def __init__(self, plan, filt, *, n_sweeps=100, tol=1e-7, select="map",
                 seed=0, on_failure="raise", initial_command=None, bindings=None, goals=None,
                 monitors=None, planner=None, max_paths=None, allow_budget_fallback=False,
                 outer_solver="auto", fallback_solvers=(), damp=0.):
        if type(n_sweeps) is not int or n_sweeps < 1 or not np.isfinite(tol) or tol <= 0:
            raise ValueError("positive iteration budget and finite positive tolerance required")
        if select not in ("map", "sample"):
            raise ValueError("select must be 'map' or 'sample'")
        if on_failure not in ("raise", "hold"):
            raise ValueError("on_failure must be 'raise' or 'hold'")
        if on_failure == "hold" and initial_command is None:
            raise ValueError("hold policy requires an initial command")
        if on_failure == "raise" and initial_command is not None:
            raise ValueError("initial_command requires the hold policy")
        self._p, self._f = plan.template.agent, filt.template.agent
        self._hybrid = isinstance(self._p, HybridPlanSpec)
        if not ((self._hybrid and isinstance(self._f, HybridFilterSpec))
                or (isinstance(self._p, GaussianPlanSpec) and isinstance(self._f, GaussianFilterSpec))):
            raise ValueError("expected matching Gaussian planning and filtering bundle declarations")
        self._control_order = _control_order(self._p, self._f)
        if select == "sample" and not self._hybrid:
            raise ValueError("sample selection requires a categorical command")
        hidden = any(getattr(spec, "regime", None) is not None for spec in (self._p, self._f))
        self._solver = outer_solver
        self._alternatives = tuple(fallback_solvers)
        self._damp = float(damp)
        self._clear_plan()
        functions = {}
        for bundle in (plan, filt):
            factors = {"gaussian", "gaussian_linear", "gaussian_affine", "equality",
                       "gaussian_nonlinear"} | GAUSSIAN_INTERVAL_TYPES
            if hidden:
                factors |= {"categorical", "matrix_cat", "gaussian_mixture", "gaussian_mixture_linear",
                            "gaussian_switched_affine"}
            for factor in bundle.template.factors.values():
                if factor.function is not None:
                    from cffg.kernels.mean_functions import resolve_mean_function
                    fn = resolve_mean_function(factor.function)
                    functions[fn.impl_id] = fn.version
            if self._hybrid:
                factors |= {"categorical", "matrix_cat", "gaussian_mixture_linear"}
                if bundle is plan:
                    factors.add("gaussian_mixture")
            allowed = {ConstraintKind.MOMENT_MATCHING: GAUSSIAN_INTERVAL_TYPES | {"gaussian_nonlinear"}}
            if bundle is plan:
                # Compilation checks the substituted role, interior state and facing goal.
                allowed[ConstraintKind.P_SUBSTITUTION] = {"gaussian_mixture", "gaussian_mixture_linear"}
                allowed[ConstraintKind.MEAN_FIELD] = {"gaussian_linear"}
            invalid_constraint = any(
                c.kind not in allowed or bundle.template.factors[c.target].type not in allowed[c.kind]
                for c in bundle.template.constraints
            )
            if bundle.template.plates or invalid_constraint or any(
                factor.type not in factors for factor in bundle.template.factors.values()
            ):
                raise ValueError("Gaussian control requires flat affine, nonlinear or declared selector windows")
        from cffg.core.gaussian_agent import range_ports

        self._preview_ranges = range_ports(plan.template)
        self._observation_ranges = range_ports(filt.template)
        _validate_learning(plan, filt)
        self.filter = Engine(compile_template(filt.template, arrays=filt.arrays))
        self.learnables = filt.learnables

        self._x64 = bool(jax.config.jax_enable_x64)
        self._dtype = self.filter.init_state().g_eta.dtype
        self._bindings = self._progress = self._last_progress = None
        self._goals = {}
        self._control_port = getattr(self._f, "control_port", None)
        ports = {k: v for k, v in self.filter.arena.gauss_data.items() if k != self._control_port}
        if bindings is None:
            if (any(group is not None and (not isinstance(group, Mapping) or group)
                    for group in (goals, monitors))
                    or set(ports) != {self._f.observation_port}):
                raise ValueError("named bindings are required for goals or additional observations")
            self.plan = self._compile_plan(plan.template, plan.arrays)
        else:
            from cffg.agents._rolling_goals import RollingGoals

            self._goals, monitors = declarations(goals, monitors)
            self._bindings = Bindings(
                plan.template, filt.template, bindings, ports=ports, dtype=self._dtype,
                rules=(*self._goals.values(), *monitors.values()),
            )
            if (not self._hybrid and any(self._bindings.action in goal.names
                                         for goal in self._goals.values())):
                width = len(self._p.commands)
                edges = self._bindings.fields[self._bindings.action]["edges"]
                if any(plan.template.variables[edge].dim != width for edge in edges):
                    raise ValueError("a planned continuous action goal needs the full command edge")
            self._goal_program = RollingGoals(
                plan.template, plan.arrays, self._bindings, self._goals, monitors,
                self._bindings.horizon, self._dtype,
            )
            self._progress = self._goal_program.initial
            self._plans = {}
            self.plan = self._planning_engine(self._progress)
        self._requested_planner = planner or ("auto" if self._hybrid else "bp")
        self._fixed_gfe = any(c.kind is ConstraintKind.P_SUBSTITUTION for c in plan.template.constraints)
        chain = self._hybrid and not self.plan.has_interval_sites and not self._fixed_gfe
        if planner in ("exact", "paired") and (
            self.plan.has_gfe or (self._bindings is not None and self._goal_program.future_gfe)
        ):
            raise ValueError("chain evidence is unavailable for a horizon with substitution")
        if planner is None or planner == "auto":
            planner = "auto" if chain else "bp"
        if planner not in ("auto", "bp", "paired", "exact"):
            raise ValueError("planner must be 'auto', 'bp', 'paired' or 'exact'")
        if planner != "bp" and not chain:
            raise ValueError("hybrid planning requires a selector chain without interval sites or substitution")
        if max_paths is not None and (
            type(max_paths) is not int or max_paths < 1 or planner not in ("auto", "exact")
        ):
            raise ValueError("max_paths requires a positive integer and auto or exact planning")
        validate_budget_fallback(planner, allow_budget_fallback)
        self._allow_budget_fallback = allow_budget_fallback
        self._planner, self._max_paths = planner, max_paths
        if self._damp and planner != "bp":
            raise ValueError("planning damp requires message passing")
        if (outer_solver != "auto" or self._alternatives) and planner != "bp":
            raise ValueError("changing planner objectives is not an outer solver fallback")
        self._dim = len(self._p.coordinates)
        self._nu = len(self._p.commands)
        self._budget = n_sweeps
        self._tol = float(tol)
        self._select = select
        self._on_failure = on_failure
        self._rng = np.random.default_rng(seed)
        self._options = self._initial_option = None
        if getattr(self._p, "options", None) is not None:
            from cffg.agents.option_planning import OptionTable

            self._options = OptionTable(self._p.options, plan.arrays, filt.template.clock,
                                        self.plan, self._dtype, self._preview_ranges)
            if initial_command is not None:
                if not isinstance(initial_command, Execution):
                    raise ValueError("an initial option and primitive require Execution")
                table = self._options
                self._initial_option = table.names[table.gate.index(initial_command.applied)]
                initial_command = initial_command.primitive
        self._initial_command = None if initial_command is None else self._command(
            initial_command, "initial held action"
        )
        self._legacy = (
            self._bindings is None and not self._hybrid and not self.learnables.plans and not filt.template.carries
            and on_failure == "raise" and not hidden and not functions and filt.template.clock is None
        )
        identity = {
            "structures": [b.manifest["structure_hash"] for b in (plan, filt)],
            "blobs": [b.manifest["blob_sha256"] for b in (plan, filt)],
            "dtype": self._dtype.str, "x64": self._x64, "n_sweeps": n_sweeps, "tol": self._tol,
        }
        if self._solver != "auto" or self._alternatives:
            identity.update(outer_solver=self._solver, fallback_solvers=self._alternatives)
            self._legacy = False
        if self._fixed_gfe:
            identity["requested_planner"] = self._requested_planner
            self._legacy = False
        if self._damp:
            identity["damp"] = self._damp
            self._legacy = False
        if functions:
            identity["functions"] = functions
        if not self._legacy:
            identity.update(
                mode="hybrid" if self._hybrid else "continuous",
                prior=_prior_digest(self.learnables.initial_params), select=select, on_failure=on_failure,
                hold=None if initial_command is None else array_digest({"action": self._command_array(self._initial_command)}),
            )
        if self._initial_option is not None:
            identity.update(initial_option=self._initial_option)
        if self._bindings is not None:
            identity.update(bindings=self._bindings.identity, goals=sorted(self._goals),
                            progress=self._progress.state_dict())
        if self.planner != "bp":
            identity.update(planner=self.planner, max_paths=max_paths)
            if allow_budget_fallback:
                identity.update(allow_budget_fallback=True)
        self._identity = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        prior = plan.template.factors[self._p.prior].param_blobs
        self._regime = None
        if hidden:
            from cffg.agents.regime_filter import RegimeFilter
            self._regime = RegimeFilter(self, plan, filt)
            self._initial = self._regime.initial.moments()
        else:
            self._initial = _moments(plan.arrays[prior["mean"]], plan.arrays[prior["cov"]],
                                     self._dim, self._dtype)
        self.filter_energy = None
        if not self._hybrid and self._control_port is None:
            offset_name = filt.template.factors[self._f.transition].param_blobs["offset"]
            self._offset = np.asarray(filt.arrays[offset_name], dtype=self._dtype)
            self._control = _array(filt.arrays[self._f.control_matrix],
                                   (len(self._offset), self._nu), self._dtype, "control matrix")
        self._start_clock({p: self._bindings.primary_name(p) if self._bindings else p for p in ports},
                          self._f.selector_port if self._hybrid else self._control_port)
        if self._hybrid and self._clock and self._clock.gate and len(self._clock.gate.durations) != self._nu:
            raise ValueError("the selector needs one duration per categorical action")
        self._moments, self._applied = self._initial, None
        self._plan_carries = carry_bindings(plan.template)
        self._filter_carries = carry_bindings(filt.template)
        self._other = {}
        if plan.template.carries.keys() != filt.template.carries.keys():
            raise ValueError("planning and filtering carry names differ")
        for name, carry in plan.template.carries.items():
            other = filt.template.carries[name]
            if (carry.blocks != other.blocks or carry.factorization != other.factorization
                    or plan.template.variables[carry.posterior].domain_key
                    != filt.template.variables[other.posterior].domain_key):
                raise ValueError(f"carry {name!r} differs between windows")
            self._other[name] = initial_belief(plan.template, plan.arrays, carry)
        self._initial_other = self._other

    def _reset(self, baseline):
        if self._bindings is not None:
            sample = None if baseline is None else self._bindings.baseline(baseline)[1]
            progress = self._progress.reset(baseline=sample)
            self._last_progress = self._progress.close()
            self._progress = progress
        elif baseline is not None:
            raise ValueError("a reset baseline requires named bindings")
        self._moments = self._initial
        self._other = self._initial_other
        self._clear_plan()
        if self._regime is not None:
            self._regime.current = self._regime.initial
        self.filter_energy = None
        self._applied = None
        self._cursor = self.cursor.reset()
        return self.belief

    def _belief_result(self):
        return self.belief

    @property
    @_synchronized
    def forecast_cutoffs(self):
        return {} if self._progress is None else self._goal_program.cutoffs(self._progress)

    @property
    @_synchronized
    def belief(self):
        return tuple(x.copy() for x in self._moments)

    @property
    def regime_belief(self):
        return None if self._regime is None else self._regime.current.copy()

    @property
    def approximation(self):
        return None if self._regime is None else self._regime.approximation

    def _clear_plan(self):
        self._last_plan_result = None
        self._last_conditional_plans = ()

    @property
    def last_conditional_plans(self):
        """Switched solves from this proposal. Reusing the entire command, restoring or resetting clears them."""
        return self._last_conditional_plans

    @property
    def last_plan_result(self):
        """Latest single message solve for diagnostics. Cleared by reset or restore."""
        return self._last_plan_result

    @property
    @_synchronized
    def planning_dispatch(self):
        """Any known solver restriction on the upcoming horizon."""
        if self._pending is not None:
            return self._pending.decision.solver_dispatch
        return self._dispatch(self._planning_engine(self._progress) if self._bindings is not None else self.plan)

    @property
    def planner(self):
        return self._planner

    @property
    def max_paths(self):
        return self._max_paths

    def _command(self, value, label, *, exact=False):
        if not self._hybrid:
            return _array(value, (self._nu,), self._dtype, label, exact=exact)
        command = np.asarray(value)
        if (command.shape != () or command.dtype.kind not in "iu"
                or (exact and command.dtype != np.dtype(np.int64))
                or not 0 <= int(command) < self._nu):
            raise ValueError(f"invalid {label} selector")
        return int(command)

    def _command_array(self, value):
        dtype = np.int64 if self._hybrid else self._dtype
        return np.empty(0, dtype) if value is None else np.asarray(value, dtype=dtype)

    def _compile_plan(self, template, arrays):
        engine = Engine(compile_template(template, arrays=arrays))
        self.learnables.write(engine, engine.init_state().params)
        if engine.has_gfe or self._damp:
            dispatch = engine._solver_options(self._solver, self._damp, self._alternatives)
            mode = dispatch.effective_mode if dispatch else self._solver
            engine._use_trust_region(mode, self._damp)
        return engine

    def _planning_engine(self, progress):
        layout = self._goal_program.layout(progress)
        if layout not in self._plans:
            template, arrays = self._goal_program.lower(progress, layout)
            self._plans[layout] = self._compile_plan(template, arrays)
        return self._plans[layout]

    def _prepared(self, engine, spec, data, updates):
        if bool(jax.config.jax_enable_x64) != self._x64:
            raise ValueError("execution precision changed since the agent was created")
        state = engine.init_state()
        bindings = self._plan_carries if spec is self._p else self._filter_carries
        planning_regime = self._regime is not None and spec is self._p
        params = self.learnables.write(engine, state.params)
        beliefs = self._other
        if planning_regime:
            # Conditional means and covariances belong to the full joint bank.
            q = self._regime.current
            updates = {spec.prior: {"mean": q.means, "cov": q.covariances}, **updates}
            bindings = bindings[1:]
        else:
            beliefs = {**beliefs, bindings[0].name: np.column_stack(self._moments)}
        if bindings:
            params = with_beliefs(engine, params, bindings, beliefs)
        if updates:
            params = set_params(engine, params, updates)
        if planning_regime and spec.regime.prior not in updates:
            params = with_log_priors(engine, params, {spec.regime.prior: self._regime.plan_logs()})
        return engine.bind_data(_replace(state, params=params), data)

    def _dispatch(self, plan=None):
        plan = self.plan if plan is None else plan
        if self._alternatives:
            dispatch = fallback(plan, self._solver, self._alternatives)
            if dispatch is not None:
                return dispatch
        if plan.has_gfe:
            return SolverDispatch(self._requested_planner, "bp", plan.objective_contract["stationarity"],
                                  "substituted prediction has local entropy bounds only")
        if self._regime is not None and self._regime.switched:
            method = "Gaussian interval EP" if plan.has_interval_sites else "conditional BP"
            return SolverDispatch("bp", "bp", method, "score live regimes before mixing command means")
        return None

    def _run(self, engine, spec, data, updates):
        state = self._prepared(engine, spec, data, updates)
        options = {}
        if spec is self._p:
            if self._damp:
                options["damp"] = self._damp
            if self._solver != "auto" or self._alternatives:
                options.update(outer_solver=self._solver, fallback_solvers=self._alternatives)
        result = engine.run(state, self._budget, tol=self._tol, **options)
        result.require_converged()
        return result

    def _chain_decision(self, data):
        state = self._prepared(self.plan, self._p, data, {})

        def failure(status, reason, phase, count=0):
            detail = FailureDiagnostic(reason, None, phase, count)
            return InferenceError(RunResult(state, status, count, (), (), np.inf, failure=detail))

        try:
            plan = self.plan.plan(
                state, action_edges=[self._p.action], mode=self.planner, max_paths=self.max_paths,
                allow_budget_fallback=self._allow_budget_fallback, n_iters=self._budget, tol=self._tol,
                max_sweeps=None if self.planner == "exact" else self._budget,
            )
        except ArithmeticError as exc:
            raise failure(RunStatus.DIVERGED, "numerical_failure", self.planner) from exc
        except ValueError as exc:
            from cffg.vm.hybrid_goal_planning import PathLimitExceeded

            if isinstance(exc, PathLimitExceeded):
                raise failure(RunStatus.BUDGET_EXHAUSTED, "path_budget", "exact") from exc
            raise failure(RunStatus.UNSUPPORTED, "unsupported_chain", self.planner) from exc
        if plan.mode == "bp":
            plan.result.require_converged()
            self._last_plan_result = plan.result
        sweeps = getattr(plan.result, "sweeps", 0)
        if not np.isfinite(plan.free_energy):
            raise failure(RunStatus.DIVERGED, "nonfinite_objective", plan.mode, sweeps)
        if plan.mode == "paired" and plan.status != RunStatus.CONVERGED:
            raise failure(RunStatus.BUDGET_EXHAUSTED, "iteration_budget", plan.mode, sweeps)
        values = plan.action_marginals.get(self._p.action, ())
        try:
            command, q = self._categorical_action(values)
        except ValueError as exc:
            raise failure(RunStatus.DIVERGED, "invalid_action_readout", plan.mode, sweeps) from exc
        return RollingDecision(self.tick, command, float(plan.free_energy),
                                probabilities=q, planner="gfe" if plan.objective == "gfe" else plan.mode,
                                solver_dispatch=plan.solver_dispatch)

    def _categorical_action(self, values):
        values = np.asarray(values)
        q = values.astype(np.float64)
        mass = q.sum()
        # Check normalization at the precision of the supplied marginal.
        tolerance = 32 * self._nu * np.finfo(np.result_type(values.dtype, np.float32)).eps
        if (q.shape != (self._nu,) or not np.all(np.isfinite(q) & (q >= 0))
                or not mass > 0 or abs(mass - 1.) > tolerance):
            raise ValueError("invalid categorical action probabilities")
        q = q / mass
        return int(np.argmax(q) if self._select == "map" else self._rng.choice(self._nu, p=q)), q

    def _new_decision(self, data):
        if self.planner != "bp":
            return self._chain_decision(data)
        if self._regime is not None and self._regime.switched:
            return self._regime.propose(self, data)
        decision, self._last_plan_result = self._message_decision(data, {})
        return decision

    def _message_decision(self, data, updates):
        result = self._run(self.plan, self._p, data, updates)
        energy = result.free_energies[-1] if result.free_energies else np.nan
        if not np.isfinite(energy):
            diagnostic = FailureDiagnostic("nonfinite_objective", None, "ledger", result.iterations)
            raise InferenceError(replace(result, status=RunStatus.DIVERGED, failure=diagnostic))
        q = None
        if self._hybrid:
            try:
                marginals = self.plan.marginals(result.state, [self._p.action])
                command, q = self._categorical_action(marginals[self._p.action])
                valid = True
            except ValueError:
                valid = False
        else:
            if self.plan.has_interval_sites:
                command = self.plan.interval_command(result, self._p.action, self._p.indices)
            else:
                mean, _ = self.plan.gaussian_marginal(result.state, self._p.action)
                command = mean[list(self._p.indices)]
            valid = np.isfinite(command).all()
        if not valid:
            diagnostic = FailureDiagnostic("invalid_action_readout", None, "readout", result.iterations)
            raise InferenceError(replace(result, status=RunStatus.DIVERGED, failure=diagnostic))
        return RollingDecision(self.tick, command, float(energy), probabilities=q,
                                planner="gfe" if self.plan.has_gfe else "bp",
                                solver_dispatch=result.solver_dispatch or self._dispatch()), result

    def _preview(self, preview):
        if not isinstance(preview, Mapping) or set(preview) != set(self._p.preview_ports):
            raise ValueError("preview must name every declared planning DATA port")
        data = {}
        for port, value in preview.items():
            dim = self.plan.arena.gauss_data[port][1]
            data[port] = _reading(value, dim, self._dtype, port, is_range=port in self._preview_ranges)
        key = array_digest({p: np.empty(0, self._dtype) if v is None else v for p, v in data.items()})
        return key, data

    def _choose(self, key, data):
        self._clear_plan()
        if self._bindings is not None:
            self.plan = self._planning_engine(self._progress)
        if self._options is None and not self.decision_due:
            return _Pending(key, RollingDecision(
                self.tick, _copy(self._applied), None, held=True, planner=self.planner,
                approximation=self.approximation, solver_dispatch=self._dispatch(),
            ))
        try:
            decision = (self._new_decision(data) if self._options is None
                        else self._options.propose(self, data))
        except InferenceError as error:
            if self._on_failure == "raise":
                raise
            result = error.result
            command = self._initial_command if self._applied is None else self._applied
            diagnostic = result.failure or FailureDiagnostic(
                result.status.value, None, "plan", result.iterations
            )
            decision = RollingDecision(
                self.tick, command, None, result.status, held=True, failure=diagnostic,
                planner=self.planner, solver_dispatch=result.solver_dispatch or self._dispatch(),
            )
            if self._options is not None:
                name = self._options.fallback(self.cursor, self._initial_option)
                decision = replace(decision, option=name, option_held=not self.decision_due)
        return _Pending(key, replace(decision, approximation=self.approximation))

    def _condition(self, cursor, applied, observation, phases):
        applied = self._command(applied, "applied action")
        port = self._f.observation_port
        payload = {"action": self._command_array(applied)}
        progress, missing_sources = self._progress, ()
        if self._bindings is None:
            if isinstance(observation, Mapping):
                if set(observation) - {port}:
                    raise ValueError(f"observation mapping may only name {port!r}")
                observation = observation.get(port)
            observation = _reading(observation, self.filter.arena.gauss_data[port][1],
                                   self._dtype, port, is_range=port in self._observation_ranges)
            data = {port: observation}
            payload["observation"] = np.empty(0, self._dtype) if observation is None else observation
        else:
            data, sample, missing_sources = self._bindings.feedback(applied, observation)
            payload["fields"] = np.asarray(json.dumps(sample, sort_keys=True, allow_nan=False))
            progress = progress.advance(sample, cursor=cursor)
        updates = {}
        observed = any(value is not None for value in data.values())
        if self._hybrid:
            data[self._f.selector_port] = applied
        elif self._control_port is not None:
            data[self._control_port] = applied[self._control_order]
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                offset = self._offset + self._control @ applied
            if not np.isfinite(offset).all():
                raise ValueError("applied action produces a nonfinite transition offset")
            updates[self._f.transition] = {"offset": offset}
        self._lock_feedback(payload, cursor)
        if self._regime is not None:
            state = self._prepared(self.filter, self._f, data, updates)
            bank = self._regime
            learner = self.learnables
            belief, energy, result = condition_bank(
                self.filter, state, self._filter_carries[0], self._f.regime, bank.current,
                bank._kernel(learner), learned=bank.owner is not None, n_iters=self._budget, tol=self._tol,
            )
            belief = bank.validate(bank.project(belief))
            moments = belief.moments()
            if learner.plans and (observed or self._clock and self._clock.parameters):
                skip = set(missing_sources)
                if self._clock:
                    skip.update(unobserved(self.filter, self._clock, phases))
                learner, cursor = stage_learning(
                    learner, self.filter, result, cursor, phases, only=None if observed else (),
                    exclude_sources=skip, validate=lambda candidate: bank.validate_learning(self, candidate))
            if progress is not None:
                progress = progress.at_boundary(cursor)
            # Extra boundaries are disconnected from the joint bank (validated
            # in core), so their posteriors agree on every live branch.
            other = posteriors(self.filter, result.branches[0][2].state, self._filter_carries[1:])
            self._regime.current, self.learnables = belief, learner
        else:
            result = self._run(self.filter, self._f, data, updates)
            energy = float(result.free_energies[-1])
            other = posteriors(self.filter, result.state, self._filter_carries)
            primary = other.pop(self._filter_carries[0].name)
            moments = _moments(primary[:, 0], primary[:, 1:], self._dim, self._dtype)
        if self._regime is None and self.learnables.plans:
            names = None if observed else ()
            cursor = self._learn(cursor, phases, result, only=names, excluded=missing_sources)
            if progress is not None:
                progress = progress.at_boundary(cursor)
        self.filter_energy = energy
        self._other = other
        self._moments, self._applied = moments, applied
        self._progress = progress
        self._cursor = cursor
        return self.belief, result, data

    def _save(self, path):
        """Atomically save a committed boundary or an outstanding decision."""
        from cffg.agents._gaussian_agent_checkpoint import save

        save(self, path)

    def _load(self, path):
        """Validate the complete checkpoint before replacing live state."""
        from cffg.agents._gaussian_agent_checkpoint import restore

        restore(self, path)
