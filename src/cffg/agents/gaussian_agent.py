"""Two-window control with one carried joint Gaussian belief."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import wraps
from hashlib import sha256
import json
from threading import RLock

import jax
import numpy as np

from cffg.agents._rolling_clock import RollingClock, _NOT_GIVEN

from cffg.vm.bundle import load_bundle
from cffg.compiler import compile_template
from cffg.core import FactorAxisMap, GaussianFilterSpec, GaussianPlanSpec, HybridFilterSpec, HybridPlanSpec
from cffg.core.ir import ConstraintKind, GAUSSIAN_INTERVAL_TYPES
from cffg.kernels.ef import resolved_correlation
from cffg.vm.engine import Engine
from cffg.kernels.neural_artifacts import array_digest
from cffg.vm.params import set_params
from cffg.vm.runtime_types import SolverDispatch, fallback
from cffg.vm.runtime_types import FailureDiagnostic, InferenceError, RunResult, RunStatus, _replace


@dataclass(frozen=True)
class GaussianDecision:
    """A proposal or marked hold at one outstanding controller tick."""

    tick: int
    command: np.ndarray | int
    free_energy: float | None
    status: RunStatus = RunStatus.CONVERGED
    probabilities: np.ndarray | None = None
    held: bool = False
    failure: FailureDiagnostic | None = None
    planner: str = "bp"
    approximation: str | None = None
    solver_dispatch: SolverDispatch | None = None

    @property
    def evidence_bound(self):
        if self.held:
            return None
        return {"exact": "exact", "paired": "upper"}.get(self.planner)

    @property
    def objective(self):
        """Identify the reported score, or None when a hold has no valid score."""
        if self.held:
            return None
        return {"bp": "bfe", "exact": "negative_log_evidence",
                "paired": "variational_free_energy"}[self.planner]


@dataclass(frozen=True)
class _Pending:
    preview: str
    decision: GaussianDecision
    feedback: str | None = None


def _array(value, shape, dtype, label, *, exact=False):
    raw = np.asarray(value)
    if (raw.shape != shape or raw.dtype.kind not in "fiu"
            or (exact and raw.dtype != dtype)):
        raise ValueError(f"invalid {label} shape or dtype")
    with np.errstate(over="ignore", invalid="ignore"):
        value = raw.astype(dtype)
    if not np.isfinite(value).all():
        raise ValueError(f"{label} must be finite at the execution precision")
    return value


def _reading(value, dim, dtype, label, *, is_range):
    if value is None:
        return None
    if is_range:
        from cffg.kernels.gaussian_interval_kernels import _bounds

        # Check the original pair before casting can erase a positive width.
        _bounds(value, dtype)
    return _array(value, (dim,), dtype, label)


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


def _copy(value):
    return value.copy() if isinstance(value, np.ndarray) else value


def _synchronized(method):
    @wraps(method)
    def locked(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return locked


class GaussianRollingAgent(RollingClock):
    """Carry a proper Gaussian across affine or known-selector hybrid windows.

    Selector chains re-evaluate their live path count and shared dynamics
    every tick. Exact and paired proposals carry their own score provenance.
    Explicit planner="bp" retains ordinary inference and legacy checkpoints.

    Interval observations take ordered finite pairs or None. Interval plans
    return the checked first tilted mean only on convergence, without clipping.
    Named bindings connect optional filter readings to independently compiled
    planning goals and real-feedback monitors. A proposal stays pending until
    the feedback for its actual command has been filtered successfully.
    """

    def __init__(self, plan_path, filter_path, *, n_sweeps=100, tol=1e-7, select="map",
                 seed=0, on_failure="raise", initial_command=None, bindings=None, goals=None,
                 monitors=None, planner=None, max_paths=None, allow_budget_fallback=False,
                 outer_solver="auto", fallback_solvers=()):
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
        plan, filt = load_bundle(plan_path), load_bundle(filter_path)
        self._p, self._f = plan.template.agent, filt.template.agent
        self._hybrid = isinstance(self._p, HybridPlanSpec)
        if not ((self._hybrid and isinstance(self._f, HybridFilterSpec))
                or (isinstance(self._p, GaussianPlanSpec) and isinstance(self._f, GaussianFilterSpec))):
            raise ValueError("expected matching Gaussian planning and filtering bundle declarations")
        self._control_order = _control_order(self._p, self._f)
        if select == "sample" and not self._hybrid:
            raise ValueError("sample selection requires a categorical command")
        hidden = any(getattr(spec, "regime", None) is not None for spec in (self._p, self._f))
        functions = {}
        for bundle in (plan, filt):
            factors = {"gaussian", "gaussian_linear", "gaussian_affine", "equality",
                       "gaussian_nonlinear"} | GAUSSIAN_INTERVAL_TYPES
            if hidden:
                factors |= {"categorical", "matrix_cat", "gaussian_mixture", "gaussian_mixture_linear"}
            for factor in bundle.template.factors.values():
                if factor.function is not None:
                    from cffg.kernels.mean_functions import resolve_mean_function
                    fn = resolve_mean_function(factor.function)
                    functions[fn.impl_id] = fn.version
            if self._hybrid:
                factors |= {"categorical", "gaussian_mixture_linear"}
            invalid_constraint = any(
                c.kind != ConstraintKind.MOMENT_MATCHING
                or bundle.template.factors[c.target].type not in GAUSSIAN_INTERVAL_TYPES | {"gaussian_nonlinear"}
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
            self.plan = Engine(compile_template(plan.template, arrays=plan.arrays))
            # Check family, shapes and target ownership at open, before planning.
            self.learnables.write(self.plan, self.plan.init_state().params)
        else:
            from cffg.agents._gaussian_rolling_bindings import GaussianBindings, declarations
            from cffg.agents._rolling_goals import RollingGoals

            self._goals, monitors = declarations(goals, monitors)
            self._bindings = GaussianBindings(
                bindings, plan.template, filt.template, ports, dtype=self._dtype,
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
        if planner == "auto" and (not self._hybrid or self.plan.has_interval_sites):
            planner = "bp"
        if planner is None:
            planner = "auto" if self._hybrid and not self.plan.has_interval_sites else "bp"
        if planner not in ("auto", "bp", "paired", "exact"):
            raise ValueError("planner must be 'auto', 'bp', 'paired' or 'exact'")
        if planner != "bp" and (not self._hybrid or self.plan.has_interval_sites):
            raise ValueError("hybrid planning requires a selector chain without interval sites")
        if max_paths is not None and (
            type(max_paths) is not int or max_paths < 1 or planner not in ("auto", "exact")
        ):
            raise ValueError("max_paths requires a positive integer and auto or exact planning")
        if type(allow_budget_fallback) is not bool or (allow_budget_fallback and planner != "auto"):
            raise ValueError("allow_budget_fallback requires automatic hybrid planning")
        self._allow_budget_fallback = allow_budget_fallback
        self._planner, self._max_paths = planner, max_paths
        self._solver = outer_solver
        self._alternatives = tuple(fallback_solvers)
        if (outer_solver != "auto" or self._alternatives) and planner != "bp":
            raise ValueError("changing planner objectives is not an outer solver fallback")
        self._dim = len(self._p.coordinates)
        self._nu = len(self._p.commands)
        self._budget = n_sweeps
        self._tol = float(tol)
        self._select = select
        self._on_failure = on_failure
        self._rng = np.random.default_rng(seed)
        self._initial_command = None if initial_command is None else self._command(
            initial_command, "initial held action"
        )
        self._legacy = (
            self._bindings is None and not self._hybrid and not self.learnables.plans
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
        if functions:
            identity["functions"] = functions
        if not self._legacy:
            identity.update(
                mode="hybrid" if self._hybrid else "continuous",
                prior=_prior_digest(self.learnables.initial_params), select=select, on_failure=on_failure,
                hold=None if initial_command is None else array_digest({"action": self._command_array(self._initial_command)}),
            )
        if self._bindings is not None:
            identity.update(bindings=self._bindings.identity(), goals=sorted(self._goals),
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
        self._lock = RLock()
        self._start_clock({p: self._bindings.primary_name(p) if self._bindings else p for p in ports},
                          self._f.selector_port if self._hybrid else self._control_port)
        if self._hybrid and self._clock and self._clock.gate and len(self._clock.gate.durations) != self._nu:
            raise ValueError("the selector needs one duration per categorical action")
        if self._regime is not None and self._clock and self._clock.parameters:
            raise ValueError("hidden regimes require immediate online learning")
        self._pending = None
        self._moments, self._applied = self._initial, None

    @_synchronized
    def reset_episode(self, *, baseline=None):
        """Start from the declared initial belief and retain the learned posterior."""
        if self._pending is not None:
            raise ValueError("cannot reset with an outstanding decision")
        if self._bindings is not None:
            sample = None if baseline is None else self._bindings.readings(baseline)[1]
            progress = self._progress.reset(baseline=sample)
            self._last_progress = self._progress.close()
            self._progress = progress
        elif baseline is not None:
            raise ValueError("a reset baseline requires named bindings")
        self._moments = self._initial
        if self._regime is not None:
            self._regime.current = self._regime.initial
        self.filter_energy = None
        self._applied = None
        self._cursor = self.cursor.reset()
        return self.belief

    @_synchronized
    def close_episode(self):
        """Close committed goal records after the final applied action."""
        if self._pending is not None:
            raise ValueError("cannot close with an outstanding decision")
        if self._progress is not None:
            self._progress = self._progress.close()
        return self.goal_records

    @property
    @_synchronized
    def goal_records(self):
        return {} if self._progress is None else self._progress.records

    @property
    @_synchronized
    def last_episode_goal_records(self):
        return {} if self._last_progress is None else self._last_progress.records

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

    def _planning_engine(self, progress):
        layout = self._goal_program.layout(progress)
        if layout not in self._plans:
            template, arrays = self._goal_program.lower(progress, layout)
            plan = Engine(compile_template(template, arrays=arrays))
            self.learnables.write(plan, plan.init_state().params)
            self._plans[layout] = plan
        return self._plans[layout]

    def _prepared(self, engine, spec, data, updates):
        if bool(jax.config.jax_enable_x64) != self._x64:
            raise ValueError("execution precision changed since the agent was created")
        state = engine.init_state()
        mean, cov = self._moments
        boundary = (self._regime.plan_updates(spec) if self._regime is not None and spec is self._p
                    else {spec.prior: {"mean": mean, "cov": cov}})
        params = set_params(engine, self.learnables.write(engine, state.params), {**boundary, **updates})
        return engine.bind_data(_replace(state, params=params), data)

    def _dispatch(self):
        return fallback(self.plan, self._solver, self._alternatives) if self._alternatives else None

    def _run(self, engine, spec, data, updates):
        state = self._prepared(engine, spec, data, updates)
        options = {}
        if spec is self._p and (self._solver != "auto" or self._alternatives):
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
        sweeps = getattr(plan.result, "sweeps", 0)
        if not np.isfinite(plan.free_energy):
            raise failure(RunStatus.DIVERGED, "nonfinite_objective", plan.mode, sweeps)
        if plan.mode == "paired" and plan.status != RunStatus.CONVERGED:
            raise failure(RunStatus.BUDGET_EXHAUSTED, "iteration_budget", plan.mode, sweeps)
        q = np.asarray(plan.action_marginals.get(self._p.action, ()), dtype=np.float64)
        mass = q.sum()
        # The host planner returns normalized double-precision probabilities.
        if (q.shape != (self._nu,) or not np.all(np.isfinite(q) & (q >= 0))
                or abs(mass - 1.) > 32 * self._nu * np.finfo(q.dtype).eps):
            raise failure(RunStatus.DIVERGED, "invalid_action_readout", plan.mode, sweeps)
        q = q / mass
        command = int(np.argmax(q) if self._select == "map" else self._rng.choice(self._nu, p=q))
        return GaussianDecision(self.tick, command, float(plan.free_energy),
                                probabilities=q, planner=plan.mode, solver_dispatch=plan.solver_dispatch)

    def _new_decision(self, data):
        if self.planner != "bp":
            return self._chain_decision(data)
        result = self._run(self.plan, self._p, data, {})
        energy = result.free_energies[-1] if result.free_energies else np.nan
        if not np.isfinite(energy):
            diagnostic = FailureDiagnostic("nonfinite_objective", None, "ledger", result.iterations)
            raise InferenceError(replace(result, status=RunStatus.DIVERGED, failure=diagnostic))
        q = None
        if self._hybrid:
            q = np.asarray(self.plan.marginals(result.state, [self._p.action])[self._p.action],
                           dtype=np.float64)
            mass = q.sum()
            valid = q.shape == (self._nu,) and np.all(np.isfinite(q) & (q >= 0)) and np.isfinite(mass) and mass > 0
            if valid:
                q = q / mass
                command = int(np.argmax(q) if self._select == "map" else self._rng.choice(self._nu, p=q))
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
        return GaussianDecision(self.tick, command, float(energy), probabilities=q,
                                solver_dispatch=result.solver_dispatch)

    @_synchronized
    def propose(self, preview):
        """Stage a decision before physical execution, with selection at most once per tick."""
        if self._progress is not None and self._progress.closed:
            raise ValueError("reset the closed episode before planning")
        if not isinstance(preview, Mapping) or set(preview) != set(self._p.preview_ports):
            raise ValueError("preview must name every declared planning DATA port")
        data = {}
        for port, value in preview.items():
            dim = self.plan.arena.gauss_data[port][1]
            data[port] = _reading(value, dim, self._dtype, port, is_range=port in self._preview_ranges)
        key = array_digest({p: np.empty(0, self._dtype) if v is None else v for p, v in data.items()})
        if self._pending is None and not self.decision_due:
            self._pending = _Pending(key, GaussianDecision(
                self.tick, _copy(self._applied), None, held=True, planner=self.planner,
                approximation=self.approximation, solver_dispatch=self._dispatch(),
            ))
        if self._pending is None:
            if self._bindings is not None:
                self.plan = self._planning_engine(self._progress)
            try:
                decision = self._new_decision(data)
            except InferenceError as error:
                if self._on_failure == "raise":
                    raise
                result = error.result
                command = self._initial_command if self._applied is None else self._applied
                diagnostic = result.failure or FailureDiagnostic(
                    result.status.value, None, "plan", result.iterations
                )
                decision = GaussianDecision(
                    self.tick, command, None, result.status, held=True, failure=diagnostic,
                    planner=self.planner, solver_dispatch=result.solver_dispatch,
                )
            self._pending = _Pending(key, replace(decision, approximation=self.approximation))
        if self._pending.preview != key:
            raise ValueError("preview changed for the outstanding decision")
        decision = self._pending.decision
        return replace(decision, command=_copy(decision.command), probabilities=_copy(decision.probabilities))

    @_synchronized
    def observe(self, applied, observation=_NOT_GIVEN, *, tick, observations=_NOT_GIVEN, events=None):
        """Commit an actual action and optional sensor/monitor feedback."""
        if type(tick) is not int or (self._clock is None and
                                    (tick != self.tick or self._pending is None)):
            raise ValueError("feedback requires the outstanding decision tick")
        request = self._pending.decision.command if self._pending else None
        cursor, applied, observation, phases = self._stage_feedback(
            applied, observation, observations, events, request
        )
        if cursor is None and tick == self.tick - 1:
            return self.belief
        if cursor is None or tick != self.tick or self._pending is None:
            raise ValueError("feedback requires the outstanding decision tick")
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
            if not isinstance(observation, Mapping):
                if len(self._bindings.ports) != 1:
                    raise ValueError("multiple sensor bindings require named feedback")
                observation = {self._bindings.primary_name(port): observation}
            data, sample = self._bindings.readings(observation)
            self._bindings.sample_action(sample, applied)
            payload["fields"] = np.asarray(json.dumps(sample, sort_keys=True, allow_nan=False))
            missing_sources = self._bindings.missing_sources(data)
            progress = progress.advance(sample, cursor=cursor)
        if self._clock is not None:
            payload["cursor"] = np.asarray(cursor.checkpoint(self._clock)["sha256"])
        feedback = array_digest(payload)
        if self._pending.feedback is not None and self._pending.feedback != feedback:
            raise ValueError("feedback changed for the outstanding decision")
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
        self._pending = replace(self._pending, feedback=feedback)
        if self._regime is not None:
            belief, learner, energy = self._regime.filter(self, data, updates, observed, missing_sources)
            moments = belief.moments()
            self._regime.current, self.learnables = belief, learner
        else:
            result = self._run(self.filter, self._f, data, updates)
            energy = float(result.free_energies[-1])
            moments = _moments(*self.filter.gaussian_marginal(result.state, self._f.posterior),
                               self._dim, self._dtype)
        if self._regime is None and self.learnables.plans:
            names = None if observed else ()
            cursor = self._learn(cursor, phases, result, only=names, excluded=missing_sources)
            if progress is not None:
                progress = progress.at_boundary(cursor)
        self.filter_energy = energy
        self._moments, self._applied, self._pending = moments, applied, None
        self._progress = progress
        self._cursor = cursor
        return self.belief

    @_synchronized
    def checkpoint(self, path):
        """Atomically save a committed boundary or an outstanding decision."""
        from cffg.agents._gaussian_agent_checkpoint import save

        save(self, path)

    @_synchronized
    def restore(self, path):
        """Validate the complete checkpoint before replacing live state."""
        from cffg.agents._gaussian_agent_checkpoint import restore

        restore(self, path)
