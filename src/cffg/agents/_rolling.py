"""Stage host feedback before dispatching to a window's typed binders."""

from dataclasses import dataclass, replace
from functools import wraps
from threading import RLock

import numpy as np

from cffg.agents import _boundary
from cffg.kernels.neural_artifacts import array_digest
from cffg.vm.boundary import ProjectedEvidence, check, outcome
from cffg.vm.runtime_types import FailureDiagnostic, InferenceError, RunStatus, SolverDispatch

from cffg.core.clock import Event, Execution, TickCursor
from cffg.core.phases import Phases
from cffg.vm.ticks import stage_learning, unobserved


_NOT_GIVEN = object()


@dataclass
class GoalCounts:
    """One posterior may roll at the next episode boundary."""

    priors: dict[str, np.ndarray]
    pending: dict[str, np.ndarray] | None = None
    episodes: int = 0

    @classmethod
    def from_plan(cls, engine, arrays, *, enabled=True, dtype=None):
        owners = engine.arena.goal_parameter_plans
        if enabled and not owners:
            raise ValueError("learn_goal requires a learned categorical goal in the planning template")
        return cls({owner.prior_blob: np.array(arrays[owner.prior_blob], dtype=dtype, copy=True)
                    for owner in owners if enabled})

    def finish(self):
        if self.pending is None:
            return False
        self.priors = {name: alpha.copy() for name, alpha in self.pending.items()}
        self.pending = None
        self.episodes += 1
        return True


@dataclass(frozen=True)
class RollingDecision:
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
    option: str | None = None
    option_held: bool = False
    option_scores: tuple[tuple[str, float], ...] = ()
    options: tuple[tuple[str, int], ...] = ()

    @property
    def action(self):
        """The default execution, before any actuator or option override."""
        if self.options:
            return Execution(primitive=self.command, options=self.options)
        if self.option is None:
            return self.command
        return Execution(self.option, self.command)

    @property
    def evidence_bound(self):
        if self.held:
            return None
        return {"exact": "exact", "paired": "upper"}.get(self.planner)

    @property
    def objective(self):
        """Identify the reported score, or None when a hold has no valid score."""
        if self.free_energy is None:
            return None
        return {"bp": "bfe", "gfe": "gfe", "exact": "negative_log_evidence",
                "paired": "variational_free_energy"}[self.planner]


@dataclass(frozen=True)
class _Pending:
    preview: str
    decision: RollingDecision
    feedback: str | None = None
    execution: str | None = None
    goals: dict | None = None

    def __post_init__(self):
        if (self.execution not in (None, "applied", "unknown")
                or (self.feedback is not None and (self.execution is not None
                    or not isinstance(self.feedback, str) or len(self.feedback) != 64
                    or any(c not in "0123456789abcdef" for c in self.feedback)))):
            raise ValueError("invalid pending execution or feedback identity")


def _copy(value):
    return value.copy() if isinstance(value, np.ndarray) else value


def _synchronized(method):
    @wraps(method)
    def locked(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return locked


class RollingLifecycle:
    """One committed cursor and one filter DATA interface per controller."""

    _cursor = TickCursor()

    def _start_clock(self, ports, action, *, graph=False):
        self._lock = RLock()
        self._receipt = _boundary.Receipt()
        self._boundary_result = None
        self._pending = None
        self._clock = self.filter.arena.clock
        self._input_fields = ports
        if self._clock is not None:
            if not graph:
                if any(c.start_port or c.option_port for c in self._clock.components):
                    raise ValueError("use RollingAgent.from_engine for graph-controlled options")
                self.cursor.can_renew(self._clock)
            for component in self._clock.components:
                component.check_filter()
                if not graph and (component.command or component.outputs):
                    raise ValueError("rolling decisions and readouts belong to the window bindings")
            if self._clock.parameters and set(self._clock.parameters) - self.learnables.plans.keys():
                raise ValueError("unknown rolling learning parameter")
            if graph:
                return
            owners = {source.port for source in self._clock.sources if source.port}
            if self._clock.action_port != action or owners != set(ports):
                raise ValueError("clock must match the filter action and observation DATA ports")

    @_synchronized
    def boundary(self):
        """Inspect the current window without drawing or executing a command."""
        return _boundary.inspect(self)

    def _accept(self, expected):
        if expected is not None:
            check(expected, self.boundary())

    @property
    def decision_due(self):
        return self.cursor.can_renew(self._clock)

    def _learn(self, cursor, phases, result, *, only, excluded, validate=None):
        projected = isinstance(result, ProjectedEvidence)
        if self._clock and self.learnables.plans and (self._clock.action_port or projected):
            excluded = set(excluded) | unobserved(self.filter, self._clock, phases, controlled=not projected)
        if validate or self._clock and self._clock.parameters:
            self.learnables, cursor = stage_learning(
                self.learnables, self.filter, result, cursor, phases,
                only=only, exclude_sources=excluded, validate=validate,
            )
        elif only is None or only:
            selection = {"exclude_sources": excluded} if excluded else {}
            if only is not None:
                selection["only"] = only
            self.learnables.accumulate(self.filter, result, **selection)
        return cursor

    @property
    def cursor(self):
        return self._cursor

    @property
    def tick(self):
        return self.cursor.tick

    @property
    def episode_tick(self):
        return self.cursor.episode_tick

    def _restore_cursor(self, tick, episode_tick, record):
        if self._clock is None:
            return TickCursor(tick, episode_tick)
        staged = TickCursor.restore(self._clock, record)
        if (staged.tick, staged.episode_tick) != (tick, episode_tick):
            raise ValueError("incompatible rolling clock cadence")
        if bool(episode_tick) != (staged.execution is not None):
            raise ValueError("incompatible rolling execution")
        return staged

    def _stage_feedback(self, applied, observation, observations, events, requested):
        if observations is not _NOT_GIVEN:
            if observation is not _NOT_GIVEN:
                raise TypeError("supply observation or observations only once")
            observation = observations
        if self._clock is None:
            if events is not None or isinstance(applied, Execution):
                raise ValueError("explicit events and execution require a filter clock")
            if observation is _NOT_GIVEN:
                raise TypeError("observe requires feedback; use {} for a tick without readings")
            return self.cursor.advance(), applied, observation, Phases()
        if observation is not _NOT_GIVEN or events is None:
            raise ValueError("clocked feedback requires events, including an empty sequence")
        events = tuple(events)
        execution = applied if isinstance(applied, Execution) else Execution(applied, applied)
        if (events and self.cursor.execution is not None
                and all(isinstance(e, Event) and e.delivery == self.tick for e in events)):
            requested = self.cursor.execution.requested
        if requested is not None:
            declared = replace(execution, requested=requested)
            if execution.requested is not None and execution != declared:
                raise ValueError("request differs from the staged decision")
            execution = declared
        delivery = self.cursor.stage(self._clock, events, execution=execution)
        if delivery.retry:
            return None, None, None, delivery.phases
        fields = {name: delivery.writes.get(port) for port, name in self._input_fields.items()}
        return delivery.cursor, execution.primitive, fields, delivery.phases

    @property
    def _request(self):
        if self._pending is None:
            return None
        row = self._pending.decision
        return row.command if row.option is None else (row.option, row.command)

    def _ensure_open(self):
        if self._progress is not None and self._progress.closed:
            raise ValueError("reset the closed episode before planning")

    @_synchronized
    def propose(self, preview=_NOT_GIVEN, *, expected=None):
        """Stage at most one decision per outstanding tick, returning detached arrays."""
        self._accept(expected)
        self._ensure_open()
        key, data = self._preview({} if preview is _NOT_GIVEN else preview)
        if self._pending is None:
            try:
                self._pending = self._choose(key, data)
            except InferenceError as exc:
                status, failure = outcome(exc.result)
                self._receipt = replace(self._receipt, status=status, failure=failure)
                raise
            self._receipt = self._receipt.advance()
        if self._pending.execution is not None:
            raise ValueError("reconcile execution before requesting another command")
        if self._pending.preview != key:
            raise ValueError("preview changed for the outstanding decision")
        decision = self._pending.decision
        return replace(decision, command=_copy(decision.command),
                       probabilities=_copy(decision.probabilities))

    @_synchronized
    def act(self, preview=_NOT_GIVEN, *, expected=None):
        """Return the command. Legacy unclocked categorical calls draw afresh."""
        if self._pending is not None and self._pending.feedback is not None:
            raise ValueError("retry applied feedback before requesting another command")
        fresh_draw = self._pending is None
        decision = self.propose(preview, expected=expected)
        if self._legacy_draw and self._clock is None and fresh_draw:
            self._goal_counts.pending = self._pending.goals
            self._pending = None
        return decision.action

    @_synchronized
    def abandon(self, *, executed=_NOT_GIVEN, expected=None):
        """Cancel an unexecuted request. Use executed=None when execution is unknown."""
        self._accept(expected)
        pending = self._pending
        if pending is None:
            raise ValueError("no outstanding decision")
        if pending.feedback is not None or pending.execution == "applied":
            raise ValueError("applied feedback must be retried, never abandoned")
        if executed is None or executed is True:
            self._pending = replace(pending, execution="unknown" if executed is None else "applied")
            raise ValueError("reconcile execution with observe before continuing")
        if executed is not _NOT_GIVEN and executed is not False:
            raise TypeError("executed must be True, False or None")
        if pending.execution == "unknown" and executed is not False:
            raise ValueError("reconcile unknown execution with observe or executed=False")
        self._pending = None
        self._receipt = self._receipt.advance()

    def _lock_feedback(self, payload, cursor):
        if self._pending is None:
            return
        if self._clock is not None:
            payload["cursor"] = np.asarray(cursor.checkpoint(self._clock)["sha256"])
        feedback = array_digest(payload)
        if self._pending.feedback is not None and self._pending.feedback != feedback:
            raise ValueError("feedback changed for the outstanding decision")
        self._pending = replace(self._pending, feedback=feedback, execution=None)

    @_synchronized
    def observe(self, applied=_NOT_GIVEN, readings=_NOT_GIVEN, *, tick=_NOT_GIVEN, events=None,
                action=_NOT_GIVEN, observation=_NOT_GIVEN, observations=_NOT_GIVEN, expected=None):
        """Commit one applied command and its readings, including overrides and missing ports."""
        self._accept(expected)
        if action is not _NOT_GIVEN:
            if applied is not _NOT_GIVEN:
                raise TypeError("supply the applied command once")
            applied = action
        if applied is _NOT_GIVEN:
            raise TypeError("observe requires the applied command")
        if observation is not _NOT_GIVEN:
            if readings is not _NOT_GIVEN:
                raise TypeError("supply observation or readings only once")
            readings = observation
        if tick is not _NOT_GIVEN and (type(tick) is not int or
                (tick != self.tick and (self._clock is None or tick != self.tick - 1))):
            raise ValueError("feedback requires the outstanding decision tick")
        if applied is None:
            if tick is not _NOT_GIVEN and tick != self.tick:
                raise ValueError("feedback requires the outstanding decision tick")
            self.abandon(executed=None)
        cursor, applied, readings, phases = self._stage_feedback(
            applied, readings, observations, events, self._request
        )
        if cursor is None:
            if tick is not _NOT_GIVEN and tick != self.tick - 1:
                raise ValueError("feedback requires the outstanding decision tick")
            return self._belief_result()
        if ((tick is not _NOT_GIVEN and tick != self.tick)
                or (not self._legacy_draw and self._pending is None)):
            raise ValueError("feedback requires the outstanding decision tick")
        if self._pending is not None and self._pending.feedback is None:
            # A caller reporting execution can correct malformed readings, never cancel it.
            self._pending = replace(self._pending, execution="applied")
        try:
            result, run, data = self._condition(cursor, applied, readings, phases)
        except InferenceError as exc:
            status, failure = outcome(exc.result)
            self._receipt = replace(self._receipt, status=status, failure=failure)
            raise
        _boundary.commit(self, applied, data, run, phases)
        if self._pending is not None and self._pending.goals is not None:
            self._goal_counts.pending = self._pending.goals
        self._pending = None
        return result

    @_synchronized
    def step(self, env_step, preview=_NOT_GIVEN, *, expected=None):
        """Execute once. Reconcile a failed external call before any new actuation."""
        if self._pending is not None and self._pending.feedback is not None:
            raise ValueError("retry applied feedback before another step")
        action = self.propose(preview, expected=expected).action
        self._pending = replace(self._pending, execution="unknown")
        readings = env_step(action)
        self._pending = replace(self._pending, execution="applied")
        if self._clock is None:
            self.observe(action, readings)
        else:
            self.observe(action, events=readings)
        return action, readings

    @_synchronized
    def reset_episode(self, *, baseline=None, expected=None):
        """Reset at a committed boundary, retaining the learned posterior."""
        self._accept(expected)
        if self._pending is not None:
            raise ValueError("cannot reset with an outstanding decision")
        result = self._reset(baseline)
        if hasattr(self, "_period"):
            # Episode goals may reset in the middle of a physical period.
            self._receipt = self._receipt.advance()
        else:
            self._boundary_result = None
            self._receipt = self._receipt.advance(
                evidence=None, applied=None, primitive=None, status=None, failure=None)
        return result

    @_synchronized
    def close_episode(self, *, expected=None):
        """Close committed goal records after the final applied action."""
        self._accept(expected)
        if self._pending is not None:
            raise ValueError("cannot close with an outstanding decision")
        if self._progress is not None and not self._progress.closed:
            self._progress = self._progress.close()
            self._receipt = self._receipt.advance()
        return self.goal_records

    @property
    @_synchronized
    def goal_records(self):
        return {} if self._progress is None else self._progress.records

    @property
    @_synchronized
    def last_episode_goal_records(self):
        return {} if self._last_progress is None else self._last_progress.records

    @_synchronized
    def checkpoint(self, path):
        """Atomically publish a verified boundary or an outstanding decision."""
        self._save(path)

    @_synchronized
    def restore(self, path, *, expected=None):
        """Validate the snapshot and, if supplied, the current destination boundary."""
        self._accept(expected)
        if self._pending and (self._pending.execution or self._pending.feedback):
            raise ValueError("reconcile applied feedback before replacing this agent")
        self._load(path)
