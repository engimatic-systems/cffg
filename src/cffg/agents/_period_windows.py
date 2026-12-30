"""Controlled categorical windows with exact elimination over a period."""

from copy import copy
from dataclasses import replace
import json

import numpy as np

from cffg.agents import _boundary, _period_checkpoint
from cffg.agents._agent_checkpoint import (
    _read_snapshot, _restore_feedback, _restore_proposal, _restore_rng, _seal_proposal,
)
from cffg.agents._rolling import _synchronized
from cffg.agents.agent import _CategoricalPolicy
from cffg.agents._period import PeriodFilter, _count
from cffg.core.phases import Rate
from cffg.kernels.neural_artifacts import write_snapshot
from cffg.vm.engine import Engine


class _PeriodWindows(_CategoricalPolicy):
    """Use the shared rolling lifecycle, retaining the joint at the slow boundary."""

    def __init__(self, plan, filter, slow, *, priors=None, goal_window=None,
                 n_sweeps=400, select="map", seed=0):
        self._period = PeriodFilter(*slow, *filter, priors=priors, planning=plan, goal_window=goal_window)
        spec = self._period.spec
        self.plan = self._period.preference.engine
        self.filter = Engine(self._period.child_arena)
        self.n_ctrl = self._period._actions
        clock = self.filter.arena.clock
        if clock is None or not clock.action_port:
            raise ValueError("conditional planning requires a controlled fast clock")
        phases = {c.name: c for c in clock.components}
        fast, parent = phases.get(spec.child_template), phases.get(spec.parent_template)
        if (len(phases) != 2 or not fast or not parent or parent.sources
                or fast.infer != Rate() or parent.infer not in (Rate(spec.thickness), "ending")
                or parent.after != (fast.name,)):
            raise ValueError("schedule the fast filter before the declared slow period")
        if clock.gate and len(clock.gate.durations) != self.n_ctrl:
            raise ValueError("the option gate must cover the controlled action axis")
        if select not in ("sample", "map"):
            raise ValueError("expected map or sample selection")
        self._reading, = (source.port for source in clock.sources if source.port)
        self._start_clock({self._reading: self._reading}, clock.action_port)
        self.n_sweeps = _count(n_sweeps, "goal planning budget")
        self.select, self.rng = select, np.random.default_rng(seed)
        self._progress = self._last_progress = None
        self.filter_energy = self.last_filter_result = self.last_plan_result = None

    @property
    def cursor(self):
        return self._period.cursor

    @property
    def current_joint(self):
        return self._period.current_joint

    def _belief_result(self):
        return self.current_joint

    @property
    def concentrations(self):
        return self._period.concentrations

    @property
    def parent_periods(self):
        return self._period.parent_periods

    @property
    def credit_totals(self):
        return self._period.credit_totals

    @property
    def _goal_counts(self):
        return self._period._goal_counts

    @_synchronized
    def forecast(self):
        """Score the next primitive at the committed boundary without selecting it."""
        return self._period.forecast()

    def _score(self):
        self.last_plan_result = self.forecast()
        result = self.last_plan_result.require_converged()
        goals = None
        if self._goal_counts.priors:
            episode, goals = self._period.episode_proposal(self.n_sweeps)
            episode.require_converged()
        return result.probabilities, result.free_energy, "gfe", goals

    def _condition(self, cursor, action, observation, phases):
        inputs = self._period.inputs(action, observation[self._reading])
        self._lock_feedback({}, cursor)
        self.last_filter_result = self._period.condition(
            cursor, phases, inputs, complete=self._period.spec.parent_template in phases.infer,
        )
        if self.last_filter_result.free_energy is None:
            status, _ = _boundary.outcome(self.last_filter_result)
            self._receipt = replace(self._receipt, status=status, failure=None)
        self.filter_energy = self.last_filter_result.require_converged().free_energy
        return self._belief_result(), self.last_filter_result, observation

    def _reset(self, baseline):
        if baseline is not None:
            raise ValueError("a goal episode preserves the physical joint and period")
        if self._period.by_ending and self.cursor.remaining:
            raise ValueError("finish or interrupt the applied option before episode reset")
        cursor = self.cursor.reset()
        self._goal_counts.finish()
        self._period._state = replace(self._period._state, cursor=cursor)
        return self._belief_result()

    def _save(self, path):
        data = _period_checkpoint.checkpoint(self._period)
        data.update({
            "rolling:request": np.asarray(json.dumps(self._request)),
            "rolling:energy": np.asarray(json.dumps(self.filter_energy, allow_nan=False)),
            "rng_state": np.asarray(json.dumps(self.rng.bit_generator.state)),
            "select": np.asarray(self.select),
            "n_sweeps": np.asarray(self.n_sweeps),
        })
        _seal_proposal(self, data, always=True)
        write_snapshot(path, data, verify=copy(self)._load)

    def _load(self, path):
        data = _read_snapshot(path)
        fields = {"rolling:request", "rolling:energy", "rolling:digest", "rng_state", "select", "n_sweeps"}
        if (not fields <= data.keys() or str(data["select"]) != self.select
                or not np.array_equal(data["n_sweeps"], self.n_sweeps)):
            raise ValueError("incompatible two-rate rolling checkpoint")
        request, energy = _restore_feedback(self, data)
        if (request is not None) != ("rolling:proposal" in data):
            raise ValueError("inconsistent two-rate proposal")
        period = copy(self._period)
        fields.update(("rolling:proposal", "rolling:boundary"))
        _period_checkpoint.restore(period, {k: v for k, v in data.items() if k not in fields}, rolling=True)
        if bool(period.child_ticks) != (energy is not None):
            raise ValueError("inconsistent two-rate filter energy")
        pending = _restore_proposal(self, data, period.cursor, request)
        record = json.loads(str(data["rolling:boundary"])) if "rolling:boundary" in data else None
        _, receipt = _boundary.restore(self, period.cursor, record)
        rng = _restore_rng(data)
        self._receipt, self._boundary_result = receipt, None
        self._period, self._pending, self.rng, self.filter_energy = period, pending, rng, energy
        self.last_filter_result = self.last_plan_result = None
