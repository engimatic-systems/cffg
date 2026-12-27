"""Frozen D16 observer and legacy replay. Production uses scheduled RollingAgent windows."""

from cffg.agents import _period_checkpoint
from cffg.agents._period import HierarchyLedger, HierarchyResult, PeriodFilter
from cffg.agents.hierarchy_credit import Credit
from cffg.agents.hierarchy_model import HierarchySpec, canonical_model, preference_window
from cffg.core.phases import Phases


class Hierarchy(PeriodFilter):
    """Exact D16 reference for the two-clock categorical schedule.

    step() consumes one event. preview() solves it without publication.
    Each nonempty budget permits one exact pass on the corresponding level.
    """

    @property
    def goal_priors(self):
        with self._lock:
            return {k: v.copy() for k, v in self._goal_counts.priors.items()}

    def plan_goals(self, n_iters, *, data=None, tol=None):
        """Stage the latest converged native child planning window, on its separate GFE ledger."""
        with self._lock:
            result, pending = self.episode_proposal(n_iters, data, tol)
            if pending is not None:
                self._goal_counts.pending = pending
            return result

    def finish_episode(self):
        """Roll one staged goal posterior. The environment and regime clocks continue."""
        with self._lock:
            return self._goal_counts.finish()

    @classmethod
    def from_tables(cls, parent_prior, parent_transition, child_prior, child_transition, emission, *,
                    thickness, goal_window=None, clock=None, priors=None, credit_lag=1, preference=None):
        """T[next,old], B[regime,(primitive),next,old], A[observed,next].

        Optional Dirichlet priors keyed by T, B and A have the same shapes
        and means as their tables. A controlled child uses a reading clock.
        """
        priors = dict(priors or {})
        model = canonical_model(parent_prior, parent_transition, child_prior, child_transition, emission,
                                thickness, learn=priors, credit_lag=credit_lag, clock=clock)
        planning = None
        if preference is not None:
            planning = preference_window(emission, *preference)
        return cls(*model, goal_window=goal_window, priors=priors, planning=planning)

    def preview(self, observation=None, *, events=None, execution=None, child_budget=1, parent_budget=1, coupled_budget=1):
        with self._lock:
            return self._run(observation, events, execution, child_budget, parent_budget, coupled_budget, commit=False)

    def step(self, observation=None, *, events=None, execution=None, child_budget=1, parent_budget=1, coupled_budget=1):
        with self._lock:
            return self._run(observation, events, execution, child_budget, parent_budget, coupled_budget, commit=True)

    def _run(self, observation, events, execution, child_budget, parent_budget, coupled_budget, *, commit):
        phases = Phases()
        action = 0
        if self._clock is None:
            if events is not None or execution is not None:
                raise ValueError("events need a child clock")
            cursor = self.cursor.advance()
        else:
            if events is None or observation is not None:
                raise ValueError("clocked hierarchy requires events")
            delivery = self.cursor.stage(self._clock, events, execution=execution)
            phases = delivery.phases
            if delivery.retry:
                return None
            cursor = delivery.cursor
            observation = delivery.writes.get(next(s.port for s in self._clock.sources if s.port))
            if self._clock.action_port:
                action = execution.primitive
        return self.condition(cursor, phases, self.inputs(action, observation), complete=self._period.due(cursor.tick),
                              commit=commit, child_budget=child_budget, parent_budget=parent_budget,
                              coupled_budget=coupled_budget)

    def checkpoint(self):
        """Return independent arrays suitable for np.savez and pickle-free restoration."""
        with self._lock:
            return _period_checkpoint.checkpoint(self)

    def restore(self, values):
        """Validate all fields before installing the saved boundary."""
        with self._lock:
            _period_checkpoint.restore(self, values)

    def save_bundle(self, path):
        """Atomically package the hierarchy declaration, native level bundles and checkpoint."""
        with self._lock:
            _period_checkpoint.save(self, path)

    @classmethod
    def load_bundle(cls, path):
        return _period_checkpoint.load(cls, path)
