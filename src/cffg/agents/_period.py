"""A two-clock categorical hierarchy compiled from two ordinary CFFG templates.

The slow regime selects the fast transition_mixture throughout a period.
Conditional on each regime the child is an exact Markov chain. Its upward
message is log p(observations | regime), computed without the parent prior.
The parent and child carry a *joint* boundary distribution between periods.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import copy
import math
import operator
from threading import RLock

import jax.numpy as jnp
import numpy as np

from cffg.agents.hierarchy_credit import Credit, CreditState
from cffg.agents._rolling import GoalCounts
from cffg.kernels.neural_artifacts import array_digest
from cffg.agents.hierarchy_kernel import child_message, initial_cost, parent_message, rollover
from cffg.agents.hierarchy_model import HierarchySpec, compile_hierarchy
from cffg.core.clock import TickCursor
from cffg.core.phases import Phases, Rate
from cffg.vm.runtime_types import RunStatus


@dataclass(frozen=True)
class HierarchyLedger:
    """Joint region Bethe terms in nats under the current period posterior."""

    parent: float
    child_prior: float
    child_transitions: float
    child_emissions: float
    child_conditional_negative_entropy: float
    child_endpoint_negative_entropy: float
    regime_separator_entropy: float

    @property
    def total(self):
        return math.fsum(vars(self).values())


@dataclass(frozen=True)
class HierarchyResult:
    status: RunStatus
    child_status: RunStatus | None
    parent_status: RunStatus | None
    parent: np.ndarray | None = None
    child: np.ndarray | None = None
    joint: np.ndarray | None = None
    log_cavity: np.ndarray | None = None
    ledger: HierarchyLedger | None = None
    residual: float | None = None
    period_complete: bool = False
    phases: Phases = Phases()
    credit: tuple[Credit, ...] = ()

    @property
    def free_energy(self):
        return self.ledger.total if self.ledger is not None else None

    def require_converged(self):
        if self.status is not RunStatus.CONVERGED:
            raise RuntimeError(f"hierarchy inference ended with {self.status.value}")
        return self


@dataclass(frozen=True)
class _Boundary:
    prior: object
    frontier: object
    cavity: object
    cost: object
    child_statistics: object
    parent_statistics: object
    cost_error: object
    cavity_error: object
    cursor: TickCursor = TickCursor()
    learning: CreditState | None = None
    periods: int = 0


def _count(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a nonnegative integer")
    try:
        value = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a nonnegative integer") from exc
    if value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


class PeriodFilter:
    """Certified D16 boundary updates on already-staged observations."""

    def __init__(self, spec: HierarchySpec, parent, parent_arrays, child, child_arrays, *,
                 goal_window=None, priors=None, planning=None):
        self._lock = RLock()
        self.spec = spec
        self.parent_template, self.child_template = copy.deepcopy((parent, child))
        self._arrays = tuple({k: np.array(v, copy=True) for k, v in a.items()}
                             for a in (parent_arrays, child_arrays))
        p, t, d, b, a, levels, self.child_arena = compile_hierarchy(
            spec, self.parent_template, self._arrays[0], self.child_template, self._arrays[1], priors or {})
        self._clock = self.child_template.clock
        self._period = Rate(spec.thickness)
        self.by_ending = bool(self._clock and any(
            c.name == spec.parent_template and c.infer == "ending" for c in self._clock.components))
        if self._clock:
            for component in self._clock.components:
                component.check_filter()
                if component.learn:
                    raise ValueError("hierarchy credit uses the period and evidence cutoff")
                if component.command or component.outputs:
                    raise ValueError("use the joint hierarchy result for readout")
        if parent.clock or (self._clock and sum(bool(s.port) for s in self._clock.sources) != 1):
            raise ValueError("hierarchy expects one child reading clock")
        self._actions = b.shape[0] // p.size
        dtype = jnp.result_type(p, t, d, b, a)
        self._transition, self._child_transition, self._emission = (jnp.asarray(v, dtype) for v in (t, b, a))
        learning = CreditState.initial(levels, {"B": self._child_transition, "T": self._transition,
                                               "A": self._emission})
        start = jnp.broadcast_to(d.astype(dtype), (p.size, d.size))
        costs = initial_cost(start)
        self._state = _Boundary(p.astype(dtype), start, jnp.zeros_like(p, dtype=dtype), costs,
                                jnp.zeros_like(self._child_transition), jnp.zeros_like(self._transition),
                                jnp.zeros_like(costs), jnp.zeros_like(p, dtype=dtype), learning=learning)
        self.structure_hash = spec.structure_hash(parent, child)
        h = sha256(self.structure_hash.encode())
        for value in (p, t, d, b, a):
            data = np.asarray(value)
            h.update(data.dtype.str.encode())
            h.update(data.tobytes())
        if learning:
            h.update(array_digest(learning.parameters(initial=True)).encode())
        self._goals = None
        self._goal_counts = GoalCounts({})
        if goal_window is not None:
            from cffg.agents._period_goals import Window
            self._goals = Window(*goal_window)
            if self._goals.engine.arena.mu3_groups:
                raise ValueError("child goal window requires deterministic learned-goal inference")
            self._goal_counts = GoalCounts.from_plan(self._goals.engine, self._goals.arrays)
            h.update(self._goals.identity.encode())
        self.preference = None
        if planning is not None:
            from cffg.agents._period_goals import ConditionalPreference
            self.preference = ConditionalPreference(*planning, regimes=p.size, emission=self._emission)
            h.update(self.preference.identity.encode())
        self.artifact_hash = h.hexdigest()

    def forecast(self):
        """Evaluate each candidate with the period's frozen conditional kernels."""
        with self._lock:
            if self.preference is None:
                raise ValueError("no conditional preference window declared")
            state = self._state
            _, b, a = self._kernels
            return self.preference.evaluate(state.prior, state.cavity, state.frontier, b, a)

    @property
    def concentrations(self):
        """Earned posteriors in level blob layout (fast selector = regime * actions + primitive)."""
        learning = self._state.learning
        return learning.parameters() if learning else {}

    @property
    def credit_totals(self):
        """Per owner, return (due, committed, censored). The remainder is pending."""
        learning = self._state.learning
        return learning.totals.copy() if learning else {}

    @property
    def _kernels(self):
        learning = self._state.learning
        active = learning.active if learning else {}
        return (active.get("T", self._transition), active.get("B", self._child_transition),
                active.get("A", self._emission))

    @property
    def cursor(self):
        return self._state.cursor

    @property
    def child_ticks(self):
        return self.cursor.tick

    @property
    def parent_periods(self):
        return self._state.periods

    @property
    def child_statistics(self):
        """Sum of the online transition beliefs, one per completed child tick."""
        return np.array(self._state.child_statistics)

    @property
    def parent_statistics(self):
        """Sum of predictive slow beliefs, including boundaries with no earned count."""
        return np.array(self._state.parent_statistics)

    @property
    def period_prior(self):
        """Downward regime message, held fixed until the next slow rollover."""
        return np.exp(np.asarray(self._state.prior))

    @property
    def current_joint(self):
        """Boundary before the next fast transition; includes the scheduled slow rollover."""
        state = self._state
        prior = np.asarray(state.prior)
        cavity = np.asarray(state.cavity)
        weights = prior + (cavity - np.max(cavity[np.isfinite(prior)]))
        mass = weights[:, None] + np.asarray(state.frontier)
        return np.exp(mass - np.logaddexp.reduce(mass, axis=None))

    def inputs(self, action, observation):
        action = _count(action, "applied primitive")
        if action >= self._actions:
            raise ValueError("applied primitive outside the declared DATA cardinality")
        if observation is None:
            code = -1
        else:
            code = _count(observation, "child observation")
            if code >= self._emission.shape[0]:
                raise ValueError("child observation outside the declared DATA cardinality")
        return action, code

    def condition(self, cursor, phases, inputs, *, complete, commit=True,
                  child_budget=1, parent_budget=1, coupled_budget=1):
        """Apply the fast kernel, certify the joint, then optionally roll the regime."""
        if cursor.tick != self.child_ticks + 1:
            raise ValueError("the conditional update requires one staged transition")
        if self.by_ending:
            complete = self.spec.parent_template in phases.infer
        action, code = inputs
        cb, pb, outer = (_count(b, label) for b, label in
                         ((child_budget, "child budget"), (parent_budget, "parent budget"), (coupled_budget, "coupled budget")))
        ok, budget, diverged, infeasible = (RunStatus.CONVERGED, RunStatus.BUDGET_EXHAUSTED,
                                             RunStatus.DIVERGED, RunStatus.INFEASIBLE)
        if not outer:
            return HierarchyResult(budget, None, None)
        if not cb:
            return HierarchyResult(budget, budget, None)
        state = self._state
        t, bank, a = self._kernels
        b = bank[action::self._actions]
        frontier, cost, reverse, cavity, cost_error, cavity_error, finite = child_message(
            state.frontier, state.cavity, state.cost, b, a, code,
            state.cost_error, state.cavity_error)
        if not bool(finite):
            return HierarchyResult(diverged, diverged, None)
        cavity = np.asarray(cavity)
        if np.isnan(cavity).any() or np.isposinf(cavity).any():
            return HierarchyResult(diverged, diverged, None)
        if np.isneginf(cavity).all():
            return HierarchyResult(infeasible, infeasible, None, log_cavity=cavity)
        if not pb:
            return HierarchyResult(budget, ok, budget, log_cavity=cavity)
        log_z, log_joint, terms, stat = parent_message(state.prior, cavity, frontier, cost, reverse)
        z = float(log_z)
        if z == -math.inf:
            return HierarchyResult(infeasible, ok, infeasible, log_cavity=cavity)
        terms = np.asarray(terms)
        if not math.isfinite(z) or not np.isfinite(terms).all():
            return HierarchyResult(diverged, ok, diverged, log_cavity=cavity)
        ledger = HierarchyLedger(*map(float, terms))
        joint = np.exp(np.asarray(log_joint))
        # Certify the joint ledger against the independently contracted partition
        # and the two normalized boundary marginals against their message product.
        prior = np.asarray(state.prior)
        weights = prior + (cavity - np.max(cavity[np.isfinite(prior)]))
        regime = np.exp(weights - np.logaddexp.reduce(weights))
        prob_residual = max(abs(joint.sum() - 1), np.max(np.abs(joint.sum(axis=1) - regime)))
        energy_residual = abs(ledger.total + z)
        eps = np.finfo(terms.dtype).eps
        # Cancellation in summing the signed Bethe terms scales with their magnitudes.
        energy_scale = max(1., np.abs(terms).sum(), abs(z))
        residual = float(max(energy_residual, prob_residual))
        if not math.isfinite(energy_residual) or not math.isfinite(prob_residual):
            return HierarchyResult(diverged, ok, ok, ledger=ledger, residual=math.nan)
        if energy_residual > 128 * eps * energy_scale or prob_residual > 128 * eps:
            return HierarchyResult(diverged, ok, ok, ledger=ledger, residual=residual)
        credit = ()
        if commit:
            learning = state.learning
            if learning:
                try:
                    learning, credit = learning.stage(self.spec, cursor.tick, log_joint, reverse, b,
                                                      t if complete else None, action, self._actions, code,
                                                      state.periods)
                except (ValueError, FloatingPointError):
                    return HierarchyResult(diverged, ok, ok, ledger=ledger, residual=residual)
            stats = state.child_statistics.at[action::self._actions].add(stat)
            staged = replace(state, cursor=cursor, frontier=frontier, cavity=jnp.asarray(cavity), cost=cost,
                             cost_error=cost_error, cavity_error=cavity_error,
                             child_statistics=stats, learning=learning)
            if complete:
                prior, frontier, cost, pstat = rollover(log_joint, t)
                staged = replace(staged, periods=state.periods + 1, prior=prior, frontier=frontier,
                                 cavity=jnp.zeros_like(prior), cost=cost,
                                 cost_error=jnp.zeros_like(cost), cavity_error=jnp.zeros_like(prior),
                                 parent_statistics=state.parent_statistics + pstat)
            self._state = staged
        return HierarchyResult(ok, ok, ok, joint.sum(axis=1), joint.sum(axis=0), joint, cavity, ledger, residual, complete, phases, credit)

    def episode_proposal(self, n_iters, data=None, tol=None):
        """Solve without mutating committed or staged episode counts."""
        if self._goals is None:
            raise ValueError("no child learned-goal planning window declared")
        engine = self._goals.engine
        state = engine.with_goal_priors(engine.init_state(), self._goal_counts.priors)
        if data:
            state = engine.bind_data(state, data)
        if tol is None:
            tol = np.sqrt(np.finfo(state.messages.dtype).eps)
        result = engine.run(state, n_iters, tol=tol, harden_last=0)
        pending = engine.goal_prior_updates(result.state) if result.status is RunStatus.CONVERGED else None
        return result, pending
