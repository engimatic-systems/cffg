"""Conditioned Gaussian filtering with an explicit finite regime boundary."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.special import logsumexp

from cffg.core import BoundaryFactorization
from cffg.core.gaussian_agent import regime_transition_owner
from cffg.kernels.changing_learning import check_count_representation
from cffg.kernels.ef import NEG
from cffg.vm.conditional import RegimeBelief, _log_mass
from cffg.vm.runtime_types import RunResult


def _read(bundle, factor, role):
    return np.asarray(bundle.arrays[bundle.template.factors[factor].param_blobs[role]])


@dataclass(frozen=True)
class ConditionalPlan:
    """One supported branch of a switched proposal before command averaging."""

    regime: int
    log_prior: float
    log_weight: float
    command: tuple[float, ...]
    result: RunResult

    @property
    def contribution(self) -> float:
        """Weight the conditional ledger including the cost of tilting this regime."""
        tilt = self.log_weight - self.log_prior
        return float(np.exp(self.log_weight) * (self.result.free_energies[-1] + tilt))


class RegimeFilter:
    """Merge paths only after the current reading has scored each live transition."""

    def __init__(self, agent, plan, filt):
        p, f = agent._p.regime, agent._f.regime
        if p is None or f is None or p.factorization is not f.factorization:
            raise ValueError("regime boundary declarations must agree across windows")
        self.factored = p.factorization == BoundaryFactorization.MEAN_FIELD
        self.approximation = "mean_field" if self.factored else "imm_one_step_history_merge"
        transition = _read(filt, f.transition, "matrix").astype(float)
        self.transition = transition / transition.sum(axis=0)
        probabilities = _read(plan, p.prior, "statistic").astype(float)
        self.k = len(probabilities)
        self.dim, self.dtype = agent._dim, agent._dtype
        if self.transition.shape != (self.k, self.k):
            raise ValueError("hidden regime counts differ between windows")
        self.switched = any(factor.type == "gaussian_switched_affine"
                            for factor in plan.template.factors.values())
        families = ("mniw", "sqrt_mniw", "component_mniw", "component_sqrt_mniw")
        self.owner = regime_transition_owner(filt.template)
        if any(plan.family not in families for name, plan in agent.learnables.plans.items()
               if name != self.owner):
            raise ValueError("regime-weighted learning requires centered MNIW or the regime transition")
        # Frozen-transition checkpoints store host double weights, even for f32 windows.
        self.log_dtype = self.dtype if self.owner is not None else np.dtype(float)
        self._kernel(agent.learnables)
        log_weights = _log_mass(probabilities).astype(self.log_dtype)
        self.initial = self.project(RegimeBelief(
            log_weights - logsumexp(log_weights),
            _read(plan, agent._p.prior, "mean").astype(self.dtype),
            _read(plan, agent._p.prior, "cov").astype(self.dtype),
        ))
        self.validate(self.initial)
        self.current = self.initial

    def _kernel(self, learner):
        if self.owner is None:
            return self.transition
        # The predictive probability of a single draw integrates the Dirichlet.
        # Conditional graphs below have unit transition mass, so E log T is absent.
        alpha = learner.predicted_transition_counts(self.owner)
        if not np.array_equal(alpha > 0, self.transition > 0):
            raise ValueError("regime transition concentrations must preserve serialized support")
        check_count_representation(self.owner, alpha, self.transition > 0, 0)
        return alpha / alpha.sum(axis=0)

    def project(self, belief):
        if not self.factored:
            return belief
        mean, cov = belief.moments()
        return RegimeBelief(belief.log_weights, np.broadcast_to(mean, belief.means.shape).copy(),
                            np.broadcast_to(cov, belief.covariances.shape).copy())

    def validate(self, belief):
        from cffg.agents.gaussian_agent import _moments
        logs, means, covs = belief.log_weights, belief.means, belief.covariances
        if (logs.shape != (self.k,) or logs.dtype != self.log_dtype or not np.isfinite(logsumexp(logs))
                or abs(logsumexp(logs)) > 64 * self.k * np.finfo(self.log_dtype).eps
                or means.shape != (self.k, self.dim) or covs.shape != (self.k, self.dim, self.dim)):
            raise ValueError("invalid hidden regime state")
        for m, c in zip(means, covs):
            _moments(m, c, self.dim, self.dtype, exact=True)
        if self.factored and (not np.all(means == means[0]) or not np.all(covs == covs[0])):
            raise ValueError("factored boundary cannot carry distinct conditional moments")
        _moments(*belief.moments(), self.dim, self.dtype)
        return belief

    def restored(self, arrays, moments):
        belief = self.validate(RegimeBelief(
            arrays["regime_log_weights"], arrays["regime_means"], arrays["regime_covariances"]
        ))
        if any(not np.array_equal(left, right) for left, right in zip(moments, belief.moments())):
            raise ValueError("checkpoint marginal does not match the regime mixture")
        return belief

    def plan_logs(self):
        logs = self.current.log_weights
        with np.errstate(over="ignore"):
            values = logs.astype(self.dtype)
        if np.any(np.isfinite(logs) & (~np.isfinite(values) | (values == NEG))):
            raise ValueError("regime log weights lose planning support")
        return np.where(np.isfinite(logs), values, NEG)

    def propose(self, agent, data):
        """Retain each live gain until its own goal and action bounds have been scored."""
        rows, solves = [], []
        live = np.flatnonzero(np.isfinite(self.current.log_weights))
        for j in live:
            point = np.zeros(self.k, dtype=self.dtype)
            point[j] = 1.
            row, solve = agent._message_decision(data, {agent._p.regime.prior: {"statistic": point}})
            rows.append(row)
            solves.append(solve)
        energies = np.array([row.free_energy for row in rows])
        # Remove a common evidence cost before adding log odds.
        shift = energies.min()
        centered = self.current.log_weights[live] - (energies - shift)
        normalizer = logsumexp(centered)
        logs = centered - normalizer
        command = np.exp(logs) @ np.stack([row.command for row in rows])
        if not (np.isfinite(logs).all() and np.isfinite(command).all() and np.isfinite(shift - normalizer)):
            raise ValueError("conditional proposal loses finite support")
        agent._last_conditional_plans = tuple(
            ConditionalPlan(int(j), float(self.current.log_weights[j]), float(log_weight),
                            tuple(map(float, row.command)), solve)
            for j, log_weight, row, solve in zip(live, logs, rows, solves, strict=True)
        )
        return replace(rows[0], command=command.astype(self.dtype), free_energy=float(shift - normalizer),
                       solver_dispatch=rows[0].solver_dispatch or agent._dispatch())

    def validate_learning(self, agent, learner):
        """Every published or deferred bank must be deployable on both windows."""
        if learner.plans:
            for engine in (agent.filter, agent.plan):
                learner.write(engine, engine.init_state().params)
            self._kernel(learner)
