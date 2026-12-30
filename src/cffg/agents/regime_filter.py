"""Conditioned Gaussian filtering with an explicit finite regime boundary."""

from dataclasses import dataclass
import numpy as np
from scipy.special import logsumexp

from cffg.core import BoundaryFactorization
from cffg.kernels.families import FAMILIES


def _mix(weights, means, covs, dtype):
    mean = weights @ means
    offsets = means - mean
    covariance = np.einsum("i,ijk->jk", weights, covs) + (offsets.T * weights) @ offsets
    return mean.astype(dtype), ((covariance + covariance.T) / 2).astype(dtype)


@dataclass(frozen=True)
class RegimeBelief:
    log_weights: np.ndarray
    means: np.ndarray
    covariances: np.ndarray

    @property
    def probabilities(self):
        return np.exp(self.log_weights)

    def moments(self):
        return _mix(self.probabilities, self.means, self.covariances, self.means.dtype)

    def copy(self):
        return RegimeBelief(self.log_weights.copy(), self.means.copy(), self.covariances.copy())

    def arrays(self):
        return {"regime_log_weights": self.log_weights, "regime_means": self.means,
                "regime_covariances": self.covariances}


def _log_mass(value):
    return np.log(value, out=np.full(np.shape(value), -np.inf), where=value > 0)


def _read(bundle, factor, role):
    return np.asarray(bundle.arrays[bundle.template.factors[factor].param_blobs[role]])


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
        if any(owner.family not in ("mniw", "sqrt_mniw") for owner in agent.learnables.plans.values()):
            raise ValueError("regime-weighted learning requires centered MNIW owners")
        log_weights = _log_mass(probabilities)
        self.initial = self.project(RegimeBelief(
            log_weights - logsumexp(log_weights),
            _read(plan, agent._p.prior, "mean").astype(self.dtype),
            _read(plan, agent._p.prior, "cov").astype(self.dtype),
        ))
        self.validate(self.initial)
        self.current = self.initial

    def project(self, belief):
        if not self.factored:
            return belief
        mean, cov = belief.moments()
        return RegimeBelief(belief.log_weights, np.broadcast_to(mean, belief.means.shape).copy(),
                            np.broadcast_to(cov, belief.covariances.shape).copy())

    def validate(self, belief):
        from cffg.agents.gaussian_agent import _moments
        logs, means, covs = belief.log_weights, belief.means, belief.covariances
        if (logs.shape != (self.k,) or logs.dtype != np.float64 or not np.isfinite(logsumexp(logs))
                or abs(logsumexp(logs)) > 64 * self.k * np.finfo(float).eps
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

    def plan_updates(self, spec):
        q = self.current
        probabilities = q.probabilities
        if np.any(np.isfinite(q.log_weights) & (probabilities == 0)):
            raise ValueError("regime mass underflow would change planning support")
        return {spec.prior: {"mean": q.means, "cov": q.covariances},
                spec.regime.prior: {"statistic": probabilities}}

    def filter(self, agent, data, updates, learn, excluded):
        """Integrate out each conditional graph and pool one weighted learning event."""
        spec = agent._f
        previous = self.current
        log_prior = _log_mass(self.transition) + previous.log_weights[None, :]
        identity = np.eye(self.k, dtype=self.dtype)
        log_joint = np.full_like(log_prior, -np.inf)
        branches = []
        for j, i in zip(*np.where(np.isfinite(log_prior))):
            # A conditional graph has unit mass on the chosen transition.
            # Its original prior mass occurs exactly once in the outer sum.
            conditional = self.transition.copy()
            conditional[:, i] = identity[j]
            result = agent._run(agent.filter, spec, data, {
                **updates, spec.prior: {"mean": previous.means[i], "cov": previous.covariances[i]},
                spec.regime.prior: {"statistic": identity[i]},
                spec.regime.transition: {"matrix": conditional},
            })
            energy = float(result.free_energies[-1])
            if not np.isfinite(energy):
                raise ValueError("non-finite conditional free energy")
            log_joint[j, i] = log_prior[j, i] - energy
            moments = agent.filter.gaussian_marginal(result.state, spec.posterior)
            branches.append((j, i, result, moments))
        # Center before normalizing so a large common energy never erases
        # the log normalizer of equally likely supported paths.
        shift = np.max(log_joint)
        log_joint -= shift
        normalizer = logsumexp(log_joint)
        logs = logsumexp(log_joint, axis=1)
        means, covs = previous.means.copy(), previous.covariances.copy()
        for j in np.flatnonzero(np.isfinite(logs)):
            rows = [(i, pair) for dest, i, _, pair in branches if dest == j]
            weights = np.exp(log_joint[j, [i for i, _ in rows]] - logs[j])
            m, c = zip(*(pair for _, pair in rows))
            means[j], covs[j] = _mix(weights, np.stack(m), np.stack(c), self.dtype)
        belief = self.validate(self.project(RegimeBelief(logs - logsumexp(logs), means, covs)))
        learner = agent.learnables
        if learn and learner.plans:
            learner = learner.copy()
            weighted = [(np.exp(log_joint[j, i] - normalizer),
                         agent.filter.gaussian_node_stats(result.state, centered=True))
                        for j, i, result, _ in branches]
            for name, plan in learner.plans.items():
                family = FAMILIES[plan.family]
                records = []
                for source in plan.sources:
                    if source in excluded or source in learner.exclude_sources:
                        continue
                    for weight, stats in weighted:
                        record = family.stats(plan.ftype, stats[source])
                        record["weight"] = weight * record["weight"]
                        records.append(record)
                if records:
                    params = family.fold(learner.params[name], family.pool(records))
                    family.validate_prior(name, params, plan.shapes)
                    learner.params[name] = params
        return belief, learner, -float(normalizer + shift)
