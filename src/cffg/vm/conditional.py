"""Finite conditional updates for an ordinary Gaussian CarrySpec and a mode prior."""

from dataclasses import dataclass, replace

import jax
import numpy as np
from scipy.special import logsumexp

from cffg.compiler.compiled import NEG
from cffg.core.gaussian_agent import regime_transition_owner
from cffg.core.ir import BoundaryFactorization
from cffg.kernels.changing_learning import check_count_representation, informative_counts
from cffg.kernels.ef import resolved_correlation
from cffg.vm.boundary import ProjectedEvidence
from cffg.vm.members import run_members, scored
from cffg.vm.params import _condition_transition, with_log_priors
from cffg.vm.readouts.gaussian import mix_moments
from cffg.vm.runtime_types import RunResult, _replace


@dataclass(frozen=True)
class RegimeBelief:
    log_weights: np.ndarray
    means: np.ndarray
    covariances: np.ndarray
    factored: bool = False

    @property
    def approximation(self):
        return "mean_field" if self.factored else "imm_one_step_history_merge"

    def checked(self, reference=None, *, restore=False):
        logs = self.log_weights
        if reference is not None and any(v.shape != w.shape or v.dtype != w.dtype
                                         for v, w in zip(self.arrays().values(), reference.arrays().values())):
            raise ValueError("invalid hidden regime state")
        norm = logsumexp(logs)
        if (not np.isfinite(self.means).all() or not np.isfinite(norm)
                or abs(norm) > 64 * len(logs) * np.finfo(logs.dtype).eps):
            raise ValueError("invalid hidden regime state")
        try:
            with np.errstate(invalid="raise", divide="raise", over="raise"):
                resolved_correlation(self.covariances)
                mean, cov = self.moments()
                resolved_correlation(cov)
        except (FloatingPointError, np.linalg.LinAlgError) as exc:
            raise ValueError("unresolved regime covariance") from exc
        if not self.factored:
            return self
        if restore:
            if any(not (v == v[0]).all() for v in (self.means, self.covariances)):
                raise ValueError("factored boundary cannot carry distinct conditional moments")
            return self
        return replace(self, means=np.broadcast_to(mean, self.means.shape).copy(),
                       covariances=np.broadcast_to(cov, self.covariances.shape).copy())

    def restored(self, arrays, moments):
        q = RegimeBelief(*(arrays[key] for key in self.arrays()), self.factored).checked(self, restore=True)
        if any(not np.array_equal(a, b) for a, b in zip(moments, q.moments())):
            raise ValueError("checkpoint marginal does not match the regime mixture")
        return q

    def plan_logs(self):
        logs = self.log_weights
        with np.errstate(over="ignore"):
            values = logs.astype(self.means.dtype)
        if np.any(np.isfinite(logs) & (~np.isfinite(values) | (values == NEG))):
            raise ValueError("regime log weights lose planning support")
        return np.where(np.isfinite(logs), values, NEG)

    @property
    def probabilities(self):
        return np.exp(self.log_weights)

    def moments(self):
        # A probability can underflow in the window dtype while its weighted
        # contribution to a large second moment is still representable.
        weights = np.exp(self.log_weights.astype(float))
        return mix_moments(weights, self.means, self.covariances, self.means.dtype)

    def copy(self):
        return RegimeBelief(*(v.copy() for v in self.arrays().values()), self.factored)

    def arrays(self):
        return {"regime_log_weights": self.log_weights, "regime_means": self.means,
                "regime_covariances": self.covariances}


def _log_mass(value):
    return np.log(value, out=np.full(np.shape(value), -np.inf), where=value > 0)


def transition(matrix, owner, learner):
    if owner is not None:
        alpha = learner.predicted_transition_counts(owner)
        if not np.array_equal(alpha > 0, matrix > 0):
            raise ValueError("regime transition concentrations must preserve serialized support")
        check_count_representation(owner, alpha, matrix > 0, 0)
        matrix = alpha
    return matrix / matrix.sum(axis=0)


def initial_regime(plan, filt, dtype):
    """Read compatible, explicitly declared regimes in the two serialized windows."""
    p, f = plan.template.agent.regime, filt.template.agent.regime
    if p is None or f is None or p.factorization is not f.factorization:
        raise ValueError("regime boundary declarations must agree across windows")
    owner = regime_transition_owner(filt.template)
    families = ("mniw", "sqrt_mniw", "component_mniw", "component_sqrt_mniw")
    if any(row.family not in families for name, row in filt.learnables.plans.items() if name != owner):
        raise ValueError("regime-weighted learning requires centered MNIW or the regime transition")

    def read(bundle, name, role, precision=float):
        return np.array(bundle.arrays[bundle.template.factors[name].param_blobs[role]], dtype=precision)

    matrix = read(filt, f.transition, "matrix")
    # Frozen kernels have always checkpointed host-precision log weights.
    logs = _log_mass(read(plan, p.prior, "statistic")).astype(dtype if owner is not None else float)
    if matrix.shape != (len(logs), len(logs)):
        raise ValueError("hidden regime counts differ between windows")
    transition(matrix, owner, filt.learnables)
    name = plan.template.agent.prior
    q = RegimeBelief(logs - logsumexp(logs), read(plan, name, "mean", dtype),
                     read(plan, name, "cov", dtype), p.factorization is BoundaryFactorization.MEAN_FIELD)
    return q.checked(), matrix, owner


def _pair_posterior(log_weights, log_transition, costs):
    """One frozen forecast, with [destination, source] axes and +inf for absent paths."""
    reduce = logsumexp if isinstance(costs, np.ndarray) else jax.scipy.special.logsumexp
    shift = costs.min()
    joint = log_weights[None, :] + log_transition - (costs - shift)
    # Center twice. A rare source may have the best likelihood but negligible mass.
    peak = joint.max()
    joint = joint - peak
    rows = reduce(joint, axis=1)
    total = reduce(rows)
    return joint - total, rows - total, shift - (peak + total)


_device_posterior = jax.jit(_pair_posterior)


def condition_bank(engine, state, binding, regime, previous, kernel, *, learned, n_iters, tol):
    """Project once after the compatible Engine members have all succeeded.

    Matrix-cat storage here uses [destination, source]. The causal forecast
    owns the transition mass. Inside each conditional the jump has unit mass.
    """
    dtype = previous.means.dtype
    logs = previous.log_weights
    destination, source = np.where((kernel > 0) & np.isfinite(logs)[None, :])
    identity = np.eye(len(logs), dtype=dtype)

    def member(j, i):
        conditional = kernel.copy()
        conditional[:, i] = identity[j]
        params = _condition_transition(engine, state.params, regime.transition, conditional)
        params = with_log_priors(engine, params, {regime.prior: np.where(identity[i], 0., NEG).astype(dtype)},
                                 moments={binding.prior: (previous.means[i], previous.covariances[i])})
        return _replace(state, params=params)

    states = [member(j, i) for j, i in zip(destination, source, strict=True)]
    runs = [scored(r) for r in run_members(engine, states, n_iters, tol=tol)]
    points = [engine.gaussian_marginal(r.require_converged(), binding.posterior) for r in runs]
    costs = np.full(kernel.shape, np.inf, dtype=logs.dtype)
    costs[destination, source] = [r.free_energies[-1] for r in runs]
    jumps = _log_mass(kernel).astype(logs.dtype)
    normalize = _device_posterior if learned else _pair_posterior
    joint, marginal, energy = map(np.asarray, normalize(logs, jumps, costs))
    if not np.isfinite(energy) or not np.isfinite(joint[destination, source]).all():
        raise ValueError("conditional regime evidence loses finite support")
    means, covs = previous.means.copy(), previous.covariances.copy()
    m, c = (np.stack(x) for x in zip(*points))
    for j in np.unique(destination):
        active = destination == j
        local = joint[j, source[active]].astype(float)
        means[j], covs[j] = mix_moments(np.exp(local - logsumexp(local)), m[active], c[active], dtype)
    belief = replace(previous, log_weights=marginal, means=means, covariances=covs).checked(previous)
    counts = (informative_counts(np.exp(joint.astype(float)), kernel, np.finfo(logs.dtype).eps)
              if learned else None)
    receipt = ProjectedEvidence(regime.transition, tuple(
        (float(joint[j, i]), float(logs[i]) + float(jumps[j, i]), result)
        for j, i, result in zip(destination, source, runs, strict=True)
    ), counts)
    return belief, float(energy), receipt


@dataclass(frozen=True)
class ConditionalPlan:
    """One conditional contribution to a posterior-mean readout."""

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


def posterior_mean(engine, state, spec, belief, n_iters, **options):
    """Legacy posterior readout. No common action is optimized here."""
    logs = belief.log_weights
    live = np.flatnonzero(np.isfinite(logs))

    def member(j):
        point = np.where(np.arange(len(logs)) == j, 0., NEG).astype(belief.means.dtype)
        return _replace(state, params=with_log_priors(engine, state.params, {spec.regime.prior: point}))

    results = [scored(r) for r in run_members(engine, [member(j) for j in live], n_iters, **options)]
    commands = [control_mean(engine, r, spec) for r in results]
    costs = np.array([[r.free_energies[-1] for r in results]])
    weights, _, energy = _pair_posterior(logs[live], 0., costs)
    mean = np.exp(weights[0]) @ np.stack(commands)
    if not (np.isfinite(weights).all() and np.isfinite(mean).all() and np.isfinite(energy)):
        raise ValueError("conditional proposal loses finite support")
    rows = tuple(ConditionalPlan(int(j), float(logs[j]), float(w), tuple(map(float, u)), result)
                 for j, w, u, result in zip(live, weights[0], commands, results, strict=True))
    return mean.astype(belief.means.dtype), float(energy), rows


def control_mean(engine, result, spec):
    state = result.require_converged()
    if engine.has_interval_sites:
        return engine.interval_command(result, spec.action, spec.indices)
    return engine.gaussian_marginal(state, spec.action)[0][list(spec.indices)]
