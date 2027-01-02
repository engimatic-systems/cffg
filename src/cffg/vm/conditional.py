"""Finite conditional updates for an ordinary Gaussian CarrySpec and a mode prior."""

from dataclasses import dataclass, replace

import jax
import numpy as np
from scipy.special import logsumexp

from cffg.compiler.compiled import NEG
from cffg.kernels.changing_learning import informative_counts
from cffg.vm.boundary import ProjectedEvidence
from cffg.vm.members import run_members
from cffg.vm.params import _condition_transition, with_log_priors
from cffg.vm.readouts.gaussian import mix_moments
from cffg.vm.runtime_types import _replace


@dataclass(frozen=True)
class RegimeBelief:
    log_weights: np.ndarray
    means: np.ndarray
    covariances: np.ndarray

    @property
    def probabilities(self):
        return np.exp(self.log_weights)

    def moments(self):
        # A probability can underflow in the window dtype while its weighted
        # contribution to a large second moment is still representable.
        weights = np.exp(self.log_weights.astype(float))
        return mix_moments(weights, self.means, self.covariances, self.means.dtype)

    def copy(self):
        return RegimeBelief(self.log_weights.copy(), self.means.copy(), self.covariances.copy())

    def arrays(self):
        return {"regime_log_weights": self.log_weights, "regime_means": self.means,
                "regime_covariances": self.covariances}


def _log_mass(value):
    return np.log(value, out=np.full(np.shape(value), -np.inf), where=value > 0)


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
    runs = run_members(engine, states, n_iters, tol=tol)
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
    belief = replace(previous, log_weights=marginal, means=means, covariances=covs)
    counts = (informative_counts(np.exp(joint.astype(float)), kernel, np.finfo(logs.dtype).eps)
              if learned else None)
    receipt = ProjectedEvidence(regime.transition, tuple(
        (float(joint[j, i]), float(logs[i]) + float(jumps[j, i]), result)
        for j, i, result in zip(destination, source, runs, strict=True)
    ), counts)
    return belief, float(energy), receipt
