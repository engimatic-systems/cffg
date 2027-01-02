"""Joint endpoint, PG and regression statistics for D12 chain coordinates."""

import jax
import numpy as np
from scipy.special import logsumexp

from cffg.vm.readouts.gaussian import mix_moments
from cffg.vm.runtime_types import _replace


def _fold(logs, means, covs):
    mass = logsumexp(logs.astype(float))
    weights = np.exp(logs.astype(float) - mass) if np.isfinite(mass) else np.zeros(len(logs))
    return mix_moments(weights, means, covs, float)


def _reported(proper, **fields):
    """Never expose a failed solve's initial iterate as a measured statistic."""
    if not proper:
        fields = {k: v if np.asarray(v).dtype.kind == "b" else np.full_like(v, np.nan)
                  for k, v in fields.items()}
    return dict(proper=proper, **fields)


def _gate(group, pair, exposure, omega, proper, live):
    logs, mean, covariance = pair
    d = mean.shape[-1] // 2
    weight = np.exp(logs.astype(float))
    exposed = np.exp(exposure.log_mass.astype(float))
    success = weight[:, :-1]
    sign = success - .5 * exposed
    linear = success[..., None] * mean[:, :-1, :d] - .5 * exposed[..., None] * exposure.mean
    linear = np.concatenate((linear, sign[..., None]), -1)
    h = np.concatenate((exposure.mean.astype(float), np.ones((*sign.shape, 1))), -1)
    second = h[..., :, None] * h[..., None, :]
    second[..., :d, :d] += exposure.covariance
    quadratic = (omega * exposed)[..., None, None] * second
    if group.owner_indices is not None:
        def pool(values):
            result = np.zeros((group.owner_count, *values.shape[2:]))
            np.add.at(result, np.asarray(group.owner_indices), values)
            return result
        linear, quadratic = pool(linear), pool(quadratic)
    x, v = _fold(logs.ravel(), mean[..., :d].reshape(-1, d), covariance[..., :d, :d].reshape(-1, d, d))
    shared = dict(omega=omega, exposure=exposed, signed_success=sign, proper=proper)
    beliefs = _reported(**shared, pair_probability=weight, pair_support=live,
                   source_probability=weight.sum(1), source_support=live.any(1),
                   destination_probability=weight.sum(0), destination_support=live.any(0),
                   drive_mean=x, drive_covariance=v, drive_second=v + np.outer(x, x),
                   pair_log_mass=logs, pair_mean=mean, pair_covariance=covariance)
    return beliefs, _reported(**shared, linear=linear, quadratic=quadratic)


def _motion(group, row, source, point, pair, centered):
    """Destination-conditional joint in regression order [out, *inputs]."""
    d, *dims = group.dims
    k, size = group.k_sel, sum(group.dims)
    x = sum(dims[:source-1]) + d
    positions = np.r_[x:x+d, :d]
    mean, cov = np.zeros((k, size)), np.zeros((k, size, size))
    for i in range(k):
        m, c = _fold(*(a[:, i] for a in pair))
        mean[i, positions] = m
        cov[i][np.ix_(positions, positions)] = c
    for r, idx in zip(group.observed_roles, np.atleast_1d(group.obs_rows[row]) if group.observed_roles else ()):
        first = sum(group.dims[:r])
        mean[:, first:first+group.dims[r]] = point(idx, group.dims[r])
    mass = np.exp(pair.log_mass.astype(float)).sum(0)
    if centered:
        return dict(responsibility=mass, mean=mean, cov_yy=cov[:, :d, :d],
                    cov_yx=cov[:, :d, d:], cov_xx=cov[:, d:, d:])
    values = np.column_stack((mean, np.ones(k)))
    second = values[..., :, None] * values[..., None, :]
    second[:, :-1, :-1] += cov
    second *= mass[:, None, None]
    return dict(responsibility=mass, Syy=second[:, :d, :d], Syx=second[:, :d, d:], Sxx=second[:, d:, d:])


def exterior(program, state):
    return program.exterior, _replace(state, params=program.restrict(state.params))


def rows(program, state, *, centered=False, centered_mixtures=False):
    arena = program.arena
    gates = {f: g for g in arena.recurrence_groups for f in g.members}
    motions = {f: (g, i) for g in arena.mix_groups for i, f in enumerate(g.members)}
    def point(row, d):
        return np.asarray(state.g_obs)[arena.g_obs_indices(row, d)]

    pairs, stats, nodes, ends = {}, {}, {}, {}
    for batch, values in zip(program.batches, jax.device_get(program.evaluate(state)), strict=True):
        ok, q, pairs_all, sticks, omega, support = values
        for i, r in enumerate(batch.regions):
            if r.bank:
                ends[r.bank] = jax.tree.map(lambda x: x[i, -1], q)
                logs, mean, cov = jax.tree.map(lambda x: x[i, 0], q)
                mass = np.exp(logs.astype(float))
                source = dict(component_mean=mean, component_covariance=cov)
                if not (centered or centered_mixtures):
                    second = cov + mean.astype(float)[..., :, None] * mean[..., None, :]
                    source = dict(weighted_mean=mass[:, None] * mean, weighted_second=mass[:, None, None] * second)
                nodes[r.bank] = _reported(ok[i], **source, responsibility=mass)
            for j, (g, m, role) in enumerate(zip(r.gates, r.motions, r.sources, strict=True)):
                pair, exposure = jax.tree.map(lambda x: x[i, j], (pairs_all, sticks))
                live = np.isfinite(pair.log_mass)
                if not ok[i]:
                    # Ordered logistic sticks have full structural transition support.
                    # Even if the first Gaussian tilt failed, hard evidence is known.
                    active = support[i]
                    live = active[j, :, None] & active[j+1, None, :] & active.any(-1).all()
                pairs[g], stats[g] = _gate(gates[g], pair, exposure, omega[i, j], ok[i], live)
                row = _motion(*motions[m], role, point, pair, centered)
                nodes[m] = _reported(ok[i], **row)
    return pairs, stats, nodes, ends


def predictives(program, state, entropy):
    from cffg.vm.readouts.gaussian import gaussian_mixture_predictives, predictive_records

    out = gaussian_mixture_predictives(*exterior(program, state), entropy=entropy)
    for batch, (logs, law) in zip(program.batches, program.predictions(state), strict=True):
        names = [f for r in batch.regions for f in r.motions]
        names.extend(r.bank for r in batch.regions if r.bank)
        out.update(predictive_records(names, logs, law, entropy))
        for name, weights in zip(names, np.asarray(logs), strict=True):
            out[name] = _reported(**out[name], log_weight=weights)
    return out
