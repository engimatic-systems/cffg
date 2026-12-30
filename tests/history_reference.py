"""Independent exhaustive references for the D23 public model inputs."""

from itertools import product

import numpy as np
from scipy.linalg import block_diag
from scipy.special import logsumexp, ndtr
from scipy.stats import norm


def scalar_tree(model):
    """All source paths. Return P(next mode 1), mean, variance and log p(y_t | past)."""
    readings = np.asarray(model["readings"])
    n = len(readings)
    probability = np.asarray(model["transition"])
    mode = np.arange(2)
    weights = np.tile(model["prior"], (n, 1))
    m = np.tile(model["means"], (n, 1))
    v = np.full_like(m, model["variance"])
    r = model["sensor_variance"]
    output = []
    for tick, y in enumerate(readings.T):
        if tick:
            u = model["actions"][tick-1]
            a = model["scale"][u]
            m = a*m + model["drift"][u]*(2*mode-1)
            v = a*a*v + model["sd"][u]**2
        density = norm.pdf(y[:, None], m, np.sqrt(v+r))
        weights *= density
        evidence = weights.sum(axis=1)
        weights /= evidence[:, None]
        m = (r*m + v*y[:, None]) / (v+r)
        v = r*v / (v+r)
        if tick:
            weights = (weights[..., None] * probability[:, mode].T).reshape(n, -1)
            m, v = m.repeat(2, axis=1), v.repeat(2, axis=1)
            mode = np.tile(np.arange(2), weights.shape[1]//2)
        mean = np.sum(weights*m, axis=1)
        var = np.sum(weights*(v + (m - mean[:, None])**2), axis=1)
        output.append(np.stack([weights[:, mode == 1].sum(1), mean, var, np.log(evidence)], 1))
    return np.stack(output, 1)


def vector_tree(model, ticks):
    """Condition the full block Gaussian at once on each positive discrete path."""
    f, q = map(np.asarray, (model["matrix"], model["noise"]))
    d = f.shape[-1]
    h, r = map(np.asarray, (model["sensor"], model["sensor_noise"]))
    seen = [index for index, y in enumerate(model["readings"][:ticks]) if y is not None]
    select = np.eye(ticks)[seen]
    design = np.kron(select, h)
    noise = np.kron(np.eye(len(seen)), r)
    y = np.array([model["readings"][i] for i in seen]).ravel()

    records = []
    for path in product(range(len(f)), repeat=ticks):
        start = path[0]
        prior = model["prior"][start]
        operator = np.eye(ticks*d)
        offsets = [model["mean"][start]]
        covs = [model["cov"][start]]
        for i, (source, destination) in enumerate(zip(path, path[1:])):
            prior *= model["transition"][i][destination][source]
            operator[(i+1)*d:(i+2)*d, i*d:(i+1)*d] = -f[source]
            offsets.append(model["offset"][source])
            covs.append(q[source])
        if prior == 0:
            continue
        transform = np.linalg.inv(operator)
        mean = transform @ np.ravel(offsets)
        cov = transform @ block_diag(*covs) @ transform.T
        residual = y - design @ mean
        cross = cov[-d:] @ design.T
        obs = design @ cov @ design.T + noise
        sign, logdet = np.linalg.slogdet(obs)
        assert sign == 1
        tilt = np.linalg.solve(obs, residual)
        logp = np.log(prior) - .5*(len(y)*np.log(2*np.pi) + logdet + residual @ tilt)
        records.append((path[-1], logp, mean[-d:] + cross @ tilt,
                        cov[-d:, -d:] - cross @ np.linalg.solve(obs, cross.T)))

    ids, logits, means, covs = map(np.asarray, zip(*records, strict=True))
    logz = logsumexp(logits)
    return ids, logits - logz, means, covs, logz


def late_choice(model, weights, means, variances, *, interval=False):
    """Evaluate the declared noisy target or the alternative interval preference."""
    routes = np.asarray(model["targets"])
    width = model["width"]
    limit = model["trim"]
    step = limit
    center = np.zeros_like(routes)
    for _ in range(model["refinements"]+1):
        trim = np.clip(center[:, None] + step*np.linspace(-1, 1, model["points"]), -limit, limit)
        delta = (routes[:, None] + trim)[..., None] - means
        if interval:
            # Evaluate on the left tail to avoid cancellation near probability one.
            density = (ndtr((width-abs(delta))/np.sqrt(variances))
                       - ndtr((-width-abs(delta))/np.sqrt(variances)))
            scores = -(density @ weights)
        else:
            scores = -logsumexp(norm.logpdf(delta, scale=np.sqrt(variances+width**2)),
                                b=weights, axis=-1)
        winners = np.argmin(scores, axis=1)
        center = trim[np.arange(len(routes)), winners]
        costs = scores[np.arange(len(routes)), winners]
        step *= 2 / (model["points"]-1)
    chosen = int(np.argmin(costs))
    return chosen, center[chosen], costs[chosen]


def late_reference(model, value, *, collapse=False):
    """Direct Gaussian products after a late measurement and final source drift."""
    p = np.asarray(model["prior"])
    m = np.asarray(model["targets"])
    v = model["sd"]**2
    if collapse:
        average = p @ m
        v = v + p @ ((m - average)**2)
        p, m = np.ones(1), np.array([average])
    r = model["sensor_sd"]**2
    mass = p * norm.pdf(value, m, np.sqrt(v+r))
    conditional = (r*m + v*value)/(v+r)
    w = np.outer(model["mode_prior"], mass/mass.sum()).ravel()
    means = (conditional + np.asarray(model["drift"])[:, None]).ravel()
    return w, means, np.full_like(w, v*r/(v+r)), np.log(mass.sum())
