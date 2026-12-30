"""Dense host references for a scalar switched process and a truncated command."""

import math

import numpy as np
from scipy.special import logsumexp, ndtr
from scipy.stats import multivariate_normal, norm


def planning_branch(model, goal, option, mean, variance):
    (a, b, c), noise = model
    # Joint prior on command, successor and partial goal residual.
    mu = a*mean + c
    var = a*a*variance + b*b + noise
    m = np.array([0., mu, mu-goal])
    cov = np.array([[1., b, b], [b, var, var], [b, var, var+.25]])
    S = cov[1:, 1:] + np.diag([.5, 4.])
    y = np.array([option, 0.])
    # Factorized predicted noise contributes only E[y^2]/(2 R).
    cost = -multivariate_normal.logpdf(y, m[1:], S) + .125/8
    column = cov[:, 1:].copy()
    delta = y - m[1:]
    m += column @ np.linalg.solve(S, delta)
    cov -= column @ np.linalg.solve(S, column.T)

    # Condition the other coordinates on a scalar, then integrate the actuator.
    s = np.sqrt(cov[0, 0])
    lo, hi = (-1.-m[0])/s, (1.-m[0])/s
    mass = ndtr(hi) - ndtr(lo)
    offset = (norm.pdf(lo) - norm.pdf(hi)) / mass
    second = 1 + (lo*norm.pdf(lo) - hi*norm.pdf(hi)) / mass
    tilt = cov[:, 0] / s
    m += tilt * offset
    cov += np.outer(tilt, tilt) * (second - offset**2 - 1.)
    terms = dict(limit=-np.log(mass*s*np.sqrt(2*np.pi)) - .5*second,
                 goal_risk=.5*np.log(8*np.pi) + (m[2]**2 + cov[2, 2] + .125)/8.,
                 parent_negative_entropy=-.5*np.log(2*np.pi*np.e*cov[2, 2]))
    return m, cov, cost - np.log(mass), terms


def plan(model, goals, option, belief):
    rows = [planning_branch(model[j], goals[j], option, m, v)
            for _, j, m, v in belief]
    logs = np.log([p for p, *_ in belief]) - [r[2] for r in rows]
    z = logsumexp(logs)
    weights = np.exp(logs - z)
    return -z, weights @ [r[0][0] for r in rows], weights, rows


def assimilate(paths, model, matrix, u, y):
    """Extend every path separately before any projection."""
    costs, rows = [], []
    for p, i, x, v in paths:
        for j, ((a, b, c), noise) in enumerate(model):
            if not p * matrix[j, i]:
                continue
            m = np.array([a*x + b*u + c, x, u, 1.])
            S = np.zeros((4, 4))
            S[:2, :2] = [[a*a*v + noise, a*v], [a*v, v]]
            log_mass = np.log(p * matrix[j, i])
            if y is not None:
                variance = S[0, 0] + .5
                log_mass += norm.logpdf(y, m[0], np.sqrt(variance))
                m += S[:, 0] * ((y-m[0]) / variance)
                S -= np.outer(S[:, 0], S[0]) / variance
            costs.append(log_mass)
            rows.append((j, i, m, S))

    z = logsumexp(costs)
    updated = []
    joint = np.zeros_like(matrix)
    stats = np.zeros((len(matrix), 4, 4))
    for mass, (j, i, m, S) in zip(np.exp(costs-z), rows, strict=True):
        updated.append((mass, j, m[0], S[0, 0]))
        joint[j, i] += mass
        stats[j] += mass * (S + np.outer(m, m))
    return updated, -z, joint, stats


def project(paths):
    """Keep two moments within each destination without changing its mass."""
    result = []
    for j in sorted({s for _, s, *_ in paths}):
        rows = [(p, x, v) for p, s, x, v in paths if s == j]
        total = math.fsum(p for p, _, _ in rows)
        mean = math.fsum(p*x for p, x, _ in rows) / total
        var = math.fsum(p*(v + (x-mean)**2) for p, x, v in rows) / total
        result.append((total, j, mean, var))
    return result
