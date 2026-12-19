"""PCGym seed-1 model and an independent observation-space ledger oracle."""

from typing import NamedTuple

import numpy as np
from scipy.special import logsumexp

from cffg.core import BlobRef, FactorSpec, PortRole, PortSpec, Template, VariableSpec


class PlanningReference(NamedTuple):
    regimes: np.ndarray
    means: np.ndarray
    covariances: np.ndarray
    energy: float


def planning_fixture(horizon=15, dtype=np.float64, noise_scale=1., habit=None):
    template = Template(name=f"retained_hybrid_h{horizon}")
    matrix = [[.9872294577831741, .08338833118938865],
              [-.175619222344668, .7290274178747534]]
    covariance = [[.00011554271987053177, 2.0576762787578282e-7],
                  [2.0576762787578282e-7, .00019275601503216264]]
    arrays = {
        "m0": [1., -1.], "P0": np.eye(2) * 1e-4,
        "A": np.tile(matrix, (3, 1, 1)),
        "b": [[-.004707853348770677, -.08696721726375882],
              [-.00017546460387765, -.0004393965675551424],
              [.004356924141015377, .08608842412864852]],
        "Q": np.tile(covariance, (3, 1, 1)) * noise_scale,
        "habit": [1 / 3] * 3 if habit is None else habit,
        "C": [[1., 0.]], "offset": [0.], "R": [[.0025000000000000005]],
    }
    arrays = {name: np.asarray(value, dtype=dtype) for name, value in arrays.items()}
    template.blobs = {name: BlobRef(name, f"{name}.npy") for name in arrays}

    def variable(name, *, discrete=False):
        template.variables[name] = VariableSpec(name, cardinality=3) if discrete else VariableSpec(
            name, dim=1 if name.startswith("g") else 2,
        )
        return name

    template.factors["prior"] = FactorSpec(
        "prior", "gaussian", edges={"out": variable("x0")},
        param_blobs={"mean": "m0", "cov": "P0"},
    )
    for index in range(horizon):
        selector = variable(f"z{index}", discrete=True)
        template.factors[f"hab{index}"] = FactorSpec(
            f"hab{index}", "categorical", edges={"out": selector},
            param_blobs={"statistic": "habit"},
        )
        source = f"x{index}"
        if index:
            source = variable(f"x{index}d")
            template.factors[f"eq{index}"] = FactorSpec(
                f"eq{index}", "equality",
                edges={"a": f"x{index}", "b": source, "c": variable(f"x{index}g")},
            )
        template.factors[f"dyn{index + 1}"] = FactorSpec(
            f"dyn{index + 1}", "gaussian_mixture_linear",
            edges={"in": source, "out": variable(f"x{index + 1}"), "selector": selector},
            param_blobs={"matrix": "A", "offset": "b", "cov": "Q"},
        )
    observations = {}
    for index in range(1, horizon + 1):
        source = f"x{index}" if index == horizon else f"x{index}g"
        goal = variable(f"g{index}")
        template.factors[f"goal{index}"] = FactorSpec(
            f"goal{index}", "gaussian_linear", edges={"in": source, "out": goal},
            param_blobs={"matrix": "C", "offset": "offset", "cov": "R"},
        )
        template.ports[goal] = PortSpec(goal, goal, PortRole.DATA)
        observations[goal] = np.zeros(1, dtype=dtype)
    return template, arrays, observations


def _entropy(covariance):
    sign, logdet = np.linalg.slogdet(covariance)
    assert sign > 0
    return .5 * (len(covariance) * (1 + np.log(2 * np.pi)) + logdet)


def _expected_nll(mean, covariance, target, noise):
    difference = mean - target
    return .5 * (len(mean) * np.log(2 * np.pi) + np.linalg.slogdet(noise)[1]
                 + difference @ np.linalg.solve(noise, difference)
                 + np.trace(np.linalg.solve(noise, covariance)))


def _suffixes(arrays, observations):
    """Represent future evidence by noisy observations in its row space.

    Shared invertible dynamics make the projected mass identical for each
    translated component. Only the habit weights enter the backward moments.
    """
    from scipy.linalg import block_diag

    a, q, b, w = (arrays[k] for k in ("A", "Q", "b", "habit"))
    assert np.all(a == a[0]) and np.all(q == q[0]) and np.linalg.det(a[0]) != 0
    row, y, noise = np.empty((0, 2)), np.empty(0), np.empty((0, 0))
    suffix = []
    for i in range(len(observations), 0, -1):
        row = np.vstack((arrays["C"], row))
        y = np.concatenate((observations[f"g{i}"], y))
        noise = block_diag(arrays["R"], noise)
        suffix.append((row, y, noise))
        projected = row @ a[0]
        innovation = noise + row @ q[0] @ row.T
        # The final reading has one row. Earlier pairs span both coordinates.
        basis = np.linalg.qr(projected.T, mode="reduced")[0]
        design = projected @ basis
        cross = np.linalg.solve(innovation, design).T
        cov = np.linalg.inv(cross @ design)
        centers = (y - b @ row.T) @ cross.T @ cov.T
        y = w @ centers
        noise = cov + (centers - y).T @ (w[:, None] * (centers - y))
        row = basis.T
    return suffix[::-1], (row, y, noise)


def _condition(mean, covariance, row, target, noise):
    innovation = noise + row @ covariance @ row.T
    gain = np.linalg.solve(innovation, row @ covariance).T
    return mean + gain @ (target - row @ mean), covariance - gain @ row @ covariance


def declared_rule_reference(arrays, observations):
    """Independent Gaussian conditioning and explicit node and edge entropies."""
    arrays = {name: np.asarray(value, np.float64) for name, value in arrays.items()}
    mean, covariance = arrays["m0"], arrays["P0"]
    means, covariances, regimes = [], [], []
    weights, c, r = arrays["habit"], arrays["C"], arrays["R"]
    weights = weights / weights.sum()
    arrays["habit"] = weights
    support = weights > 0
    log_weights = np.full(3, -np.inf)
    log_weights[support] = np.log(weights[support])
    suffixes, prior_evidence = _suffixes(arrays, observations)
    m0, p0 = _condition(mean, covariance, *prior_evidence)
    means.append(m0)
    covariances.append(p0)
    # The prior node and initial edge entropy cancel at the same belief.
    energy = _expected_nll(m0, p0, mean, covariance)
    for i, (row, y, noise) in enumerate(suffixes, 1):
        components, scores, node_terms = [], [], []
        for a, b, q in zip(arrays["A"], arrays["b"], arrays["Q"]):
            mu, cov = a @ mean + b, q + a @ covariance @ a.T
            components.append((mu, cov))
            innovation = noise + row @ cov @ row.T
            scores.append(-_expected_nll(row @ mu, np.zeros_like(noise), y, innovation))
            joint = np.block([[covariance, covariance @ a.T], [a @ covariance, cov]])
            h = np.hstack((np.zeros_like(row), row))
            m, p = _condition(np.r_[mean, mu], joint, h, y, noise)
            residual = np.hstack((-a, np.eye(2)))
            node_terms.append(_expected_nll(residual @ m, residual @ p @ residual.T, b, q)
                              - _entropy(p))
        logs = log_weights + scores
        logs -= logsumexp(logs)
        rho = np.exp(logs)
        regimes.append(rho)
        energy += rho @ node_terms + rho[support] @ (logs[support] - log_weights[support])
        pred = sum(w * m for w, (m, _) in zip(weights, components))
        spread = sum(w * (p + np.outer(m - pred, m - pred))
                     for w, (m, p) in zip(weights, components))
        m, p = _condition(pred, spread, row, y, noise)
        means.append(m)
        covariances.append(p)
        target = observations[f"g{i}"]
        mean, covariance = _condition(pred, spread, c, target, r)
        energy += _expected_nll(c @ m, c @ p @ c.T, target, r)
        if i < len(observations):
            energy += _entropy(p)
    return PlanningReference(np.asarray(regimes), np.asarray(means), np.asarray(covariances),
                             float(energy))
