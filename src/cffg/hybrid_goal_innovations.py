"""Shared Gaussian innovation geometry for an affine chain with switching offsets."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math

import numpy as np

from cffg.hybrid_goal_likelihood import _affine_residual, _root, constant_goal_log_density


@dataclass
class InnovationStep:
    live: np.ndarray
    log_prior: np.ndarray
    pushes: np.ndarray
    error: np.ndarray
    precision: np.ndarray
    observation: np.ndarray
    slope: np.ndarray
    curvature: np.ndarray
    next_map: np.ndarray | None
    log_normalizer: float


def _common(stage):
    live = np.isfinite(stage.log_prior)
    if not live.any():
        raise ValueError("hybrid selector has empty support")
    first = int(np.argmax(live))
    return all(np.all(values[live] == values[first]) for values in (stage.matrices, stage.covariances))


def _two_sum(first, second):
    """Represent the sum as a rounded physical origin and its remaining displacement."""
    total = first + second
    part = total - first
    residual = (first - (total - part)) + (second - part)
    return total, residual


def _predict(matrix, mean, offset, shift):
    origin, displacement = mean
    predicted = matrix @ origin + offset
    lost = -_affine_residual(predicted, matrix, origin, offset)
    return _two_sum(predicted, (lost + shift) + matrix @ displacement)


def _computational_root(cov, name):
    try:
        return _root(cov, len(cov), name)
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise FloatingPointError(f"unresolved {name} in innovation calculation") from exc


def _check_projection(result, magnitude, natural_scale, terms):
    # A well-resolved update may be tiny or large. Reserve half the host
    # precision relative to its size or one Gaussian standard deviation.
    eps = np.finfo(np.float64).eps
    if np.any(terms * eps * magnitude > math.sqrt(eps) * np.maximum(natural_scale, abs(result))):
        raise FloatingPointError("unresolved projection of a Gaussian innovation")


def _compose(left, right, *, original=False):
    """Distinguish exact directional zeros from roundoff on a whitened map."""
    result = left @ right
    size = np.abs(left) @ np.abs(right)
    tolerance = left.shape[1] * np.finfo(np.float64).eps
    uncertain = (size > 0) & (np.abs(result) <= tolerance * size)
    if not original and np.any(uncertain):
        raise FloatingPointError("unresolved rotation of a Gaussian innovation direction")
    for i, j in zip(*np.nonzero(uncertain)):
        terms = (Fraction(a) * Fraction(b) for a, b in zip(left[i], right[:, j]) if a and b)
        result[i, j] = float(sum(terms))
    return result


def _stack(goals, dim, constants):
    maps, offsets, readings, roots = [], [], [], []
    for matrix, offset, cov, value in goals:
        if not np.any(matrix):
            constants.append(-constant_goal_log_density(offset, cov, value))
            continue
        if matrix.shape != (len(value), dim) or offset.shape != value.shape:
            raise ValueError("incompatible Gaussian goal dimensions")
        maps.append(matrix)
        offsets.append(offset)
        readings.append(value)
        roots.append(_root(cov, len(value), "observation covariance"))
    if not maps:
        return np.empty((0, dim)), np.empty(0), np.empty(0), np.empty((0, 0))
    count = sum(len(root) for root in roots)
    noise = np.zeros((count, count))
    start = 0
    for root in roots:
        end = start + len(root)
        noise[start:end, start:end] = root
        start = end
    return (np.vstack(maps).astype(np.float64), np.concatenate(offsets).astype(np.float64),
            np.concatenate(readings).astype(np.float64), noise)


def _condition(mean, prior_root, goals):
    """Return the updated reference and a square root of its conditional covariance."""
    C, offset, value, noise = goals
    dim = len(prior_root)
    if len(value) == 0:
        return mean, prior_root, np.eye(dim), value, noise, C, noise, np.zeros(dim), 0.0
    origin, displacement = mean
    relative = _affine_residual(value, C, origin, offset)
    error = _affine_residual(relative, C, displacement, np.zeros(len(value)))

    design = C @ prior_root
    innovation_root = _computational_root(design @ design.T + noise @ noise.T,
                                          "innovation covariance")
    whitened = np.linalg.solve(innovation_root, C)
    inverse_root = np.linalg.solve(innovation_root, np.eye(len(value)))
    precision = inverse_root.T @ inverse_root
    normalizer = 0.5 * len(value) * math.log(2 * math.pi) + np.log(innovation_root.diagonal()).sum()

    # In prior-standardized coordinates, the posterior precision is I + UᵀU.
    # Its unshifted root retains small residual sensitivity when K C rounds to I.
    U = np.linalg.solve(noise, design)
    info_root = _computational_root(np.eye(dim) + U.T @ U, "posterior information")
    post_root = np.linalg.solve(info_root, prior_root.T).T
    transfer = post_root @ np.linalg.solve(info_root, np.linalg.solve(prior_root, np.eye(dim)))
    gain = (prior_root @ np.linalg.solve(innovation_root, design).T) @ inverse_root
    sd = np.hypot.reduce(post_root, axis=1)
    predicted_sd = np.hypot.reduce(prior_root, axis=1)
    terms = len(value) + dim
    score_scale = abs(precision) @ abs(error)
    slope = -(C.T @ (precision @ error))
    _check_projection(slope, abs(C.T) @ score_scale, 1 / predicted_sd, terms)
    update = gain @ error
    gain_bound = (abs(prior_root) @ abs(design.T)) @ abs(precision)
    _check_projection(update, gain_bound @ abs(error), sd, terms)

    # Evaluate the posterior around a nearby physical point. Either K or I-KC
    # can round to the identity while its complement still transports information.
    candidate = origin + (displacement + update)
    mismatch = _affine_residual(value, C, candidate, offset)
    delta = (origin - candidate) + displacement
    correction = transfer @ delta + gain @ mismatch
    _check_projection(correction, abs(transfer) @ abs(delta) + gain_bound @ abs(mismatch),
                      sd, terms)
    return (_two_sum(candidate, correction), post_root, transfer, error, precision,
            whitened, innovation_root, slope, float(normalizer))


def _prepare(chain):
    if not all(_common(stage) for stage in chain.stages):
        raise ValueError("paired planning requires shared A and Q across live actions at each step; "
                         "use mode='exact' with a suitable max_paths for action-dependent dynamics")
    constants = []
    initial = np.asarray(chain.initial_mean, dtype=np.float64)
    mean = initial, np.zeros_like(initial)
    root = _root(chain.initial_cov, len(initial), "root covariance")
    root_goals = _stack(chain.root_goals, len(initial), constants)
    mean, root, _, error, precision, _, _, _, norm = _condition(mean, root, root_goals)
    constants.append(float(norm + (0.5 * error) @ precision @ error))

    steps, rows = [], []
    for stage in chain.stages:
        live = np.isfinite(stage.log_prior)
        logs = stage.log_prior[live].astype(np.float64)
        first = int(np.argmax(live))
        matrix = stage.matrices[first].astype(np.float64)
        offsets = stage.offsets[live].astype(np.float64)
        representative = offsets[np.argmax(logs)]
        relative = offsets - representative
        weights = np.exp(logs - logs.max())
        if np.any(weights == 0):
            raise FloatingPointError("a supported reference action probability underflowed")
        shift = (weights / weights.sum()) @ relative
        pushes = relative - shift
        mean = _predict(matrix, mean, representative, shift)
        process_root = _root(stage.covariances[first], len(representative), "transition covariance")
        projected = matrix @ root
        root = _computational_root(projected @ projected.T + process_root @ process_root.T,
                                   "predicted covariance")
        goals = _stack(stage.goals, len(root), constants)
        previous_transfer = transfer if steps else None
        if steps:
            steps[-1].next_map = _compose(matrix, previous_transfer)
        mean, root, transfer, error, precision, whitened, measurement_root, slope, norm = _condition(
            mean, root, goals)
        rows.append((whitened, measurement_root, matrix, previous_transfer))
        steps.append(InnovationStep(live, logs, pushes, error, precision, goals[0], slope,
                                    np.empty((0, 0)), None, norm))

    # Keep a square root of the suffix Hessian. Row reduction is orthogonal,
    # so no positive eigenvalue threshold is needed for rank-deficient goals.
    future = None
    for t in reversed(range(len(steps))):
        step = steps[t]
        local, measurement_root, matrix, previous_transfer = rows[t]
        step.curvature = local.T @ local
        if future is not None:
            step.curvature += future.T @ future
        if t:
            # Compose the two original maps before whitening. A direction
            # annihilated by C A stays exactly flat at every observation scale.
            observed = _compose(step.observation, matrix, original=True)
            pulled = _compose(np.linalg.solve(measurement_root, observed), previous_transfer)
            if future is not None:
                pulled = np.vstack((pulled, _compose(future, steps[t - 1].next_map)))
            future = np.linalg.qr(pulled, mode="r") if len(pulled) > pulled.shape[1] else pulled
    return tuple(steps), math.fsum(constants)


def prepare(chain):
    """Prepare centered, normalized Gaussian innovation scores for all live actions."""
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            return _prepare(chain)
    except (OverflowError, np.linalg.LinAlgError) as error:
        raise FloatingPointError("paired Gaussian geometry is numerically unresolved") from error
