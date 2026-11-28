"""Normalized Gaussian observation likelihoods propagated backward along one affine path."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
import operator

import numpy as np

from cffg.readouts.gaussian import _resolved_correlation


@dataclass(frozen=True)
class _Observation:
    matrix: np.ndarray
    offset: np.ndarray
    target: np.ndarray
    root: np.ndarray


@dataclass(frozen=True)
class Residual:
    """log L(x) = log_scale - ||matrix @ (x - anchor) - target||² / 2."""

    matrix: np.ndarray
    target: np.ndarray
    log_scale: float
    anchor: np.ndarray
    observation: _Observation | None = None


def unit(dim: int) -> Residual:
    """The likelihood of no observations in a state of dimension dim."""
    if isinstance(dim, (bool, np.bool_)):
        raise ValueError("state dimension must be a positive integer")
    try:
        dim = operator.index(dim)
    except TypeError as error:
        raise ValueError("state dimension must be a positive integer") from error
    if dim < 1:
        raise ValueError("state dimension must be a positive integer")
    return Residual(np.empty((0, dim)), np.empty(0), 0.0, np.zeros(dim))


def _array(value, ndim, name):
    array = np.asarray(value)
    if array.ndim != ndim or array.dtype.kind not in "fiu" or array.dtype.itemsize > 8:
        raise ValueError(f"{name} must be a real {ndim}-dimensional array")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def _root(cov, dim, name):
    source = _array(cov, 2, name)
    if source.shape != (dim, dim) or dim < 1 or (source.diagonal() <= 0).any():
        raise ValueError(f"{name} must be a proper covariance of dimension {dim}")
    if source.dtype.kind != "f":
        source = source.astype(np.float64)
    # Use the same dimension- and storage-dtype-scaled correlation guard as Gaussian
    # readouts. Only the unshifted matrix enters the subsequent likelihood calculation.
    corr, scale, admitted = _resolved_correlation(source)
    if not admitted:
        raise ValueError(f"{name} is asymmetric or unresolved at stored precision")
    return scale[:, None] * np.linalg.cholesky(corr)


def _finite_result(value):
    if not np.isfinite(value).all():
        raise FloatingPointError("Gaussian path likelihood exceeds float64 range")
    return value


def _reduce(rows, offset, log_scale, anchor, observation=None):
    """Orthogonal row reduction preserves the quadratic, including its constant part."""
    dim = rows.shape[1]
    if rows.shape[0] > dim:
        augmented = np.column_stack((rows, offset))
        upper = _finite_result(np.linalg.qr(augmented, mode="r"))
        rows, offset = upper[:dim, :dim], upper[:dim, dim]
        log_scale -= 0.5 * upper[dim, dim] * upper[dim, dim]
    return Residual(rows, offset, float(_finite_result(log_scale)), anchor, observation)


def _affine(matrix, offset, name):
    matrix = _array(matrix, 2, name).astype(np.float64, copy=False)
    offset = _array(offset, 1, "affine offset").astype(np.float64, copy=False)
    if matrix.shape[0] != offset.size or min(matrix.shape) < 1:
        raise ValueError(f"incompatible {name} and affine offset dimensions")
    return matrix, offset


def _center(matrix, rhs):
    """Choose a nearby coordinate origin; all original likelihood rows are retained."""
    if not np.any(rhs) or not np.any(matrix):
        return np.zeros(matrix.shape[1])
    return _finite_result(np.linalg.lstsq(matrix, rhs, rcond=None)[0])


def _affine_residual(target, matrix, position, offset):
    """Evaluate target - offset - matrix @ position at the stored coordinates."""
    result = (target - offset) - matrix @ position
    if not np.any(position):
        return result
    scale = np.maximum(np.abs(target), np.abs(offset))
    scale = np.maximum(scale, np.abs(matrix) @ np.abs(position))
    # In a translated frame, forward error in a dot product can exceed the entire
    # residual. Re-evaluate only cancellation-sensitive rows using their exact words.
    suspect = (scale > 0) & (np.abs(result) <= np.sqrt(np.finfo(float).eps) * scale)
    for i in np.flatnonzero(suspect):
        products = (Fraction(a) * Fraction(b) for a, b in zip(matrix[i], position) if a and b)
        value = Fraction(target[i]) - Fraction(offset[i]) - sum(products)
        result[i] = float(value)
    return result


def _log_normalizer(root):
    return -0.5 * len(root) * math.log(2 * math.pi) - np.log(root.diagonal()).sum()


@np.errstate(over="raise", invalid="raise", divide="raise")
def constant_goal_log_density(b, R, y) -> float:
    """Log density for a state-independent Gaussian observation."""
    b = _array(b, 1, "observation offset").astype(np.float64, copy=False)
    y = _array(y, 1, "observation").astype(np.float64, copy=False)
    if y.shape != b.shape:
        raise ValueError("observation and offset dimensions differ")
    root = _root(R, len(y), "observation covariance")
    delta = _finite_result(np.linalg.solve(root, y - b))
    return float(_finite_result(_log_normalizer(root) - (0.5 * delta) @ delta))


@np.errstate(over="raise", invalid="raise", divide="raise")
def observe(likelihood: Residual, H, b, R, y) -> Residual:
    """Multiply by the normalized density N(y; Hx+b,R); H can have any rank."""
    H, b = _affine(H, b, "observation matrix")
    y = _array(y, 1, "observation").astype(np.float64, copy=False)
    if y.shape != b.shape:
        raise ValueError("observation and offset dimensions differ")
    if H.shape[1] != likelihood.matrix.shape[1]:
        raise ValueError("likelihood and observation input dimensions differ")
    root = _root(R, len(y), "observation covariance")
    M, v, previous = likelihood.matrix, likelihood.target, likelihood.anchor
    design = np.linalg.solve(root, H)
    rows = np.vstack((M, design))
    if len(v):
        residual = _affine_residual(y, H, previous, b)
        offset = np.concatenate((v, np.linalg.solve(root, residual)))
        anchor = previous + _center(rows, offset)
    else:
        anchor = _center(H, y - b)
    # Re-evaluate before whitening. Subtracting two large whitened absolute
    # positions can inject order-one energy even for repeated identical readings.
    old = _at(likelihood, anchor)
    new = np.linalg.solve(root, _affine_residual(y, H, anchor, b))
    # For a single unreduced observation, retain the physical map. Projecting
    # before whitening can certify exact rotated nulls lost in rounded rows.
    raw = None
    if not len(v) and H.shape[0] <= H.shape[1]:
        raw = _Observation(H.copy(), b.copy(), y.copy(), root)
    return _reduce(rows, np.concatenate((old, new)),
                   likelihood.log_scale + _log_normalizer(root), anchor, raw)


def _noise_root(likelihood, root):
    # The residual-space covariance is I + B Bᵀ. QR of [B, I]ᵀ gives its
    # triangular square root without squaring the scale of B or subtracting a Gram.
    B = _finite_result(_project(likelihood, root))
    eye = np.eye(B.shape[0])
    upper = _finite_result(np.linalg.qr(np.vstack((eye, B.T)), mode="r"))
    lower = upper.T
    diagonal = np.abs(lower.diagonal())
    # Compare the squared relative pivot to covariance roundoff. Below this
    # margin, collinear residuals can give a plausible but inaccurate log determinant.
    row_scales = np.maximum(1.0, np.max(np.abs(B), axis=1))
    tolerance = math.sqrt(sum(B.shape) * np.finfo(np.float64).eps)
    if np.any(diagonal / row_scales <= tolerance):
        raise FloatingPointError("unresolved residual covariance at float64 precision")
    return lower


def _project(likelihood, vectors):
    """Map columns or a displacement into the centered residual coordinates."""
    raw = likelihood.observation
    matrix = likelihood.matrix if raw is None else raw.matrix
    vector = vectors.ndim == 1
    columns = vectors[:, None] if vector else vectors
    product = matrix @ columns
    magnitude = np.abs(matrix) @ np.abs(columns)
    # A whitened row has already rounded. In a cancellation-dominated dot
    # product, even exact accumulation of its stored words cannot distinguish
    # a genuine weak direction from roundoff in an originally flat one.
    tolerance = matrix.shape[1] * np.finfo(float).eps
    uncertain = (magnitude > 0) & (np.abs(product) <= tolerance * magnitude)
    if raw is None:
        unresolved = uncertain
        if vector:
            # For an offset, bound the change |v|e + e²/2 in the squared
            # residual against roundoff on max(1, v²). A slope can later
            # be applied arbitrarily far away and has no such allowance.
            v = np.abs(likelihood.target)
            scale = np.maximum(1.0, v)
            allowed = tolerance * scale / np.maximum(math.sqrt(tolerance), v / scale)
            unresolved = uncertain & (tolerance * magnitude > allowed[:, None])
        if np.any(unresolved):
            raise FloatingPointError("unresolved affine composition of a goal direction")
    for i, j in zip(*np.nonzero(uncertain)):
        terms = (Fraction(a) * Fraction(b) for a, b in zip(matrix[i], columns[:, j]) if a and b)
        product[i, j] = float(sum(terms))
    if raw is not None:
        product = np.linalg.solve(raw.root, product)
    return product[:, 0] if vector else product


def _at(likelihood, position):
    raw = likelihood.observation
    if raw is not None:
        delta = _affine_residual(raw.target, raw.matrix, position, raw.offset)
        return np.linalg.solve(raw.root, delta)
    return likelihood.target - _project(likelihood, position - likelihood.anchor)


@np.errstate(over="raise", invalid="raise", divide="raise")
def pullback(likelihood: Residual, A, b, Q) -> Residual:
    """Integrate L(x_next) against the normalized transition N(x_next; Ax+b,Q)."""
    A, b = _affine(A, b, "transition matrix")
    if likelihood.matrix.shape[1] != len(b):
        raise ValueError("likelihood and transition output dimensions differ")
    root = _root(Q, len(b), "transition covariance")
    M, v = likelihood.matrix, likelihood.target
    if not len(v):
        return Residual(np.empty((0, A.shape[1])), v, likelihood.log_scale, np.zeros(A.shape[1]))
    lower = _noise_root(likelihood, root)
    anchor = _center(A, likelihood.anchor - b)
    displacement = _affine_residual(likelihood.anchor, A, anchor, b)
    rhs = np.column_stack((_project(likelihood, A), v + _project(likelihood, displacement)))
    white = _finite_result(np.linalg.solve(lower, rhs))
    log_scale = likelihood.log_scale - np.log(np.abs(lower.diagonal())).sum()
    return _reduce(white[:, :-1], white[:, -1], log_scale, anchor)


@np.errstate(over="raise", invalid="raise", divide="raise")
def log_integral(likelihood: Residual, mean, cov) -> float:
    """Integrate against a normalized root prior, returning the path log evidence."""
    mean = _array(mean, 1, "prior mean").astype(np.float64, copy=False)
    M, v = likelihood.matrix, likelihood.target
    if M.shape[1] != len(mean):
        raise ValueError("likelihood and prior dimensions differ")
    root = _root(cov, len(mean), "prior covariance")
    if not len(v):
        return likelihood.log_scale
    lower = _noise_root(likelihood, root)
    delta = _at(likelihood, mean)
    error = _finite_result(np.linalg.solve(lower, delta))
    result = likelihood.log_scale - np.log(np.abs(lower.diagonal())).sum() - (0.5 * error) @ error
    return float(_finite_result(result))
