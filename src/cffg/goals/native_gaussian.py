"""Normalized Gaussian likelihoods on one affine projection of a vector edge."""

from dataclasses import replace
from fractions import Fraction

import numpy as np

from cffg.core.ir import FactorSpec, VariableSpec
from cffg.kernels.registry import BUILTIN_KERNELS, kernel_for
from cffg.core.numeric import _resolved_correlation

from .native import add_blobs, goal_branch


def _stored(value, dtype, name):
    value = np.asarray(value)
    with np.errstate(over="ignore", under="ignore"):
        cast = value.astype(dtype)
    if (not np.isfinite(cast).all()
            or np.any((value != 0) & (np.abs(cast) < np.finfo(dtype).tiny))):
        raise ValueError(f"{name} is unresolved in {dtype}")
    return cast


def _covariance(value, dimension, dtype):
    a = np.asarray(value)
    if a.shape != (dimension, dimension) or a.dtype.kind not in "fiu":
        raise ValueError(f"expected a {dimension}-by-{dimension} goal covariance")
    for matrix in (a.astype(np.result_type(a.dtype, np.float32)), _stored(a, dtype, "covariance")):
        if (not np.isfinite(matrix).all() or np.any(matrix.diagonal() <= 0)
                or not _resolved_correlation(matrix)[2]):
            raise ValueError("goal covariance must be symmetric positive definite at stored precision")
    cov = matrix.astype(np.float64)
    # Symmetry was checked in correlation space at both source and destination.
    cov = cov + (cov.T - cov) / 2
    _stored(np.linalg.solve(cov, np.eye(dimension)), dtype, "goal precision")
    return cov


def _point(rule, dimension, dtype):
    if rule.kind == "allow" and rule.region.kind == "whole":
        raise ValueError("a flat goal has no normalized Gaussian density on the whole real domain")
    if rule.kind not in ("quadratic", "mahalanobis") or rule.region.kind != "near":
        raise ValueError("Gaussian BFE supports symmetric quadratic point targets with sd or cov")
    name, = rule.names
    blocks, offset = rule.region.value.affine({name: dimension}, exact=True)
    matrix, offset = np.asarray(blocks[name]), np.asarray(offset)
    size = matrix.shape[0]
    target = np.atleast_1d(np.asarray(rule.region.target, dtype=object))
    if target.shape != (size,):
        raise ValueError("point target shape differs from affine observation dimension")
    if rule.kind == "quadratic":
        sd = float(rule.parameter)
        cov = np.eye(size) * (sd * sd)
    else:
        cov = rule.parameter
    residual = np.array([float(Fraction(y) - b) for y, b in zip(target, offset, strict=True)])
    return matrix, offset, residual, _covariance(cov, size, dtype)


def _pool(terms, dtype):
    """Normalize the product on the common observation space only once."""
    if len(terms) == 1:
        mean, cov = terms[0]
    elif all(np.array_equal(cov, np.diag(np.diag(cov))) for _, cov in terms):
        # A far, weak target can contribute a finite pull even when subtracting
        # its center from the combined answer would lose every low-order bit.
        locations, variances = [], []
        for coordinate in range(len(terms[0][0])):
            precisions = [1 / Fraction(float(c[coordinate, coordinate])) for _, c in terms]
            variance = 1 / sum(precisions)
            location = sum(Fraction(m[coordinate].item()) * w
                           for (m, _), w in zip(terms, precisions, strict=True))
            locations.append(float(variance * location))
            variances.append(float(variance))
        mean = np.array(locations)
        cov = _covariance(np.diag(variances), len(mean), dtype)
    else:
        centers = np.asarray([m for m, _ in terms])
        variances = np.asarray([np.diag(v) for _, v in terms])
        # Use the most precise source in each coordinate as its origin.
        origin = centers[np.argmin(variances, axis=0), np.arange(centers.shape[1])]
        precision = np.zeros_like(terms[0][1])
        rhs = np.zeros_like(origin, dtype=np.float64)
        absolute_rhs = np.zeros_like(rhs)
        for center, covariance in terms:
            root = np.linalg.cholesky(covariance)
            whitening = np.linalg.solve(root, np.eye(len(origin)))
            precision += whitening.T @ whitening
            rhs += whitening.T @ np.linalg.solve(root, center - origin)
            absolute_rhs += abs(whitening).T @ (abs(whitening) @ abs(center - origin))
        displacement = np.linalg.solve(precision, rhs)
        mean = origin + displacement
        inverse = np.linalg.solve(precision, np.eye(len(origin)))
        cov = _covariance(inverse, len(origin), dtype)
        # Detect loss of the center in a difference of large information vectors.
        work_eps = len(terms) * len(origin) * np.finfo(float).eps
        bound = work_eps * (abs(inverse) @ (absolute_rhs + abs(precision) @ abs(displacement)))
        rounding = [abs(float(Fraction(a) + Fraction(b) - Fraction(c)))
                    for a, b, c in zip(origin, displacement, mean, strict=True)]
        whitening = np.linalg.solve(np.linalg.cholesky(cov), np.eye(len(origin)))
        uncertainty = np.linalg.norm(abs(whitening) @ (bound + rounding))
        if not np.isfinite(uncertainty) or uncertainty > len(mean) * np.sqrt(np.finfo(dtype).eps):
            raise ValueError("Gaussian product center is unresolved in working precision")
    target = _stored(mean, dtype, "target")
    root = np.linalg.cholesky(cov)
    discrepancy = np.linalg.solve(root, target.astype(np.float64) - mean)
    if np.linalg.norm(discrepancy) > len(mean) * np.sqrt(np.finfo(dtype).eps):
        raise ValueError("Gaussian target rounding exceeds working precision in standard deviations")
    return target, _stored(cov, dtype, "covariance")


def install_gaussian(t, points, edge, rules, peer, prefix, dtype, objective, *, indices=None):
    dim = t.variables[edge].dim
    matrix, offset, center, cov = _point(rules[0], dim, dtype)
    terms = [(center, cov)]
    for rule in rules[1:]:
        h, b, center, cov = _point(rule, dim, dtype)
        if not np.array_equal(matrix, h) or not np.array_equal(offset, b):
            raise ValueError("one target edge requires a common affine map to normalize its point goals")
        terms.append((center, cov))
    direct = np.array_equal(matrix, np.eye(dim))
    if objective == "gfe" and not direct:
        raise ValueError("hybrid GFE requires a fixed Gaussian goal directly on its full output")
    if peer is not None:
        if not direct:
            raise ValueError("a prewired full-dimensional Gaussian preference requires an identity projection")
        refs = peer.param_blobs
        if (set(refs) != {"mean", "cov"} or not all(name in points for name in refs.values())
                or any(set(s.blobs).intersection(refs.values()) for s in t.learnables.values())
                or getattr(t.agent, "prior", None) == peer.name
                or any(b.prior == peer.name for b in t.carries.values())):
            raise ValueError("cannot replace a dynamic or unresolved prewired Gaussian preference")
        base = np.asarray(points[refs["mean"]])
        if base.shape != (dim,) or base.dtype.kind not in "fiu" or not np.isfinite(base).all():
            raise ValueError("invalid prewired Gaussian goal mean")
        terms.append((base, _covariance(points[refs["cov"]], dim, dtype)))
    for kind in (("gaussian",) if direct else ("gaussian", "gaussian_linear")):
        if kernel_for(kind) is not BUILTIN_KERNELS[kind]:
            raise ValueError(f"goal lowering requires the built-in {kind} kernel")

    mean, cov = _pool(terms, dtype)
    if indices is not None:
        # The authored likelihood reads public commands u[indices] from physical u.
        order = np.argsort(indices)
        if direct:
            mean, cov = mean[order], cov[np.ix_(order, order)]
        else:
            matrix = matrix[:, order]
    if peer is None:
        branch = goal_branch(t, edge, prefix)
    if not direct:
        # Integrating z out of N(z; Hx, R/2) N(z; target-b, R/2) gives the
        # normalized likelihood N(target; Hx+b, R), including for singular H.
        half = _covariance(cov.astype(np.float64) / 2, len(mean), dtype).astype(dtype)
        matrix = _stored(matrix, dtype, "affine projection")
        z = f"{prefix}_projection"
        t.variables[z] = VariableSpec(z, dim=len(mean))
        factor = f"{prefix}_affine"
        refs = add_blobs(t, points, factor, {
            "matrix": matrix, "offset": np.zeros(len(mean), dtype=dtype), "cov": half,
        })
        t.factors[factor] = FactorSpec(factor, "gaussian_linear", {"in": branch, "out": z},
                                       param_blobs=refs)
        branch, cov = z, half
    params = add_blobs(t, points, prefix, {"mean": mean, "cov": cov})
    if peer is not None:
        t.factors[peer.name] = replace(peer, param_blobs=params)
    else:
        factor = f"{prefix}_preference"
        t.factors[factor] = FactorSpec(factor, "gaussian", {"out": branch}, param_blobs=params)
