"""Exact hard supports and constant-height costs on native half-open cells."""

from collections import defaultdict
from math import fsum, inf, isfinite

import numpy as np

from cffg.core.ir import FactorSpec
from cffg.core.intervals import source_message

from .native import add_blobs, goal_branch
from .numeric import NumericRegion


def _bands(region, logical, dim):
    """Return a coordinate and a union of disjoint half-open physical intervals."""
    if not isinstance(region, NumericRegion):
        raise ValueError("an interval forest needs numeric band operands")
    if region.kind in ("any", "all"):
        children = [_bands(child, logical, dim) for child in region.children]
        coords = {coord for coord, _ in children}
        if len(coords) != 1:
            raise ValueError("joint Boolean band costs require a single coordinate")
        bands = [band for _, band in children]
        cuts = sorted({endpoint for union in bands for cell in union for endpoint in cell})
        combine = any if region.kind == "any" else all
        result = [(lo, hi) for lo, hi in zip(cuts, cuts[1:])
                  if combine(_contains(union, lo) for union in bands)]
        return coords.pop(), result
    if region.kind not in ("between", "at_least", "at_most", "whole"):
        raise ValueError("interval BFE requires a positive-width half-open band")
    matrices, offset = region.value.affine({logical: dim}, exact=True)
    matrix = matrices[logical]
    if region.kind == "whole":
        return 0, [(-inf, inf)]
    if matrix.shape != (1, dim) or offset[0] != 0:
        raise ValueError("bind an interval coordinate directly when authoring its endpoints")
    selected = np.flatnonzero(matrix[0])
    if len(selected) != 1 or matrix[0, selected[0]] != 1:
        raise ValueError("band must select one unscaled interval coordinate")
    if ((isfinite(region.lo) and region.closed not in ("left", "both"))
            or (isfinite(region.hi) and region.closed in ("right", "both"))):
        raise ValueError("native half-open bands include the finite lower endpoint and exclude the upper")
    return int(selected[0]), [(region.lo, region.hi)]


def _contains(bands, point):
    return any(lo <= point < hi for lo, hi in bands)


def _cells(terms, dtype):
    cuts = sorted({-inf, inf} | {cut for bands, _ in terms for band in bands for cut in band})
    finite = np.asarray(cuts[1:-1], dtype=dtype)
    if not np.isfinite(finite).all() or np.any(finite[1:] <= finite[:-1]):
        raise ValueError("distinct interval boundaries unresolved in working precision")
    result = []
    for lo, hi in zip(cuts, cuts[1:]):
        scores = [weights[0 if _contains(bands, lo) else 1] for bands, weights in terms]
        if -inf in scores:
            continue
        height = fsum(scores)
        cast = dtype.type(height)
        if not np.isfinite(cast) or (height != 0 and abs(cast) < np.finfo(dtype).tiny):
            raise ValueError("interval log height is unresolved in working precision")
        if result and result[-1][1] == lo:
            last_lo, _, previous = result[-1]
            if previous == height:
                result[-1] = (last_lo, hi, height)
                continue
            if dtype.type(previous) == cast:
                raise ValueError("distinct interval penalties coincide at requested precision")
        result.append((lo, hi, height))
    return result


def install_interval(t, points, edge, rules, prefix, dtype):
    var = t.variables[edge]
    dim, cap = var.interval_dim, var.interval_capacity
    by_coord = defaultdict(list)
    for rule in rules:
        if rule.truth_scores is None:
            raise ValueError("interval BFE supports hard membership, fixed miss and in-band penalties")
        logical, = rule.names
        coord, bands = _bands(rule.region, logical, dim)
        by_coord[coord].append((bands, rule.truth_scores))
    arrays = {r: np.zeros((dim, cap), dtype) for r in ("lower", "upper", "log_height")}
    arrays["count"] = np.zeros(dim, np.int32)
    arrays["tails"] = np.zeros((dim, 2), bool)
    for row in range(dim):
        cells = _cells(by_coord[row], dtype)
        if len(cells) > cap:
            raise ValueError(f"goal needs {len(cells)} interval cells on coordinate {row}, capacity is {cap}")
        for j, (lo, hi, height) in enumerate(cells):
            if lo == -inf:
                arrays["tails"][row, 0] = True
            else:
                arrays["lower"][row, j] = lo
            if hi == inf:
                arrays["tails"][row, 1] = True
            else:
                arrays["upper"][row, j] = hi
            arrays["log_height"][row, j] = height
        arrays["count"][row] = len(cells)
    source_message(arrays, tuple(arrays), dtype)
    branch = goal_branch(t, edge, prefix)
    refs = add_blobs(t, points, prefix, arrays)
    factor = f"{prefix}_preference"
    t.factors[factor] = FactorSpec(factor, "interval_potential", {"out": branch}, param_blobs=refs)
