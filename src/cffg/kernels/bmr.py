"""Dirichlet evidence differences on a shared simplex face."""

import math
from typing import NamedTuple

import numpy as np
from scipy import special


def _log_rising(a, c, xp, functions):
    """log Γ(a+c)/Γ(a), avoiding subtraction of log Γ at saturated counts."""

    # Subtract Stirling expansions algebraically before either log Gamma is
    # rounded. At a >= 16 the first omitted Bernoulli term is < 1e-17.
    def remainder(x):
        inv = 1 / x
        z = inv * inv
        polynomial = -691 / 360360
        for coefficient in (1 / 1188, -1 / 1680, 1 / 1260, -1 / 360, 1 / 12):
            polynomial = coefficient + z * polynomial
        return inv * polynomial

    x = xp.maximum(a, 16)
    large = (
        c * xp.log(x)
        + ((x + c - 0.5) * xp.log1p(c / x) - c)
        + (remainder(x + c) - remainder(x))
    )
    ratio = xp.where(a >= 16, large, functions.gammaln(a + c) - functions.gammaln(a))
    return xp.where(c == 0, 0, xp.where(c == 1, xp.log(a), ratio))


def _log_ratio(reset, retain, counts, xp, functions):
    """Log Bayes factor per gamma ratio after canceling common increments."""
    lo = xp.minimum(reset, retain)
    delta = xp.abs(reset - retain)
    direct = _log_rising(reset, counts, xp, functions) - _log_rising(
        retain, counts, xp, functions
    )
    shifted = _log_rising(lo + counts, delta, xp, functions) - _log_rising(
        lo, delta, xp, functions
    )
    # Subtract the shorter increments. Even a large common prior can
    # change by a single count while both log evidences round together.
    return xp.where(counts > delta, xp.sign(reset - retain) * shifted, direct)


def _column_log_bf(full, reduced, counts, allowed, xp, functions):
    """One log evidence ratio per simplex. The transition filter also uses soft counts."""
    terms = _log_ratio(xp.where(allowed, reduced, 1), xp.where(allowed, full, 1),
                       counts, xp, functions)
    return xp.sum(terms, axis=-1) - _log_ratio(
        xp.sum(reduced, axis=-1), xp.sum(full, axis=-1), xp.sum(counts, axis=-1),
        xp, functions,
    )


class PriorReplacement(NamedTuple):
    """Reduced model minus full model, summed across independent simplexes."""

    delta_log_evidence: float

    @property
    def delta_nle(self):
        return -self.delta_log_evidence


def fixed_count_bmr(full, reduced, counts, *, axis=0) -> PriorReplacement:
    """Replace a Dirichlet prior on fixed, observed categorical assignments.

    For prior a, the ordered-data likelihood is B(a+n)/B(a). Form the
    reduced-to-full log ratio on the common support. Each remaining index
    selects an independent parameter owner. Pool tied readers exactly once.
    Fractional responsibilities and topology changes require predictive scoring.
    """
    arrays = tuple(np.asarray(x) for x in (full, reduced, counts))
    shape = arrays[0].shape
    if not shape or not arrays[0].size or any(x.shape != shape for x in arrays):
        raise ValueError("priors and counts need one nonempty shape")
    if any(x.dtype.kind not in "iuf" or x.dtype.itemsize > 8
           or not np.isfinite(x).all() or (x < 0).any() for x in arrays):
        raise ValueError("expected finite nonnegative real priors and counts")
    if isinstance(axis, (bool, np.bool_)):
        raise ValueError("expected a simplex axis")
    a, b, n = (np.moveaxis(x.astype(np.float64, copy=False), axis, -1) for x in arrays)
    active = a > 0
    if not np.array_equal(active, b > 0) or not active.any(axis=-1).all():
        raise ValueError("both priors must have the same nonempty support in every simplex")
    # Binary64 accumulation must distinguish consecutive count totals.
    exact_limit = 2 ** (np.finfo(n.dtype).nmant + 1)
    if (np.any(n != np.floor(n)) or np.any(n[~active])
            or np.any(n.sum(axis=-1) >= exact_limit)):
        raise ValueError("expected representable fixed integer counts on the prior support")
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        values = _column_log_bf(a, b, n, active, np, special)
    if not np.isfinite(values).all():
        raise ArithmeticError("nonfinite Dirichlet evidence difference")
    return PriorReplacement(math.fsum(values.flat))
