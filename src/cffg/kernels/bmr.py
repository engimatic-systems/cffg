"""Dirichlet evidence differences on a shared simplex face."""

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
    """Log Bayes factor per gamma ratio; cancel a common large count first."""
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
    return xp.where(
        counts > delta, xp.sign(reset - retain) * shifted, direct
    )


def column_log_bf(full, reduced, counts, allowed, xp, functions):
    """One log evidence ratio per simplex. The transition filter also uses soft counts."""
    terms = _log_ratio(xp.where(allowed, reduced, 1), xp.where(allowed, full, 1),
                       counts, xp, functions)
    return xp.sum(terms, axis=-1) - _log_ratio(
        xp.sum(reduced, axis=-1), xp.sum(full, axis=-1), xp.sum(counts, axis=-1),
        xp, functions,
    )
