"""Transfer conjugate sufficient statistics between validated parameter owners."""

from fractions import Fraction

import numpy as np

from cffg.kernels import conj
from cffg.kernels._column_precision import dense_precision


def _increase(base, amount):
    if np.any(amount < 0):
        raise ArithmeticError("posterior count is below its prior")
    result = base + amount
    if np.any((amount > 0) & (result == base)):
        raise ArithmeticError("destination count cannot represent the increment")
    return result


def niw_transfer(base, pieces):
    """Add NIW natural increments in coordinates centered on the receiving mean.

    Each piece is (weight, source prior, source posterior). Keeping the
    arithmetic generic also lets a component bank retain its two-word precision.
    """
    mean, k, psi, nu = (base[key] for key in ("mu", "kappa", "psi", "nu"))
    first = 0
    for weight, p, q in pieces:
        k = _increase(k, weight * (q["kappa"] - p["kappa"]))
        nu = _increase(nu, weight * (q["nu"] - p["nu"]))
        left, right = p["mu"] - mean, q["mu"] - mean
        first = first + weight * (q["kappa"] * right - p["kappa"] * left)
        psi = psi + weight * (q["psi"] - p["psi"]
                              + q["kappa"] * np.outer(right, right)
                              - p["kappa"] * np.outer(left, left))
    shift = first / k
    return dict(mu=mean + shift, kappa=k, psi=psi - k * np.outer(shift, shift), nu=nu)


def _precision(row):
    return row["lam"] if "lam" in row else dense_precision(row["lam_root"])


def _regression(base, pieces, keep):
    """Project both design axes and the cross moment, keeping the final intercept."""
    syy = np.zeros_like(base["psi"])
    syx = np.zeros_like(base["m"])
    sxx = np.zeros_like(_precision(base))
    n = 0.
    for weight, p, q in pieces:
        columns = np.arange(p["m"].shape[-1]) if keep is None else np.r_[keep, p["m"].shape[-1]-1]
        center = np.zeros_like(p["m"])
        center[:, columns] = base["m"]
        left, right = p["m"] - center, q["m"] - center
        a, b = _precision(p), _precision(q)
        x, y = left @ a, right @ b
        n = _increase(n, weight * (q["nu"] - p["nu"]))
        sxx += weight * (b-a)[np.ix_(columns, columns)]
        syx += weight * (y-x)[:, columns]
        syy += weight * (q["psi"] - p["psi"] + y @ right.T - x @ left.T)
    # In the new centered frame the prior coefficient matrix is zero.
    prior = conj.MNIW(np.zeros_like(base["m"]), _precision(base), base["psi"], base["nu"])
    post = prior.update(syy, syx, sxx, n)
    values = dict(m=base["m"] + post.m, psi=post.psi, nu=_increase(base["nu"], n))
    if "lam_root" in base:
        return dict(values, lam_root=conj.SquareRootMNIW.from_dense(post).lam_root)
    return dict(values, lam=post.lam)


def _work(row, exact):
    if exact:
        as_fraction = np.vectorize(Fraction, otypes=[object])
        return {k: as_fraction(v) for k, v in row.items()}
    return {k: np.asarray(v, dtype=np.float64) for k, v in row.items()}


def _cast(base, values):
    result = {}
    for key, old in base.items():
        value = np.asarray(values[key], dtype=old.dtype)
        if value.shape != old.shape or not np.isfinite(value).all():
            raise ArithmeticError(f"unrepresentable migrated field {key!r}")
        if key in ("kappa", "nu", "alpha", "shape", "rate", "a", "b"):
            if np.any((values[key] > old) & (value == old)):
                raise ArithmeticError("destination count lost an increment")
        result[key] = value
    return result


def add_counts(prior, increment):
    """Install one nonnegative increment without silently saturating a count."""
    if prior.shape != increment.shape:
        raise ValueError("count migration requires an exact destination shape")
    values = _increase(prior.astype(np.float64), increment)
    return _cast({"alpha": prior}, {"alpha": values})["alpha"]


def rebase(base, pieces, *, keep=None):
    """Pool signed natural-coordinate differences, adding the new prior once."""
    if not pieces:
        return {k: v.copy() for k, v in base.items()}
    if any(not np.isfinite(w) or w <= 0 or p.keys() != q.keys()
           or p.keys() != base.keys() for w, p, q in pieces):
        raise ValueError("expected positive evidence weights and matching parameter fields")
    # Exact temporaries avoid cancellation when pooling distant NIW means
    # and preserve compensated bank rows until the final destination cast.
    exact = "mu" in base or any(v.dtype == object for _, p, _ in pieces for v in p.values())
    target = _work(base, exact)
    terms = [((Fraction(float(w)) if exact else w), _work(p, exact), _work(q, exact))
             for w, p, q in pieces]
    if "mu" in base:
        values = niw_transfer(target, terms)
    elif "m" in base:
        values = _regression(target, terms, keep)
    else:
        values = target
        for w, p, q in terms:
            for key in values:
                delta = w * (q[key] - p[key])
                if key in ("eta", "precision"):
                    values[key] = values[key] + delta
                else:
                    values[key] = _increase(values[key], delta)
    return _cast(base, values)
