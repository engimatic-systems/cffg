"""Observation adapters. A site represents one observation, with its scale recorded."""

from dataclasses import dataclass
import numpy as np
from scipy.special import logsumexp

from cffg import Engine, compile_template
from cffg.core import BlobRef, FactorSpec, PortRole, PortSpec, Template, VariableSpec
from cffg.models.kalman import lgssm


def probabilities(p):
    p = np.asarray(p, dtype=float)
    if (
        p.ndim != 1
        or not np.isfinite(p).all()
        or np.any(p < 0)
        or not np.isclose(p.sum(), 1, atol=0, rtol=1e-6)
    ):
        raise ValueError("expected a probability vector")
    return p / p.sum()


def log_site(logits, training):
    """log q(z | y) - log p_train(z), including the common scale."""
    p = probabilities(training)
    logits = np.asarray(logits, float)
    if (
        np.any(p == 0)
        or logits.shape[-1:] != p.shape
        or np.isnan(logits).any()
        or np.isposinf(logits).any()
        or not np.isfinite(logits).any(axis=-1).all()
    ):
        raise ValueError("missing training support or invalid posterior")
    return logits - logsumexp(logits, axis=-1, keepdims=True) - np.log(p)


@dataclass(frozen=True)
class Update:
    belief: np.ndarray
    covariance: np.ndarray | None
    graph_fe: float
    log_scale: float

    @property
    def log_ratio(self):
        """log p_live(y) / p_train(y) for an exact recognition posterior."""
        return self.log_scale - self.graph_fe


def observe_class(prior, site):
    """Bind a binary event with probability proportional to the likelihood."""
    p = probabilities(prior)
    ell = np.zeros_like(p) if site is None else np.asarray(site, float)
    if ell.shape != p.shape or np.any(np.isnan(ell) | np.isposinf(ell)):
        raise ValueError("invalid categorical site")
    live = (p > 0) & np.isfinite(ell)
    if not live.any():
        raise ValueError("impossible observation")
    # A common shift only over possible states preserves all posterior odds.
    shift = ell[live].max()
    r = np.zeros_like(p)
    r[live] = np.exp(ell[live] - shift)
    t = Template(
        "camera",
        variables={"z": VariableSpec("z", len(p)), "seen": VariableSpec("seen", 2)},
        factors={
            "map": FactorSpec(
                "map", "categorical", {"out": "z"}, param_blobs={"statistic": "p"}
            ),
            "cue": FactorSpec(
                "cue",
                "matrix_cat",
                {"in": "z", "out": "seen"},
                param_blobs={"matrix": "a"},
            ),
        },
        ports={"frame": PortSpec("frame", "seen", PortRole.DATA)},
        blobs={k: BlobRef(k, k + ".npy") for k in ("p", "a")},
    )
    engine = Engine(compile_template(t, arrays={"p": p, "a": np.stack([1 - r, r])}))
    state = engine.run(
        engine.bind_data(engine.init_state(), {"frame": 1}), 20, tol=1e-6
    ).require_converged()
    return Update(
        engine.marginals(state)["z"],
        None,
        engine.fe_breakdown(state).total,
        float(shift),
    )


def canonical(mean, cov):
    m, v = np.asarray(mean, float), np.asarray(cov, float)
    if (
        m.ndim != 1
        or v.shape != (len(m), len(m))
        or not np.isfinite(m).all()
        or not np.isfinite(v).all()
        or not np.allclose(v, v.T)
    ):
        raise ValueError("invalid Gaussian")
    l = np.linalg.cholesky(v)
    j = np.linalg.solve(v, np.eye(len(m)))
    return j @ m, j, -0.5 * (m @ j @ m) - np.log(np.diag(l)).sum()


@dataclass(frozen=True)
class GaussianSite:
    eta: np.ndarray
    precision: np.ndarray
    log_offset: float


def gaussian_site(posterior, training):
    q, p = canonical(*posterior), canonical(*training)
    if q[0].shape != p[0].shape:
        raise ValueError("different state dimensions")
    return GaussianSite(*(x - y for x, y in zip(q, p, strict=True)))


def observe_position(prior, site):
    """The identity measurement construction requires a proper Gaussian site."""
    m, v = map(np.asarray, prior)
    canonical(m, v)
    if site is None:
        return Update(m, v, 0.0, 0.0)
    eta, j = site.eta, site.precision
    if j.shape != v.shape or eta.shape != m.shape or not np.isfinite(site.log_offset):
        raise ValueError("incompatible Gaussian site")
    if np.all(j == 0) and np.all(eta == 0):
        return Update(m, v, 0.0, site.log_offset)
    if (
        not np.isfinite(j).all()
        or not np.isfinite(eta).all()
        or not np.allclose(j, j.T)
    ):
        raise ValueError("invalid information parameters")
    np.linalg.cholesky(j)
    eye = np.eye(len(m))
    noise = np.linalg.solve(j, eye)
    y = noise @ eta
    offset = site.log_offset - canonical(y, noise)[2] + len(m) * np.log(2 * np.pi) / 2
    t, arrays = lgssm(1, eye, eye, eye, noise, m, v)
    engine = Engine(compile_template(t, arrays=arrays))
    state = engine.run(
        engine.bind_data(engine.init_state(), {"y0": y}), 20, tol=1e-6
    ).require_converged()
    return Update(
        *engine.gaussian_marginal(state, "x0"),
        engine.fe_breakdown(state).total,
        float(offset),
    )
