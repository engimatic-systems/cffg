"""Small mixed open-loop problems with conditional Gaussian goal evidence."""

from dataclasses import dataclass
from itertools import product

import jax
import numpy as np
from scipy.special import logsumexp

from cffg.colony import Colony
from cffg.core import Template
from cffg.models.kalman import lgssm


@dataclass(frozen=True)
class Curve:
    base: float
    curvature: float
    rows: dict
    check_error: float

    def __call__(self, residual):
        return self.base + self.curvature * np.square(residual)


def response(variance, *, steps=0, f=None, q=None, h=None, p=None):
    """Tabulate the exact quadratic on the centered Gaussian tree.

    For steps=0 the initial and observation variances sum to variance.
    Otherwise variance is just the observation variance.
    """
    if steps == 0:
        f = h = q = np.eye(1)
        p = np.array([[variance / 2]])
        variance /= 2
    t: Template
    t, arrays = lgssm(1 + steps, f, q, h, np.array([[variance]]), np.zeros(len(p)), p)
    # Only the final target is observed. Earlier sensor leaves integrate to one.
    cov = p
    for _ in range(steps):
        cov = f @ cov @ f.T + q
    scale = np.sqrt((h @ cov @ h.T).item() + variance)
    offsets = scale * np.array([0.0, 1.0, -1.0, 2.75])
    colony = Colony(schedule="flood", cut_observed_data=False)
    members = [
        colony.spawn(t, arrays, observations={f"y{steps}": [z]}) for z in offsets
    ]
    (engine,) = colony.engines.values()
    tol = 1e-9 if jax.config.x64_enabled else 1e-5
    runs = colony.run(30, tol=tol)
    ledgers = [engine.fe_breakdown(runs[i].require_converged()) for i in members]
    values = np.array([l.total for l in ledgers])
    owners = np.array([sum(e.total for e in l.entries) for l in ledgers])
    np.testing.assert_allclose(values, owners, atol=5 * tol, rtol=5 * tol)
    base = values[0]
    curvature = ((values[1] + values[2]) / 2 - base) / scale**2
    if not np.isfinite(values).all() or curvature <= 0:
        raise ArithmeticError("invalid predictive ledger")
    scores = base + curvature * offsets**2
    oracle = 0.5 * (np.log(2 * np.pi * scale**2) + (offsets / scale) ** 2)
    np.testing.assert_allclose(values, scores, rtol=10 * tol, atol=10 * tol)
    np.testing.assert_allclose(values, oracle, rtol=10 * tol, atol=10 * tol)
    rows = {
        f"{i}:{e.owner_kind}/{e.owner_name}": e.total
        for i, e in enumerate(ledgers[-1].entries)
    }
    return Curve(base, curvature, rows, float(np.max(abs(scores - oracle))))


def marginal(costs, weights):
    """Sum out uncertain worlds. Inputs share one observation measure."""
    w = np.asarray(weights)
    if (
        not np.isfinite(w).all()
        or np.any(w < 0)
        or not np.isclose(w.sum(-1), 1.0).all()
    ):
        raise ValueError("invalid scenario probabilities")
    return -logsumexp(-np.asarray(costs), b=w, axis=-1)


@dataclass(frozen=True)
class Choice:
    route: int
    command: np.ndarray
    score: float
    calls: int


def search(routes, bounds, evaluate, *, points=7, refinements=2):
    """Evaluate every route, refine a bounded mesh about each route's incumbent.

    evaluate(routes, commands) returns one score per route and sample.
    All feasible scores are finite. Screen infeasible routes before calling.
    """
    routes = np.asarray(routes)
    box = np.asarray(bounds, float)
    if (
        not len(routes)
        or box.ndim != 2
        or box.shape[1] != 2
        or not len(box)
        or not np.isfinite(box).all()
        or np.any(box[:, 0] > box[:, 1])
        or points < 3
        or points % 2 == 0
        or refinements < 0
    ):
        raise ValueError("invalid search domain")
    grid = np.asarray(list(product(np.linspace(-1.0, 1.0, points), repeat=len(box))))
    center = np.tile(box.mean(1), (len(routes), 1))
    half = (box[:, 1] - box[:, 0]) / 2
    for _ in range(refinements + 1):
        u = np.clip(center[:, None, :] + half * grid, box[:, 0], box[:, 1])
        scores = np.asarray(evaluate(routes, u))
        if scores.shape != u.shape[:2] or not np.isfinite(scores).all():
            raise ArithmeticError("invalid rollout scores")
        best = scores.argmin(1)
        rows = np.arange(len(routes))
        center = u[rows, best]
        minima = scores[rows, best]
        half = 2 * half / (points - 1)
    i = int(minima.argmin())
    return Choice(i, center[i], float(minima[i]), scores.size * (refinements + 1))
