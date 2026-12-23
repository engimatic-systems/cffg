"""Two frozen neural sensors. Run as a module with an output directory argument."""

from dataclasses import dataclass, asdict
import json
from pathlib import Path
import sys

import jax
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax

from .recognition import gaussian_site, log_site, observe_class, observe_position


def write(folder, name, result):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / (name + ".json")).write_text(
        json.dumps(
            result,
            allow_nan=False,
            default=lambda x: np.asarray(x).tolist(),
            separators=(",", ":"),
        )
        + "\n"
    )


def rng(seed):
    return np.random.default_rng(np.asarray(jax.random.key_data(jax.random.key(seed))))


def camera(east, noise):
    """Two optical channels. The first measures stripe contrast, the second is background."""
    return np.stack(
        (np.where(east, 0.75, -0.75) + noise[..., 0], noise[..., 1]), axis=-1
    )


def frames(seed, n, prevalence):
    g = rng(seed)
    east = g.permutation(np.arange(n) < round(n * prevalence))
    return camera(east, g.normal(size=(n, 2))), east


def fixes(seed, n, mean):
    g = rng(seed)
    z = g.normal(mean, 1.0, n)
    y = z + g.normal(0.0, 0.65, n)
    return np.stack([np.tanh(y / 3), np.cos(y)], axis=-1), z, y


def features(x, weights):
    return np.column_stack([np.ones(len(x)), np.tanh(x @ weights[:-1] + weights[-1])])


def logistic(x, label, reg):
    def objective(w):
        a = x @ w
        return (
            np.logaddexp(0, a).sum() - a @ label + reg * (w @ w) / 2,
            x.T @ (expit(a) - label) + reg * w,
        )

    fit = minimize(
        objective,
        np.zeros(x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 2000, "ftol": 1e-12},
    )
    if not fit.success or not np.isfinite(fit.fun):
        raise RuntimeError(fit.message)
    return fit.x


@dataclass(frozen=True)
class Sensors:
    hidden: np.ndarray
    classifier: np.ndarray
    calibration: np.ndarray
    regression: np.ndarray
    variance: float

    def logits(self, x):
        score = features(x, self.hidden) @ self.classifier
        return np.column_stack(
            [np.zeros(len(x)), self.calibration[0] + self.calibration[1] * score]
        )

    def sites(self, x):
        return log_site(self.logits(x), [0.1, 0.9])

    def means(self, x):
        return features(x, self.hidden) @ self.regression


def train():
    # Extreme learning machine. Only the two readouts and calibration are fitted.
    h = rng(100).normal(size=(3, 32))
    x, y = frames(101, 12000, 0.9)
    w = logistic(features(x, h), y, 0.5)
    x, y = frames(102, 4000, 0.9)
    cal = logistic(np.column_stack([np.ones(len(x)), features(x, h) @ w]), y, 0.0)
    x, z, _ = fixes(103, 12000, 0.0)
    a = features(x, h)
    v = np.linalg.solve(a.T @ a + 0.01 * np.eye(a.shape[1]), a.T @ z)
    x, z, _ = fixes(104, 4000, 0.0)
    return Sensors(h, w, cal, v, float(np.mean((z - features(x, h) @ v) ** 2)))


def metrics(p, y):
    bins = np.minimum((p * 10).astype(int), 9)
    return dict(
        nll=float(-np.log(np.where(y, p, 1 - p)).mean()),
        brier=np.mean((p - y) ** 2),
        ece=sum(abs((p - y)[bins == i].sum()) for i in range(10)) / len(y),
        accuracy=np.mean((p > 0.5) == y),
    )


def evaluate(model):
    x, east = frames(105, 4000, 0.1)
    raw = model.logits(x)
    site = model.sites(x)
    p = [0.9, 0.1]
    corrected = softmax(site + np.log(p), axis=-1)[:, 1]
    naive = softmax(raw + np.log(p), axis=-1)[:, 1]
    truth = expit(1.5 * x[:, 0] + np.log(p[1] / p[0]))
    # Evenly spaced signal ranks include the hardest tail cases.
    ids = np.argsort(x[:, 0])[np.linspace(0, len(x) - 1, 16, dtype=int)]
    audit = []
    for i in ids:
        u = observe_class(p, site[i])
        np.testing.assert_allclose(u.belief[1], corrected[i], atol=2e-6)
        np.testing.assert_allclose(u.log_ratio, np.log(p @ np.exp(site[i])), atol=3e-6)
        audit.append(
            [x[i, 0], naive[i], u.belief[1], truth[i], u.graph_fe, u.log_scale]
        )
    inputs, z, y = fixes(106, 4000, 1.25)
    m = model.means(inputs)
    v = model.variance
    # Both priors have variance one. Removing the old precision adds 1.25*v.
    corrected_m = m + v * 1.25
    naive_m = (m + v * 1.25) / (1 + v)
    exact_m = (y + 0.65**2 * 1.25) / (1 + 0.65**2)
    for i in ids:
        site_g = gaussian_site(([m[i]], [[v]]), ([0.0], [[1.0]]))
        u = observe_position(([1.25], [[1.0]]), site_g)
        np.testing.assert_allclose(u.belief, [corrected_m[i]], atol=4e-6)
        np.testing.assert_allclose(u.covariance, [[v]], atol=3e-6)
    return dict(
        model=asdict(model),
        n=len(x),
        checks_per_head=len(ids),
        audit=audit,
        classes={
            name: metrics(q, east)
            for name, q in dict(
                naive=naive,
                corrected=corrected,
                oracle=truth,
                prior=np.full(len(x), 0.1),
            ).items()
        },
        rmse={
            name: np.sqrt(np.mean((v - z) ** 2))
            for name, v in dict(
                naive=naive_m, corrected=corrected_m, oracle=exact_m
            ).items()
        },
    )


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    data = evaluate(train())
    print(data["classes"], data["rmse"])
    write(sys.argv[1], "sensors", data)
