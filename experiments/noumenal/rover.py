"""Rover scheduler replay and straight-line, 24-tick approach extension."""

from pathlib import Path
from dataclasses import asdict
import sys
import jax
import numpy as np
from scipy.special import digamma, xlogy

from .search import search, response, marginal
from .sensors import write, rng


def scheduler(d):
    """Independent prefix recursion. Separate visit and band marginals."""
    cases = d["cases"]

    def point(n, index):
        p = np.maximum(np.eye(n)[index], 1e-6)
        return p / p.sum(-1, keepdims=True)

    cell = point(256, cases[:, 0])
    band = point(8, cases[:, 1])
    a = np.stack([d[f"field{i}"] for i in range(len(cases))]).astype(float)
    mean = a / a.sum(1, keepdims=True)
    novelty = digamma(a + 1) - digamma(a.sum(1, keepdims=True) + 1) - np.log(mean)
    gain = np.zeros(len(cases))
    counts = d["counts"].astype(float)
    transition = counts / counts.sum(0, keepdims=True)
    travel = d["travel"].astype(float)
    np.testing.assert_allclose(
        travel[:, :, 1:], np.repeat(travel[:, :, 1:2], 7, axis=2)
    )
    travel /= travel.sum(0, keepdims=True)
    for step in range(3):
        indices = np.repeat(np.arange(len(cases)), 7**step)
        info = np.einsum("bi,bki->bk", cell, mean[indices])
        info = (info * np.einsum("bi,bki->bk", cell, novelty[indices])).sum(-1)
        gain = (gain[:, None] + info[:, None] * d["readings"]).ravel()
        b = np.einsum(
            "bi,bj,ijka->bak",
            cell,
            band,
            transition.transpose(2, 1, 0, 3),
            optimize=True,
        )
        c = np.stack(
            [
                band[:, :1] * (cell @ travel[:, :, 0, i].T)
                + (1 - band[:, :1]) * (cell @ travel[:, :, 1, i].T)
                for i in range(7)
            ],
            axis=1,
        )
        cell, band = c.reshape(-1, 256), b.reshape(-1, 8)
    risk = (xlogy(band, band) - band * d["terminal"]).sum(-1)
    order = d["rover"] @ [49, 7, 1]
    return (risk - gain).reshape(len(cases), -1)[:, order]


def run(folder):
    with np.load(Path(folder) / "reference.npz") as f:
        d = dict(f)
    scores = scheduler(d)
    native = np.array([d[f"native{i}"] for i in range(12)])
    routes = d["rover"]
    print(
        "max error",
        np.max(abs(scores - native)),
        "first matches",
        np.sum(routes[scores.argmin(1), 0] == routes[native.argmin(1), 0]),
        flush=True,
    )
    np.testing.assert_allclose(scores, native, atol=3e-5, rtol=1e-6)
    # The fast tier travels along a pre-aligned corridor to a sampling point
    # in each quadrant or the real charger. No maps change during the approach.
    cells = d["cells"]
    destinations = np.vstack([d["approach"].mean(0), d["sites"]])
    # Select a point inside each sector from cells whose nearest point is itself.
    for j in range(4):
        destinations[j] = cells[(d["approach"][:, j, :] == cells).all(1)].mean(0)
    curve = response(0.25**2 + 24 * 0.02**2)
    cases = []
    for i, (cell, band, known) in enumerate(d["cases"]):
        distances = np.linalg.norm(destinations - cells[cell], axis=1)
        gain = 0.3 * (23 + 2.0**-24)

        def evaluate(plans, commands):
            u = commands[..., 0]
            k = plans[:, 0]
            residual = distances[k, None, None] - gain * u[..., None] * np.array(
                [1.0, 0.75]
            )
            return (
                scores[i, :, None] + marginal(curve(residual), [0.7, 0.3]) + 0.5 * u**2
            )

        first = routes[scores[i].argmin(), 0]
        nominal = min(1.0, distances[first] / gain)
        g = rng(300 + i)
        traction = np.where(g.random(64) < 0.7, 1.0, 0.75)
        shock = g.normal(0.0, 0.02, (24, 64))
        modes = {}
        for method in ("separate", "coarse", "mixed"):
            if method == "separate":
                u, k = nominal, first
            else:
                opt = search(
                    routes,
                    [[0.0, 1.0]],
                    evaluate,
                    points=3 if method == "coarse" else 7,
                    refinements=0 if method == "coarse" else 2,
                )
                k, u = routes[opt.route, 0], opt.command[0]
            velocity = distance = 0.0
            for change in shock:
                velocity = 0.5 * velocity + 0.15 * u * traction
                distance = distance + velocity + change
            misses = abs(distance - distances[k])
            modes[method] = dict(
                option=k,
                drive=u,
                miss=misses,
                within=np.mean(misses <= 0.375),
                schedule_cost=scores[i, routes[:, 0] == k].min(),
            )
        cases.append(
            dict(
                band=band,
                known=known,
                xy=cells[cell],
                route=routes[scores[i].argmin()],
                native=routes[native[i].argmin()],
                runs=modes,
            )
        )
    write(
        folder,
        "rover",
        dict(
            scores=scores,
            native=native,
            routes=routes,
            cases=cases,
            targets=destinations,
            curve=asdict(curve),
            options=d["options"],
        ),
    )


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    run(sys.argv[1])
