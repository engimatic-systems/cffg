"""Station keeping and a divert to a rescue buoy in a reversing tide."""

from dataclasses import asdict
from pathlib import Path
import sys

import jax
import numpy as np
from scipy.special import logsumexp, softmax

from .reversal import DRIFT, F, R, SD, T
from .search import response, search
from .sensors import write, rng


def entropy(w, m, v):
    # Midpoint of the two pairwise bounds used by the reference mission.
    d = (m[:, :, None] - m[:, None, :]) ** 2
    a, b = v[:, :, None], v[:, None, :]
    kl = 0.5 * ((a + d) / b - 1 + np.log(b / a))
    bh = d / (4 * (a + b)) + 0.5 * np.log((a + b) / (2 * np.sqrt(a * b)))

    def overlap(distance):
        return (w * logsumexp(-distance, b=w[:, None, :], axis=-1)).sum(1)

    h = 0.5 * (w * np.log(2 * np.pi * np.e * v)).sum(1)
    return h - overlap(bh), h - overlap(kl)


def forecast(routes, belief, goal, info, curve):
    # A common shift translates all branches equally within one route.
    w, m, v = [np.tile(a, (len(routes), 1)) for a in belief]
    mode = np.arange(2)
    gain = np.zeros(len(routes))
    terms = []
    for u in routes.T:
        gain = F[u] * gain + 1
        m = F[u, None] * m + DRIFT[u, None] * (2 * mode - 1)
        v = F[u, None] ** 2 * v + SD[u, None] ** 2
        lo, hi = entropy(w, m, v)
        gain_y = (
            np.mean(entropy(w, m, v + R), axis=0) - 0.5 * np.log(2 * np.pi * np.e * R)
            if info
            else np.zeros_like(lo)
        )
        terms.append((w, m - goal, v, gain, lo, hi, gain_y))
        w = (w[:, :, None] * T[:, mode].T).reshape(len(routes), -1)
        m, v = m.repeat(2, axis=1), v.repeat(2, axis=1)
        mode = np.tile(np.arange(2), m.shape[1] // 2)

    def evaluate(plans, commands):
        if not np.array_equal(plans, routes):
            raise ValueError("rebuild forecasts when routes change")
        thrust = commands[..., 0]
        score = np.zeros_like(thrust)
        for weight, delta, var, g, lo, hi, gain_y in terms:
            error = delta[:, None, :] + g[:, None, None] * thrust[:, :, None]
            risk = (
                weight[:, None, :] * (curve(error) + curve.curvature * var[:, None, :])
            ).sum(-1)
            mid = 0.5 * (np.maximum(0, risk - hi[:, None]) + risk - lo[:, None])
            score += mid - gain_y[:, None] + 0.25 * thrust**2
        return score

    return evaluate


def update(belief, y, last):
    w, m, v = belief
    if last is not None:
        u, thrust = last
        m = F[u] * m + DRIFT[u] * np.array([-1.0, 1.0]) + thrust
        v = F[u] ** 2 * v + SD[u] ** 2
    z = v + R
    logpost = np.log(w) - 0.5 * (np.log(z) + (y - m) ** 2 / z)
    m, v = (R * m + v * y) / z, R * v / z
    if last is None:
        return softmax(logpost), m, v
    paths = logpost[None, :] + np.log(T)
    p = softmax(paths, axis=1)
    mean = p @ m
    return (
        softmax(logsumexp(paths, axis=1)),
        mean,
        (p * (v + (m - mean[:, None]) ** 2)).sum(1),
    )


def episode(seed, kind, routes, curve):
    g = rng(seed)
    sensor, process = g.normal(size=(2, 8))
    x, last = 0.0, None
    belief = np.array([0.5, 0.5]), np.zeros(2), np.full(2, 0.25)
    trace = []
    for t in range(8):
        y = x + 0.3 * sensor[t]
        belief = update(belief, y, last)
        job = forecast(routes, belief, 3.0, True, curve)
        bounds = [[0.0, 0.0]] if kind == "off" else [[-0.8, 0.8]]
        choice = search(
            routes,
            bounds,
            job,
            points=3 if kind == "coarse" else 7,
            refinements=2 if kind == "mixed" else 0,
        )
        u, thrust = int(routes[choice.route, 0]), float(choice.command[0])
        direction = (1 if seed % 2 else -1) * (1 if t < 4 else -1)
        x = F[u] * x + DRIFT[u] * direction + thrust + SD[u] * process[t]
        trace.append(
            dict(
                y=y,
                estimate=belief[0] @ belief[1],
                right=belief[0][1],
                u=u,
                thrust=thrust,
                flow=direction,
                after=x,
                score=choice.score,
            )
        )
        last = u, thrust
    return dict(
        seed=seed,
        trace=trace,
        miss=abs(x - 3.0),
        fuel=sum(r["thrust"] ** 2 for r in trace),
    )


def run(folder):
    with np.load(Path(folder) / "reference.npz") as ref:
        routes = ref["boat"]
        curve = response(0.55**2)
        belief = np.array([0.5, 0.5]), np.zeros(2), np.full(2, 0.25)
        controls = []
        for i in (0, 1):
            job = forecast(routes, belief, 0.0, i, curve)
            scores = job(routes, np.zeros((27, 1, 1)))[:, 0]
            for k in (8, 16):
                native = ref[f"boat{k}_{i}"]
                controls.append(
                    dict(
                        info=i,
                        k=k,
                        max_error=abs(scores - native).max(),
                        chosen=routes[scores.argmin()],
                        reference=routes[native.argmin()],
                        scores=scores,
                        native=native,
                    )
                )
                print(
                    i,
                    k,
                    controls[-1]["max_error"],
                    controls[-1]["chosen"],
                    controls[-1]["reference"],
                    flush=True,
                )
                if k == 16:
                    np.testing.assert_allclose(scores, native, atol=2e-5, rtol=1e-6)
    runs = {
        kind: [episode(i, kind, routes, curve) for i in range(200, 232)]
        for kind in ("off", "coarse", "mixed")
    }
    write(
        folder,
        "boat",
        dict(routes=routes, controls=controls, curve=asdict(curve), runs=runs),
    )


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    run(sys.argv[1])
