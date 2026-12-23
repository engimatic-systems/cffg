"""Replan with the actual learned motor and score two selectable gears."""

from dataclasses import asdict
from itertools import product
from pathlib import Path
import sys
import runpy
from tempfile import TemporaryDirectory

import jax
import numpy as np
from scipy.special import logsumexp, softmax
from scipy.stats import norm

from cffg import RollingAgent
from .search import response, marginal, search
from .sensors import write, rng

DEMO = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "examples/adaptive_robot.py")
)
BOUNDS = np.array([[-0.65, 0.65], [-0.6, 0.35]])
TICKS = [(2.0, -0.2, 0.9), (-1.5, 0.3, None), (-1.0, 0.1, -0.4)]


def command_grid(n):
    grid, weights = np.polynomial.legendre.leggauss(n)
    axes, masses = [], []
    for a, b in BOUNDS:
        u = (a + b + (b - a) * grid) / 2
        axes.append(u)
        masses.append((b - a) * weights * norm.pdf(u, scale=np.sqrt(0.5)) / 2)
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(
        -1, 2
    ), np.outer(*masses).ravel()


def terminal(a):
    """Each label pair gets a two-transition Colony solve with centered state."""
    f = a["plant"][:, :2]
    weights, curves = [], []
    for i, j in product(range(2), repeat=2):
        weights.append(a["modes"][i] * a["calibration"][j])
        curves.append(
            response(
                a["target_noise"][j].item(),
                steps=2,
                f=f,
                q=a["process"],
                h=a["H"][j],
                p=a["spread"][i],
            )
        )

    def score(u, goal):
        x = np.broadcast_to(a["start"], u.shape[:-1] + (2, 2))
        for k in range(2):
            x = x @ f.T + u[..., k, None, None] * a["plant"][:, 2] + a["bias"]
        costs = [
            curve(goal - (x[..., i, :] @ a["H"][j, 0] + a["correction"][j, 0]))
            for curve, (i, j) in zip(curves, product(range(2), repeat=2), strict=True)
        ]
        return marginal(np.stack(costs, axis=-1), weights)

    return score, curves


def quadrature(a, goal, score=None):
    u, mass = command_grid(24 if score else 64)
    if score is None:
        # Independent direct two-step affine propagation for every quadrature node.
        f, b = a["plant"][:, :2], a["plant"][:, 2]
        density = np.zeros(len(u))
        for p, m, v in zip(a["modes"], a["start"], a["spread"], strict=True):
            z = f @ f @ m + (np.eye(2) + f) @ a["bias"] + u @ np.stack([f @ b, b])
            cov = f @ (f @ v @ f.T + a["process"]) @ f.T + a["process"]
            for j, q in enumerate(a["calibration"]):
                loc = z[:, 0] + a["correction"][j, 0]
                density += (
                    p
                    * q
                    * norm.pdf(
                        goal, loc, np.sqrt(cov[0, 0] + a["target_noise"][j, 0, 0])
                    )
                )
        logw = np.log(mass * density)
    else:
        logw = np.log(mass) - score(u, goal)
    return np.array([softmax(logw) @ u[:, 0], -logsumexp(logw)])


def test_gears(a, score, tick):
    # Paired draws from the last observed predictive model, before this tick's override.
    g = rng(400 + tick)
    n = 96
    mode = g.choice(2, n, p=a["modes"])
    initial = a["start"][mode] + np.einsum(
        "nij,nj->ni", np.linalg.cholesky(a["spread"][mode]), g.normal(size=(n, 2))
    )
    shock = g.multivariate_normal([0.0, 0.0], a["process"], size=(2, n))
    goals = g.uniform(-2.4, 2.4, 16)
    routes = np.array(list(product([1.0, 1.7], repeat=2)))
    results = {}
    for kind in ("fixed", "coarse", "mixed"):
        trials = []
        for goal in goals:

            def evaluate(gears, u):
                torque = gears[:, None, :] * u
                shift = 0.12 * (gears[:, 0] != gears[:, 1])[:, None]
                boost = 0.18 * (gears > 1).sum(1)[:, None]
                return score(torque, goal) + (u * u).sum(-1) + shift + boost

            choices = routes[:1] if kind == "fixed" else routes
            best = search(
                choices,
                BOUNDS,
                evaluate,
                points=3 if kind == "coarse" else 7,
                refinements=0 if kind == "coarse" else 2,
            )
            gear = choices[best.route]
            z = initial
            for u, e in zip(gear * best.command, shock, strict=True):
                z = z @ a["plant"][:, :2].T + u * a["plant"][:, 2] + a["bias"] + e
            miss = abs(z[:, 0] - goal)
            trials.append(
                dict(
                    goal=goal,
                    gear=gear,
                    command=best.command,
                    score=best.score,
                    miss=miss.mean(),
                    within=(miss <= 0.5).mean(),
                )
            )
        results[kind] = trials
    return results


def run(folder):
    _, initial = DEMO["window"](True)
    a = dict(initial)
    rows = []
    with TemporaryDirectory() as temp:
        paths = DEMO["bundles"](temp)

        def fresh():
            return RollingAgent.from_gaussian_bundles(*paths, tol=1e-5, seed=42)

        agent = fresh()
        for tick, (goal, applied, reading) in enumerate(TICKS):
            preview = {"target": [goal], "available": BOUNDS[1].tolist()}
            decision = agent.propose(preview)
            if tick == 1:
                path = Path(temp) / "pending.npz"
                agent.checkpoint(path)
                agent = fresh()
                agent.restore(path)
                repeat = agent.propose(preview)
                np.testing.assert_array_equal(repeat.command, decision.command)
                assert repeat.free_energy == decision.free_energy
            score, curves = terminal(a)
            graph = quadrature(a, goal, score)
            oracle = quadrature(a, goal)
            np.testing.assert_allclose(graph, oracle, atol=1e-8, rtol=0.0)
            native = [decision.command.item(), decision.free_energy]
            print(tick, native, graph, oracle, flush=True)
            gears = test_gears(a, score, tick)
            mean, _ = agent.observe(
                [applied], None if reading is None else [reading], tick=tick
            )
            q = agent.regime_belief
            a.update(
                start=q.means,
                spread=q.covariances,
                modes=q.probabilities,
                plant=agent.learnables.rollover("motor", "matrix"),
                bias=agent.learnables.rollover("motor", "offset"),
                process=agent.learnables.rollover("motor", "cov"),
            )
            rows.append(
                dict(
                    tick=tick,
                    goal=goal,
                    native=native,
                    graph=graph,
                    oracle=oracle,
                    applied=applied,
                    reading=reading,
                    posterior=mean,
                    nu=agent.learnables.params["motor"]["nu"],
                    gear_trials=gears,
                    curves=[asdict(c) for c in curves],
                )
            )
    write(folder, "robot", dict(rows=rows))


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    run(sys.argv[1])
