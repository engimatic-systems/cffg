"""One-shot rendezvous after a target disappears into a bank of fog."""

from dataclasses import asdict
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import softmax, ndtr

from .sensors import camera, rng, train, write
from .bank import Bank, reduce_bank
from .recognition import observe_class
from .search import marginal, response, search

GATES = np.array([-3.0, 3.0])
RANGE_SD = 2.1
WIDTH = 0.45
SPREAD = 0.35


def histories(prob, k):
    """Each steering history can arrive under either current."""
    p = jnp.array([1.0 - prob, prob])
    w = jnp.log(jnp.tile(p, 2) / 2)
    x = jnp.tile(jnp.array(GATES), 2)
    return reduce_bank(
        Bank(w, jnp.array([0, 0, 1, 1]), x[:, None], jnp.full((4, 1, 1), SPREAD**2)), k
    )


def infer(east, fix, k):
    batch = jax.jit(jax.vmap(lambda p: histories(p, k)))(jnp.asarray(east))
    if not np.asarray(batch.valid).all():
        raise ArithmeticError("invalid compression")
    w, mode, m, v = map(np.asarray, batch.bank)
    # The fix arrives before the last half-meter of drift.
    m, v = m[:, :, 0], v[:, :, 0, 0]
    s = RANGE_SD**2
    posterior = softmax(
        w - 0.5 * (np.log(v + s) + (fix[:, None] - m) ** 2 / (v + s)), axis=1
    )
    return (
        posterior,
        (m * s + v * fix[:, None]) / (v + s) + (2 * mode - 1) * 0.5,
        v * s / (v + s),
    )


def plan(worlds, curve, trim=True, hit=False):
    weight, m, v = worlds
    scale = np.sqrt(v + WIDTH**2)

    def score(route, u):
        residual = route[:, None, None] + u - m
        if hit:
            d = np.abs(residual)
            # Subtract CDFs on the left tail to avoid 1 - 1 cancellation.
            return -(
                (ndtr((WIDTH - d) / np.sqrt(v)) - ndtr((-WIDTH - d) / np.sqrt(v)))
                @ weight
            )
        return marginal(curve(residual / scale) + np.log(scale), weight)

    limit = 0.9 if trim else 0.0
    return search(GATES, [[-limit, limit]], score)


def run(folder, seed=501):
    g = rng(seed)
    n = 2000
    side = g.permutation(np.arange(n) < n // 10)
    pos = GATES[side.astype(int)] + g.normal(0.0, SPREAD, n)
    drift = g.choice([-0.5, 0.5], n)
    fix = pos + g.normal(0.0, RANGE_SD, n)
    frames = camera(side, g.normal(size=(n, 2)))
    target = pos + drift
    # A finite telemetry alphabet lets every camera reading use a graph result.
    model = train()
    logit = model.logits(frames)[:, 1]
    labels = np.clip(np.rint(logit * 2), -12, 16).astype(int)
    live = [0.9, 0.1]
    prior_odds = np.log(0.9 / 0.1)

    def beliefs(correct):
        lookup = {}
        for code in np.unique(labels):
            site = np.array([0.0, code / 2 - (prior_odds if correct else 0)])
            lookup[code] = observe_class(live, site).belief[1]
        return np.array([lookup[i] for i in labels])

    corrected, naive = beliefs(True), beliefs(False)
    curve = response(1.0)
    outputs = {}
    arms = [
        ("mixed", corrected, 4, True),
        ("early", corrected, 2, True),
        ("naive", naive, 4, True),
        ("fixed", corrected, 4, False),
    ]
    if seed != 501:
        arms += [("hit", corrected, 4, True)]
    for name, p, k, trim in arms:
        w, m, v = infer(p, fix, k)
        goals = [
            plan(row, curve, trim, hit=name == "hit")
            for row in zip(w, m, v, strict=True)
        ]
        aim = np.array([GATES[z.route] + z.command[0] for z in goals])
        miss = abs(aim - target)
        outputs[name] = dict(
            aim=aim,
            miss=miss,
            success=miss <= WIDTH,
            within=np.mean(miss <= WIDTH),
            mae=miss.mean(),
            gate=np.mean((aim > 0) == side),
            mean=(w * m).sum(1),
            weights=w,
            locations=m,
            variances=v,
        )
        print(name, outputs[name]["within"], outputs[name]["mae"], flush=True)
    # Paired, stratified bootstrap preserves the specified 90/10 mix.
    bootstrap = rng(seed + 1)
    gaps = {}
    baseline = "mixed" if seed == 501 else "hit"
    for name in outputs:
        if name == baseline:
            continue
        d = outputs[baseline]["success"].astype(int) - outputs[name]["success"]
        gain = outputs[name]["miss"] - outputs[baseline]["miss"]
        distance = (
            sum(
                bootstrap.choice(
                    gain[side == s], size=(2000, int(np.sum(side == s)))
                ).sum(1)
                for s in (False, True)
            )
            / n
        )
        draws = (
            sum(
                bootstrap.choice(d[side == s], size=(2000, int(np.sum(side == s)))).sum(
                    1
                )
                for s in (False, True)
            )
            / n
        )
        gaps[name] = dict(
            distance=np.quantile(distance, [0.025, 0.975]),
            lift=d.mean(),
            ci=np.quantile(draws, [0.025, 0.975]),
            wins=(d > 0).sum(),
            losses=(d < 0).sum(),
        )
    write(
        folder,
        "rescue" if seed == 501 else "holdout",
        dict(
            n=n,
            seed=seed,
            side=side,
            code=labels,
            fix=fix,
            pos=pos,
            drift=drift,
            target=target,
            corrected=corrected,
            naive=naive,
            curve=asdict(curve),
            runs=outputs,
            gaps=gaps,
        ),
    )


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    run(sys.argv[1])
    run(sys.argv[1], 503)
