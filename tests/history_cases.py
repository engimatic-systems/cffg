"""Load the immutable D23 v1 fixtures into the public, outside-wheel oracle."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from oracles.history_reduction import Histories, Motion, Sensor, replay, summarize

FIXTURES = Path(__file__).with_name("fixtures")
INPUTS = json.loads((FIXTURES / "history-v1-inputs.json").read_text())
EXPECTED = json.loads((FIXTURES / "history-v1-expected.json").read_text())


def histories(p, mode, mean, cov, *, width, dtype):
    p, mean, cov = (jnp.asarray(x, dtype) for x in (p, mean, cov))
    extra = width-len(p)
    return Histories(jnp.pad(jnp.log(p), (0, extra), constant_values=-jnp.inf),
                     jnp.pad(jnp.asarray(mode, jnp.int32), (0, extra), constant_values=-1),
                     jnp.pad(mean, ((0, extra), (0, 0))),
                     jnp.pad(cov, ((0, extra), (0, 0), (0, 0))))


def scalar(p, mode, means, variance, width, dtype):
    return histories(p, mode, np.array(means)[:, None], np.full((len(p), 1, 1), variance),
                     width=width, dtype=dtype)


def direct(prior, readings, noise, modes):
    """Independent fixes of one prior. No motion or switch after conditioning."""
    dtype = prior.mean.dtype

    def empty(*shape):
        return jnp.empty((0, modes, *shape), dtype)

    dynamics = Motion(empty(1, 1), empty(1), empty(1, 1), empty(modes))
    sensor = Sensor(jnp.ones((1, 1), dtype), jnp.array([[noise]], dtype))
    values = jnp.asarray(readings, dtype)[:, None, None]
    return prior, dynamics, sensor, values, jnp.ones(values.shape[:2], bool)


def reversal(width, dtype):
    item = INPUTS["sweep"]
    prior = scalar(item["prior"], [0, 1], item["means"], item["variance"], width, dtype)
    values = jnp.asarray(item["readings"], dtype)[..., None]
    action = np.asarray(item["actions"][:-1])
    f, b, s = (np.asarray(item[key])[action] for key in ("scale", "drift", "sd"))

    def repeat(x):
        return jnp.asarray(np.tile(x[:, None, None, None], (1, 2, 1, 1)), dtype)

    motion = Motion(repeat(f), jnp.asarray(b[:, None, None] * np.array([[-1.], [1.]]), dtype),
                    repeat(s**2), jnp.log(jnp.tile(jnp.array(item["transition"], dtype),
                                                 (len(action), 1, 1))))
    sensor = Sensor(jnp.ones((1, 1), dtype), jnp.array([[item["sensor_variance"]]], dtype))
    return prior, motion, sensor, values, jnp.ones(values.shape[:2], bool)


def correlated(width, dtype):
    model = INPUTS["vector"]
    prior = histories(model["prior"], [0, 1], model["mean"], model["cov"], width=width, dtype=dtype)
    n = len(model["transition"])

    def repeated(key):
        x = jnp.asarray(model[key], dtype)
        return jnp.broadcast_to(x, (n, *x.shape))

    motion = Motion(repeated("matrix"), repeated("offset"), repeated("noise"),
                    jnp.log(jnp.array(model["transition"], dtype)))
    sensor = Sensor(jnp.asarray(model["sensor"], dtype), jnp.asarray(model["sensor_noise"], dtype))
    values = jnp.array([x if x is not None else [jnp.nan]*2 for x in model["readings"]], dtype)
    observed = jnp.array([x is not None for x in model["readings"]])
    return prior, motion, sensor, values, observed


members = jax.vmap(replay, in_axes=(None, None, None, 0, 0, None))


def sweep(prior, motion, sensor, values, observed, capacity):
    traces = members(prior, motion, sensor, values, observed, capacity)
    mass, count, mean, cov = summarize(traces.reductions.bank, 2)
    data = jnp.stack((jnp.exp(mass[..., 1]), mean[..., 0], cov[..., 0, 0],
                      traces.log_evidence), -1)
    return data, traces.reductions.status, count, traces.reductions.bound
