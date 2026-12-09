"""Block-Gaussian and independently integrated selector-effect authorities."""

from dataclasses import replace
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import block_diag
from scipy.stats import multivariate_normal, norm

from cffg import Engine, RunStatus, compile_template
from cffg.core.ir import BlobRef, FactorSpec, PortRole, PortSpec, Template, VariableSpec


def factor(t, a, name, kind, edges, **params):
    paths = {}
    for r, v in params.items():
        key = f"{name}/{r}"
        t.blobs[key] = BlobRef(key, key + ".npy")
        a[key] = np.asarray(v, dtype=float)
        paths[r] = key
    t.factors[name] = FactorSpec(name, kind, edges, param_blobs=paths)


def gaussian_tree():
    t, a = Template("affine tree"), {}
    dims = {"p": 2, "q": 1, "r": 2, "z": 2, "y": 2}
    t.variables.update({n: VariableSpec(n, dim=d) for n, d in dims.items()})
    for n in ["p", "q", "r"]:
        d = dims[n]
        factor(
            t,
            a,
            "prior_" + n,
            "gaussian",
            {"out": n},
            mean=np.arange(d) + 0.3,
            cov=0.8 * np.eye(d) + 0.1 * np.ones((d, d)),
        )
    factor(
        t,
        a,
        "z",
        "gaussian_affine",
        {"out": "z", "x0": "p", "x1": "q"},
        matrix=[[1, 0.2, 0.4], [0.1, 1.2, -0.3]],
        offset=[0.3, -0.2],
        cov=[[0.8, 0.15], [0.15, 0.6]],
    )
    factor(
        t,
        a,
        "y",
        "gaussian_affine",
        {"out": "y", "x0": "z", "x1": "r"},
        matrix=[[0.9, 0.2, -0.6, 0.4], [-0.3, 0.8, 0.2, 1.0]],
        offset=[-0.2, 0.5],
        cov=[[0.6, -0.1], [-0.1, 0.7]],
    )
    t.ports["data"] = PortSpec("data", "y", PortRole.DATA)
    return t, a


def joint_prior(a):
    mean = np.concatenate([a["prior_" + n + "/mean"] for n in "pqr"])
    cov = block_diag(*(a["prior_" + n + "/cov"] for n in "pqr"))
    for node, inputs in (("z", [0, 1, 2]), ("y", [5, 6, 3, 4])):
        matrix = np.zeros((2, len(mean)))
        matrix[:, inputs] = a[node + "/matrix"]
        mean = np.r_[mean, matrix @ mean + a[node + "/offset"]]
        cross = matrix @ cov
        cov = np.block([[cov, cross.T], [cross, matrix @ cross.T + a[node + "/cov"]]])
    return mean, cov


@pytest.mark.parametrize("x64", [True, False])
@pytest.mark.parametrize("schedule", ["auto", "flood"])
def test_multilayer_posterior_and_ledger(x64, schedule):
    t, a = gaussian_tree()
    mean, cov = joint_prior(a)
    y = np.array([0.3, 0.7])
    gain = np.linalg.solve(cov[-2:, -2:], cov[-2:, :-2]).T
    post = mean[:-2] + gain @ (y - mean[-2:])
    conditional = cov[:-2, :-2] - gain @ cov[-2:, :-2]
    with jax.enable_x64(x64):
        engine = Engine(compile_template(t, arrays=a), schedule=schedule)
        tol = 256 * np.finfo(np.float64 if x64 else np.float32).eps
        state = engine.bind_data(engine.init_state(), {"data": y})
        result = engine.run(state, 80, tol=tol)
        assert result.status is RunStatus.CONVERGED
        assert engine.bfe(result.state) == pytest.approx(
            -multivariate_normal.logpdf(y, mean[-2:], cov[-2:, -2:]), abs=tol
        )
        marginals = engine.gaussian_marginals(result.state)
        for n, sl in zip("pqrz", [slice(0, 2), slice(2, 3), slice(3, 5), slice(5, 7)], strict=True):
            m, v = marginals[n]
            np.testing.assert_allclose(m, post[sl], atol=tol, rtol=0)
            np.testing.assert_allclose(v, conditional[sl, sl], atol=tol, rtol=0)
        missing = engine.run(engine.bind_data(state, {"data": None}), 80, tol=tol)
        assert missing.status is RunStatus.CONVERGED and abs(engine.bfe(missing.state)) < tol


@pytest.mark.parametrize("x64", [True, False])
def test_vacuous_parent_only_erases_its_image(x64):
    from cffg.multiparent_gaussian import messages

    with jax.enable_x64(x64):
        p = dict(A=jnp.eye(2)[None], b=jnp.zeros((1, 2)), W=jnp.eye(2)[None])
        e = jnp.zeros((1, 3, 2)).at[0, 2, 0].set(4)
        l = jnp.zeros((1, 3, 2, 2)).at[0, 2, 0, 0].set(2)
        args = (p, (2, 1, 1), 0, jnp.array([[1.0, 3.0]]), jnp.array([True]))
        out = messages(e, l, *args)
        np.testing.assert_allclose(out[0][0][0], [0, 4 / 3], atol=1e-6)
        np.testing.assert_allclose(out[0][1][0], np.diag([0, 2 / 3]), atol=1e-6)
        np.testing.assert_allclose(out[2][0][0], [3.0], atol=1e-6)
        tilted = messages(e.at[0, 1, 0].set(0.3), l, *args)
        np.testing.assert_allclose(tilted[0][0][0], [0.3, 4 / 3], atol=1e-6)

        rotation = jnp.array([[0.8, -0.6], [0.6, 0.8]])
        rotated = messages(e, l, {**p, "A": rotation[None]}, *args[1:])
        expected = rotation @ jnp.diag(jnp.array([0.0, 2 / 3])) @ rotation.T
        np.testing.assert_allclose(rotated[0][1][0], expected, atol=2e-6)


def test_sixteen_64_dimensional_parents():
    t, a = Template("wide affine"), {}
    n, d = 16, 64
    t.variables["y"] = VariableSpec("y", dim=d)
    edges = {"out": "y"}
    for i in range(n):
        parent = f"x{i}"
        edges[parent] = parent
        t.variables[parent] = VariableSpec(parent, dim=d)
        factor(
            t, a, "prior" + parent, "gaussian", {"out": parent}, mean=np.full(d, i / n), cov=np.eye(d)
        )
    factor(
        t,
        a,
        "sum",
        "gaussian_affine",
        edges,
        matrix=np.tile(np.eye(d), (1, n)),
        offset=np.full(d, 0.5),
        cov=2 * np.eye(d),
    )
    t.ports["Y"] = PortSpec("Y", "y", PortRole.DATA)
    y = np.arange(d) * 0.01
    engine = Engine(compile_template(t, arrays=a))
    result = engine.run(engine.bind_data(engine.init_state(), {"Y": y}), 80, tol=1e-8)
    expected = -norm.logpdf(y, 0.5 + (n - 1) / 2, np.sqrt(n + 2)).sum()
    assert result.status is RunStatus.CONVERGED
    assert engine.bfe(result.state) == pytest.approx(expected, rel=1e-11)
