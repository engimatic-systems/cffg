"""Eliminate the live goal parent independently of the message schedule."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cffg import Engine, compile_template
from cffg.core import BlobRef, FactorSpec, VariableSpec
from cffg.compiled import NEG
from test_goal_lowering import chain
from test_hybrid_gfe import _prior_template, _probe_template


def explicit(t):
    bead, = t.constraints
    t.constraints = [replace(bead, detail=(*bead.detail, ("goal_mode", "explicit")))]


def run(t, arrays, schedule="auto"):
    engine = Engine(compile_template(t, arrays=arrays), schedule=schedule)
    state = engine.run(engine.init_state(), 80, tol=1e-9).require_converged()
    return engine, state, float(engine.bfe(state))


@pytest.mark.parametrize("kind", ["categorical", "prior", "linear"])
def test_terminal_elimination(kind):
    if kind == "categorical":
        t, arrays = chain()
    elif kind == "prior":
        t, arrays = _prior_template()
    else:
        _, t, arrays = _probe_template()
    _, _, expected = run(t, arrays)
    explicit(t)
    engine, state, actual = run(t, arrays)
    assert not engine.arena.gfe_x_edges
    np.testing.assert_allclose(actual, expected, atol=1e-8)
    assert np.isfinite(engine.fe_breakdown(state).total)


def discrete_parent():
    t, arrays = chain()
    t.variables["g"] = VariableSpec("g", 2)
    t.factors["target"] = FactorSpec("target", "categorical", {"out": "g"}, param_blobs={"statistic": "a"})
    t.factors["relation"] = FactorSpec("relation", "matrix_cat", {"out": "y", "in": "g"}, param_blobs={"matrix": "C"})
    arrays.update(a=np.array([.25, .75]), C=np.array([[.9, .3], [.1, .7]]))
    t.blobs.update({k: BlobRef(k, k+".npy") for k in ("a", "C")})
    return t, arrays


@pytest.mark.parametrize("schedule", ["auto", "flood"])
def test_discrete_parent(schedule):
    t, arrays = discrete_parent()
    engine, state, score = run(t, arrays, schedule)
    c = arrays["C"] @ arrays["a"]
    root = np.sqrt(c*arrays["d"])
    q = root/root.sum()
    marginals = engine.marginals(state)
    np.testing.assert_allclose(marginals["u"], q, atol=1e-8)
    np.testing.assert_allclose(marginals["y"], q, atol=1e-8)
    np.testing.assert_allclose(marginals["g"], arrays["a"]*(arrays["C"].T @ (q/c)), atol=1e-8)
    np.testing.assert_allclose(score, -2*np.log(root.sum()), atol=1e-8)


def gaussian_parent():
    t, arrays = _prior_template()
    t.variables["g"] = VariableSpec("g", dim=1)
    t.factors["goal"] = replace(t.factors["goal"], edges={"out": "g"})
    t.factors["relation"] = FactorSpec("relation", "gaussian_linear", {"in": "g", "out": "x"},
                                      param_blobs={"matrix": "B", "offset": "b", "cov": "R"})
    arrays.update(mean=np.array([[-2.], [2.]]), noise=np.ones((2, 1, 1)),
                  goal_cov=np.eye(1), B=np.eye(1), b=np.zeros(1), R=np.eye(1))
    t.blobs.update({k: BlobRef(k, k+".npy") for k in ("B", "b", "R")})
    return t, arrays


@pytest.mark.parametrize("schedule", ["auto", "flood"])
def test_signed_message_to_uncertain_goal(schedule):
    t, arrays = gaussian_parent()
    engine, state, score = run(t, arrays, schedule)
    moments = engine.gaussian_marginals(state)
    np.testing.assert_allclose(moments["g"][1], [[1.75]], atol=1e-8)
    np.testing.assert_allclose(moments["x"][1], [[5.]], atol=1e-8)
    np.testing.assert_allclose(score, .5*np.log(4*np.pi) + 1.25 - .63272019, atol=1e-8)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_sparse_and_vacuous_face(dtype):
    from cffg.interior_gfe import evaluate

    d = jnp.zeros((3, 20), dtype)
    c = d.at[0, 1:].set(NEG).at[1, :5].set(-jnp.inf)
    result = jax.jit(evaluate)(d, jnp.stack([jnp.eye(20, dtype=dtype)]*3), d, c)
    np.testing.assert_array_equal(result.status, 0)
    np.testing.assert_array_equal(result.outgoing[0, 1:], dtype(NEG))
    np.testing.assert_array_equal(result.latent[1, :5], dtype(NEG))
    assert np.isfinite(result.structural).all()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_permuted_members_vary_live_goal_and_selector_feedback(dtype):
    from scipy.optimize import brentq
    from scipy.special import expit
    from cffg.colony import Colony
    from test_gaussian_softplus import integral

    with jax.enable_x64(dtype is np.float64):
        colony = Colony()
        parents = {}
        for position in [-.6, 0., .6]:
            t, arrays = gaussian_parent()
            arrays["goal_mean"] = np.array([position])
            parents[colony.spawn(t, arrays)] = position
        colony.instances = {k: colony.instances[k] for k in reversed(parents)}
        tol = 128*np.finfo(dtype).eps
        for key, result in colony.run(80, tol=max(tol, 1e-9)).items():
            state = result.require_converged()
            engine = colony.engines[colony.instances[key].key]
            v = parents[key]
            logit = brentq(lambda l: 2*l + 2*v + integral(-l-8, 16) - integral(l-8, 16), -5, 5)
            p = expit(logit)
            mean = 2 - 4*p
            variance = 5 - mean**2
            h = -p*np.log(p) - (1-p)*np.log1p(-p)
            mi = h - p*integral(-logit-8, 16) - (1-p)*integral(logit-8, 16)
            risk = .5*np.log(4*np.pi) + .25*(5 - 2*v*mean + v*v)
            atol = max(2e-8, 8*tol)
            np.testing.assert_allclose(engine.marginals(state)["s"], [p, 1-p], atol=atol)
            g, cov = engine.gaussian_marginals(state)["g"]
            np.testing.assert_allclose(g, [(mean + v)/2], atol=atol)
            np.testing.assert_allclose(cov, [[.5 + .25*variance]], atol=atol)
            np.testing.assert_allclose(engine.bfe(state), risk - mi + np.log(2) - h, atol=atol)
            report = engine.fe_breakdown(state)
            assert {e.owner_name for e in report.entries if e.owner_kind == "edge_entropy"} >= {"g", "x"}


def test_rank_deficient_signed_cavity_combines_to_proper_prediction():
    from cffg.hybrid_gfe import prior_update

    eta = jnp.zeros((1, 2))
    precision = jnp.diag(jnp.array([-1., 0.]))[None]
    means = jnp.zeros((1, 20, 2))
    noise = jnp.broadcast_to(jnp.eye(2), (1, 20, 2, 2))
    _, _, outgoing, _, status = jax.jit(
        lambda: prior_update(jnp.zeros((1, 20)), means, noise, eta, precision, interior=True)
    )()
    np.testing.assert_array_equal(status, 0)
    np.testing.assert_allclose(outgoing + precision, jnp.eye(2)[None])
