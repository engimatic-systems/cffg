"""Independent physical channel, support and differential checks for D05."""

from functools import partial
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import softmax

from cffg.kernels.ef import NEG
from cffg.kernels.predictive_discrete import possible, predictive_stats
from test_interior_gfe import pack, signed
from test_multiparent_gfe import FAMILIES


def data(family, widths, levels, dtype, seed=14):
    rng = np.random.default_rng(seed)
    def draw(*shape):
        return rng.normal(size=shape).astype(dtype)

    c, e = pack(softmax(draw(levels, 2), axis=0), softmax(draw(2)))
    bias, weights = draw(levels), draw(levels, sum(widths))
    if family == "noisy_max":
        leak, causes = pack(softmax(bias), softmax(weights, axis=0))
        params = dict(leak=leak, causes=causes)
    else:
        params = dict(bias=jnp.asarray(bias), weights=jnp.asarray(weights))
    d = np.full((len(widths), max(widths)), NEG, dtype=dtype)
    for row, k in zip(d, widths, strict=True):
        row[:k] = np.log(softmax(draw(k)))
    return jnp.asarray(d), params, c, e


def columns(params, widths):
    for x in product(*map(range, widths)):
        ids = np.asarray(x) + np.cumsum((0, *widths[:-1]))
        if "leak" in params:
            pmfs = np.c_[np.exp(params["leak"]), np.exp(params["causes"])[:, ids]]
            cdf = pmfs.cumsum(0).prod(1)
            yield np.diff(cdf, prepend=0.)
        else:
            yield softmax(np.asarray(params["bias"]) + np.asarray(params["weights"])[:, ids].sum(1))


@pytest.mark.parametrize("family", FAMILIES)
def test_stationary_envelope_and_derivative_include_all_inputs(family):
    widths = (2, 3, 4)
    d, params, c, e = data(family, widths, 4, np.float64)

    def energy(x):
        result = predictive_stats(x, params, c, e, widths)
        q = result.solve.solution
        return result.terms.sum() - (q*x).sum() - result.parent @ e, result

    (_, r), grad = jax.jit(jax.value_and_grad(energy, has_aux=True))(d)
    assert r.solve.status == 0
    np.testing.assert_allclose(grad, -r.solve.solution, atol=1.e-10)
    # Construct the complete tilted joint independently from the two
    # neighboring beliefs. Its entropy includes all parent dependence.
    a = np.stack(list(columns(params, widths)), axis=1)
    h = -(a*np.log(a)).sum(0)
    scores = a.T @ (c @ r.parent - r.prediction) - h
    prior = np.array([sum(d[i, x] for i, x in enumerate(row)) for row in product(*map(range, widths))])
    z = softmax(prior + scores)
    np.testing.assert_allclose(a @ z, np.exp(r.prediction), atol=1.e-10)
    np.testing.assert_allclose(r.terms, signed(z, np.asarray(r.parent), a, np.exp(c)), atol=1.e-10)

    def forecast(x):
        return jnp.exp(predictive_stats(x, params, c, e, widths).prediction[0])
    step = np.cbrt(np.finfo(float).eps)
    direction = jnp.where(d == NEG, 0., np.random.default_rng(8).normal(size=d.shape))
    response = jax.jit(jax.grad(forecast))(d)
    difference = (forecast(d+step*direction)-forecast(d-step*direction))/(2*step)
    np.testing.assert_allclose((response*direction).sum(), difference, atol=1.e-8)


def test_sparse_noisy_max_threshold_feasibility_against_boolean_enumeration():
    rng = np.random.default_rng(23)
    widths = (2, 3, 4)
    n, levels = 512, 5
    active = [rng.random((n, k)) < .6 for k in widths]
    allowed = rng.random((n, levels, 3)) < .55
    supported = rng.random((n, levels, 1+sum(widths))) < .2
    supported[np.arange(n)[:, None], rng.integers(levels, size=(n, 1+sum(widths))),
              np.arange(1+sum(widths))] = True
    raw = np.where(supported, 0., NEG)
    params = {"leak": raw[:, :, 0], "causes": raw[:, :, 1:]}
    any_ok = np.zeros(n, bool)
    all_ok = np.zeros(n, bool)
    for x in product(*map(range, widths)):
        row = np.all([a[:, i] for i, a in zip(x, active, strict=True)], axis=0)
        chosen = np.r_[0, np.asarray(x) + np.cumsum((1, *widths[:-1]))]
        masks = supported[:, :, chosen]
        reachable = masks.any(2) & (masks.cumsum(1)>0).all(2)
        any_ok |= row & (reachable[..., None] & allowed).any((1, 2))
        all_ok |= row & (~reachable[..., None] | allowed).all(1).any(1)
    assert 0 < all_ok.sum() < any_ok.sum() < n
    for mode, expected in [(True, any_ok), (False, all_ok)]:
        check = partial(possible, model_only=mode)
        np.testing.assert_array_equal(check(active, params, allowed, xp=np), expected)
        np.testing.assert_array_equal(jax.jit(check)(active, params, allowed), expected)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_padded_vacuous_cavities_exact_zeros_and_diagnostics(family, dtype):
    with jax.enable_x64(dtype is np.float64):
        widths = (2, 5, 3)
        d, params, c, e = data(family, widths, 6, dtype)
        d = jnp.zeros_like(d).at[2, 1].set(NEG)
        e = jnp.zeros_like(e)
        c = jnp.full_like(c, -np.log(len(c)))
        solve = jax.jit(partial(predictive_stats, widths=widths), static_argnames=("max_iters",))
        normal = solve(d, params, c, e)
        assert normal.solve.status == 0
        q = np.asarray(normal.solve.solution)
        assert q[2, 1] == 0.
        assert q[0, 2:].sum() == q[2, 3:].sum() == 0.
        np.testing.assert_allclose(q.sum(1), 1., atol=1.e-5)
        assert np.isfinite(normal.terms).all()
        failed = solve(d, params, c, e, max_iters=0)
        assert failed.solve.status == 1 and failed.solve.residual > 0
        invalid = solve(d.at[1, 0].set(jnp.nan), params, c, e)
        assert invalid.solve.status == 2
        impossible = solve(d.at[1].set(NEG), params, c, e)
        assert not impossible.feasible and impossible.solve.status == 0


@pytest.mark.slow
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_streamed_channel_workspace(family, dtype):
    with jax.enable_x64(dtype is np.float64):
        for count in (2, 8, 16):
            widths = (2,)*count
            d, params, c, e = data(family, widths, 64, dtype)
            inputs = d, params, c[:, :1], e[:1]
            compute = jax.jit(partial(predictive_stats, widths=widths)).lower(*inputs).compile()
            result = jax.block_until_ready(compute(*inputs))
            assert result.solve.status == 0
            assert np.isfinite(result.terms).all()
            np.testing.assert_allclose(result.solve.solution.sum(1), 1., atol=5.e-5)
            temp = compute.memory_analysis().temp_size_in_bytes
            dense = 64 * (2**count) * np.dtype(dtype).itemsize
            print(family, dtype.__name__, count, temp, dense)
            if count == 16:
                assert temp < dense//4



@pytest.mark.parametrize("family", FAMILIES)
def test_two_compact_readers_pool_one_learned_preference(family):
    from cffg import Engine
    from cffg.core import FactorSpec, VariableSpec, BlobRef
    from test_goal_hyperprior import _arrays, _model

    t = _model(slices=2)
    a = _arrays()
    dense = Engine.from_template(t, arrays=a)
    a["extra"] = np.array([.25, .75])
    if family == "noisy_max":
        leak = np.array([1., 0., 0.])
        a.update(leak=leak, causes=np.column_stack((a["A"], leak, leak)))
        keys = ("leak", "causes")
    else:
        a.update(bias=np.zeros(3), weights=np.column_stack((np.log(a["A"]), np.zeros((3, 2)))))
        keys = ("bias", "weights")
    for i in range(2):
        name, prior, extra = f"obs{i}", f"aux{i}", f"extra{i}"
        t.variables[extra] = VariableSpec(extra, 2)
        t.factors[prior] = FactorSpec(prior, "categorical", {"out": extra}, param_blobs={"statistic": "extra"})
        t.factors[name] = FactorSpec(name, family, {"out": f"x{i}", "x0": f"z{i}", "x1": extra},
                                     param_blobs={k: k for k in keys})
    del a["A"]
    t.blobs = {k: BlobRef(k, k+".npy") for k in a}
    compact = Engine.from_template(t, arrays=a, reserve=True)

    def solve(engine):
        state = engine.run(engine.init_state(), 80, tol=1.e-10).require_converged()
        priors = engine.goal_prior_updates(state)
        assert set(priors) == {"Cc"}
        np.testing.assert_allclose(priors["Cc"].sum(), a["Cc"].sum()+2)
        return np.r_[engine.bfe(state), priors["Cc"], engine.marginals(state)["z0"]]

    np.testing.assert_allclose(solve(compact), solve(dense), atol=1.e-8)
