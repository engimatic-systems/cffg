"""Scalar conjugate continuation against a single equivalent graph."""

import jax
import numpy as np
import pytest

from cffg import Engine, compile_template, load_bundle, save_bundle
from cffg.core import LearnableSpec
from cffg.vm.learn import Learnables
from cffg.vm.runtime_types import _replace
from test_ef_engine import beta_bernoulli, gamma_poisson
from test_gauss_vmp import gamma_gauss_prec


def model(t, arrays):
    family = t.factors["prior"].type
    t.learnables["scalar"] = LearnableSpec("scalar", family, ("a0", "b0"))
    engine = Engine(compile_template(t, arrays=arrays))
    return engine, Learnables(engine)


def solve(engine, data, learning):
    initial = engine.bind_data(engine.init_state(), data)
    state = _replace(initial, params=learning.write(engine, initial.params))
    result = engine.run(state, 100, tol=1e-6)
    result.require_converged()
    learning.accumulate(engine, result)
    return next(iter(engine.ef_marginals(result.state).values())).params


@pytest.mark.parametrize("factory,port,counts", [
    (gamma_poisson, "count", [0, None, 0, 100, 0]),
    (beta_bernoulli, "flip", [0, None, 0, 1, 1]),
])
@pytest.mark.parametrize("x64", [False, True])
def test_scalar_resume(tmp_path, factory, port, counts, x64):
    with jax.enable_x64(x64):
        t, arrays = factory(1)
        engine, learning = model(t, arrays)
        data = counts * 2
        for tick, value in enumerate(data):
            if tick == 5:
                save_bundle(tmp_path / "scalar.cffgz", t, arrays, learnables=learning)
                learning = load_bundle(tmp_path / "scalar.cffgz").learnables
            posterior = solve(engine, {port + "0": value}, learning)
            np.testing.assert_allclose(list(learning.params["scalar"].values()), posterior)
        joint, batch = model(*factory(len(data)))
        expected = solve(joint, {f"{port}{i}": x for i, x in enumerate(data)}, batch)
        np.testing.assert_allclose(posterior, expected)
        np.testing.assert_allclose(learning.expected("scalar"), batch.expected("scalar"))
        np.testing.assert_allclose(solve(engine, {port + "0": None}, learning), expected)


@pytest.mark.parametrize("x64", [True, False])
def test_precision_uses_full_expected_residual(tmp_path, x64):
    with jax.enable_x64(x64):
        t, arrays = gamma_gauss_prec(10, xs=np.arange(10), m=1., xcov=.25)
        engine, learning = model(t, arrays)
        result = engine.run(engine.init_state(), 100, tol=1e-6)
        learning.accumulate(engine, result)
        moments = engine.gaussian_marginals(result.require_converged())
        rate = 1.5 + .5 * sum(((m - 1)**2 + c).item() for m, c in moments.values())
        save_bundle(tmp_path / "precision.cffgz", t, arrays, learnables=learning)
        restored = load_bundle(tmp_path / "precision.cffgz").learnables
        np.testing.assert_allclose(restored.expected("scalar"), 7 / rate, rtol=2e-5)
        np.testing.assert_allclose(solve(engine, {}, restored), solve(engine, {}, learning))
