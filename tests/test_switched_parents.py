"""Independent regression posteriors and nuisance-volume oracles for D3.8."""

from dataclasses import replace

import jax
import numpy as np
import pytest
from scipy.special import logsumexp, softmax
from scipy.stats import norm

from cffg import Engine, RunStatus, load_bundle, save_bundle
from cffg.agents.colony import Colony
from cffg.core import (
    ConstraintKind, ConstraintSpec, FactorAxisMap, LearnableSpec, ModelError, PlateSpec,
    PortRole, PortSpec, Template, VariableSpec, validate,
)
from cffg.kernels import conj
from cffg.vm.learn import Learnables
from test_multiparent_gaussian import factor


def regression(widths, pins=(), *, probs=(.6, .4), learn=False, order=None):
    t, arrays = Template("regression"), {}
    t.variables["y"] = VariableSpec("y", dim=1)
    t.variables["s"] = VariableSpec("s", 2)
    factor(t, arrays, "mode", "categorical", {"out": "s"}, statistic=probs)
    data = {"y": np.array([1.25])}
    t.ports["y"] = PortSpec("y", "y", PortRole.DATA)
    blocks = []
    for i, d in enumerate(widths):
        name = f"v{i}"
        t.variables[name] = VariableSpec(name, dim=d)
        if i in pins:
            t.ports[name] = PortSpec(name, name, PortRole.DATA)
            data[name] = np.arange(d) + .25
        else:
            factor(t, arrays, f"p{i}", "gaussian", {"out": name}, mean=np.zeros(d), cov=np.eye(d))
        # Different signs and scales but identical row spaces at each target.
        blocks.append(np.array([1., -2. if i % 2 == 0 else .5])[:, None, None]
                      * (1 + np.arange(d))[None, None, :] / (i + 1))
    order = tuple(range(len(widths))) if order is None else order
    factor(t, arrays, "f", "gaussian_switched_affine",
           {"selector": "s", "out": "y", **{f"x{i}": f"v{j}" for i, j in enumerate(order)}},
           matrix=np.concatenate([blocks[i] for i in order], -1),
           offset=[[.15], [-.25]], cov=[[[.8]], [[1.1]]])
    if learn:
        t.learnables["reg"] = LearnableSpec("reg", "component_mniw",
                                           ("f/matrix", "f/offset", "f/cov"), ("f",))
    return t, arrays, data


def reference(widths, arrays, data):
    # Condition the full regression with the rank-one covariance update.
    m = np.concatenate([data.get(f"v{i}", np.zeros(w)) for i, w in enumerate(widths)])
    v = np.diag(np.repeat([float(f"v{i}" not in data) for i in range(len(widths))], widths))
    a = arrays["f/matrix"][:, 0]
    residual = data["y"].item() - arrays["f/offset"][:, 0] - a @ m
    var = arrays["f/cov"][:, 0, 0] + ((a @ v) * a).sum(-1)
    logs = norm.logpdf(residual, scale=np.sqrt(var)) + np.log(arrays["mode/statistic"])
    means = m + (residual / var)[:, None] * (a @ v)
    covs = v - (a @ v)[:, :, None] * (a @ v)[:, None, :] / var[:, None, None]
    # Project the extrinsic likelihood to v0 before the unit prior. Its
    # relative mode masses carry the Jacobian of each slope.
    w = arrays["mode/statistic"] / np.abs(a[:, 0])
    w = w / w.sum()
    backward = residual / a[:, 0]
    mean = w @ backward
    spread = w @ ((var - a[:, 0]**2) / a[:, 0]**2 + (backward - mean)**2)
    return softmax(logs), -logsumexp(logs), means, covs, (mean / (1 + spread), spread / (1 + spread))


@pytest.mark.parametrize("widths,pins,x64", [
    ((1,), (), True), ((1, 2, 1), (), False), ((1, 2, 1), (1,), True), ((1, 2, 1), (1, 2), False),
])
def test_ordered_regression(widths, pins, x64, tmp_path):
    with jax.enable_x64(x64):
        t, a, data = regression(widths, pins, learn=True)
        d = sum(widths)
        priors = tuple(conj.MNIW(np.zeros((1, d+1)), np.eye(d+1), np.eye(1), 4.) for _ in range(2))
        e = Engine.from_template(t, arrays=a, schedule="auto" if x64 else "flood", reserve=not x64)
        learner = Learnables(e, priors={"reg": priors})
        save_bundle(tmp_path / "r.cffgz", t, a, learnables=learner)
        assert load_bundle(tmp_path / "r.cffgz").template.factors["f"].edges == t.factors["f"].edges
        rho, cost, means, covs, bp = reference(widths, a, data)
        tol = 3e-9 if x64 else 1e-4
        initial = e.bind_data(e.init_state(), data)
        result = e.run(initial, 32, tol=tol / 4)
        state = result.require_converged()
        exact = e.condition_discrete(initial, max_assignments=2)
        assert exact.status is RunStatus.CONVERGED, exact.reason
        assert exact.free_energy == pytest.approx(cost, abs=tol)
        np.testing.assert_allclose(exact.discrete_marginals["s"], rho, atol=tol)
        np.testing.assert_allclose(e.marginals(state)["s"], rho, atol=tol)
        np.testing.assert_allclose(e.gaussian_marginal(state, "v0")[0], bp[0], atol=tol)
        np.testing.assert_allclose(e.gaussian_marginal(state, "v0")[1], bp[1], atol=tol)
        np.testing.assert_allclose(exact.gaussian_marginals["v0"][0], rho @ means[:, 0], atol=tol)
        stats = e.gaussian_node_stats(state, centered=True)["f"]
        np.testing.assert_allclose(stats["mean"][:, 1:], means, atol=tol)
        np.testing.assert_allclose(stats["cov_xx"], covs, atol=tol)
        np.testing.assert_allclose(stats["responsibility"], rho, atol=tol)
        assert e.fe_breakdown(state).total == pytest.approx(e.bfe(state), abs=tol)

        learner.accumulate(e, result)
        post = learner.params["reg"]
        for i, prob in enumerate(rho):
            x = np.r_[means[i], 1]
            xx = np.outer(x, x) + np.pad(covs[i], ((0, 1), (0, 1)))
            lam = np.eye(d+1) + prob * xx
            m = np.linalg.solve(lam, prob * data["y"] * x)
            psi = 1 + prob * data["y"]**2 - m @ lam @ m
            np.testing.assert_allclose(post["lam"][i], lam, atol=tol)
            np.testing.assert_allclose(post["m"][i, 0], m, atol=tol)
            np.testing.assert_allclose(post["psi"][i, 0], psi, atol=tol)
            np.testing.assert_allclose(post["nu"][i], 4 + prob, atol=tol)


def test_flat_parent_changes_the_integrated_mode_volume_and_zero_modes_are_inert():
    # Integrating the second axis over a flat nuisance supplies 1/s. Omitting
    # that factor gives 1/2 instead of 2/3 in the likelihood to v0.
    t, a, data = regression((1, 1, 1), (1, 2))
    t.variables["y"] = VariableSpec("y", dim=2)
    a["f/matrix"] = np.array([[[1., 0., s-1], [0., s, 0.]] for s in (1., 2.)])
    a["f/offset"] = np.zeros((2, 2))
    a["f/cov"] = np.array([np.eye(2)] * 2)
    a["mode/statistic"] = np.array([.5, .5])
    data.update(y=np.array([2., 0.]), v1=None, v2=np.ones(1))
    e = Engine.from_template(t, arrays=a)

    def solve(arrays):
        engine = Engine.from_template(t, arrays=arrays)
        st = engine.bind_data(engine.init_state(), data)
        return engine.run(st, 32, tol=1e-9)

    state = solve(a).require_converged()
    p, q = e.marginals(state)["s"]
    assert p / q == pytest.approx(2 * np.exp(-.75))
    mean, cov = e.gaussian_marginal(state, "v0")
    np.testing.assert_allclose(mean, .75)
    np.testing.assert_allclose(cov, .55)
    # A genuinely unconstrained active coordinate is improper. An identical
    # zero-weight component has no vote on the joint precision.
    a["f/matrix"][1, 1, 1] = 0.
    assert solve(a).status is RunStatus.DIVERGED
    a["mode/statistic"] = np.array([1., 0.])
    state = solve(a).require_converged()
    np.testing.assert_array_equal(e.marginals(state)["s"], [1., 0.])
    np.testing.assert_allclose(e.gaussian_marginal(state, "v0")[0], 1.)


def test_variadic_validation_axis_edits_and_unsupported_direct_substitution():
    from cffg.kernels.packing import CompileError

    t, a, _ = regression((1, 2, 1))
    changed = FactorAxisMap(t).permute("v1", [1, 0], a)
    np.testing.assert_array_equal(changed.arrays["f/matrix"], a["f/matrix"][..., [0, 2, 1, 3]])
    t.factors["f"].edges["x3"] = t.factors["f"].edges.pop("x2")
    with pytest.raises(ModelError, match="contiguous"):
        validate(t)
    t, a, _ = regression((1,))
    t.constraints.append(ConstraintSpec(ConstraintKind.P_SUBSTITUTION, "f", (("substituted_role", "out"),)))
    with pytest.raises((CompileError, ModelError), match="substitution"):
        Engine.from_template(t, arrays=a)


@pytest.mark.parametrize("n", [1, 3])
def test_incompatible_live_parent_subspaces_fail_by_name(n):
    t, a, data = regression((2,) + (1,) * (n-1), tuple(range(1, n)))
    a["f/matrix"][:, 0, :2] = np.eye(2)
    e = Engine.from_template(t, arrays=a)
    result = e.run(e.bind_data(e.init_state(), data), 30, tol=1e-8)
    assert result.status is RunStatus.UNSUPPORTED
    assert result.failure.factor == "f" and result.failure.reason == "dropped_information"


def test_permuted_parents_and_two_pinned_blocks_in_a_padded_colony():
    widths = (1, 2, 1)
    _, a, data = regression(widths, (1, 2))
    expected = reference(widths, a, data)
    t, arrays, readings = regression(widths, (1, 2), order=(2, 0, 1))
    bank = Template("replicas", plates={"p": PlateSpec(t, (2,))})
    batch = Colony(reserve=True, schedule="flood")
    samples = {f"p/{i}/{name}": value for i in range(2) for name, value in readings.items()}
    ids = [batch.spawn(bank, arrays, observations=samples) for _ in range(2)]
    results = batch.run(24, tol=1e-8)
    for key in ids:
        results[key].require_converged()
        for i in range(2):
            np.testing.assert_allclose(batch.marginals(key)[f"p/{i}/s"], expected[0], atol=1e-8)
            mean, cov = batch.gaussian_marginals(key)[f"p/{i}/v0"]
            np.testing.assert_allclose(mean, expected[-1][0], atol=1e-8)
            np.testing.assert_allclose(cov, expected[-1][1], atol=1e-8)


def test_twelve_inputs_and_two_data_rows_share_one_affine_law():
    widths = (1,) * 12
    t, a, data = regression(widths, (8, 11))
    rho, cost, means, covs, bp = reference(widths, a, data)
    engine = Engine.from_template(t, arrays=a)
    state = engine.run(engine.bind_data(engine.init_state(), data), 32, tol=1e-8).require_converged()
    np.testing.assert_allclose(engine.marginals(state)["s"], rho, atol=1e-8)
    np.testing.assert_allclose(engine.gaussian_marginal(state, "v0")[0], bp[0], atol=1e-8)
    # Both the regular affine kernel and the switched conditional must use
    # the same order past x9. Check substitution against the first mode.
    del t.variables["s"], t.factors["mode"]
    f = t.factors["f"]
    t.factors["f"] = replace(f, type="gaussian_affine", edges={k: v for k, v in f.edges.items()
                                                             if k != "selector"})
    a = {key: val[0] if key.startswith("f/") else val for key, val in a.items()}
    plain = Engine.from_template(t, arrays=a)
    solved = plain.run(plain.bind_data(plain.init_state(), data), 32, tol=1e-8).require_converged()
    np.testing.assert_allclose(plain.gaussian_marginal(solved, "v0")[0], means[0, 0], atol=1e-8)
    stats = plain.gaussian_node_stats(solved, centered=True)["f"]
    np.testing.assert_allclose(stats["cov_xx"], covs[0], atol=1e-8)
    np.testing.assert_allclose(stats["mean"][1:], means[0], atol=1e-8)


def test_large_observation_does_not_cancel_finite_mode_volume():
    import jax.numpy as jnp
    from cffg.kernels.switched_affine import project
    from cffg.vm.execution.parameters import MixtureParameters

    with jax.enable_x64(False):
        # Both modes can fit y exactly, so their relative masses are 2:1
        # independently of the noise and translation. The mean is 5y/6.
        params = MixtureParameters(jnp.array([[[[3.]], [[7.]]]]),
                                   jnp.array([[[[1.]], [[2.]]]]), jnp.zeros((1, 2, 1)))
        def mean(y):
            e, p, *_ = project((1, 1), 0, jnp.zeros((1, 2)), jnp.zeros((1, 2, 1)),
                                jnp.ones((1, 2, 1, 1)), params, jnp.array([[y]]), jnp.ones(1))
            return e[0, 1, 0] / p[0, 1, 0, 0]

        solve = jax.jit(jax.value_and_grad(mean))
        for y in (1., 1_000_000.):
            value, slope = solve(y)
            assert float(value) == pytest.approx(5*y/6, rel=2e-5)
            assert float(slope) == pytest.approx(5/6, rel=2e-5)


def test_partial_child_likelihood_has_finite_projected_tangents():
    import jax.numpy as jnp
    from cffg.kernels.switched_affine import project
    from cffg.vm.execution.parameters import MixtureParameters

    with jax.enable_x64(False):
        params = MixtureParameters(jnp.tile(jnp.eye(2), (1, 2, 1, 1)),
                                   jnp.array([[[[1., 0., 1.], [0., 1., 0.]],
                                               [[1., 0., -.6], [0., 1., 0.]]]]),
                                   jnp.zeros((1, 2, 2)))
        eta = jnp.array([[[2., 0.], [1., 2.], [1., 0.]]])

        def solve(z, logs):
            # The output constrains only the first coordinate. Differentiating
            # a null-space basis here can turn a finite slope into NaN.
            precision = jax.vmap(jnp.diag)(jnp.array([[z, 0.], [2., 2.], [3., 0.]]))
            e, p, *_ = project((2, 2, 1), None, logs, eta, precision[None], params, None, None)
            return e[0, 1, 0] + p[0, 2, 0, 0]

        slope = jax.jit(jax.grad(solve))
        for logs in (jnp.array([[0., -jnp.inf]]), jnp.zeros((1, 2))):
            delta = .003
            fd = (solve(2. + delta, logs) - solve(2. - delta, logs)) / (2*delta)
            np.testing.assert_allclose(slope(2., logs), fd, atol=2.e-4)


def test_extrinsic_selector_likelihood_survives_a_zero_incoming_mode():
    from cffg.kernels import mixg
    import jax.numpy as jnp

    h = jnp.ones((1, 1))
    j = jnp.ones((1, 1, 1))
    a = jnp.ones((1, 2, 1, 1))
    b = jnp.array([[[0.], [1.]]])
    # Output likelihood N(1,1), input N(0,1), unit noise. Both likelihoods
    # exist regardless of the incoming prior.
    row = mixg.mixlin_to_selector(h, j, h * 0., j, a, b, a, selector=jnp.array([[0., -jnp.inf]]))
    np.testing.assert_allclose(row, [[-1/6, 0.]])
