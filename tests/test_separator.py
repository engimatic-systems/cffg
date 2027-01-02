"""Exact hybrid conditioning against elimination, quadrature and switched Kalman smoothing."""

from math import fsum

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import logsumexp
from scipy.stats import norm

from cffg.core import BlobRef, FactorSpec, PortRole, PortSpec, Template, VariableSpec
from cffg.core.equality_tree import plan_equality_tree
from cffg.vm import csp
from cffg.vm.bundle import load_bundle, save_bundle
from cffg.vm.engine import Engine, RunStatus
from cffg.vm.runtime_types import _replace

from swkf_reference import enumerate_exact
from test_hybrid_engine import _observed_mixture
from test_switching_kf import _swkf_template
from test_swkf_reference import CASE_2D_YS, case_1d_model, case_2d_model


def _shared(n=4, pi=(.8, .2), slopes=(1., .25)):
    t = Template(name="shared")
    k = len(pi)
    a = dict(pi=np.array(pi), m=np.zeros(1), V=np.array([[.05]]),
             A=np.ones((k, 1, 1)), Q=np.full((k, 1, 1), .02),
             d=np.array(slopes)[:, None], H=np.ones((1, 1)), R=np.array([[.04]]))
    a["end"] = .3 * a["d"]

    def factor(name, kind, edges, **blobs):
        for key, edge in edges.items():
            t.variables.setdefault(edge, VariableSpec(edge, k) if (key == "selector" or edge == "s")
                                   else VariableSpec(edge, dim=1))
        t.factors[name] = FactorSpec(name, kind, edges, param_blobs=blobs)

    factor("p", "categorical", {"out": "s"}, statistic="pi")
    factor("start", "gaussian", {"out": "x0"}, mean="m", cov="V")
    branches = [f"s{i+1}" for i in range(n)]
    plan_equality_tree("s", branches, "fan").install(t.variables, t.factors, t.variables["s"])
    before = "x0"
    for i, s in enumerate(branches, 1):
        out = f"x{i}"
        factor(f"u{i}", "gaussian_mixture_linear", {"out": out, "in": before, "selector": s},
               matrix="A", cov="Q", offset="end" if i == n else "d")
        before = out
        if i == 3:
            factor("tap", "equality", {"a": out, "b": "next", "c": "sense"})
            before, out = "next", "sense"
        if i in (3, n):
            y = f"y{i}"
            factor(f"obs{i}", "gaussian_linear", {"in": out, "out": y},
                   matrix="H", offset="m", cov="R")
            t.ports[y] = PortSpec(y, y, PortRole.DATA)
    t.blobs = {name: BlobRef(name, f"blobs/{name}.npy") for name in a}
    return t, a


def _eliminate(y, n=4):
    # Joint covariance before observing x3. Conditioning subtracts a rank-one term.
    times = np.arange(n+1)
    cov = .05 + .02 * np.minimum.outer(times, times)
    means = np.outer([1., .25], np.r_[times[:-1], n - .7])
    likelihood = norm.logpdf(y, means[:, 3], np.sqrt(.15))
    for mu, lp in zip(means[:, 3], likelihood, strict=True):
        integral = quad(lambda z: norm.pdf(z, mu, np.sqrt(.11)) * norm.pdf(y, z, .2),
                        -np.inf, np.inf, epsabs=1e-14)[0]
        assert np.exp(lp) == pytest.approx(integral, rel=2e-10)
    weights = likelihood + np.log([.8, .2])
    z = logsumexp(weights)
    q = np.exp(weights - z)
    means += np.outer(y - means[:, 3], cov[3] / .15)
    cov = cov - np.outer(cov[3], cov[3]) / .15
    return likelihood, q, -z, means, cov


def _assert_exact(result, y, tol, n=4):
    likelihood, q, fe, means, cov = _eliminate(y, n)
    assert result.status is RunStatus.CONVERGED, result.reason
    table, = result.conditional_stats
    assert tuple(table.rows) == ((0,), (1,))
    np.testing.assert_allclose(result.discrete_marginals["s"], q, atol=tol)
    np.testing.assert_allclose(table.log_weights - fe - likelihood, np.log([.8, .2]), atol=tol)
    np.testing.assert_allclose([c.log_evidence for c in table.rows.values()], likelihood, atol=tol)
    for key in ("s", "s1", "s3", f"s{n}"):
        np.testing.assert_allclose(result.discrete_marginals[key], q, atol=tol)
    assert result.free_energy == pytest.approx(fe, abs=tol)
    entries = result.ledger.entries
    assert fsum(e.total for e in entries) == pytest.approx(fe, abs=tol)
    assert [e.total for e in entries if e.owner_kind == "negative_entropy"] == pytest.approx(
        [q @ np.log(q)], abs=tol)
    assert len([e for e in entries if e.owner_name == "p"]) == 1
    assert q @ (-likelihood + np.log(q) - np.log([.8, .2])) == pytest.approx(fe)
    for i in (0, 3, n):
        m, v = result.gaussian_marginals[f"x{i}"]
        mean = q @ means[:, i]
        np.testing.assert_allclose(m, mean, atol=tol)
        np.testing.assert_allclose(v, cov[i, i] + q @ (means[:, i] - mean)**2, atol=tol)
    # The unique path spans the entire chain, including the equality fan.
    ends = result.joint_query(("x0", f"x{n}"), budget=2)
    offsets = means - q @ means
    assert ends.covariance[0, 1] == pytest.approx(
        cov[0, n] + q @ (offsets[:, 0] * offsets[:, n]), abs=tol)
    for j, c in enumerate(table.rows.values()):
        assert c.relative_residual <= 64 * np.finfo(c.marginals["x0"][0].dtype).eps
        stats = c.node_stats[f"u{n}"]
        cross = stats["cov_yx"][0, 0] + np.prod(stats["mean"])
        assert cross == pytest.approx(means[j, -2] * means[j, -1] + cov[-2, -1], rel=tol, abs=tol)
        np.testing.assert_array_equal(c.marginals["y3"][1], 0.)
        np.testing.assert_allclose(c.marginals[f"y{n}"][1], cov[-1, -1] + .04, atol=tol)


@pytest.mark.parametrize("x64", [True, False])
def test_shared_cause_identified_once_through_a_decision_reversal(x64):
    with jax.enable_x64(x64):
        t, arrays = _shared()
        engine = Engine.from_template(t, arrays=arrays, schedule="auto" if x64 else "flood")
        cost = engine.separator_cost()
        assert cost.cardinalities == (2,) and cost.flat_assignments == 2
        for y in (.85, 1.5, 1.85, 2.2):
            start = engine.bind_data(engine.init_state(), {"y3": [y], "y4": None})
            result = engine.condition_discrete(start, budget=2)
            _assert_exact(result, y, 2e-10 if x64 else 6e-5)
            if y == 1.85 and x64:
                projected = engine.run(start, 300, damp=.5, tol=1e-9).require_converged()
                q = engine.marginals(projected)["s"][1]
                assert q == pytest.approx(.465420, abs=2e-6)
                assert result.discrete_marginals["s"][1] == pytest.approx(.26672662)
                assert result.discrete_marginals["s"][1] < .35 < q
                assert engine.bfe(projected) != pytest.approx(result.free_energy)
                again = engine.condition_discrete(projected, budget=2)
                np.testing.assert_array_equal(again.discrete_marginals["s"], result.discrete_marginals["s"])


def _given(engine, **data):
    state = engine.bind_data(engine.init_state(), data)
    return engine.condition_discrete(state, budget=engine.separator_cost().flat_assignments)


def test_two_causes_partial_measurement_and_correlation():
    model = case_2d_model()
    t, arrays = _swkf_template(model, 2)
    oracle = enumerate_exact(model, CASE_2D_YS)
    engine = Engine.from_template(t, arrays=arrays, reserve=True)
    result = _given(engine, obs1=CASE_2D_YS[0], obs2=CASE_2D_YS[1])
    assert result.status is RunStatus.CONVERGED, result.reason
    assert result.cost.cardinalities == (2, 2)
    assert result.free_energy == pytest.approx(-oracle.log_evidence, abs=1e-10)
    for i, marginal in enumerate(oracle.regime_marginals, 1):
        np.testing.assert_allclose(result.discrete_marginals[f"s{i}"], marginal, atol=1e-10)
    for i, mean in enumerate(oracle.state_mean):
        m, v = result.gaussian_marginals[f"x{i}"]
        np.testing.assert_allclose(m, mean, atol=1e-10)
        np.testing.assert_allclose(v, oracle.state_cov[i], atol=1e-10)
    entries = result.ledger.entries
    assert fsum(e.total for e in entries) == pytest.approx(result.free_energy, abs=1e-10)
    independent = np.outer(*oracle.regime_marginals)
    assert not np.allclose(result.joint_query(("s1", "s2"), budget=4).probabilities, independent)


@pytest.mark.parametrize("linear", [True, False])
def test_direct_data_sparse_clamps_invalid_conditionals_and_permutation(linear):
    t, a = _observed_mixture(linear, k=3)
    a["c"][:] = [.3, 0., .7]
    a["b"][:, 0] = [-.2, .3, .8]
    if linear:
        a["A"][:] = 0.
    engine = Engine.from_template(t, arrays=a)
    prior = _given(engine, yout=None)
    assert prior.status is RunStatus.CONVERGED, prior.reason
    assert prior.free_energy == pytest.approx(0., abs=1e-12)
    np.testing.assert_allclose(prior.discrete_marginals["s"], a["c"], atol=1e-12)
    assert (1,) not in prior.conditional_stats[0].rows and prior.conditional_stats[0].log_weights[1] == -np.inf
    state = engine.bind_data(engine.init_state(), {"yout": [.6]})
    observed = engine.condition_discrete(state, budget=3)
    assert observed.status is RunStatus.CONVERGED
    density = norm.pdf(.6, a["b"][:, 0], np.sqrt(a["V"][:, 0, 0]))
    p = a["c"] * density
    np.testing.assert_allclose(observed.discrete_marginals["s"], p / p.sum(), atol=1e-11)
    assert observed.free_energy == pytest.approx(-np.log(p.sum()))
    np.testing.assert_array_equal(observed.gaussian_marginals["y"][1], 0.)
    certain = csp.clamp_edge(engine, state, "s", 0)
    clamped = engine.condition_discrete(certain, budget=3)
    np.testing.assert_array_equal(clamped.discrete_marginals["s"], [1., 0., 0.])
    assert clamped.free_energy == pytest.approx(-np.log(p[0]))
    impossible = csp.clamp_edge(engine, state, "s", 1)
    failed = engine.condition_discrete(impossible, budget=3)
    assert failed.status is RunStatus.INFEASIBLE and failed.free_energy == np.inf
    assert not failed.conditional_stats and not failed.discrete_marginals

    key = engine.arena.mix_groups[0].name + ":W"
    for label, expected in [(1, RunStatus.CONVERGED), (2, RunStatus.DIVERGED)]:
        params = {**state.params, key: state.params[key].at[0, label].set(-1.)}
        result = engine.condition_discrete(_replace(state, params=params), budget=3)
        assert result.status is expected
        if label == 2:
            assert not result.discrete_marginals and result.ledger is None
    order = [2, 0, 1]
    for name in ("c", "b", "V", "A"):
        if name in a:
            a[name] = a[name][order]
    permuted = _given(Engine.from_template(t, arrays=a), yout=[.6])
    np.testing.assert_allclose(permuted.discrete_marginals["s"], observed.discrete_marginals["s"][order], atol=1e-11)


def test_live_rows_cold_rebuild_and_bundle(tmp_path):
    t, a = _shared()
    engine = Engine.from_template(t, arrays=a)
    state = engine.bind_data(engine.init_state(), {"y3": [1.85], "y4": None})
    start = engine.condition_discrete(state, budget=2)
    g = engine.arena.mix_groups[0]
    key = g.name + ":b"
    a["d"] = np.array([[.25], [1.]])
    a["pi"] = np.array([.4, .6])
    key_p = next(g.name for g in engine.arena.groups if g.type == "categorical")
    params = {**state.params, key_p: jnp.log(a["pi"])[None]}
    params[key] = params[key].at[[g.members.index(f"u{i}") for i in range(1, 4)], :, :].set(a["d"])
    live = engine.condition_discrete(_replace(state, params=params), budget=2)
    path = tmp_path / "shared.cffgz"
    save_bundle(path, t, a)
    restored = load_bundle(path)
    cold = Engine.from_template(restored.template, arrays=restored.arrays, reserve=True)
    replay = _given(cold, y3=[1.85], y4=None)
    joint = _eliminate(1.85)[0][::-1] + np.log(a["pi"])
    np.testing.assert_allclose(live.discrete_marginals["s"], np.exp(joint - logsumexp(joint)), atol=2e-11)
    assert not np.allclose(live.discrete_marginals["s"], start.discrete_marginals["s"])
    np.testing.assert_allclose(live.discrete_marginals["s"], replay.discrete_marginals["s"], atol=2e-11)
    assert live.free_energy == pytest.approx(replay.free_energy, abs=1e-10)
    for name, (mean, cov) in live.gaussian_marginals.items():
        cold_mean, cold_cov = replay.gaussian_marginals[name]
        np.testing.assert_allclose(mean, cold_mean, atol=1e-10)
        np.testing.assert_allclose(cov, cold_cov, atol=1e-10)


def test_budget_precedes_cartesian_product_and_gaussian_program(monkeypatch):
    from cffg.vm import separator

    t, arrays = _swkf_template(case_1d_model(), 80)
    engine = Engine.from_template(t, arrays=arrays)
    state = engine.init_state()
    assert engine.separator_cost().flat_assignments == 2**80
    for key in ("_discrete", "_forest"):
        monkeypatch.setattr(separator, key, lambda *_: pytest.fail("expanded past the cap"))
    for limit in (0, 1000, 2**80 - 1):
        result = engine.condition_discrete(state, budget=limit)
        assert result.status is RunStatus.BUDGET_EXHAUSTED
        assert result.ledger is None and not result.conditional_stats
    for cap in (-1, 2.5, None, True):
        with pytest.raises(ValueError, match="nonnegative integer"):
            engine.condition_discrete(state, budget=cap)


def test_linear_growth_at_fixed_separator():
    t, arrays = _shared(n=40)
    engine = Engine.from_template(t, arrays=arrays)
    assert engine.separator_cost().flat_assignments == 2
    result = _given(engine, y3=[1.85], y40=None)
    _assert_exact(result, 1.85, 3e-9, n=40)


def test_gaussian_cycle_remains_unsupported_after_conditioning():
    t, arrays = _observed_mixture(False)
    for var, source in (("left", "right"), ("right", "left")):
        t.variables[var] = VariableSpec(var, dim=1)
        t.factors[var] = FactorSpec(var, "gaussian_linear", {"out": var, "in": source},
                                    param_blobs={"matrix": "gain", "offset": "bias", "cov": "noise"})
    for key, value in dict(gain=[[.5]], bias=[0.], noise=[[1.]]).items():
        arrays[key] = np.array(value)
        t.blobs[key] = BlobRef(key, f"blobs/{key}.npy")
    engine = Engine.from_template(t, arrays=arrays)
    result = _given(engine, yout=[.6])
    assert result.status is RunStatus.UNSUPPORTED
    assert result.ledger is None and "two_pass" in result.reason


def test_affine_forest_with_a_measured_input():
    from test_controlled_affine import motor_window, oracle
    from test_multiparent_gaussian import factor

    t, a, _ = motor_window(False, dim=1)
    t.agent = None
    t.learnables.clear()
    del t.factors["prior"]
    t.variables["s"] = VariableSpec("s", 2)
    factor(t, a, "mode", "categorical", {"out": "s"}, statistic=[.4, .6])
    factor(t, a, "xprior", "gaussian_mixture", {"out": "x", "selector": "s"},
           mean=[[0.], [0.]], cov=[[[1.]], [[1.]]])
    engine = Engine.from_template(t, arrays=a)
    result = _given(engine, reading=[.8], applied=[.3])
    assert result.status is RunStatus.CONVERGED, result.reason
    mean, cov, fe = oracle(a, .3, .8)
    assert result.free_energy == pytest.approx(fe, abs=1e-10)
    for j, key in enumerate(("next", "x", "u")):
        m, v = result.gaussian_marginals[key]
        np.testing.assert_allclose(m, mean[j], atol=1e-10)
        np.testing.assert_allclose(v, cov[j, j], atol=1e-10)


def test_interior_data_and_missing_final_reading():
    from cffg.core import observe_interior
    from test_multiparent_gaussian import factor

    t, a = _observed_mixture(False)
    a["b"][:, 0] = [-.6, .9]
    t.variables.update(z=VariableSpec("z", dim=1), last=VariableSpec("last", dim=1))
    for before, after in (("y", "z"), ("z", "last")):
        factor(t, a, "to_" + after, "gaussian_linear", {"in": before, "out": after},
               matrix=[[1.]], offset=[0.], cov=[[.1]])
    t.ports = {"end": PortSpec("end", "last", PortRole.DATA)}
    t, port = observe_interior(t, "z")
    engine = Engine.from_template(t, arrays=a)
    result = _given(engine, **{port: [1.25], "end": None})
    assert result.status is RunStatus.CONVERGED, result.reason
    p = a["c"] * norm.pdf(1.25, a["b"][:, 0], np.sqrt(.1 + a["V"][:, 0, 0]))
    np.testing.assert_allclose(result.discrete_marginals["s"], p / sum(p), atol=1e-10)
    assert result.free_energy == pytest.approx(-np.log(p.sum()))
    np.testing.assert_allclose(result.gaussian_marginals["last"][0], 1.25)
    np.testing.assert_allclose(result.gaussian_marginals["last"][1], .1)
    np.testing.assert_array_equal(result.gaussian_marginals["z"][1], 0.)


def test_vacuous_input_exact_jacobian_and_live_singular_branch():
    t, arrays = _observed_mixture(True, k=3)
    del t.factors["xprior"]
    t.ports["xin"] = PortSpec("xin", "x", PortRole.GLUE)
    arrays["A"][:, 0, 0] = [2., -5., 0.]
    arrays["c"][:] = [.5, .5, 0.]
    with jax.enable_x64(False):
        engine = Engine.from_template(t, arrays=arrays)
        state = engine.bind_data(engine.init_state(), {"yout": [.75]})
        result = engine.condition_discrete(state, budget=3)
        assert result.status is RunStatus.CONVERGED, result.reason
        np.testing.assert_allclose(result.discrete_marginals["s"], [5/7, 2/7, 0.], atol=2e-6)
        assert result.free_energy == pytest.approx(-np.log(.35), abs=2e-6)
        key = next(g.name for g in engine.arena.groups if g.type == "categorical")
        params = {**state.params, key: jnp.log(jnp.array([[.25, .5, .25]]))}
        bad = engine.condition_discrete(_replace(state, params=params), budget=3)
        assert bad.status is RunStatus.DIVERGED and bad.ledger is None
