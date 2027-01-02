"""Check serialized continuous goal factors against independent physical-space integrals."""

from copy import deepcopy
from math import log, pi

import jax
import numpy as np
import pytest

from cffg import Engine, RunStatus, compile_template, goals as g, load_bundle, save_bundle
from cffg.core.ir import BlobRef, FactorSpec, PortRole, PortSpec, Template, VariableSpec


def gaussian_prior(dim):
    mean = np.zeros(dim)
    mean[0] = 0.25
    cov = np.diag(np.linspace(1., 2., dim))
    points = {"m": mean, "P": cov}
    t = Template("gaussian", variables={"x": VariableSpec("x", dim=dim)},
                 factors={"prior": FactorSpec("prior", "gaussian", {"out": "x"},
                                              param_blobs={"mean": "m", "cov": "P"})},
                 ports={"plan": PortSpec("plan", "x", PortRole.GOAL)},
                 blobs={k: BlobRef(k, k + ".npy") for k in points})
    return t, points


def solved(t, a, dtype):
    engine = Engine(compile_template(t, arrays=a))
    result = engine.run(engine.init_state(), 40, tol=128 * np.finfo(dtype).eps)
    return engine, result.require_converged()


@pytest.mark.parametrize("dtype,dim", [(np.float32, 2), (np.float64, 32)])
def test_normalized_rectangular_goal_keeps_unsensed_spread(tmp_path, dtype, dim):
    t, a = gaussian_prior(dim)
    x = g.var("pos")
    # Two correlated readings of one coordinate. All other directions are flat.
    reading = g.vector(x[0], 2 * x[0] + 1)
    y = np.array([1., -.3])
    R = np.array([[1., .2], [.2, .6]])
    h = np.zeros((2, dim))
    h[:, 0] = [1., 2.]
    bindings = {"pos": {"edge": "x", "role": "state"}}
    with jax.enable_x64(dtype is np.float64):
        lower, points = g.lower(t, a, bindings=bindings, goals={"docking": reading.near(y).prefer(cov=R)},
                                dtype=dtype)
        assert t.ports["plan"].role is PortRole.GOAL
        bundle = tmp_path / "projection.cffgz"
        save_bundle(bundle, lower, points)
        restored = load_bundle(bundle)
        engine, state = solved(restored.template, restored.arrays, dtype)
        m, p = engine.gaussian_marginal(state, "x")
        S = R + h @ a["P"] @ h.T
        innovation = y - [0., 1.] - h @ a["m"]
        gain = a["P"] @ h.T @ np.linalg.inv(S)
        expected_fe = (2 * log(2 * pi) + np.linalg.slogdet(S)[1]
                       + innovation @ np.linalg.solve(S, innovation)) / 2
        tol = 128 * dim * np.finfo(dtype).eps
        np.testing.assert_allclose(engine.bfe(state), expected_fe, atol=tol)
        np.testing.assert_allclose(m, a["m"] + gain @ innovation, atol=tol)
        np.testing.assert_allclose(p, a["P"] - gain @ h @ a["P"], atol=tol)


def test_shared_observation_pools_existing_and_two_new_gaussians_once():
    t, a = gaussian_prior(1)
    del t.ports["plan"]
    t.factors["base_goal"] = FactorSpec("base_goal", "gaussian", {"out": "x"},
                                       param_blobs={"mean": "m", "cov": "P"})
    x = g.var("reading")
    goals = {"one": x.near(1.).prefer(sd=1, objective="bfe"),
             "two": x.near(2.).prefer(sd=.5, objective="bfe")}
    binding = {"reading": {"role": "predicted_observation", "edge": "x", "generator": ("prior", "out")}}
    original = deepcopy(t)
    lower, points = g.lower(t, a, bindings=binding, goals=goals, dtype=np.float64)
    assert t == original and len(lower.factors) == 2
    assert lower.factors["prior"] == t.factors["prior"]
    # Normalize base N(.25,1) * N(1,1) * N(2,.25) in the observation space.
    m = (.25 + 1 + 4 * 2) / 6
    v = 1 / 6
    engine, state = solved(lower, points, np.float64)
    expected = (log(2 * pi * (1 + v)) + (m - .25) ** 2 / (1 + v)) / 2
    np.testing.assert_allclose(engine.bfe(state), expected, atol=1e-10)


def interval_prior(dim=1, cap=8):
    t = Template("independent_uniform", variables={"x": VariableSpec("x", interval_dim=dim,
                                                                      interval_capacity=cap)})
    a = {r: np.zeros((dim, cap)) for r in ("lower", "upper", "log_height")}
    a["upper"][:, 0] = 4.
    a["log_height"][:, 0] = -log(4.)
    a["count"] = np.ones(dim, np.int32)
    a["tails"] = np.zeros((dim, 2), bool)
    t.blobs = {k: BlobRef(k, f"{k}.npy") for k in a}
    t.factors["prior"] = FactorSpec("prior", "interval_potential", {"out": "x"},
                                    param_blobs={k: k for k in a})
    t.ports["plan"] = PortSpec("plan", "x", PortRole.GOAL)
    return t, a


@pytest.mark.parametrize("dtype,dim", [(np.float32, 16), (np.float64, 1)])
def test_interval_normalizer_and_exact_endpoints(tmp_path, dtype, dim):
    t, a = interval_prior(dim)
    x = g.var("x")[0]
    goals = {"admissible": g.any_of(x.between(0, 1), x.between(1, 3)).allow(),
             "desired": x.at_least(1).prefer(miss_cost=log(2)),
             "avoid": x.between(2, 3).penalize(nats=log(4))}
    lower, points = g.lower(t, a, bindings={"x": {"edge": "x", "role": "state"}},
                            goals=goals, dtype=dtype)
    with jax.enable_x64(dtype is np.float64):
        bundle = tmp_path / "bands.cffgz"
        save_bundle(bundle, lower, points)
        restored = load_bundle(bundle)
        engine, state = solved(restored.template, restored.arrays, dtype)
        # Weights 1/2, 1 and 1/4 on [0,1), [1,2) and [2,3).
        z = (0.5 + 1 + 0.25) / 4
        np.testing.assert_allclose(engine.bfe(state), -log(z), atol=dim * 64 * np.finfo(dtype).eps)
        posterior = engine.interval_marginals(state)["x"]
        assert posterior.count[0] == 3
        np.testing.assert_array_equal(posterior.lower[0, :3], [0, 1, 2])
        np.testing.assert_array_equal(posterior.upper[0, :3], [1, 2, 3])
        np.testing.assert_allclose(np.exp(posterior.log_height[0, :3]), np.array([.5, 1, .25]) / (4*z),
                                   rtol=64 * np.finfo(dtype).eps)


def test_empty_support_and_improper_integral_have_native_outcomes():
    t, a = interval_prior()
    x = g.var("x")
    bind = {"x": {"edge": "x", "role": "state"}}
    lower, points = g.lower(t, a, bindings=bind, goals={"never": x.at_least(5.).allow()})
    e = Engine(compile_template(lower, arrays=points))
    assert e.run(e.init_state(), 1).status == RunStatus.INFEASIBLE
    a["upper"][:] = 0
    a["tails"][:] = True
    lower, points = g.lower(t, a, bindings=bind, goals={"soft": x.at_least(1.).penalize(nats=1)})
    e = Engine(compile_template(lower, arrays=points))
    result = e.run(e.init_state(), 1)
    assert result.status == RunStatus.DIVERGED and result.failure.reason == "interval_improper"


def test_unqualified_numeric_lowerings_fail_at_binding():
    x = g.var("x")
    bind = {"x": {"edge": "x", "role": "state"}}
    for t_a, rule, reason in (
        (interval_prior(cap=2), x.between(1, 2).penalize(nats=1), "capacity"),
        (interval_prior(), x.at_most(2).allow(), "half-open"),
        (interval_prior(), x.between(2**60, 2**60+1).allow(), "boundaries"),
        (gaussian_prior(1), x.allow(), "flat goal"),
        (interval_prior(), x.between(1., 1. + 1e-10).allow(), "boundaries"),
        (interval_prior(), x.between(1, 2).prefer(sd=1), "interval BFE"),
        (gaussian_prior(1), x.near(1).allow(), "symmetric quadratic"),
        (gaussian_prior(1), x.near(0).prefer(sd=1e-30), "covariance"),
        (gaussian_prior(1), x.between(1, 2).prefer(sd=1), "symmetric quadratic"),
        (gaussian_prior(1), x.near(0).prefer(sd=1, objective="gfe"), "GFE"),
    ):
        with pytest.raises(ValueError, match=reason):
            g.lower(*t_a, bindings=bind, goals={"check": rule}, dtype=np.float32)
    x2 = g.var("x")
    with pytest.raises(ValueError, match="incompatible units"):
        g.lower(*gaussian_prior(2), bindings={"x": {"edge": "x", "role": "state",
                                                    "units": ["m", "s"]}},
                goals={"units": (x2[0] + x2[1]).near(0).prefer(sd=1)})
    with pytest.raises(ValueError, match="GFE"):
        g.lower(*gaussian_prior(1), bindings={"x": {"edge": "x", "role": "predicted_observation"}},
                goals={"read": x.near(0).prefer(sd=2)})


def test_gaussian_action_indices_must_preserve_the_full_command_domain():
    model, arrays = gaussian_prior(3)
    rule = g.var("act").near([2., -1., 3.]).prefer(sd=1.)
    for indices in ([0, 1], [1, 1, 2], [False, 1, 2], [0, 1, 3]):
        binding = {"act": {"edge": "x", "role": "action", "indices": indices}}
        with pytest.raises(ValueError, match="action indices"):
            g.lower(model, arrays, bindings=binding, goals={"drive": rule})
    binding = {"act": {"edge": "x", "role": "action", "indices": [1, 2, 0]}}
    with jax.enable_x64(False):
        t, a = g.lower(model, arrays, bindings=binding, goals={"drive": rule})
        engine, state = solved(t, a, np.float32)
        prior_variance = arrays["P"].diagonal()
        expected = (arrays["m"] + prior_variance * [3., 2., -1.]) / (1 + prior_variance)
        np.testing.assert_allclose(engine.gaussian_marginal(state, "x")[0], expected,
                                   rtol=32 * np.finfo(np.float32).eps)


def test_affine_shift_keeps_exact_integer_difference_before_storage():
    t, a = gaussian_prior(1)
    rule = (g.var("x") + 2**60).near(2**60 + 1).prefer(sd=1)
    lower, points = g.lower(t, a, bindings={"x": {"edge": "x", "role": "state"}},
                            goals={"offset": rule}, dtype=np.float64)
    engine, state = solved(lower, points, np.float64)
    np.testing.assert_allclose(engine.gaussian_marginal(state, "x")[0], [.625])
    np.testing.assert_allclose(engine.bfe(state), (log(4 * pi) + .75**2 / 2) / 2)


@pytest.mark.parametrize("linear", [False, True])
def test_mixture_output_default_absorbs_one_normalized_goal(tmp_path, linear):
    from test_hybrid_gfe import _linear_template, _prior_template

    if linear:
        t, a = _linear_template(matrix=np.ones((2, 1, 1)), offset=[[-1.], [1.]],
                                noise=[[[.4]], [[.4]]], state_mean=[0.], state_cov=[[.5]],
                                selector=[.5, .5], goal_mean=[0.], goal_cov=[[1.2]])
        del t.factors["goal"]
        t.constraints.clear()
        t.ports["out"] = PortSpec("out", "x", PortRole.GOAL)
        owner = "emission"
        target_var, predictive_var = .5, 1.9
    else:
        t, a = _prior_template()
        owner = "mixture"
        target_var, predictive_var = 1 / (1 / 1.2 + 2), 1.4

    x = g.var("reading")
    bind = {"reading": {"edge": "x", "role": "predicted_observation", "generator": (owner, "out")}}
    rules = {"left": x.near(-1).prefer(sd=1), "right": x.near(1).prefer(sd=1)}
    lower, arrays = g.lower(t, a, bindings=bind, goals=rules, dtype=np.float64)
    inferred, points = g.lower(t, a, bindings={"reading": "x"}, goals=rules, dtype=np.float64)
    assert inferred == lower and points.keys() == arrays.keys()
    for key in arrays:
        np.testing.assert_array_equal(points[key], arrays[key])
    assert len(lower.constraints) == 1 and lower.constraints[0].target == owner
    bundle = tmp_path / "composite.cffgz"
    save_bundle(bundle, lower, arrays)
    restored = load_bundle(bundle)
    engine, state = solved(restored.template, restored.arrays, np.float64)
    group, = engine.arena.hybrid_gfe_groups
    assert group.members == (owner,) and len(group.goal_members) == 1
    diagnostic = engine.hybrid_gfe_diagnostics(state)[owner]
    risk = (log(2 * pi * target_var) + predictive_var / target_var) / 2
    from oracles.hybrid_epistemics import Predictive, entropy_quadrature, gauss_entropy

    density = Predictive(np.full(2, .5), np.array([[-1.], [1.]]), np.full((2, 1, 1), predictive_var-1))
    exact = risk - entropy_quadrature(density) + gauss_entropy(np.array([[.4]]))
    np.testing.assert_allclose(diagnostic["rho"], [.5, .5], atol=1e-10)
    np.testing.assert_allclose(diagnostic["goal_risk"], risk, atol=1e-10)
    input_entropy = log(2) + ((1 + log(pi)) / 2 if linear else 0)
    assert diagnostic["gfe_lower_bound"] <= exact-input_entropy <= diagnostic["gfe_upper_bound"]
    np.testing.assert_allclose(engine.bfe(state), exact, atol=1e-9, rtol=0)


def test_pooling_exactly_resolves_a_weak_distant_target_and_opposing_targets():
    x = g.var("x")
    rules = {"weak": x.near(1e30).prefer(sd=1e15), "left": x.near(-1e20).prefer(sd=1),
             "right": x.near(1e20).prefer(sd=1)}
    t, a = gaussian_prior(1)
    lower, points = g.lower(t, a, bindings={"x": {"edge": "x", "role": "state"}},
                            goals=rules, dtype=np.float64)
    engine, state = solved(lower, points, np.float64)
    # Prior precision 1, pooled goal precision 2 with information vector 1.
    np.testing.assert_allclose(engine.gaussian_marginal(state, "x")[0], [(1 + .25) / 3])


@pytest.mark.parametrize("binding", ["x", {"edge": "x", "role": "state"}])
def test_whole_interval_goal_preserves_uniform_base(binding):
    t, a = interval_prior()
    lower, points = g.lower(t, a, bindings={"x": binding},
                            goals={"admit": g.var("x").allow()}, dtype=np.float64)
    engine, state = solved(lower, points, np.float64)
    np.testing.assert_allclose(engine.bfe(state), 0, atol=1e-12)
    posterior = engine.interval_marginals(state)["x"]
    assert posterior.count[0] == 1 and posterior.log_height[0, 0] == pytest.approx(-log(4))


def test_dense_gaussian_points_pool_in_the_same_observation_space():
    t, a = gaussian_prior(2)
    y = g.var("y")
    cov1 = np.array([[1., -.4], [-.4, .8]])
    cov2 = np.array([[2., .6], [.6, 1.]])
    target1, target2 = np.array([2., -3.]), np.array([-1., 1.])
    lower, points = g.lower(t, a, bindings={"y": {"edge": "x", "role": "state"}},
                            goals={"a": y.near(target1).prefer(cov=cov1),
                                   "b": y.near(target2).prefer(cov=cov2)}, dtype=np.float64)
    # Equivalent Kalman conditioning of target1 on target2.
    K = cov1 @ np.linalg.inv(cov1 + cov2)
    mean = target1 + K @ (target2 - target1)
    cov = cov1 - K @ cov1
    engine, state = solved(lower, points, np.float64)
    S = a["P"] + cov
    d = mean - a["m"]
    np.testing.assert_allclose(engine.bfe(state),
                               (2*log(2*pi) + np.linalg.slogdet(S)[1] + d @ np.linalg.solve(S, d))/2)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_hybrid_preference_projection_and_data_have_the_same_absolute_evidence(dtype):
    from hybrid_planning_fixture import planning_fixture
    from test_hybrid_goal_planning import _assert_plan, _dense_reference

    with jax.enable_x64(dtype is np.float64):
        model, arrays, readings = planning_fixture(2, dtype)
        arrays["offset"][:] = .25
        arrays["R"][:] = .5
        readings["g2"][:] = 1.
        explicit = Engine(compile_template(model, arrays=arrays))
        for masked in (False, True):
            data = dict(readings, g1=None if masked else readings["g1"])
            state = explicit.bind_data(explicit.init_state(), data)
            reference = _dense_reference(model, arrays, data)
            _assert_plan(explicit.plan_hybrid(state), reference, dtype)
            t, a = deepcopy(model), deepcopy(arrays)
            # Keep the first DATA port, and replace the second by the
            # convolution of an affine sensor and a normalized preference.
            t.ports["g2"] = PortSpec("g2", "g2", PortRole.GOAL)
            a["half"] = .5 * a["R"]
            t.blobs["half"] = BlobRef("half", "half.npy")
            t.factors["goal2"].param_blobs["cov"] = "half"
            lower, points = g.lower(
                t, a, bindings={"position": {"edge": "g2", "role": "predicted_observation",
                                              "generator": ("goal2", "out")}},
                goals={"target": g.var("position").near(1.).prefer(sd=.5, objective="bfe")},
                dtype=dtype)
            other = Engine(compile_template(lower, arrays=points))
            current = other.bind_data(other.init_state(), {"g1": data["g1"]})
            _assert_plan(other.plan_hybrid(current), reference, dtype)
            for mode in ("exact", "paired"):
                left = explicit.plan_hybrid(state, mode=mode)
                right = other.plan_hybrid(current, mode=mode)
                assert left.free_energy == pytest.approx(right.free_energy)
                for edge in left.action_probabilities:
                    np.testing.assert_allclose(left.action_probabilities[edge],
                                               right.action_probabilities[edge])


def test_twenty_step_partial_preference_matches_data_and_paired_oracle():
    from test_hybrid_goal_horizon import _assert_terminal_plan, _position_chain

    t, arrays = _position_chain(20, np.float64)
    engine = Engine(compile_template(t, arrays=arrays))
    reading = engine.bind_data(engine.init_state(), {"destination": [-2.]})
    data = engine.plan_hybrid(reading)
    _assert_terminal_plan(data, 20, -2., 1e-8)
    del t.factors["sensor"], t.variables["reading"], t.ports["destination"]
    for name in ("C", "offset", "R"):
        del arrays[name], t.blobs[name]
    t.ports["target"] = PortSpec("target", "x20", PortRole.GOAL)
    rule = (g.var("pose")[0] + 1.).near(-1.).prefer(sd=np.sqrt(.5), objective="bfe")
    lowered, points = g.lower(t, arrays, bindings={"pose": {"edge": "x20", "role": "state"}},
                              goals={"terminal": rule}, dtype=np.float64)
    engine = Engine(compile_template(lowered, arrays=points))
    result = engine.plan_hybrid(engine.init_state(), mode="paired")
    _assert_terminal_plan(result, 20, -2., 1e-8)
    np.testing.assert_allclose(result.trace, data.trace, atol=1e-10)
