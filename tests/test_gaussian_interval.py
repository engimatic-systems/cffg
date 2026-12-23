"""D15a interval kernels and serialized affine inference."""

from pathlib import Path
import runpy

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from cffg.gaussian_interval import IntervalStatus, interval_moments
from test_gaussian_interval_derivation import integrate_tilt

interval_model = runpy.run_path(str(Path(__file__).parents[1] / 'examples/gaussian_interval.py'))['interval_model']


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_conditional_moments_and_statuses(dtype):
    with jax.enable_x64(dtype == np.float64):
        lo = np.array([40., -41., 1., -1., 0., -2., -1., -10., 2.], dtype=dtype)
        hi = np.array([41., -40., np.nextafter(dtype(1), dtype(2)), 1., 3., -.5, -.9, 1., 9.], dtype=dtype)
        reference = integrate_tilt(np.zeros(len(lo)), np.ones(len(lo)), np.stack((lo, hi), 1).astype(float), 128)
        computed = jax.jit(interval_moments)(0., 1., lo, hi)
        np.testing.assert_array_equal(computed.status, IntervalStatus.OK)
        tol = 512 * np.finfo(dtype).eps
        assert np.all(computed.variance > 0)
        for index, (actual, expected) in enumerate(zip(computed[:4], reference, strict=True)):
            assert_allclose(actual, expected, rtol=tol, atol=0. if index == 1 else tol)
        for n in (15, 50, 500):
            bounds = jnp.resize(jnp.stack((lo, hi), 1), (n, 2))
            mapped = jax.jit(jax.vmap(lambda b: interval_moments(0., 1., *b)))(bounds)
            for actual, expected in zip(mapped, computed, strict=True):
                assert_allclose(actual, np.resize(expected, n), rtol=tol, atol=tol)
        invalid = interval_moments(0., jnp.array([1., 1., jnp.inf, -1.]),
                                   jnp.array([2., 1., -1., -1.]), 1.)
        np.testing.assert_array_equal(invalid.status, [3, 1, 2, 3])
        assert np.isneginf(invalid.log_mass[1])
        assert_allclose(invalid.variance[2], 1 / 3)
        free = interval_moments(1., 2., -jnp.inf, jnp.inf)
        assert_allclose(free[:3], [1., 2., 0.])


@pytest.mark.parametrize("schedule", ["auto", "flood"])
def test_one_bound(schedule):
    from cffg import Engine, compile_template

    t, arrays = interval_model()
    engine = Engine(compile_template(t, arrays=arrays), schedule=schedule)
    result = engine.run(engine.init_state(), 40, tol=1e-8)
    state = result.require_converged()
    mean, covariance = engine.gaussian_marginal(state, "controls")
    prior = arrays["P"] + arrays["Q"]
    column = prior[:, 1] / np.sqrt(prior[1, 1])
    assert_allclose(mean, column * np.sqrt(2 / np.pi), atol=1e-7)
    assert_allclose(covariance, prior - np.outer(column, column) * (2 / np.pi), atol=1e-7)
    assert_allclose(engine.bfe(state), np.log(2), atol=1e-7)
    stats = engine.gaussian_node_stats(state)["bound"]
    assert_allclose(stats["tilted_mean"], mean, atol=1e-7)
    assert_allclose(stats["tilted_covariance"], covariance, atol=1e-7)
    assert_allclose(stats["cavity_variance"], 1.25)
    assert stats["status"] == IntervalStatus.OK
    assert not stats["site_precision"][0].any()


def test_interval_declaration_and_serialization(tmp_path):
    from dataclasses import replace
    from cffg import Engine, compile_template
    from cffg.bundle import load_bundle, save_bundle
    from cffg.core import ModelError, validate
    from cffg.core.compose import scoped
    from cffg.core.serialize import from_json, structure_hash, to_json

    t, arrays = interval_model("gaussian_box", (-.8, .4))
    restored = from_json(to_json(t))
    assert structure_hash(t) == structure_hash(restored)
    nested = scoped(restored, "arm")
    assert nested.factors["arm/bound"].interval_coordinate == 1
    path = tmp_path / "controls.cffgz"
    save_bundle(path, nested, {"arm/" + k: value for k, value in arrays.items()})
    model = load_bundle(path)
    engine = Engine(compile_template(model.template, arrays=model.arrays))
    result = engine.run(engine.init_state(), 20, tol=1e-7)
    state = result.require_converged()
    from scipy.stats import norm
    mass = np.diff(norm.cdf(arrays["box"] / np.sqrt(1.25)))[0]
    assert_allclose(engine.bfe(state), -np.log(mass / 1.2), atol=1e-7)
    assert engine.objective_metadata["arm/bound"]["normalization"] == "uniform density"
    restored.factors["bound"] = replace(restored.factors["bound"], interval_coordinate=0)
    assert structure_hash(t) != structure_hash(restored)
    for invalid in (-1, True, None, 2):
        restored.factors["bound"] = replace(restored.factors["bound"], interval_coordinate=invalid)
        with pytest.raises(ModelError, match="interval_coordinate"):
            validate(restored)
    t.constraints.clear()
    with pytest.raises(ModelError, match="MOMENT_MATCHING"):
        validate(t)


def test_missing_range_and_replacement():
    from cffg import Engine, RunStatus, compile_template

    t, arrays = interval_model("gaussian_range")
    e = Engine(compile_template(t, arrays=arrays))
    state = e.init_state()
    with pytest.raises(ValueError, match="ordered"):
        e.bind_data(state, {"reading": [1., -1.]})
    empty = e.bind_data(state, {"reading": [.3, .3]})
    assert e.run(empty, 20).status is RunStatus.INFEASIBLE
    assert np.isposinf(e.bfe(empty))
    for limits, expected in (([0., np.inf], np.log(2)), (None, 0.), ([-np.inf, 0.], np.log(2))):
        state = e.bind_data(state, {"reading": limits})
        state = e.run(state, 30, tol=1e-7).require_converged()
        stats = e.gaussian_node_stats(state)["bound"]
        assert_allclose(e.bfe(state), expected, atol=1e-7)
        assert_allclose(stats["cavity_variance"], 1.25, atol=1e-7)
        if limits is None:
            assert not stats["site_precision"].any()
        else:
            assert np.sign(stats["tilted_mean"][1]) == (1 if limits[0] == 0 else -1)


def _overlapping_intervals():
    from cffg.core import BlobRef, FactorSpec, MomentProjection, VariableSpec, moment_matching

    t, arrays = interval_model("gaussian_range")
    for name in ("a", "b"):
        t.variables[name] = VariableSpec(name, dim=2)
    t.factors["bound"].edges["in"] = "a"
    t.factors["fork"] = FactorSpec("fork", "equality", {"a": "controls", "b": "a", "c": "b"})
    t.blobs["fixed"] = BlobRef("fixed", "fixed.npy")
    arrays["fixed"] = np.array([0., 2.])
    t.factors["fixed"] = FactorSpec("fixed", "gaussian_interval", {"in": "b"},
                                    param_blobs={"bounds": "fixed"}, interval_coordinate=1)
    t.constraints.append(moment_matching("fixed", "in", MomentProjection.GAUSSIAN))
    return t, arrays


def test_intersect_before_projection():
    from cffg import Engine, RunStatus, compile_template

    t, arrays = _overlapping_intervals()
    e = Engine(compile_template(t, arrays=arrays))
    state = e.bind_data(e.init_state(), {"reading": [-2., -.25]})
    assert e.run(state, 20).status is RunStatus.INFEASIBLE
    state = e.bind_data(state, {"reading": [-1., 1.]})
    state = e.run(state, 30, tol=1e-7).require_converged()
    from scipy.stats import norm
    assert_allclose(e.bfe(state), -np.log(norm.cdf(1 / np.sqrt(1.25)) - .5), atol=1e-7)


@pytest.mark.parametrize("x64", [False, True])
def test_reserved_interval_refresh_preserves_capacity_and_member_batching(x64):
    from scipy.stats import norm
    from cffg.colony import Colony, _batch_signature
    from cffg.reserved_parameters import ReservedParameters, parameter_layout
    from cffg.resource_analysis import state_storage

    with jax.enable_x64(x64):
        t, arrays = _overlapping_intervals()
        colony = Colony(reserve=True)
        first = colony.spawn(t, arrays)
        sibling = colony.spawn(t, arrays, observations={"reading": [-1., 1.]})
        engine, = colony.engines.values()
        layout = parameter_layout(engine.arena)
        packed = ReservedParameters.pack(engine.arena.log_params, layout)
        expected_bytes = sum(leaf.nbytes for leaf in jax.tree.leaves(packed))
        signature = _batch_signature(engine.init_state())

        def check_layout():
            for iid in (first, sibling):
                state = colony.instances[iid].state
                assert isinstance(state.params, ReservedParameters)
                assert state.params.rows == layout
                assert state_storage(state)["parameter_bytes"] == expected_bytes
                assert _batch_signature(state) == signature

        check_layout()
        tol = 128 * np.finfo(colony.instances[first].state.g_eta.dtype).eps
        for result in colony.run(30, tol=tol).values():
            result.require_converged()
        check_layout()
        colony.bind(first, {"reading": [0., .5]})
        check_layout()
        results = colony.run(30, tol=tol)
        for iid, upper in ((first, .5), (sibling, 1.)):
            state = results[iid].require_converged()
            expected = -np.log(norm.cdf(upper / np.sqrt(1.25)) - .5)
            assert_allclose(engine.bfe(state), expected, atol=tol)
        colony.bind(first, {"reading": None})
        check_layout()


def test_batched_interval_sites_and_adjoint():
    from cffg.gaussian_interval_kernels import results

    for dtype in (np.float32, np.float64):
        with jax.enable_x64(dtype == np.float64):
            tolerance = 512 * np.finfo(dtype).eps
            rho = 1. - np.sqrt(np.finfo(dtype).eps)
            j = np.linalg.inv(np.array([[1., rho], [rho, 1.]], dtype=dtype))

            def moments(x):
                tilt = interval_moments(x[0], x[1], 0., jnp.inf)
                return jnp.stack(tilt[:4])

            x = jnp.array([0., 1.25], dtype=dtype)
            assert_allclose(jax.jacfwd(moments)(x), jax.jacrev(moments)(x), atol=tolerance)

            def apply(h, p, params):
                return results(h, p, params, (2,), None, None, None)

            def inputs(n):
                bounds = np.resize(np.array([[0., 1.], [1., 1.], [-2., -.1]], dtype=dtype), (n, 2))
                return (np.zeros((n, 1, 2), dtype=dtype), np.broadcast_to(j, (n, 1, 2, 2)),
                        dict(bounds=bounds, axis=np.tile(np.array([0., 1.], dtype=dtype), (n, 1)),
                             combined=np.zeros(n, dtype=dtype), intersection=bounds,
                             log_height=np.zeros(n, dtype=dtype)))

            small = apply(*inputs(3))
            np.testing.assert_array_equal(small["status"], [0, 1, 0])
            for n in (15, 50, 500):
                full = jax.jit(apply)(*inputs(n))
                for key in ("status", "proper", "energy", "tilted_mean", "tilted_covariance",
                            "site_eta", "site_precision"):
                    assert_allclose(full[key], np.asarray(small[key])[np.arange(n) % 3],
                                    atol=tolerance, rtol=tolerance)


def test_plate_range_ports_and_invalid_widths():
    from cffg import Engine, compile_template
    from cffg.core import Expose, PlateSpec, Template
    from cffg.core.serialize import from_json, to_json

    fragment, arrays = interval_model("gaussian_range")
    host = Template("arms", plates={"arm": PlateSpec(fragment, (15,), (Expose(),))})
    t = from_json(to_json(host))
    e = Engine(compile_template(t, arrays=arrays))
    s = e.bind_data(e.init_state(), {"arm/1/reading": [-1., 0.]})
    assert s.g_mask.sum() == 1
    from cffg.estimate import estimate_plate_storage
    from cffg.resource_analysis import state_storage
    estimate = estimate_plate_storage(t)
    for key, value in state_storage(s).items():
        assert estimate[key] == value, key
    group, = (g for g in e.arena.gauss_groups if g.obs_rows is not None)
    assert len(group.members) == 15
    with jax.enable_x64(False):
        t, arrays = interval_model(bounds=(1., np.nextafter(1., 2.)))
        with pytest.raises(ValueError, match="collapse"):
            compile_template(t, arrays=arrays)
    t, arrays = interval_model(kind="gaussian_box", bounds=(0., 0.))
    with pytest.raises(ValueError, match="positive width"):
        compile_template(t, arrays=arrays)


def test_empty_interval_with_mean_field():
    from cffg import Engine, RunStatus, compile_template
    from cffg.core import BlobRef, ConstraintKind, ConstraintSpec, FactorSpec, PortRole, PortSpec, VariableSpec

    template, arrays = _overlapping_intervals()
    for edge in ("x", "y"):
        template.variables[edge] = VariableSpec(edge, 2)
        template.ports[edge] = PortSpec(edge, edge, PortRole.DATA)
    template.blobs["matrix"] = BlobRef("matrix", "matrix.npy")
    arrays["matrix"] = np.full((2, 2), .5)
    template.factors["channel"] = FactorSpec("channel", "matrix_cat", {"in": "x", "out": "y"},
                                              param_blobs={"matrix": "matrix"})
    template.constraints.append(ConstraintSpec(ConstraintKind.MEAN_FIELD, "channel"))
    engine = Engine(compile_template(template, arrays=arrays))
    state = engine.bind_data(engine.init_state(), {"reading": [-2., -.25], "x": 1, "y": 1})
    assert engine.run(state, 20).status is RunStatus.INFEASIBLE
