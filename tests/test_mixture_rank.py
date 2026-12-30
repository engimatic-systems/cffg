"""Producer-owned rank certificates, without a global precision floor."""

from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cffg.kernels import gauss, mixg
from cffg.kernels.gaussian_components import backward_component, forward_component


def message(direction, eta, precision, matrix, noise, offset=None, components=1):
    output = matrix.shape[0]
    if offset is None:
        offset = jnp.zeros(output, dtype=matrix.dtype)
    rule = mixg.mixlin_forward if direction == "forward" else mixg.mixlin_backward
    return rule(
        eta[None], precision[None], jnp.zeros((1, components), matrix.dtype),
        jnp.broadcast_to(matrix, (1, components, *matrix.shape)),
        jnp.broadcast_to(offset, (1, components, output)),
        jnp.broadcast_to(noise, (1, components, output, output)),
    )


@pytest.mark.parametrize("dtype", [jnp.float32, pytest.param(jnp.float64, marks=pytest.mark.slow)])
def test_forward_rotated_nullspace_is_not_reclassified_after_reconstruction(dtype):
    matrix = jnp.array([[3.], [4.]], dtype)
    noise = jnp.eye(2, dtype=dtype)
    component = forward_component(jnp.zeros(1, dtype), jnp.zeros((1, 1), dtype),
                                  matrix, jnp.zeros(2, dtype), noise)
    assert bool(component.valid)
    assert not bool(component.normalizable)
    np.testing.assert_allclose(component.precision, np.array([[16., -12.], [-12., 9.]]) / 25,
                               rtol=32 * np.finfo(dtype).eps, atol=32 * np.finfo(dtype).eps)
    for evaluate in (message, jax.jit(message, static_argnames=("direction", "components"))):
        result = evaluate("forward", jnp.zeros(1, dtype), jnp.zeros((1, 1), dtype), matrix, noise)
        for value in result:
            np.testing.assert_array_equal(value, 0.)


@pytest.mark.parametrize("dtype", [jnp.float32, pytest.param(jnp.float64, marks=pytest.mark.slow)])
def test_backward_proportional_columns_preserve_the_shared_direction(dtype):
    matrix = jnp.array([[1., 2.], [2., 4.]], dtype)
    identity = jnp.eye(2, dtype=dtype)
    component = backward_component(jnp.zeros(2, dtype), identity, matrix,
                                   jnp.zeros(2, dtype), identity)
    assert bool(component.valid)
    assert not bool(component.normalizable)
    result = jax.jit(message, static_argnames=("direction", "components"))(
        "backward", jnp.zeros(2, dtype), identity, matrix, identity,
    )
    np.testing.assert_array_equal(result[0], 0.)
    np.testing.assert_allclose(result[1][0], .5 * matrix.T @ matrix,
                               rtol=64 * np.finfo(dtype).eps)


@pytest.mark.parametrize("dtype", [jnp.float32, pytest.param(jnp.float64, marks=pytest.mark.slow)])
def test_singular_output_information_can_still_inform_every_input_direction(dtype):
    matrix = jnp.array([[1.], [0.]], dtype)
    precision = jnp.diag(jnp.array([1., 0.], dtype))
    result = message("backward", jnp.array([2., 0.], dtype), precision, matrix,
                     jnp.eye(2, dtype=dtype))
    np.testing.assert_allclose(result[0], [[1.]], rtol=32 * np.finfo(dtype).eps)
    np.testing.assert_allclose(result[1], [[[.5]]], rtol=32 * np.finfo(dtype).eps)


@pytest.mark.parametrize("dtype,vector", [(jnp.float32, [2., 3.]), pytest.param(jnp.float64, [3., 4.], marks=pytest.mark.slow)])
def test_equilibration_does_not_amplify_an_annihilated_input_direction(dtype, vector):
    matrix = jnp.asarray(vector, dtype)[:, None]
    perpendicular = jnp.array([vector[1], -vector[0]], dtype)
    precision = jnp.outer(perpendicular, perpendicular) / (perpendicular @ perpendicular)
    identity = jnp.eye(2, dtype=dtype)
    component = backward_component(jnp.zeros(2, dtype), precision, matrix,
                                   jnp.zeros(2, dtype), identity)
    assert bool(component.valid)
    assert not bool(component.normalizable)
    result = message("backward", jnp.zeros(2, dtype), precision, matrix, identity)
    for value in result:
        np.testing.assert_array_equal(value, 0.)


@pytest.mark.parametrize("dtype,noise", [
    (jnp.float32, [[1.4636034966, -.7008606791], [-.7008606791, 2.9060730934]]),
    (jnp.float64, [[1.6869178030638454, 1.8398016399284158],
                   [1.8398016399284158, 6.544232290923466]]),
])
def test_backward_rank_uses_incoming_subspace_not_subtractive_eigenvector_noise(dtype, noise):
    matrix = jnp.array([[0.], [1.]], dtype)
    precision = jnp.diag(jnp.array([1., 0.], dtype))
    noise = jnp.asarray(noise, dtype)
    component = jax.jit(backward_component)(jnp.zeros(2, dtype), precision, matrix,
                                          jnp.zeros(2, dtype), noise)
    assert bool(component.valid)
    assert not bool(component.normalizable)
    result = message("backward", jnp.zeros(2, dtype), precision, matrix, noise)
    for value in result:
        np.testing.assert_array_equal(value, 0.)


@pytest.mark.parametrize("dtype,information", [
    (jnp.float32, [1e-3, 1e5, 0.]),
    pytest.param(jnp.float64, [1e-8, 1e8, 0.], marks=pytest.mark.slow),
])
def test_singular_incoming_subspace_preserves_independently_scaled_information(dtype, information):
    incoming = jnp.diag(jnp.asarray(information, dtype))
    matrix = jnp.eye(3, dtype=dtype)[:, :2]
    result = message("backward", jnp.zeros(3, dtype), incoming, matrix, jnp.eye(3, dtype=dtype))
    expected = np.asarray(information[:2]) / (1 + np.asarray(information[:2]))
    tolerance = 64 * np.finfo(dtype).eps
    np.testing.assert_allclose(result[1][0], np.diag(expected), rtol=tolerance, atol=0)


@pytest.mark.parametrize("dtype", [jnp.float32, pytest.param(jnp.float64, marks=pytest.mark.slow)])
@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_coordinate_rescaling_preserves_proper_covariance_branch(dtype, direction):
    # Twelve orders of coordinate scale are not twelve orders of uncertainty.
    scales = np.array([1e-6, 1., 1e6])
    matrix = jnp.diag(jnp.asarray(scales, dtype))
    noise = jnp.diag(jnp.asarray(1 / scales**2, dtype))
    incoming_precision = jnp.eye(3, dtype=dtype) if direction == "forward" else noise
    eta = jnp.zeros(3, dtype)
    result = message(direction, eta, incoming_precision, matrix, noise)
    expected = np.diag(.5 / scales**2) if direction == "forward" else np.eye(3) * .5
    np.testing.assert_allclose(result[0], 0., atol=0)
    np.testing.assert_allclose(result[1][0], expected, rtol=128 * np.finfo(dtype).eps, atol=0)
    assert bool(gauss._pd_ok(incoming_precision))


@pytest.mark.parametrize("dtype,large", [(jnp.float32, 1e30), pytest.param(jnp.float64, 1e200, marks=pytest.mark.slow)])
def test_invalid_predictive_covariance_cannot_expose_an_inverse_placeholder(dtype, large):
    identity = jnp.ones((1, 1), dtype)
    component = forward_component(jnp.zeros(1, dtype), identity,
                                  identity * large, jnp.zeros(1, dtype), identity)
    assert not bool(component.valid)
    result = message("forward", jnp.zeros(1, dtype), identity, identity * large, identity)
    assert all(np.isnan(value).all() for value in result)


@pytest.mark.parametrize("dtype,large", [(jnp.float32, 1e30), pytest.param(jnp.float64, 1e200, marks=pytest.mark.slow)])
def test_invalid_backward_gram_is_not_a_rank_deficient_initialization(dtype, large):
    identity = jnp.ones((1, 1), dtype)
    result = message("backward", jnp.zeros(1, dtype), identity * large,
                     identity * large, identity * large)
    assert all(np.isnan(value).all() for value in result)


@pytest.mark.parametrize("direction", ["forward", "backward"])
@pytest.mark.parametrize("problem", ["indefinite", "nonsymmetric"])
def test_invalid_input_is_failure_not_initialization(direction, problem):
    precision = -jnp.eye(2) if problem == "indefinite" else jnp.array([[1., 1.], [0., 1.]])
    result = message(direction, jnp.zeros(2), precision, jnp.eye(2), jnp.eye(2))
    assert all(np.isnan(value).all() for value in result)


@pytest.mark.parametrize("dtype", [jnp.float32, pytest.param(jnp.float64, marks=pytest.mark.slow)])
def test_large_rank_deficient_map_and_vmap_members_are_independent(dtype):
    dimension = 30
    identity = jnp.eye(dimension, dtype=dtype)
    singular = identity.at[:, -1].set(identity[:, 0])
    matrices = jnp.stack((identity, singular))

    def evaluate(matrix):
        return message("backward", jnp.zeros(dimension, dtype), identity, matrix,
                       identity, components=32)

    batched = jax.jit(jax.vmap(evaluate))(matrices)
    np.testing.assert_allclose(batched[1][0, 0], np.eye(dimension) * .5,
                               rtol=128 * np.finfo(dtype).eps, atol=0)
    np.testing.assert_allclose(batched[1][1, 0], .5 * singular.T @ singular,
                               rtol=128 * np.finfo(dtype).eps, atol=128 * np.finfo(dtype).eps)
    for index in range(2):
        single = evaluate(matrices[index])
        for actual, expected in zip(batched, single):
            np.testing.assert_allclose(actual[index], expected, rtol=128 * np.finfo(dtype).eps)


@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_proper_component_gradients_match_scalar_covariance_oracle(direction):
    def production(value):
        matrix = value.reshape(1, 1)
        result = message(direction, jnp.array([.7]), jnp.array([[2.]]),
                         matrix, jnp.array([[3.]]), jnp.array([.2]))
        return jnp.concatenate([array.ravel() for array in result])

    def oracle(value):
        if direction == "forward":
            precision = 1 / (1 / 3 + value[0]**2 / 2)
            eta = precision * (.2 + value[0] * .7 / 2)
        else:
            precision = value[0]**2 / (1 / 3 + 1 / 2)
            eta = value[0] * (.7 / 2 - .2) / (1 / 3 + 1 / 2)
        return jnp.stack((eta, precision))

    for derivative in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(jax.jit(derivative(production))(jnp.array([1.3])),
                                   derivative(oracle)(jnp.array([1.3])), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_proper_matrix_gradients_do_not_differentiate_unused_repeated_eigenspace(direction):
    identity = jnp.eye(2)

    def production(matrix):
        return message(direction, jnp.zeros(2), identity, matrix, identity)[1][0]

    def oracle(matrix):
        return jnp.linalg.inv(identity + matrix @ matrix.T) if direction == "forward" else matrix.T @ matrix / 2

    for derivative in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(jax.jit(derivative(production))(identity),
                                   derivative(oracle)(identity), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_backward_certificate_distinguishes_constant_and_lost_information(dtype):
    from cffg.vm.mixture_rank import BackwardStatus as S, classify

    eye = jnp.eye(2, dtype=dtype)
    along = jnp.asarray([3., 4.], dtype)
    across = jnp.asarray([-4., 3.], dtype)
    lo = jnp.outer(along, along)
    constant = jnp.outer(across, along)
    matrices = jnp.stack([eye, constant])
    both = jnp.zeros(2, dtype)
    first = jnp.asarray([0., -jnp.inf], dtype)
    last = first[::-1]
    evaluate = jax.jit(classify)
    assert evaluate(lo, last, matrices, False, True) == S.CONSTANT
    assert evaluate(lo, both, matrices, False, True) == S.DROPPED_INFORMATION
    assert evaluate(lo, first, matrices, False, True) == S.PRESERVED
    assert evaluate(eye, first, matrices, False, True) == S.PRESERVED
    assert evaluate(eye, last, matrices, True, True) == S.PRESERVED
    assert evaluate(eye, both, matrices, True, False) == S.VACUOUS
    assert evaluate(lo * 0, both, matrices, False, True) == S.VACUOUS
    assert evaluate(lo, jnp.full_like(both, -jnp.inf), matrices, False, True) == S.EMPTY_SUPPORT
    assert evaluate(lo * 0, last, matrices, False, True, eta=along) == S.CONSTANT
    assert evaluate(lo * 0, first, matrices, False, True, eta=along) == S.DROPPED_LINEAR_TERM
    assert evaluate(lo, first, matrices, False, True, eta=across) == S.DROPPED_LINEAR_TERM
    assert evaluate(lo, last, matrices, False, True, eta=along) == S.CONSTANT


def two_sensors():
    from cffg.core import BlobRef, FactorSpec, PortRole, PortSpec, Template, VariableSpec

    t = Template("two coordinate sensors")
    t.variables = {k: VariableSpec(k, dim=2) for k in ("x", "left", "right")}
    t.factors["prior"] = FactorSpec("prior", "gaussian", {"out": "x"},
                                    param_blobs={"mean": "m", "cov": "P"})
    t.factors["fork"] = FactorSpec("fork", "equality", {"a": "x", "b": "left", "c": "right"})
    arrays = dict(m=np.zeros(2), P=np.eye(2), Q=np.ones((2, 1, 1)), b=np.zeros((2, 1)),
                  habit=np.array([.4, .6]))
    for index, edge in enumerate(("left", "right")):
        selector, out = "s" + edge, "y" + edge
        t.variables[selector] = VariableSpec(selector, cardinality=2)
        t.variables[out] = VariableSpec(out, dim=1)
        t.ports[out] = PortSpec(out, out, PortRole.DATA)
        t.factors[selector] = FactorSpec(selector, "categorical", {"out": selector},
                                         param_blobs={"statistic": "habit"})
        arrays[edge] = np.tile(np.eye(2)[index], (2, 1, 1))
        t.factors[edge] = FactorSpec(edge, "gaussian_mixture_linear",
                                     {"in": edge, "out": out, "selector": selector},
                                     param_blobs={"matrix": edge, "offset": "b", "cov": "Q"})
    t.blobs = {name: BlobRef(name, name + ".npy") for name in arrays}
    return t, arrays, {"yleft": [2.], "yright": [-1.]}


def test_incompatible_backward_ranges_do_not_authorize_a_colony_decision():
    from cffg import RunStatus
    from cffg.agents.colony import Colony
    from cffg.vm.runtime_types import InferenceError

    t, arrays, readings = two_sensors()
    arrays["left"][1, 0] = [0., 1.]
    colony = Colony()
    bad = colony.spawn(t, arrays, observations=readings)
    good = colony.spawn(t, dict(arrays, habit=np.array([1., 0.])), observations=readings)
    missing = colony.spawn(t, arrays, observations=dict.fromkeys(readings))
    results = colony.run(40, tol=1e-6)
    assert results[bad].status is RunStatus.UNSUPPORTED
    assert results[bad].failure.factor == "left"
    assert results[bad].failure.phase == "mixture_backward"
    with pytest.raises(InferenceError):
        results[bad].require_converged()
    results[good].require_converged()
    results[missing].require_converged()
    engine = next(iter(colony.engines.values()))
    np.testing.assert_allclose(engine.gaussian_marginal(results[good].state, "x")[0], [1., -.5])


def test_complementary_observations_and_held_ledger_have_no_evidence_bound():
    from scipy.integrate import quad
    from scipy.stats import norm

    from cffg import Engine, compile_template

    t, arrays, data = two_sensors()
    engine = Engine(compile_template(t, arrays=arrays))
    run = engine.run(engine.bind_data(engine.init_state(), data), 30, tol=1e-8)
    mean, cov = engine.gaussian_marginal(run.require_converged(), "x")
    np.testing.assert_allclose(mean, [1., -.5])
    np.testing.assert_allclose(cov, .5 * np.eye(2))
    assert run.free_energies[-1] == pytest.approx(-norm.logpdf([2., -1.], scale=np.sqrt(2)).sum())

    arrays.update(b=np.array([[-1.], [1.]]), habit=np.array([.5, .5]))
    for z, sign in [(0., -1), (1.5, 1)]:
        arrays["m"][0] = z
        engine = Engine(compile_template(t, arrays=arrays))
        obs = {"yleft": [0.], "yright": None}
        run = engine.run(engine.bind_data(engine.init_state(), obs), 40, tol=1e-8)
        mean, cov = engine.gaussian_marginal(run.require_converged(), "x")
        # N(0, 2) projected likelihood times N(z, 1).
        np.testing.assert_allclose(mean, [2 * z / 3, 0.], atol=1e-12)
        np.testing.assert_allclose(cov, np.diag([2/3, 1.]))

        def density(x):
            return norm.pdf(x - z) * .5 * (norm.pdf(x - 1) + norm.pdf(x + 1))

        mass = quad(density, -np.inf, np.inf)[0]
        tilted = quad(lambda x: (x - z)**2 * density(x), -np.inf, np.inf)[0] / mass
        # The prior quadratic uses the projected marginal. The local
        # likelihood node retains the exact tilted conditional moments.
        difference = run.free_energies[-1] + np.log(mass)
        assert sign * difference > 0
        assert difference == pytest.approx(.5 * (2/3 + (z/3)**2 - tilted), abs=1e-10)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_rotated_partial_likelihood_uses_projected_volume_and_component_scale(dtype):
    # For y=3 and v=[2,-1]x, component distributions of v have means
    # 2 and 1, variances 2 and .5 and integrated masses 1 and 1/2.
    v = jnp.array([2., -1.], dtype)
    a = jnp.array([1., 2.], dtype)[:, None, None] * v[None, None, :]
    h, j = mixg.mixlin_backward(
        jnp.array([[3.]], dtype), jnp.ones((1, 1, 1), dtype), jnp.zeros((1, 2), dtype),
        a[None], jnp.ones((1, 2, 1), dtype), jnp.ones((1, 2, 1, 1), dtype),
    )
    m = 5/3
    variance = (2 * (2 + (2 - m)**2) + .5 + (1 - m)**2) / 3
    tol = 128 * np.finfo(dtype).eps
    np.testing.assert_allclose(h[0], v * m / variance, rtol=tol)
    np.testing.assert_allclose(j[0], np.outer(v, v) / variance, rtol=tol)
    np.testing.assert_allclose(j[0] @ np.array([1., 2.]), 0, atol=tol)


@pytest.mark.parametrize("dtype,tight", [(jnp.float32, 1e12), (jnp.float64, 1e32)])
def test_tight_sibling_keeps_both_backward_directions(dtype, tight):
    from cffg.vm.mixture_rank import BackwardStatus as S, classify

    matrix = jnp.array([[1., 1.], [1., -1.], [0., 0.]], dtype)
    precision = jnp.diag(jnp.array([tight, 1., 0.], dtype))
    noise = jnp.eye(3, dtype=dtype)
    target = jnp.array([0., 3., 0.], dtype)
    backward = jax.jit(message, static_argnames=("direction", "components"))
    eta, lam = backward("backward", target, precision, matrix, noise, components=2)
    # Effective precisions along the sum and difference are tight/(1+tight) and 1/2.
    tol = 64 * np.finfo(dtype).eps
    np.testing.assert_allclose(lam[0], [[1.5, .5], [.5, 1.5]], rtol=tol)
    np.testing.assert_allclose(eta[0], [1.5, -1.5], rtol=tol)
    # Correlation mixes the tight and ordinary channels in the source
    # eigenbasis. The effective precision still has a well-conditioned limit.
    coupling = .5 * tight**.5
    correlated = precision.at[0, 1].set(coupling).at[1, 0].set(coupling)
    inverse = np.array([[2., -coupling], [-coupling, 1. + tight]]) / (1.75 * tight + 2.)
    g = np.eye(2) - inverse
    design = np.asarray(matrix[:2])
    eta, lam = backward("backward", target, correlated, matrix, noise, components=2)
    np.testing.assert_allclose(lam[0], design.T @ g @ design, rtol=tol, atol=tol)
    np.testing.assert_allclose(eta[0], design.T @ inverse @ np.asarray(target[:2]), rtol=tol, atol=tol)
    mixed = jnp.stack([matrix, matrix.at[1].set(0.)])
    evaluate = jax.jit(classify)
    assert evaluate(precision, jnp.zeros(2, dtype), mixed, False, True) == S.DROPPED_INFORMATION
    first = jnp.array([0., -jnp.inf], dtype)
    assert evaluate(precision, first, mixed, False, True) == S.PRESERVED


def test_final_cavity_rejects_dropped_nullspace_tilt():
    from cffg import Engine, RunStatus, compile_template
    from cffg.vm import run_results
    from cffg.vm.runtime_types import InferenceError, RunResult, _replace
    from hybrid_planning_fixture import planning_fixture

    t, arrays, _ = planning_fixture(horizon=1)
    arrays["A"] = np.tile(np.eye(2), (3, 1, 1))
    engine = Engine(compile_template(t, arrays=arrays))
    state = engine.init_state()
    arena = engine.arena
    slot = arena.mix_groups[0].g_gather[0, 0]
    eta = arena.g_eta_indices(slot, 2)
    lam = arena.g_lam_indices(slot, 2)
    for h, j in (([0., 5.], [0., 0.]), ([2., 5.], [1., 0.])):
        cavity = _replace(state, g_eta=state.g_eta.at[eta].set(jnp.array(h)),
                         g_lam=state.g_lam.at[lam].set(jnp.diag(jnp.array(j))))
        candidate = RunResult(cavity, RunStatus.CONVERGED, 1, (0.,), (0.,), 0.)
        checked = run_results.check_mixtures(arena, candidate)
        assert checked.status is RunStatus.UNSUPPORTED
        assert checked.failure.factor == "dyn1"
        assert checked.failure.reason == "dropped_linear_term"
        with pytest.raises(InferenceError):
            checked.require_converged()


@pytest.mark.parametrize("dtype,scale", [(jnp.float32, 1e5), (jnp.float64, 1e15)])
def test_shared_units_precede_row_scaling(dtype, scale):
    from cffg.vm.mixture_rank import BackwardStatus as S, classify

    matrix = jnp.array([[scale, 1., 0., 0.], [scale, 0., 0., 0.], [0., 1., 1., 0.]], dtype)
    noise = jnp.eye(3, dtype=dtype)
    target = jnp.array([1., 2., 3.], dtype)
    status = classify(noise, jnp.zeros(2, dtype), jnp.stack([matrix, matrix]), False, True)
    assert status == S.PRESERVED
    h, j = message("backward", target, noise, matrix, noise, components=2)
    units = np.array([scale, 1., 1., 1.])
    design = np.asarray(matrix) / units
    tol = 256 * np.finfo(dtype).eps
    np.testing.assert_allclose(h[0] / units, .5 * design.T @ target, rtol=tol, atol=tol)
    np.testing.assert_allclose(j[0] / units[:, None] / units, .5 * design.T @ design,
                               rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype,scales", [(jnp.float32, [1e2, 1e3]), (jnp.float64, [1e5, 1e8])])
def test_rotated_channel_has_only_one_backward_direction(dtype, scales):
    from cffg.kernels.gaussian_components import backward_evidence
    from cffg.vm.mixture_rank import BackwardStatus as S, classify

    eye = jnp.eye(2, dtype=dtype)
    maps = jnp.stack([eye, eye.at[1, 1].set(2.)])
    weights = jnp.zeros(2, dtype)
    noise = jnp.stack([eye, eye])

    def evaluate(u):
        precision = jnp.outer(u, u)
        evidence = backward_evidence(precision, eye, False, eye)
        component = backward_component(u, precision, eye, weights, eye)
        code = classify(precision, weights, maps, False, True, noise, u)
        h, j = mixg.mixlin_backward(u[None], precision[None], weights[None], maps[None],
                                    jnp.zeros((1, 2, 2), dtype), noise[None])
        return evidence, component, code, h, j

    # The last two outer products can round to positive Cholesky pivots.
    u = np.array([[scales[0], 1.], [scales[1], 1.], [.31, .132], [.1, .3]])
    evidence, component, code, h, j = jax.jit(jax.vmap(evaluate))(jnp.array(u, dtype))
    assert evidence.valid.all() and evidence.resolved.all()
    np.testing.assert_array_equal(evidence.rank, 1)
    assert component.valid.all() and not component.normalizable.any()
    denominator = 1 + (u * u).sum(axis=1)
    tol = 64 * np.finfo(dtype).eps
    np.testing.assert_allclose(component.eta, u / denominator[:, None], rtol=tol)
    np.testing.assert_allclose(component.precision, u[:, :, None] * u[:, None, :] /
                               denominator[:, None, None], rtol=tol)
    np.testing.assert_array_equal(code, S.DROPPED_INFORMATION)
    np.testing.assert_array_equal(h, 0.)
    np.testing.assert_array_equal(j, 0.)


@pytest.mark.parametrize("dtype,scales", [(jnp.float32, [1e6, 1e12]), (jnp.float64, [1e15, 1e32])])
def test_tight_channel_does_not_hide_a_flat_direction_tilt(dtype, scales):
    from cffg.vm.mixture_rank import BackwardStatus as S, classify

    matrix = jnp.array([[1., 1.], [1., -1.]], dtype)
    maps = jnp.stack([matrix, matrix.at[1].set(0.)])
    noise = jnp.stack([jnp.eye(2, dtype=dtype), jnp.array([[2., .5], [.5, 1.]], dtype)])
    both = jnp.zeros(2, dtype)
    last = jnp.array([-jnp.inf, 0.], dtype)

    def evaluate(tight):
        precision = jnp.diag(jnp.array([tight, 0.], dtype))
        eta = jnp.array([tight, 1.], dtype)
        return (classify(precision, both, maps, False, True, noise, eta),
                classify(precision, last, maps, False, True, noise, eta),
                classify(precision, both, maps, False, True, noise, eta.at[1].set(0.)))

    lost, excluded, clean = jax.jit(jax.vmap(evaluate))(jnp.array(scales, dtype))
    np.testing.assert_array_equal(lost, S.DROPPED_LINEAR_TERM)
    assert (excluded != S.DROPPED_LINEAR_TERM).all()
    np.testing.assert_array_equal(clean, excluded)


def test_rotated_channel_noise_derivative_uses_the_gaussian_integral():
    u = jnp.array([1e8, 1.])
    eye = jnp.eye(2)

    def projected(weight):
        component = backward_component(u, jnp.outer(u, u), eye, jnp.zeros(2), weight * eye)
        return jnp.concatenate([component.eta, component.precision.ravel()])

    # The common multiplier is w / (w + u.T u).
    expected = (u @ u) / (1 + u @ u)**2 * jnp.concatenate([u, jnp.outer(u, u).ravel()])
    for derivative in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(jax.jit(derivative(projected))(1.), expected, rtol=64 * np.finfo(float).eps)

@pytest.mark.parametrize("dtype", [jnp.float32, pytest.param(jnp.float64, marks=pytest.mark.slow)])
def test_forward_free_coordinate_mapped_alongside_a_proper_parent(dtype):
    # One independent incoming coordinate has not yet received a prior. Its
    # image is unbounded for every nonzero gain, even beside a stiff channel.
    eta = jnp.zeros(2, dtype)
    precision = jnp.diag(jnp.array([0., 1.], dtype))
    noise = jnp.array([[4.083748]], dtype)

    def apply(gain):
        matrix = jnp.array([[gain, 1.0018137]], dtype)
        return message("forward", eta, precision, matrix, noise)

    scales = jnp.asarray([.3657404, .01, 100., 0., jnp.inf], dtype)
    for run in (jax.vmap(apply), jax.jit(jax.vmap(apply))):
        h, p = run(scales)
        np.testing.assert_array_equal(h[:4], 0.)
        np.testing.assert_array_equal(p[:3], 0.)
        expected = 1 / (1 / 4.083748 + 1.0018137**2)
        np.testing.assert_allclose(p[3], expected, rtol=64 * np.finfo(dtype).eps)
        assert np.isnan(h[-1]).all() and np.isnan(p[-1]).all()


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_forward_rotated_incoming_rank_one_and_nullspace_tilt(dtype):
    # Rotating both this input and the map cannot change the output.
    angles = jnp.asarray(np.deg2rad(np.arange(0, 180, 3)), dtype)
    noise = jnp.array([[4.083748]], dtype)
    gain = jnp.array([[.3657404, 1.0018137]], dtype)

    def rotate(angle):
        source = jnp.array([-jnp.sin(angle), jnp.cos(angle)])
        free = jnp.array([jnp.cos(angle), jnp.sin(angle)])
        matrix = gain @ jnp.stack((free, source))
        prior = jnp.outer(source, source)
        ordinary = message("forward", jnp.zeros(2, dtype), prior, matrix, noise)
        tilted = forward_component(free, prior, matrix, jnp.zeros(1, dtype), noise)
        # Mapping only the informed coordinate leaves a proper image.
        supported = forward_component(2 * source, prior, source[None, :],
                                      jnp.zeros(1, dtype), noise)
        return ordinary, tilted, supported

    (eta, precision), tilted, supported = jax.jit(jax.vmap(rotate))(angles)
    np.testing.assert_array_equal(eta, 0.)
    np.testing.assert_array_equal(precision, 0.)
    assert tilted.valid.all() and not tilted.normalizable.any()
    np.testing.assert_array_equal(tilted.precision, 0.)
    tol = 128 * np.finfo(dtype).eps
    np.testing.assert_allclose(tilted.eta, 1 / .3657404, rtol=tol)
    assert supported.valid.all() and supported.normalizable.all()
    expected = 1 / (1 + 1 / 4.083748)
    np.testing.assert_allclose(supported.precision, expected, rtol=tol)
    np.testing.assert_allclose(supported.eta, 2 * expected, rtol=tol)


def test_singular_projection_derivative_and_invisible_tilt():
    h, p = jnp.array([0., 2.]), jnp.diag(jnp.array([0., 1.]))
    w = jnp.array([[2.]])

    def image(a):
        return forward_component(h, p, jnp.array([[0., a]]), jnp.zeros(1), w).eta[0]

    # The first coordinate integrates to a common scale only without a tilt.
    expected = lambda a: 2 * a / (.5 + a**2)
    np.testing.assert_allclose(jax.grad(image)(1.5), jax.grad(expected)(1.5), atol=1e-10)
    tilted = forward_component(h.at[0].set(1.), p, jnp.array([[0., 1.]]), jnp.zeros(1), w)
    assert not tilted.valid


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_free_image_rank_is_independent_of_finite_gain_and_noise_scales(dtype):
    h = jnp.zeros(2, dtype)
    p = jnp.diag(jnp.array([0., 1.], dtype))
    eye = jnp.eye(2, dtype=dtype)

    def solve(g, weight):
        gain = jnp.array([[1., g], [0., 1.]], dtype)

        def image(offset):
            return forward_component(h, p, gain, offset, eye)

        pair = image(h)
        prior = p.at[1, 1].set(weight)
        ones = jnp.ones((1, 2), dtype)
        scalar = forward_component(h, prior, ones, h[:1], eye[:1, :1])
        sent = message("forward", h, prior, ones, eye[:1, :1]), message("forward", h, p, gain, eye)
        free = forward_component(h, jnp.zeros_like(p), jnp.array([[1., 1.], [1., -1.]], dtype),
                                 h, eye.at[0, 0].set(g**2))
        slope = jax.jvp(lambda b: image(b).eta, (h,), (eye[1],))[1]
        return pair, scalar, free, slope, sent

    scales = jnp.array([1., 1e3, 1e6, 1e7, 1e15, 1e17], dtype)
    weights = (1 / scales**2).at[1].set(1e-13)
    pair, scalar, free, slope, sent = jax.jit(jax.vmap(solve))(scales, weights)
    for outgoing in jax.tree.leaves(sent):
        np.testing.assert_array_equal(outgoing, 0.)
    for result in (pair, scalar, free):
        assert result.valid.all() and not result.normalizable.any()
    np.testing.assert_array_equal(scalar.precision, 0.)
    np.testing.assert_array_equal(free.precision, 0.)
    expected = np.broadcast_to(np.diag([0., .5]), pair.precision.shape)
    np.testing.assert_allclose(pair.precision, expected, atol=64 * np.finfo(dtype).eps)
    np.testing.assert_allclose(slope, expected[:, 1], atol=64 * np.finfo(dtype).eps)


@pytest.mark.parametrize("dtype,scale", [(jnp.float32, 1e7), (jnp.float64, 1e15)])
def test_nearly_parallel_gain_retains_its_transverse_component(dtype, scale):
    angles = np.deg2rad(np.arange(0, 180, 3))
    c, s = np.cos(angles), np.sin(angles)
    rotations = np.array([[c, -s], [s, c]]).transpose(2, 0, 1)
    gains = jnp.asarray(rotations @ np.array([[1., scale], [0., 1.]]), dtype)
    h, p = jnp.zeros(2, dtype), jnp.diag(jnp.array([0., 1.], dtype))

    def solve(gain):
        return forward_component(h, p, gain, h, jnp.eye(2, dtype=dtype))

    def expected(gain):
        # The stored coefficients can differ materially from the ideal rotation.
        a, b, c, d = (Fraction(float(x)) for x in gain.flat)
        transverse_sq = (a * d - b * c)**2 / (a * a + c * c)
        return float(1 / (1 + transverse_sq))

    result = jax.jit(jax.vmap(solve))(gains)
    assert result.valid.all() and not result.normalizable.any()
    np.testing.assert_allclose(np.trace(result.precision, axis1=1, axis2=2),
                               list(map(expected, np.asarray(gains))), rtol=64 * np.finfo(dtype).eps)


def test_informative_subspace_sees_tilt_shift_in_correlated_noise():
    gain = jnp.array([[1., .5], [0., 1.]])
    noise = jnp.linalg.inv(jnp.array([[2., .3], [.3, 1.]]))
    source = jnp.diag(jnp.array([0., 1.]))
    h, b = jnp.array([.4, .6]), jnp.array([.7, -.8])
    result = forward_component(h, source, gain, b, noise)
    assert result.valid and not result.normalizable
    np.testing.assert_allclose(result.precision, np.diag([0., .5]), atol=1e-12)
    np.testing.assert_allclose(result.eta, [.4, (-.8 + .6 - .5 * .4 - .3 * .4) / 2], atol=1e-12)


def test_partial_forward_keeps_a_stable_residual_basis_for_a_nearly_axial_gain():
    # Row balancing the free column is useful for rank but can make two
    # residual rows nearly parallel if it also chooses their coordinates.
    args = (
        jnp.array([.4, -.5, .2]),
        jnp.diag(jnp.array([0., 1.7, 2.3])),
        jnp.array([[4.8, .2, .3], [-1.7e-6, 3., -.4], [.51, .7, 4.]]),
        jnp.array([1., .3, -.7]),
        jnp.array([[2., .5, -.1], [.5, 1., .3], [-.1, .3, 2.3]]),
    )
    direction = (
        jnp.array([.1, -.7, 1.]),
        jnp.diag(jnp.array([0., .5, .2])),
        jnp.eye(3),
        jnp.ones(3),
        jnp.eye(3),
    )

    def dense(h, p, a, b, w):
        # The conditional precision is well conditioned in this reference.
        gain = jnp.linalg.solve(a.T @ w @ a + p, a.T @ w).T
        prec = w - gain @ a.T @ w
        return gain @ h + prec @ b, prec

    def actual(*inputs):
        out = forward_component(*inputs)
        return out.eta, out.precision

    expected = jax.jvp(dense, args, direction)
    p, v = jax.tree.map(lambda x: x.astype(jnp.float32), (args, direction))
    result = jax.jvp(actual, p, v)
    for value, reference in zip(jax.tree.leaves(result), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(value, reference, rtol=2e-5, atol=2e-6)
