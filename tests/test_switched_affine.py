"""Mass, parent-specific rank and joint moments for affine switching rules."""

from math import fsum

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import norm

from cffg import Engine
from cffg.core import PortRole, PortSpec
from cffg.kernels import switched_affine
from cffg.vm.execution.parameters import MixtureParameters
from cffg.vm.runtime_types import RunStatus
from switched_affine_fixture import windows
from test_multiparent_gaussian import factor


@pytest.mark.parametrize("x64,schedule", [(True, "auto"), (False, "flood")])
def test_exact_input_deterministic_moments_and_signed_owners(x64, schedule):
    # No projection error on either side of an isolated live component.
    with jax.enable_x64(x64):
        t, arrays, _ = windows(False, masses=(0., 1., 0.))
        e = Engine.from_template(t, arrays=arrays, reserve=not x64, schedule=schedule)
        tol = 1e-9 if x64 else 6e-5
        s = e.bind_data(e.init_state(), {"applied": [.2], "reading": [.6]})
        r = e.run(s, 50, tol=tol)
        st = r.require_converged()
        cond = e.condition_discrete(s, max_assignments=9)
        assert cond.status is RunStatus.CONVERGED, cond.reason
        assert cond.free_energy == pytest.approx(-norm.logpdf(.8), abs=tol)
        np.testing.assert_allclose(e.gaussian_marginal(st, "next")[0], .2, atol=tol)
        np.testing.assert_allclose(e.gaussian_marginal(st, "u")[1], 0., atol=tol)
        ledger = e.fe_breakdown(st)
        assert fsum(row.total for row in ledger.entries) == pytest.approx(cond.free_energy, abs=tol)
        assert len([r for r in ledger.entries if r.owner_name == "step"]) == 1
        assert ledger.total == pytest.approx(e.bfe(st), abs=tol)
        assert e.objective_contract["evidence_bound"] is None
        stats = e.gaussian_node_stats(st, centered=True)["step"]
        np.testing.assert_array_equal(stats["responsibility"], [0., 1., 0.])
        np.testing.assert_allclose(stats["mean"][1], [.2, .4, .2], atol=tol)
        np.testing.assert_allclose(stats["cov_yx"][1],
                                   [[.25, 0.]], atol=tol)
        np.testing.assert_allclose(stats["cov_xx"][1], [[.75, 0.], [0., 0.]], atol=tol)
        raw = e.gaussian_node_stats(st)["step"]
        np.testing.assert_allclose(raw["Syx"][1], [[.33, .04, .2]], atol=tol)
        np.testing.assert_array_equal(raw["Syx"][[0, 2]], 0.)
        pred = e.gaussian_mixture_predictives(st)["step"]
        np.testing.assert_allclose(pred["mean"], -.2, atol=tol)
        np.testing.assert_allclose(pred["covariance"], .5, atol=tol)


def _parents(gains=(1., -1.), masses=(.8, .2), measured=None, dim=1):
    t, a, _ = windows(False, masses=masses, gains=gains, learn=False, dim=dim)
    t.agent = None
    del t.variables["s"], t.variables["y"], t.factors["modes"], t.factors["jump"], t.factors["sense"]
    factor(t, a, "label", "categorical", {"out": "gate"}, statistic=masses)
    t.ports.clear()
    if measured == "x":
        del t.factors["prior"]
    if measured:
        t.ports["point"] = PortSpec("point", measured, PortRole.DATA)
    factor(t, a, "act", "gaussian", {"out": "u"}, mean=[0.], cov=[[1.]])
    if measured != "next":
        factor(t, a, "goal", "gaussian", {"out": "next"}, mean=np.eye(1, dim)[0], cov=.5*np.eye(dim))
    return t, a


@pytest.mark.parametrize("x64,schedule", [(False, "flood"), (True, "auto")])
def test_staggered_input_information_reaches_the_same_controllable_state(x64, schedule):
    from cffg.core import Template, VariableSpec

    # The two observations of x are one hop apart. During flooding the
    # second coordinate carries information while the first is still free.
    t, arrays = Template("asynchronous"), {}
    for name in ("x", "left", "right", "u", "next", "v", "z", "relay"):
        t.variables[name] = VariableSpec(name, dim=2 if name in ("x", "left", "right") else 1)
    t.variables["s"] = VariableSpec("s", 2)
    factor(t, arrays, "tie", "equality", {"a": "x", "b": "left", "c": "right"})
    for key, source, out, matrix in (("a", "left", "z", [1., 0.]), ("b", "right", "v", [0., 1.]),
                                     ("delay", "z", "relay", [1.])):
        factor(t, arrays, key, "gaussian_linear", {"in": source, "out": out},
               matrix=[matrix], offset=[0.], cov=[[.5]])
    for edge, m, var in (("v", 0., .5), ("relay", 0., .5), ("u", 0., 1.), ("next", 1., .5)):
        factor(t, arrays, f"p_{edge}", "gaussian", {"out": edge}, mean=[m], cov=[[var]])
    factor(t, arrays, "mode", "categorical", {"out": "s"}, statistic=[.6, .4])
    row = [.3657404, 1.0018137]
    factor(t, arrays, "step", "gaussian_switched_affine",
           {"out": "next", "x0": "x", "x1": "u", "selector": "s"},
           matrix=[[[*row, b]] for b in (1., -1.)], offset=[[0.], [0.]],
           cov=[[[1. / 4.083748]]] * 2)
    with jax.enable_x64(x64):
        engine = Engine.from_template(t, arrays=arrays, schedule=schedule)
        result = engine.run(engine.init_state(), 50, tol=1e-9 if x64 else 1e-4)
        state = result.require_converged()
        # The backward mixture on u has mean .2 and adds .96 of spread
        # between the two possible signs. Then apply the unit prior.
        variance = 1.5 * row[0]**2 + row[1]**2 + 1 / 4.083748 + .5 + .96
        mean, cov = engine.gaussian_marginal(state, "u")
        tol = 2e-8 if x64 else 2e-4
        np.testing.assert_allclose(mean, .2 / (1 + variance), atol=tol)
        np.testing.assert_allclose(cov, variance / (1 + variance), atol=tol)


@pytest.mark.parametrize("x64,schedule", [(False, "flood"), (True, "auto")])
def test_full_rank_free_parent_starts_flat_then_recovers(x64, schedule):
    with jax.enable_x64(x64):
        t, a = _parents(dim=2, gains=(1., 1.))
        matrix = np.array([[.25, 0.], [.75, 1.]])
        a["step/matrix"][:, :, :2] = matrix
        engine = Engine.from_template(t, arrays=a, schedule=schedule)
        result = engine.run(engine.init_state(), 30, tol=1e-8 if x64 else 1e-5)
        state = result.require_converged()
        # The first flood sweep has no x prior. After it arrives, x and
        # both noises give a proper channel from u to the goal.
        weight = np.linalg.inv(matrix @ matrix.T + .75 * np.eye(2))[0, 0]
        m, c = engine.gaussian_marginal(state, "u")
        tol = 2e-8 if x64 else 2e-4
        np.testing.assert_allclose(m, weight / (1 + weight), atol=tol)
        np.testing.assert_allclose(c, 1 / (1 + weight), atol=tol)
        assert np.isfinite(engine.bfe(state))


def test_free_parent_distinguishes_zero_full_partial_and_invalid_images():
    a = jnp.array([[[0., 0.], [0., 0.]], [[1., 2.], [3., 4.]],
                   [[1., 2.], [2., 4.]], [[jnp.nan, 0.], [0., 1.]]], jnp.float32)
    offset = jnp.ones((4, 2), a.dtype)
    w = jnp.broadcast_to(4 * jnp.eye(2, dtype=a.dtype), (4, 2, 2))
    h, p = jnp.zeros(2, a.dtype), jnp.zeros((2, 2), a.dtype)
    from cffg.kernels.gaussian_components import forward_component

    forward = jax.jit(jax.vmap(forward_component, (None, None, 0, 0, 0)))
    result = forward(h, p, a, offset, w)
    np.testing.assert_array_equal(result.normalizable[:3], [True, False, False])
    constant = (result.precision == 0).all((-1, -2)) & (result.eta == 0).all(-1)
    np.testing.assert_array_equal(constant[:3], [False, True, False])
    np.testing.assert_array_equal(result.valid, [True, True, True, False])
    np.testing.assert_array_equal(result.eta[0], w[0] @ offset[0])
    np.testing.assert_array_equal(result.precision[0], w[0])


def test_backward_scan_preserves_vacuity_until_an_output_is_present():
    from cffg.vm.mixture_rank import BackwardStatus, backward_statuses

    t, a = _parents(dim=2, gains=(1., 0.), measured="next")
    e = Engine.from_template(t, arrays=a)
    initial = e.init_state()
    # A free input projects to only part of the output. There is no
    # information to drop until the measurement appears.
    assert dict(backward_statuses(e.arena, initial))["step"] is BackwardStatus.VACUOUS
    observed = e.bind_data(initial, {"point": [.1, .3]})
    assert dict(backward_statuses(e.arena, observed))["step"] is BackwardStatus.DROPPED_INFORMATION


def test_incomplete_parent_does_not_hide_an_invalid_likelihood():
    from cffg.vm.mixture_rank import BackwardStatus, backward_statuses
    from cffg.vm.runtime_types import _replace

    t, a = _parents(dim=2)
    a["step/matrix"][:, :, 1] = 0.
    e = Engine.from_template(t, arrays=a)
    initial = e.init_state()
    group, = e.arena.mix_groups
    output = e.arena.g_lam_indices(group.g_gather[:, 0], 2)
    bad = _replace(initial, g_lam=initial.g_lam.at[output].set(-jnp.eye(2)))
    assert dict(backward_statuses(e.arena, bad))["step"] is BackwardStatus.INVALID_RANK


def test_different_joint_row_spaces_share_one_input_subspace():
    t, a = _parents()
    e = Engine.from_template(t, arrays=a)
    st = e.run(e.init_state(), 20, tol=1e-8).require_converged()
    # Both parent-specific backward directions are full rank. A joint
    # projection of [.5, ±1] would lose both directions.
    joint = e.gaussian_node_stats(st, centered=True)["step"]
    np.testing.assert_allclose(joint["mean"], [[.75, .25, .5], [.75, .25, -.5]], atol=1e-10)
    np.testing.assert_allclose(joint["cov_yx"][:, 0], [[.125, .25], [.125, -.25]], atol=1e-10)
    np.testing.assert_allclose(joint["cov_xx"][:, 1, 0], [-.25, .25], atol=1e-10)
    # Backward to u mixes N(±1,1) before multiplying the unit prior.
    expected = .6 / (1. + 1. + .64)
    np.testing.assert_allclose(e.gaussian_marginal(st, "u")[0], expected, atol=1e-10)
    cond = e.condition_discrete(st, max_assignments=2)
    np.testing.assert_allclose(cond.gaussian_marginals["u"][0], .3, atol=1e-10)
    assert cond.free_energy != pytest.approx(e.bfe(st))


@pytest.mark.parametrize("measured", ["next", "x"])
def test_point_on_other_roles_and_zero_authority(measured):
    t, a = _parents(gains=(1., 0.), measured=measured)
    e = Engine.from_template(t, arrays=a)
    initial = e.bind_data(e.init_state(), {"point": [.3]})
    r = e.run(initial, 30, tol=1e-8)
    assert r.status is RunStatus.UNSUPPORTED
    assert r.failure.factor == "step" and r.failure.reason == "dropped_information"
    cond = e.condition_discrete(initial, max_assignments=2)
    assert cond.status is RunStatus.CONVERGED
    np.testing.assert_allclose(cond.gaussian_marginals[measured][0], .3)
    np.testing.assert_allclose(cond.gaussian_marginals[measured][1], 0., atol=1e-12)


def test_equal_gains_match_existing_affine_factor():
    t, a = _parents(gains=(.65, .65))
    new = Engine.from_template(t, arrays=a)
    result = new.run(new.init_state(), 30, tol=1e-9)
    result.require_converged()
    del t.factors["label"], t.variables["gate"]
    factor(t, a, "step", "gaussian_affine", {"out": "next", "x0": "x", "x1": "u"},
           matrix=[[.5, .65]], offset=[0.], cov=[[.25]])
    common = Engine.from_template(t, arrays=a)
    exact = common.run(common.init_state(), 1).require_converged()
    for key in ("u", "x", "next"):
        actual = new.gaussian_marginal(result.state, key)
        expected = common.gaussian_marginal(exact, key)
        for left, right in zip(actual, expected, strict=True):
            np.testing.assert_allclose(left, right, atol=2e-10)
    assert new.bfe(result.state) == pytest.approx(common.bfe(exact), abs=2e-10)


def test_free_inputs_vacuous_startup_invalid_precision_and_batched_rows():
    # Repeating a row across an outer batch and a member group must not
    # let the invalid lane contaminate the proper lane.
    dims = (1, 1, 1)
    h = jnp.zeros((2, 3, 1)).at[:, 0].set(1.)
    p = jnp.ones((2, 3, 1, 1))
    selector = jnp.log(jnp.array([[.6, .4], [.7, .3]]))
    params = MixtureParameters(jnp.ones((2, 2, 1, 1)), jnp.ones((2, 2, 1, 2)), jnp.zeros((2, 2, 1)))

    def read(precision):
        return switched_affine.messages(dims, None, selector, h, precision, params, None, None)[1][1]

    batch = jnp.stack((p, p.at[:, 2].set(0.), p.at[:, 2].set(-1.)))
    actual = jax.jit(jax.vmap(read))(batch)
    for rows, single in zip(actual, read(p), strict=True):
        np.testing.assert_allclose(rows[0], single, atol=1e-10)
        np.testing.assert_array_equal(rows[1], 0.)
        assert np.isnan(rows[2]).all()


@pytest.mark.slow
@pytest.mark.parametrize("x64", [False, True])
def test_partial_singular_channel_at_ten_dimensions(x64):
    with jax.enable_x64(x64):
        t, arrays = _parents(dim=10)
        e = Engine.from_template(t, arrays=arrays)
        r = e.run(e.init_state(), 35, tol=1e-8 if x64 else 1e-5)
        state = r.require_converged()
        target = np.r_[.25, np.zeros(9)]
        np.testing.assert_allclose(e.gaussian_marginal(state, "x")[0], target, atol=2e-5)
        assert np.isfinite(e.fe_breakdown(state).total)


def test_missing_input_integrates_a_free_coordinate_instead_of_clamping_zero():
    t, a = _parents()
    del t.factors["act"]
    t.ports["reading"] = PortSpec("reading", "u", PortRole.DATA)
    engine = Engine.from_template(t, arrays=a)
    for point, mean, variance, cost in [(None, .6, 1.64, 0.), ([0.], 0., 0., -norm.logpdf(1.))]:
        state = engine.bind_data(engine.init_state(), {"reading": point})
        exact = engine.condition_discrete(state, max_assignments=2)
        assert exact.free_energy == pytest.approx(cost, abs=1e-10)
        solved = engine.run(state, 50, tol=1e-9).require_converged()
        assert engine.bfe(solved) == pytest.approx(cost, abs=1e-10)
        m, v = engine.gaussian_marginal(solved, "u")
        np.testing.assert_allclose(m, mean, atol=1e-10)
        np.testing.assert_allclose(v, variance, atol=1e-10)


def test_command_and_component_permutations_do_not_share_a_matrix_axis():
    from dataclasses import replace
    from cffg.core import FactorAxisMap, VariableSpec
    from cffg.kernels import conj
    from cffg.vm.learn import Learnables

    t, a, _ = windows(False, dim=2)
    t.variables["u"] = VariableSpec("u", dim=2)
    t.agent = replace(t.agent, commands=("left", "right"))
    matrix = a["step/matrix"] = np.arange(24.).reshape(3, 2, 4)
    priors = tuple(conj.MNIW(np.c_[m, np.ones(2)], np.diag(np.arange(1., 6.)), np.eye(2), 5.)
                   for m in matrix)
    owner = Learnables(Engine.from_template(t, arrays=a), priors={"dynamics": priors})
    moved = FactorAxisMap(t).permute("u", [1, 0], a, priors=owner.initial_params)
    assert moved.template.agent.commands == ("right", "left")
    np.testing.assert_array_equal(moved.arrays["step/matrix"], matrix[..., [0, 1, 3, 2]])
    np.testing.assert_array_equal(moved.priors["dynamics"]["m"],
                                  owner.initial_params["dynamics"]["m"][..., [0, 1, 3, 2, 4]])
    np.testing.assert_array_equal(moved.priors["dynamics"]["lam"][0], np.diag([1., 2., 4., 3., 5.]))
    modes = FactorAxisMap(t).permute("gate", [2, 0, 1], a, priors=owner.initial_params)
    np.testing.assert_array_equal(modes.arrays["step/matrix"], matrix[[2, 0, 1]])


def test_hidden_selector_must_be_bound_to_the_control_law():
    from cffg.core import VariableSpec

    t, a, _ = windows(True)
    t.variables["other"] = VariableSpec("other", 3)
    factor(t, a, "unrelated", "categorical", {"out": "other"}, statistic=[.5, .3, .2])
    t.factors["step"].edges["selector"] = "other"
    t.ports["dangling"] = PortSpec("dangling", "gate", PortRole.GLUE)
    with pytest.raises(ValueError, match="shared boundary selector"):
        Engine.from_template(t, arrays=a)
