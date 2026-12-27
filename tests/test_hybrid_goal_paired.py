"""Public paired planning against a dense integral over each supported action path."""

from dataclasses import replace
from itertools import pairwise, product

import jax
import numpy as np
import pytest
from scipy.linalg import block_diag
from scipy.special import logsumexp, xlogy
from scipy.stats import multivariate_normal

from cffg import Engine, compile_template, set_params
from cffg.vm.bundle import load_bundle, save_bundle
from cffg.core import FactorSpec, PortRole, PortSpec, VariableSpec
from cffg.core.compose import scoped
from cffg.vm.runtime_types import _replace
from hybrid_planning_fixture import planning_fixture
from test_hybrid_goal_planning import _rectangular_chain, _set_role


def _path_scores(template, arrays, readings, root, stage_names, goal_names):
    """Push independent root/process noises through the model, then score all goals jointly."""

    def params(factor, *roles):
        blobs = template.factors[factor].param_blobs
        return [np.asarray(arrays[blobs[r]], np.float64) for r in roles]

    m0, p0 = params(root, "mean", "cov")
    dynamics = [params(dyn, "matrix", "offset", "cov") for _, dyn in stage_names]
    priors = [params(habit, "statistic")[0] for habit, _ in stage_names]
    # Specify observation times from the fixture independently of graph extraction.
    goals = [
        (t, *params(name, "matrix", "offset", "cov"), np.asarray(readings[key]))
        for t, name, key in goal_names
        if readings.get(key) is not None
    ]
    paths = np.array(list(product(*(np.flatnonzero(p) for p in priors))))
    log_prior = np.sum([np.log(p[paths[:, t]]) for t, p in enumerate(priors)], axis=0)
    log_goal = np.zeros(len(paths))
    for i, path in enumerate(paths):
        if not goals:
            continue
        cov = block_diag(
            p0, *(q[u] for u, (_, _, q) in zip(path, dynamics, strict=True))
        )
        width = len(cov)
        origin = np.eye(width)
        stop = len(m0)
        means = [m0]
        maps = [origin[:stop]]
        for u, (a, b, _) in zip(path, dynamics, strict=True):
            end = stop + len(b[u])
            means.append(a[u] @ means[-1] + b[u])
            maps.append(a[u] @ maps[-1] + origin[stop:end])
            stop = end
        mean = np.concatenate([c @ means[t] + d for t, c, d, _, _ in goals])
        design = np.vstack([c @ maps[t] for t, c, _, _, _ in goals])
        noise = block_diag(*(r for _, _, _, r, _ in goals))
        y = np.concatenate([v for _, _, _, _, v in goals])
        log_goal[i] = multivariate_normal.logpdf(
            y, mean, design @ cov @ design.T + noise
        )
    return paths, log_prior, log_goal


def _retained_scores(template, arrays, readings):
    h = sum(f.type == "gaussian_mixture_linear" for f in template.factors.values())
    return _path_scores(
        template,
        arrays,
        readings,
        "prior",
        [(f"hab{i}", f"dyn{i + 1}") for i in range(h)],
        [(i, f"goal{i}", f"g{i}") for i in range(1, h + 1)],
    )


def _assert_law(result, scores, selectors, *, exact=False, atol=2e-9):
    paths, log_prior, log_goal = scores
    assert result.log_evidence is None
    assert result.mode == "paired"
    assert len(result.trace) == result.sweeps + 1
    assert result.trace[-1] == result.free_energy
    assert (
        set(result.action_probabilities)
        == set(result.action_log_probabilities)
        == set(selectors)
    )
    assert set(result.pair_probabilities) == set(pairwise(selectors))
    assert result.converged == (result.status == "converged")
    singles = [np.asarray(result.action_probabilities[name]) for name in selectors]
    mass = singles[0][paths[:, 0]].copy()
    for t, name in enumerate(selectors):
        p = singles[t]
        active = np.isin(np.arange(len(p)), paths[:, t])
        assert np.all(p[active] > 0)
        np.testing.assert_array_equal(p[~active], 0)
        logs = np.asarray(result.action_log_probabilities[name])
        np.testing.assert_array_equal(np.isneginf(logs), ~active)
        np.testing.assert_allclose(logs[active], np.log(p[active]), rtol=0, atol=atol)
        if t:
            pair = np.asarray(result.pair_probabilities[selectors[t - 1], name])
            np.testing.assert_allclose(pair.sum(axis=0), p, rtol=0, atol=atol)
            np.testing.assert_allclose(
                pair.sum(axis=1), singles[t - 1], rtol=0, atol=atol
            )
            live_pair = np.outer(singles[t - 1] > 0, active)
            np.testing.assert_array_equal(pair[~live_pair], 0)
            assert np.all(pair[live_pair] >= 0)
            mass *= pair[paths[:, t - 1], paths[:, t]] / singles[t - 1][paths[:, t - 1]]
    np.testing.assert_allclose(mass.sum(), 1, atol=atol, rtol=0)
    entropy = -xlogy(mass, mass).sum()
    goal_nll = -mass @ log_goal
    prior_nll = -mass @ log_prior
    np.testing.assert_allclose(
        [
            result.expected_goal_nll,
            result.expected_action_nll,
            result.path_entropy,
            result.free_energy,
        ],
        [goal_nll, prior_nll, entropy, goal_nll + prior_nll - entropy],
        atol=atol,
        rtol=0,
    )
    evidence = logsumexp(log_prior + log_goal)
    assert result.free_energy >= -evidence - atol
    if exact:
        np.testing.assert_allclose(
            mass, np.exp(log_prior + log_goal - evidence), atol=atol, rtol=0
        )
        np.testing.assert_allclose(result.free_energy, -evidence, atol=atol, rtol=0)
    return mass


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_paired_and_default_exact_switch_on_rebound_terminal_goal(dtype):
    with jax.enable_x64(dtype is np.float64):
        t, a, obs = planning_fixture(horizon=2, dtype=dtype)
        e = Engine(compile_template(t, arrays=a))
        state = e.bind_data(e.init_state(), obs)
        assert state.g_eta.dtype == dtype
        for final, best in ((0.0, 0), (2.0, 2)):
            obs["g2"] = np.array([final], dtype=dtype)
            state = e.bind_data(state, {"g2": obs["g2"]})
            result = e.plan_hybrid(state, mode="paired")
            assert result.status == "converged"
            assert np.argmax(result.action_probabilities["z0"]) == best
            scores = _retained_scores(t, a, obs)
            # Float32 precision packing rounds the Gaussian factors before host integration.
            _assert_law(
                result,
                scores,
                ("z0", "z1"),
                exact=True,
                atol=1e-4 if dtype is np.float32 else 2e-9,
            )
            bounded = e.plan_hybrid(state, max_paths=9)
            assert bounded.path_count == 9
            np.testing.assert_allclose(
                bounded.log_evidence, -result.free_energy, atol=1e-8, rtol=0
            )
            default = e.plan_hybrid(state)
            assert default.mode == bounded.mode == "exact"
            assert (
                default.path_count == 9 and default.log_evidence == bounded.log_evidence
            )
            with pytest.raises(ValueError, match="max_paths"):
                e.plan_hybrid(state, mode="exact", max_paths=8)


def _scoped_problem():
    t, a = _rectangular_chain()
    # At the first slice labels 1 and 3 are live, at the second 0 and 2.
    # A and Q differ on forbidden labels but agree on each slice's live support.
    t.variables["turn"] = replace(t.variables["turn"], cardinality=4)
    a["turn_prior_statistic"] = np.array([0.0, 0.28, 0.0, 0.72])
    a["brake_prior_statistic"] = np.array([0.31, 0.0, 0.69])
    for suffix in ("matrix", "cov"):
        a["widen_" + suffix] = a["widen_" + suffix][[1, 0, 1, 0]]
        a["narrow_" + suffix] = a["narrow_" + suffix][[0, 1, 0]]
    a["widen_offset"] = np.array([[5.0, -3.0], [0.2, -0.8], [3.0, 4.0], [-0.6, 1.2]])
    # Two independent measurements at the same final state share its latent uncertainty.
    for edge in ("view", "repeat"):
        t.variables[edge] = VariableSpec(edge, dim=1)
    t.variables["echo"] = VariableSpec("echo", dim=2)
    t.factors["copy"] = FactorSpec(
        "copy", "equality", edges={"a": "finish", "b": "view", "c": "repeat"}
    )
    end = t.factors["end_read"]
    t.factors["end_read"] = replace(end, edges={"in": "view", "out": "after"})
    t.factors["echo_read"] = replace(
        end, name="echo_read", edges={"in": "repeat", "out": "echo"}, param_blobs={}
    )
    _set_role(t, a, "echo_read", "matrix", [[-0.8], [0.25]])
    _set_role(t, a, "echo_read", "offset", [0.12, -0.21])
    _set_role(t, a, "echo_read", "cov", [[0.13, 0.03], [0.03, 0.18]])
    t.ports["echo"] = PortSpec("echo", "echo", PortRole.DATA)
    return scoped(t, "road"), {"road/" + k: v for k, v in a.items()}


@pytest.mark.parametrize("schedule", ["auto", "flood"])
def test_scoped_rectangular_labels_root_and_two_goals_roundtrip(tmp_path, schedule):
    t, a = _scoped_problem()
    path = tmp_path / "road.cffgz"
    save_bundle(path, t, a)
    bundle = load_bundle(path)
    e = Engine(
        compile_template(bundle.template, arrays=bundle.arrays), schedule=schedule
    )
    full = {
        "road/before": np.array([1.55]),
        "road/after": np.array([-0.85]),
        "road/echo": np.array([0.71, -0.34]),
    }
    initial = e.bind_data(e.init_state(), full)
    selectors = ("road/turn", "road/brake")

    def check(state, obs, arrays):
        scores = _path_scores(
            t,
            arrays,
            obs,
            "road/start",
            [("road/turn_prior", "road/widen"), ("road/brake_prior", "road/narrow")],
            [
                (0, "road/root_read", "road/before"),
                (2, "road/end_read", "road/after"),
                (2, "road/echo_read", "road/echo"),
            ],
        )
        result = e.plan_hybrid(state, mode="paired")
        assert result.status == "converged"
        assert result.pair_probabilities[selectors].shape == (4, 3)
        return _assert_law(result, scores, selectors, exact=True)

    original = check(initial, full, a)
    for removed in (("road/before",), ("road/after",), ("road/echo",), tuple(full)):
        clear = dict.fromkeys(removed)
        check(e.bind_data(initial, clear), full | clear, a)
    new_offsets = a["road/narrow_offset"][[2, 1, 0]]
    params = set_params(e, initial.params, {"road/narrow": {"offset": new_offsets}})
    installed = check(
        _replace(initial, params=params), full, a | {"road/narrow_offset": new_offsets}
    )
    assert np.max(abs(original - installed)) > 0.05


@pytest.mark.parametrize("role", ["matrix", "cov"])
def test_live_action_dependent_dynamics_need_exact_mode(role):
    t, a = _scoped_problem()
    a["road/widen_" + role][3] *= 1.4
    e = Engine(compile_template(t, arrays=a))
    state = e.bind_data(e.init_state(), {"road/after": np.array([0.2])})
    with pytest.raises(ValueError, match="shared"):
        e.plan_hybrid(state, mode="paired")
    result = e.plan_hybrid(state, max_paths=4)
    assert result.path_count == 4 and np.isfinite(result.log_evidence)


def _pushes(horizon):
    t, a, obs = planning_fixture(horizon=horizon, habit=[0.5, 0.0, 0.5])
    delayed = horizon == 3
    a["A"][:] = [[0.0, 1.0], [1.0, 0.0]] if delayed else np.eye(2)
    a["b"][:] = (
        [[-3.0, 0.0], [0.0, 0.0], [3.0, 0.0]]
        if delayed
        else [[-1.0, 0.0], [0.0, 0.0], [1.0, 0.0]]
    )
    a["m0"][:] = 0
    a["P0"][:] = (1.0 if delayed else 0.01) * np.eye(2)
    a["Q"][:] = (1.0 if delayed else 0.02) * np.eye(2)
    a["R"][:] = 1.0 if delayed else 0.04
    return t, a, obs


def test_adjacent_opposing_pushes_recover_exact_joint():
    t, a, obs = _pushes(2)
    e = Engine(compile_template(t, arrays=a))
    result = e.plan_hybrid(e.bind_data(e.init_state(), obs), mode="paired")
    scores = _retained_scores(t, a, obs)
    mass = _assert_law(result, scores, ("z0", "z1"), exact=True)
    assert mass[scores[0][:, 0] != scores[0][:, 1]].sum() > 0.999999
    assert result.converged


def test_two_edge_dependence_has_a_gap_even_at_the_markov_optimum():
    t, a, obs = _pushes(3)
    e = Engine(compile_template(t, arrays=a))
    initial = e.bind_data(e.init_state(), obs)
    result = e.plan_hybrid(initial, mode="paired")
    assert result.converged
    selectors = ("z0", "z1", "z2")
    scores = _retained_scores(t, a, obs)
    mass = _assert_law(result, scores, selectors)
    paths, log_prior, log_goal = scores
    opposite = paths[:, 0] != paths[:, 2]
    log_z = logsumexp(log_prior + log_goal)
    truth = np.exp(log_prior + log_goal - log_z)
    # The exact lag-two interaction is -(9/11) s0 s2. At this strength,
    # conditional independence of the endpoints makes uniform the Markov optimum.
    np.testing.assert_allclose(
        truth[opposite].sum(), 1 / (1 + np.exp(-18 / 11)), atol=2e-12
    )
    np.testing.assert_allclose(mass, np.full(8, 1 / 8), atol=2e-12)
    np.testing.assert_allclose(
        result.free_energy + log_z, np.log(np.cosh(9 / 11)), atol=2e-12
    )
    # Break the spin symmetry and rescore the actual joint from its two different pairs.
    changes = {"g1": np.array([0.5]), "g2": np.array([-0.3]), "g3": np.array([0.25])}
    result = e.plan_hybrid(e.bind_data(initial, changes), mode="paired")
    assert result.converged
    _assert_law(result, _retained_scores(t, a, changes), selectors)


@pytest.mark.parametrize("budget", [0, 1])
def test_budget_reports_last_scored_distribution(budget):
    t, a, obs = planning_fixture(horizon=2)
    e = Engine(compile_template(t, arrays=a))
    result = e.plan_hybrid(e.bind_data(e.init_state(), obs), mode="paired", max_sweeps=budget)
    assert result.status == "budget_exhausted" and not result.converged
    assert result.sweeps == budget
    mass = _assert_law(result, _retained_scores(t, a, obs), ("z0", "z1"))
    if budget == 0:
        np.testing.assert_allclose(mass, np.full(9, 1 / 9), atol=2e-14)


def test_singleton_habit_at_horizon_one():
    t, a, obs = planning_fixture(horizon=1, habit=[0.0, 0.0, 1.0])
    e = Engine(compile_template(t, arrays=a))
    result = e.plan_hybrid(e.bind_data(e.init_state(), obs), mode="paired")
    assert result.converged
    _assert_law(result, _retained_scores(t, a, obs), ("z0",), exact=True)
    assert result.path_entropy == 0 and result.expected_action_nll == 0


@pytest.mark.parametrize("center", [0.0, 0.5])
def test_opposing_observation_rows_preserve_odds_or_refuse_unresolved_projection(center):
    t, a, _ = planning_fixture(horizon=1, habit=[0.5, 0.0, 0.5])
    a.update(A=np.tile(np.eye(2), (3, 1, 1)), b=np.array([[-1., 0.], [0., 0.], [1., 0.]]),
             m0=np.zeros(2), P0=0.25*np.eye(2), Q=np.tile(0.25*np.eye(2), (3, 1, 1)),
             C=np.array([[1., 0.], [1., 0.]]), offset=np.zeros(2), R=np.eye(2))
    t.variables["g1"] = replace(t.variables["g1"], dim=2)
    engine = Engine(compile_template(t, arrays=a))
    # The sensor difference is independent of the push. The average is
    # N(push,1), hence log p(+1)/p(-1) = 2*center for either order.
    expected = 1 / (1 + np.exp(-2 * center))
    for magnitude in (2., 2.**50):
        for sign in (1, -1):
            observation = center + sign * np.array([magnitude, -magnitude])
            state = engine.bind_data(engine.init_state(), {"g1": observation})
            try:
                plan = engine.plan_hybrid(state, mode="paired")
            except FloatingPointError:
                if magnitude == 2.:
                    raise
                continue
            assert plan.converged
            assert plan.action_probabilities["z0"][2] == pytest.approx(expected, abs=2e-10, rel=0)


def test_rotated_flat_pushes_preserve_goal_energy_or_refuse_unresolved_trace():
    t, a, _ = planning_fixture(horizon=2, habit=[0.5, 0.0, 0.5])
    h = np.array([1.1, -3.6])
    direction = np.array([-h[1], h[0]])  # exactly orthogonal in the stored model
    r = 1e-16
    a.update(A=np.tile(np.eye(2), (3, 1, 1)), m0=np.zeros(2), P0=r*np.eye(2),
             Q=np.tile(r*np.eye(2), (3, 1, 1)), C=h[None, :], offset=np.zeros(1), R=np.array([[r]]))
    expected = 0.5 * np.log(2 * np.pi * r * (1 + 3 * np.dot(h, h)))
    for scale in (1e-9, 2.**28):
        a["b"] = scale * np.array([direction, np.zeros(2), -direction])
        engine = Engine(compile_template(t, arrays=a))
        state = engine.bind_data(engine.init_state(), {"g2": np.array([0.])})
        try:
            plan = engine.plan_hybrid(state, mode="paired", max_sweeps=0)
        except FloatingPointError:
            if scale == 1e-9:
                raise
            continue
        assert plan.expected_goal_nll == pytest.approx(expected, abs=1e-9, rel=0)


def test_auto_rechecks_dynamics_when_a_previously_excluded_label_becomes_live():
    with jax.enable_x64(True):
        template, arrays, _ = planning_fixture(7, habit=[0.5, 0.0, 0.5])
        _set_role(template, arrays, "hab6", "statistic", arrays["habit"].copy())
        arrays["Q"][1] *= 2.0
        engine = Engine(compile_template(template, arrays=arrays))
        initial = engine.init_state()
        # The inactive label's different covariance leaves all 128 live paths eligible.
        assert engine.plan_hybrid(initial).mode == "paired"

        params = set_params(engine, initial.params, {"hab6": {"statistic": [0.25, 0.5, 0.25]}})
        switching = engine.plan_hybrid(_replace(initial, params=params))
        assert switching.mode == "exact" and switching.path_count == 3 * 2**6
        np.testing.assert_allclose(switching.action_probabilities["z6"], [0.25, 0.5, 0.25])


@pytest.mark.parametrize("width", [3, 4])
@pytest.mark.parametrize("x64", [True, False])
def test_full_clique_recovers_dense_action_joint_and_evidence(width, x64):
    template, arrays, obs = _pushes(width)
    with jax.enable_x64(x64):
        engine = Engine(compile_template(template, arrays=arrays))
        state = engine.bind_data(engine.init_state(), obs)
        result = engine.plan_hybrid(state, mode="paired", clique_width=width)
    paths, prior, sensor = _retained_scores(template, arrays, obs)
    log_z = logsumexp(prior + sensor)
    names = tuple(f"z{i}" for i in range(width))
    joint = result.clique_probabilities[names]
    tolerance = 256 * np.finfo(np.float64 if x64 else np.float32).eps
    assert result.converged and result.clique_width == width
    np.testing.assert_allclose(joint[tuple(paths.T)], np.exp(prior + sensor - log_z),
                               atol=tolerance, rtol=tolerance)
    np.testing.assert_allclose(result.free_energy, -log_z, atol=tolerance, rtol=tolerance)
    assert np.count_nonzero(joint) == len(paths)
    for t in range(width - 1):
        summed = joint.sum(axis=tuple(i for i in range(width) if i not in (t, t + 1)))
        np.testing.assert_allclose(result.pair_probabilities[names[t:t + 2]], summed, atol=tolerance)
    if width == 3:
        assert 1 - np.trace(joint.sum(axis=1)) == pytest.approx(.83704, abs=1e-5)


def test_sliding_action_cliques_at_horizon_thirty():
    template, arrays, obs = _pushes(30)
    engine = Engine(compile_template(template, arrays=arrays))
    state = engine.bind_data(engine.init_state(), obs)
    for width in (3, 4):
        result = engine.plan_hybrid(state, clique_width=width)
        assert result.clique_width == width and result.converged
        assert np.all(np.diff(result.trace) <= 256 * np.finfo(float).eps * result.free_energy)
        for t in range(width, 30):
            names = tuple(f"z{i}" for i in range(t - width, t + 1))
            left = result.clique_probabilities[names[:-1]].sum(axis=0)
            right = result.clique_probabilities[names[1:]].sum(axis=-1)
            np.testing.assert_allclose(left, right, atol=128 * np.finfo(float).eps)
    for invalid in (True, 1, 5, 3.5):
        with pytest.raises(ValueError, match="clique_width"):
            engine.plan_hybrid(state, clique_width=invalid)
