"""Public exact planning against the joint Gaussian density of both goals."""

from dataclasses import replace
from itertools import product

import jax
import numpy as np
import pytest
from scipy.linalg import block_diag
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

from cffg import Engine, compile_template, set_params
from cffg.vm.bundle import load_bundle, save_bundle
from cffg.core import (
    BlobRef,
    FactorSpec,
    MomentProjection,
    PortRole,
    PortSpec,
    Template,
    VariableSpec,
    moment_matching,
)
from cffg.core.compose import scoped
from cffg.vm.runtime_types import _replace
from hybrid_planning_fixture import planning_fixture


def _dense_reference(template, arrays, observations):
    """For each action pair integrate the two states in one stacked normal."""

    def params(factor, *roles):
        names = template.factors[factor].param_blobs
        return tuple(
            np.asarray(arrays[names[role]], dtype=np.float64) for role in roles
        )

    m0, p0 = params("prior", "mean", "cov")
    a1, b1, q1 = params("dyn1", "matrix", "offset", "cov")
    a2, b2, q2 = params("dyn2", "matrix", "offset", "cov")
    c1, d1, r1 = params("goal1", "matrix", "offset", "cov")
    c2, d2, r2 = params("goal2", "matrix", "offset", "cov")
    (h1,) = params("hab0", "statistic")
    (h2,) = params("hab1", "statistic")
    paths = list(product(np.flatnonzero(h1), np.flatnonzero(h2)))
    observed = [observations.get("g1"), observations.get("g2")]
    rows = np.repeat([g is not None for g in observed], [len(d1), len(d2)])
    readings = [g for g in observed if g is not None]
    target = np.concatenate(readings).astype(np.float64) if readings else np.empty(0)
    observation = block_diag(c1, c2)
    noise = block_diag(r1, r2)
    offset = np.concatenate((d1, d2))
    log_goal, log_prior = [], []
    for i, j in paths:
        m1 = a1[i] @ m0 + b1[i]
        m2 = a2[j] @ m1 + b2[j]
        p1 = a1[i] @ p0 @ a1[i].T + q1[i]
        cross = p1 @ a2[j].T
        p2 = a2[j] @ cross + q2[j]
        cov = (
            observation @ np.block([[p1, cross], [cross.T, p2]]) @ observation.T + noise
        )
        mean = observation @ np.concatenate((m1, m2)) + offset
        log_goal.append(
            multivariate_normal.logpdf(target, mean[rows], cov[np.ix_(rows, rows)])
            if readings
            else 0.0
        )
        log_prior.append(np.log(h1[i]) + np.log(h2[j]))
    return _path_reference(
        paths, log_prior, log_goal, (("z0", len(h1)), ("z1", len(h2)))
    )


def _path_reference(paths, log_prior, log_goal, selectors):
    joint = np.add(log_prior, log_goal)
    evidence = logsumexp(joint)
    centered = joint - np.max(joint)
    log_q = centered - logsumexp(centered)
    q = np.exp(log_q)
    indices = np.asarray(paths)
    marginals = {}
    for t, (name, cardinality) in enumerate(selectors):
        marginals[name] = np.array(
            [logsumexp(log_q[indices[:, t] == action]) for action in range(cardinality)]
        )
    return dict(
        log_evidence=evidence,
        path_count=len(paths),
        log_marginals=marginals,
        expected_goal_nll=-np.dot(q, log_goal),
        expected_action_nll=-np.dot(q, log_prior),
        path_entropy=-np.dot(q, log_q),
    )


def _assert_plan(result, ref, dtype=np.float64):
    assert result.path_count == ref["path_count"]
    assert (
        set(result.action_probabilities)
        == set(result.action_log_probabilities)
        == set(ref["log_marginals"])
    )
    rtol = 32 * np.finfo(dtype).eps
    # Both host integrals resolve small path odds next to potentially large log densities.
    atol = rtol + 64 * np.finfo(np.float64).eps * max(1, abs(ref["log_evidence"]))
    for key in (
        "log_evidence",
        "expected_goal_nll",
        "expected_action_nll",
        "path_entropy",
    ):
        np.testing.assert_allclose(getattr(result, key), ref[key], atol=atol, rtol=rtol)
    np.testing.assert_allclose(
        result.free_energy, -ref["log_evidence"], atol=atol, rtol=rtol
    )
    np.testing.assert_allclose(
        result.expected_goal_nll + result.expected_action_nll - result.path_entropy,
        result.free_energy,
        atol=atol,
        rtol=rtol,
    )
    for edge, expected in ref["log_marginals"].items():
        actual = np.asarray(result.action_log_probabilities[edge])
        np.testing.assert_array_equal(np.isneginf(actual), np.isneginf(expected))
        np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)
        np.testing.assert_allclose(
            result.action_probabilities[edge], np.exp(expected), atol=atol, rtol=rtol
        )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_terminal_goal_changes_first_action_on_retained_nine_paths(dtype):
    with jax.enable_x64(dtype is np.float64):
        t, arrays, goals = planning_fixture(horizon=2, dtype=dtype)
        engine = Engine(compile_template(t, arrays=arrays))
        initial = engine.bind_data(engine.init_state(), goals)
        assert initial.g_eta.dtype == dtype
        first = engine.plan_hybrid(initial, max_paths=9)
        _assert_plan(first, _dense_reference(t, arrays, goals), dtype)
        assert first.path_count == 9
        updated = {**goals, "g2": np.array([2.0], dtype=dtype)}
        rebound = engine.bind_data(initial, {"g2": updated["g2"]})
        second = engine.plan_hybrid(rebound)
        _assert_plan(second, _dense_reference(t, arrays, updated), dtype)
        assert (
            np.argmax(first.action_probabilities["z0"]),
            np.argmax(second.action_probabilities["z0"]),
        ) == (0, 2)


def _set_role(t, arrays, factor, role, value):
    name = f"{factor}_{role}"
    t.blobs[name] = BlobRef(name, f"{name}.npy")
    t.factors[factor].param_blobs[role] = name
    arrays[name] = np.asarray(value, dtype=np.float64)


def test_distinct_components_and_ranks_survive_bundle_and_partial_rebinding(tmp_path):
    t, arrays, _ = planning_fixture(horizon=2)
    arrays["m0"] = np.array([0.5, -0.7])
    arrays["P0"] = np.array([[0.7, 0.12], [0.12, 0.52]])
    arrays["A"] = np.array(
        [
            [[0.9, 0.3], [-0.1, 0.7]],
            [[0.1, -0.8], [0.6, 0.2]],
            [[-0.3, 0.5], [-0.2, 0.8]],
        ]
    )
    arrays["Q"] = np.array(
        [
            [[0.2, 0.03], [0.03, 0.1]],
            [[0.15, -0.02], [-0.02, 0.3]],
            [[0.4, 0.07], [0.07, 0.2]],
        ]
    )
    _set_role(t, arrays, "dyn2", "matrix", arrays["A"][[2, 0, 1]])
    _set_role(t, arrays, "dyn2", "offset", [[0.4, 0.1], [-0.2, 0.8], [0.1, -0.3]])
    _set_role(t, arrays, "hab1", "statistic", [0.5, 0.2, 0.3])
    t.variables["g1"] = replace(t.variables["g1"], dim=2)
    _set_role(t, arrays, "goal1", "matrix", [[0.6, 0.4], [-0.1, 0.9]])
    _set_role(t, arrays, "goal1", "offset", [0.13, -0.31])
    _set_role(t, arrays, "goal1", "cov", [[0.13, 0.03], [0.03, 0.21]])
    _set_role(t, arrays, "goal2", "matrix", [[0.25, -0.5]])
    _set_role(t, arrays, "goal2", "offset", [0.31])
    goals = {"g1": np.array([-0.2, 0.3]), "g2": np.array([0.8])}

    path = tmp_path / "hybrid.cffgz"
    save_bundle(path, t, arrays)
    bundle = load_bundle(path)
    for template, values in ((t, arrays), (bundle.template, bundle.arrays)):
        engine = Engine(compile_template(template, arrays=values))
        full = engine.bind_data(engine.init_state(), goals)
        for cleared in ((), ("g1",), ("g2",), ("g1", "g2")):
            updates = dict.fromkeys(cleared)
            state = engine.bind_data(full, updates)
            actual = engine.plan_hybrid(state)
            _assert_plan(actual, _dense_reference(t, arrays, goals | updates))

    # Updating the live model after reload changes the terminal projection.
    new_matrix = np.array([[1.5, 0.25]])
    params = set_params(engine, full.params, {"goal2": {"matrix": new_matrix}})
    installed = engine.plan_hybrid(_replace(full, params=params))
    _assert_plan(
        installed, _dense_reference(t, arrays | {"goal2_matrix": new_matrix}, goals)
    )
    original = engine.plan_hybrid(full)
    assert np.argmax(original.action_probabilities["z1"]) != np.argmax(
        installed.action_probabilities["z1"]
    )


def test_rank_zero_goals_keep_their_absolute_density():
    t, arrays, goals = planning_fixture(horizon=2)
    arrays["C"][:] = 0
    arrays["offset"][:] = 0.37
    arrays["R"][:] = 0.19
    goals["g2"][:] = 1.4
    engine = Engine(compile_template(t, arrays=arrays))
    state = engine.bind_data(engine.init_state(), goals)
    result = engine.plan_hybrid(state)
    _assert_plan(result, _dense_reference(t, arrays, goals))
    assert abs(result.log_evidence) > 1.0
    for probabilities in result.action_probabilities.values():
        np.testing.assert_allclose(probabilities, arrays["habit"], atol=1e-14)


@pytest.mark.parametrize("habit", [[0.4, 0.0, 0.6], [0.0, 1.0, 0.0]])
def test_budget_uses_only_live_paths_and_preserves_structural_zeros(habit):
    t, arrays, goals = planning_fixture(horizon=2, habit=habit)
    engine = Engine(compile_template(t, arrays=arrays))
    state = engine.bind_data(engine.init_state(), goals)
    live = int(np.count_nonzero(habit) ** 2)
    _assert_plan(
        engine.plan_hybrid(state, max_paths=live), _dense_reference(t, arrays, goals)
    )
    for result in engine.plan_hybrid(state).action_probabilities.values():
        np.testing.assert_array_equal(np.asarray(result)[np.asarray(habit) == 0], 0.0)
    if live > 1:
        with pytest.raises(ValueError, match="max_paths"):
            engine.plan_hybrid(state, mode="exact", max_paths=live - 1)


def test_finite_but_underflowed_action_and_forbidden_action_have_distinct_log_mass():
    t, arrays, goals = planning_fixture(horizon=2, habit=[0.5, 0.0, 0.5])
    arrays["A"][:] = np.eye(2)
    arrays["b"] = np.array([[0.0, 0.0], [0.0, 0.0], [20.0, 0.0]])
    engine = Engine(compile_template(t, arrays=arrays))
    result = engine.plan_hybrid(engine.bind_data(engine.init_state(), goals))
    _assert_plan(result, _dense_reference(t, arrays, goals))
    assert result.action_probabilities["z0"][2] == 0
    assert np.isfinite(result.action_log_probabilities["z0"][2])
    assert np.isneginf(result.action_log_probabilities["z0"][1])


def test_unrelated_discrete_graph_is_refused():
    model = Template(
        name="categorical_only",
        variables={"z": VariableSpec("z", cardinality=2)},
        factors={
            "prior": FactorSpec(
                "prior",
                "categorical",
                edges={"out": "z"},
                param_blobs={"statistic": "p"},
            )
        },
        ports={"out": PortSpec("out", "z", PortRole.GLUE)},
        blobs={"p": BlobRef("p", "p.npy")},
    )
    engine = Engine(compile_template(model, arrays={"p": np.array([0.4, 0.6])}))
    with pytest.raises(ValueError):
        engine.plan_hybrid(engine.init_state())


def test_huge_independent_goal_shifts_evidence_and_preserves_action_odds():
    t, arrays, goals = planning_fixture(horizon=2)
    _set_role(t, arrays, "goal1", "matrix", [[0.0, 0.0]])
    _set_role(t, arrays, "goal1", "cov", [[1.0]])
    goals["g2"][:] = 2.0
    engine = Engine(compile_template(t, arrays=arrays))
    terminal = engine.bind_data(engine.init_state(), {"g2": goals["g2"]})
    missing = engine.plan_hybrid(terminal)
    _assert_plan(missing, _dense_reference(t, arrays, {"g2": goals["g2"]}))
    assert np.ptp(missing.action_probabilities["z0"]) > 0.1

    extra = np.array([1e10])
    both = engine.plan_hybrid(engine.bind_data(terminal, {"g1": extra}))
    # At this common NLL, one float64 ULP exceeds the differences between
    # path scores. Adding the constant before normalization loses the odds.
    common_nll = -multivariate_normal.logpdf(extra, mean=[0.0], cov=[[1.0]])
    np.testing.assert_allclose(
        both.free_energy - missing.free_energy, common_nll, rtol=4e-15
    )
    np.testing.assert_allclose(
        both.log_evidence - missing.log_evidence, -common_nll, rtol=4e-15
    )
    for edge in ("z0", "z1"):
        np.testing.assert_allclose(
            both.action_probabilities[edge],
            missing.action_probabilities[edge],
            atol=1e-13,
        )
        np.testing.assert_allclose(
            both.action_log_probabilities[edge],
            missing.action_log_probabilities[edge],
            rtol=0,
            atol=1e-12,
        )
    np.testing.assert_allclose(both.path_entropy, missing.path_entropy, atol=1e-12)


def test_valid_chain_with_unrelated_factor_is_refused():
    t, arrays, goals = planning_fixture(horizon=2)
    t.variables["unrelated"] = VariableSpec("unrelated", cardinality=2)
    t.ports["unrelated"] = PortSpec("unrelated", "unrelated", PortRole.GLUE)
    t.factors["unrelated_prior"] = FactorSpec(
        "unrelated_prior",
        "categorical",
        edges={"out": "unrelated"},
        param_blobs={"statistic": "p"},
    )
    t.blobs["p"] = BlobRef("p", "p.npy")
    arrays["p"] = np.array([0.4, 0.6])
    engine = Engine(compile_template(t, arrays=arrays))
    with pytest.raises(ValueError):
        engine.plan_hybrid(engine.bind_data(engine.init_state(), goals))


def test_huge_informative_goal_refuses_numerically_unresolved_finite_odds():
    t, arrays, goals = planning_fixture(horizon=1, habit=[0.5, 0.5, 0.0])
    arrays["A"][:] = 0.0
    arrays["b"][:] = 0.0
    arrays["b"][1, 0] = 1e-10
    arrays["Q"][:] = np.eye(2)
    arrays["R"][:] = 1.0
    goals["g1"][:] = 1e10
    # Both predictive variances are 2. Subtract analytically before rounding.
    delta = arrays["b"][1, 0]
    log_odds = (goals["g1"].item() - delta / 2) * delta / 2
    assert log_odds == pytest.approx(0.5)
    engine = Engine(compile_template(t, arrays=arrays))
    state = engine.bind_data(engine.init_state(), goals)
    with pytest.raises(FloatingPointError, match="action odds"):
        engine.plan_hybrid(state)


def test_moment_projection_on_otherwise_supported_goal_is_refused():
    t, arrays, goals = planning_fixture(horizon=2)
    t.constraints.append(moment_matching("goal1", "in", MomentProjection.GAUSSIAN))
    engine = Engine(compile_template(t, arrays=arrays))
    with pytest.raises(ValueError, match="constrain"):
        engine.plan_hybrid(engine.bind_data(engine.init_state(), goals))


def _rectangular_chain():
    t = Template("switching")
    for name in ("origin", "feed", "side", "before", "finish", "after"):
        t.variables[name] = VariableSpec(name, dim=1)
    t.variables["middle"] = VariableSpec("middle", dim=2)
    for selector, size in (("turn", 2), ("brake", 3)):
        t.variables[selector] = VariableSpec(selector, cardinality=size)
    arrays = {}

    def factor(name, kind, edges, **values):
        blobs = {}
        for role, value in values.items():
            key = name + "_" + role
            arrays[key] = np.array(value, dtype=np.float64)
            t.blobs[key] = BlobRef(key, key + ".npy")
            blobs[role] = key
        t.factors[name] = FactorSpec(name, kind, edges=edges, param_blobs=blobs)

    factor("start", "gaussian", {"out": "origin"}, mean=[0.7], cov=[[0.9]])
    factor("tee", "equality", {"a": "origin", "b": "feed", "c": "side"})
    factor("turn_prior", "categorical", {"out": "turn"}, statistic=[0.3, 0.7])
    factor("brake_prior", "categorical", {"out": "brake"}, statistic=[0.2, 0.45, 0.35])
    # Both selector and factor names sort in the opposite order to chronology.
    factor(
        "widen",
        "gaussian_mixture_linear",
        {"in": "feed", "out": "middle", "selector": "turn"},
        matrix=[[[0.3], [1.4]], [[-0.8], [0.5]]],
        offset=[[0.4, -0.3], [-0.2, 0.7]],
        cov=[[[0.2, 0.04], [0.04, 0.35]], [[0.35, -0.08], [-0.08, 0.25]]],
    )
    factor(
        "narrow",
        "gaussian_mixture_linear",
        {"in": "middle", "out": "finish", "selector": "brake"},
        matrix=[[[1.2, -0.5]], [[-0.7, 0.3]], [[0.6, 0.9]]],
        offset=[[0.2], [-0.6], [0.9]],
        cov=[[[0.3]], [[0.25]], [[0.12]]],
    )
    for name, source, edge, scale, bias, var in (
        ("root_read", "side", "before", 1.3, -0.2, 0.28),
        ("end_read", "finish", "after", -0.8, 0.12, 0.09),
    ):
        factor(
            name,
            "gaussian_linear",
            {"in": source, "out": edge},
            matrix=[[scale]],
            offset=[bias],
            cov=[[var]],
        )
        t.ports[edge] = PortSpec(edge, edge, PortRole.DATA)
    return t, arrays


@pytest.mark.parametrize("schedule", ["auto", "flood"])
def test_scoped_rectangular_six_paths_with_root_goal(schedule):
    t, a = _rectangular_chain()
    engine = Engine(
        compile_template(
            scoped(t, "road"), arrays={"road/" + k: v for k, v in a.items()}
        ),
        schedule=schedule,
    )
    obs = np.array([1.55, -0.85])
    full = engine.bind_data(
        engine.init_state(), {"road/before": obs[:1], "road/after": obs[1:]}
    )
    paths = list(product(range(2), range(3)))
    for keep in ((True, True), (False, True), (True, False)):
        # Map independent root/process noises directly into the two observations.
        mask = np.array(keep)
        priors, goals = [], []
        for i, j in paths:
            first, second = a["widen_matrix"][i, :, 0], a["narrow_matrix"][j, 0]
            gain = second @ first
            end_mean = (
                gain * 0.7 + second @ a["widen_offset"][i] + a["narrow_offset"][j, 0]
            )
            mean = np.array([1.3 * 0.7 - 0.2, -0.8 * end_mean + 0.12])
            projection = np.array(
                [[1.3, 0.0, 0.0, 0.0], [-0.8 * gain, *(-0.8 * second), -0.8]]
            )
            cov = projection @ block_diag(
                0.9, a["widen_cov"][i], a["narrow_cov"][j]
            ) @ projection.T + np.diag([0.28, 0.09])
            goals.append(
                multivariate_normal.logpdf(
                    obs[mask], mean[mask], cov[np.ix_(mask, mask)]
                )
            )
            priors.append(
                np.log(a["turn_prior_statistic"][i])
                + np.log(a["brake_prior_statistic"][j])
            )
        state = engine.bind_data(
            full,
            {
                port: None
                for port, active in zip(("road/before", "road/after"), keep)
                if not active
            },
        )
        result = engine.plan_hybrid(state, max_paths=6)
        _assert_plan(
            result,
            _path_reference(
                paths, priors, goals, (("road/turn", 2), ("road/brake", 3))
            ),
        )


def test_planning_options_distinguish_path_and_sweep_budgets():
    template, arrays, _ = planning_fixture(horizon=1)
    engine = Engine(compile_template(template, arrays=arrays))
    state = engine.init_state()
    for options, diagnostic in (
        ({"mode": "pair"}, "mode"),
        ({"mode": "paired", "max_paths": 9}, "max_paths"),
        ({"mode": "exact", "max_sweeps": 2}, "max_sweeps"),
        ({"max_paths": 0}, "max_paths"),
        ({"max_paths": True}, "max_paths"),
        ({"max_sweeps": -1}, "max_sweeps"),
        ({"max_sweeps": 0.5}, "max_sweeps"),
    ):
        with pytest.raises(ValueError, match=diagnostic):
            engine.plan_hybrid(state, **options)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("sources", [(), ("dyn1", "dyn2")])
def test_tied_learned_dynamics_are_live_and_planning_is_read_only(tmp_path, dtype, sources):
    from cffg.kernels import conj
    from cffg.core import LearnableSpec
    from cffg.vm.learn import Learnables

    with jax.enable_x64(dtype is np.float64):
        t, a, goals = planning_fixture(2, dtype)
        t.learnables["motion"] = LearnableSpec("motion", "component_mniw",
                                               ("A", "b", "Q"), sources)
        a["P0"] = np.eye(2, dtype=dtype)
        a["R"][:] = .2
        engine = Engine(compile_template(t, arrays=a))
        priors = [conj.MNIW(np.column_stack((.5 * x, b + [i, 0.])), np.eye(3),
                             .5 * np.eye(2), 5.) for i, (x, b) in enumerate(zip(a["A"], a["b"]))]
        learner = Learnables(engine, priors={"motion": priors})
        bundle = tmp_path / "window.cffgz"
        save_bundle(bundle, t, a, learnables=learner)
        loaded = load_bundle(bundle)
        current = dict(a)
        for key, values in zip(("A", "b", "Q"), zip(*(p.rollover() for p in priors))):
            current[key] = np.stack(values).astype(dtype)
        for model, arrays, owner in ((t, a, learner), (loaded.template, loaded.arrays, loaded.learnables)):
            engine = Engine(compile_template(model, arrays=arrays))
            state = engine.bind_data(engine.init_state(), goals)
            before = engine.plan_hybrid(state)
            original = {k: np.array(v) for k, v in owner.state_dict().items()}
            live = _replace(state, params=owner.write(engine, state.params))
            planned = engine.plan_hybrid(live)
            assert not np.allclose(before.action_probabilities["z0"], planned.action_probabilities["z0"])
            _assert_plan(planned, _dense_reference(t, current, goals), dtype)
            rebound = dict(g1=None, g2=np.asarray([1.4], dtype))
            changed = engine.bind_data(live, rebound)
            _assert_plan(engine.plan_hybrid(changed), _dense_reference(t, current, rebound), dtype)
            _assert_plan(engine.plan_hybrid(live), _dense_reference(t, current, goals), dtype)
            for key, value in owner.state_dict().items():
                np.testing.assert_array_equal(value, original[key])
