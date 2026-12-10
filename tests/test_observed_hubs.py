"""Two conditionals sharing a clamped label admit an exact residual forest."""

import jax
import numpy as np
import pytest

from cffg import Engine, RunStatus, compile_template
from cffg.colony import Colony
from cffg.core.ir import PortRole
from cffg.models.factored import _Graph


def shared_sensor(first, second):
    graph = _Graph("two readings of one hidden cause")
    for name, matrix in (("f", first), ("g", second)):
        graph.factor(
            name,
            "matrix_cat",
            {"in": ("z", 2), "out": ("x", 2)},
            param_blobs={"matrix": graph.blob(name, matrix)},
        )
    graph.factor(
        "prior",
        "categorical",
        {"out": ("z", 2)},
        param_blobs={"statistic": graph.blob("p", [0.4, 0.6])},
    )
    graph.port("X", "x", 2, PortRole.DATA)
    template, edges = graph.materialize()
    return template, graph.arrays, edges["factor", "prior", "out"]


@pytest.mark.parametrize("x64", [False, True])
def test_observation_selects_and_releases_exact_forest(x64):
    with jax.enable_x64(x64):
        f = np.array([[0.9, 0.3], [0.1, 0.7]])
        g = np.array([[0.8, 0.4], [0.2, 0.6]])
        template, arrays, latent = shared_sensor(f, g)
        arena = compile_template(template, arrays=arrays)
        engine = Engine(arena)
        reference = Engine(arena, cut_observed_data=False)
        state = engine.init_state()
        tol = 128 * np.finfo(np.float64 if x64 else np.float32).eps
        for label in (0, None, 1):
            state = engine.bind_data(state, {"X": label})
            expected = reference.bind_data(reference.init_state(), {"X": label})
            actual = engine.run(state, 100, tol=tol)
            ref = reference.run(expected, 100, tol=tol)
            assert engine.schedule_for(state).kind == ("colored" if label is None else "two_pass")
            assert actual.status == ref.status == RunStatus.CONVERGED
            assert engine.bfe(actual.state) == pytest.approx(reference.bfe(ref.state), abs=tol)
            beliefs = engine.marginals(actual.state)[latent]
            np.testing.assert_allclose(beliefs, reference.marginals(ref.state)[latent], atol=tol)
            if label is not None:
                joint = [0.4, 0.6] * f[label] * g[label]
                assert actual.iterations == 1
                np.testing.assert_allclose(beliefs, joint / joint.sum(), atol=tol)
                assert engine.bfe(actual.state) == pytest.approx(-np.log(joint.sum()), abs=tol)
            state = actual.state


def test_rebinding_releases_inferred_zeros_but_preserves_impossible_observations():
    template, arrays, latent = shared_sensor(np.eye(2), np.eye(2))
    engine = Engine(compile_template(template, arrays=arrays))
    state = engine.init_state()
    for label in (0, None, 1, 0):
        state = engine.bind_data(state, {"X": label})
        result = engine.run(state, 100, tol=1e-8)
        if label is not None:
            assert result.status == RunStatus.CONVERGED
            np.testing.assert_array_equal(engine.marginals(result.state)[latent], np.eye(2)[label])
        state = result.state
    template, arrays, _ = shared_sensor(np.eye(2), np.eye(2)[::-1])
    engine = Engine(compile_template(template, arrays=arrays))
    result = engine.run(engine.bind_data(engine.init_state(), {"X": 0}), 100, tol=1e-8)
    assert result.status == RunStatus.INFEASIBLE


def test_colony_members_choose_schedules_from_their_own_clamps():
    t, a, _ = shared_sensor([[0.9, 0.3], [0.1, 0.7]], [[0.8, 0.4], [0.2, 0.6]])
    colony = Colony()
    readings = [0, 1, None]
    members = [colony.spawn(t, a, observations={"X": x}) for x in readings]
    results = colony.run(80, tol=1e-8)
    for member, label in zip(members, readings, strict=True):
        engine = colony.engines[colony.instances[member].key]
        ref = engine.run(engine.bind_data(engine.init_state(), {"X": label}), 80, tol=1e-8)
        assert results[member].status == ref.status == RunStatus.CONVERGED
        assert results[member].iterations == ref.iterations
        np.testing.assert_allclose(results[member].state.messages, ref.state.messages)


def test_runtime_parameter_replacement_reindexes_supported_tuples():
    from dataclasses import replace

    t, a, latent = shared_sensor(np.eye(2), np.eye(2))
    engine = Engine(compile_template(t, arrays=a))
    reference = Engine(engine.arena, cut_observed_data=False)
    state = engine.bind_data(engine.init_state(), {"X": 1})
    first = engine.run(state, 50, tol=1e-8)
    assert first.status == RunStatus.CONVERGED
    group = next(g for g in engine.arena.groups if g.type == "matrix_cat")
    path = dict(group.parameter_paths)["logf"]
    params = dict(state.params)
    # Open one previously forbidden likelihood at each sensor.
    params[path] = params[path].at[:, 1, 0].set(np.log(0.4)).at[:, 0, 0].set(np.log(0.6))
    changed = replace(state, params=params)
    second = engine.run(changed, 80, tol=1e-8)
    check = reference.run(changed, 80, tol=1e-8)
    assert second.status == check.status == RunStatus.CONVERGED
    assert engine.bfe(second.state) == pytest.approx(reference.bfe(check.state))
    np.testing.assert_allclose(
        engine.marginals(second.state)[latent], reference.marginals(check.state)[latent]
    )
    assert engine.bfe(first.state) == pytest.approx(-np.log(0.6))


def test_packed_forest_preserves_parameter_precision_and_exact_zero_arithmetic():
    from dataclasses import replace

    with jax.enable_x64(True):
        t, arrays, _ = shared_sensor(np.eye(2), np.eye(2))
        arena = compile_template(t, arrays=arrays)
        packed = Engine(arena, bucket_policy="bucketed")
        reference = Engine(arena)
        state = packed.bind_data(packed.init_state(), {"X": 1})
        key = next(iter(state.params))
        params = {**state.params, key: state.params[key].astype(np.float32)}
        for trial in (replace(state, params=params), replace(state, messages=state.messages.at[0].set(1e28))):
            expected = reference.run(trial, 50, tol=1e-8)
            actual = packed.run(trial, 50, tol=1e-8)
            assert actual.status == expected.status
            np.testing.assert_allclose(actual.state.messages, expected.state.messages)


def test_opt_out_avoids_expanding_the_unrolled_conditioned_schedule():
    t, a, _ = shared_sensor(np.eye(2), np.eye(2))
    arena = compile_template(t, arrays=a)
    packed = Engine(arena)
    fixed = Engine(arena, stage_unroll_limit=0)
    unpadded = Engine(arena, bucket_policy="none", stage_unroll_limit=0)
    state = packed.bind_data(packed.init_state(), {"X": 1})
    assert len(packed.schedule_for(state).stages) >= len(unpadded.schedule.stages)
    assert unpadded.schedule_for(state) is unpadded.schedule
    assert fixed.schedule_for(state) is fixed.schedule
