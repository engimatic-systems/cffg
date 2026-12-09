"""Public parity at capacity boundaries and exact support on growing categorical models."""

from dataclasses import replace

import jax
import numpy as np
import pytest

from cffg import Engine, RunStatus, compile_template
from cffg.compiled import NEG
from cffg.core.ir import ConstraintKind, ConstraintSpec
from cffg.models.factored import _Graph


def sensors(count, *, positive_channel=False):
    graph = _Graph("fixed categorical sensors")
    goals = []
    for i in range(count):
        z, x = f"z{i}", f"x{i}"
        for name, edge, weights in (
            (f"prior{i}", z, [1., 0.] if i % 2 else [.6, .4]),
            (f"goal{i}", x, [.2, .3, .5]),
        ):
            graph.factor(name, "categorical", {"out": (edge, len(weights))},
                         param_blobs={"statistic": graph.blob(name, weights)})
        name = f"sensor{i}"
        channel = [[.6, .1], [.3, .8], [.1, .1]] if positive_channel else [[.7, .1], [.3, .9], [0., 0.]]
        graph.factor(name, "matrix_cat", {"in": (z, 2), "out": (x, 3)},
                     param_blobs={"matrix": graph.blob(name, channel)})
        goals.append(ConstraintSpec(ConstraintKind.P_SUBSTITUTION, name, (("substituted_role", "out"),)))
    template, _ = graph.materialize()
    template.constraints.extend(goals)
    return compile_template(template, arrays=graph.arrays)


@pytest.mark.parametrize(("x64", "count"), [(False, 3), (True, 33)])
def test_bucketed_gfe_matches_unpadded_messages_ledger_and_status(x64, count):
    with jax.enable_x64(x64):
        arena = sensors(count)
        packed = Engine(arena, stage_unroll_limit=0)
        reference = Engine(arena, bucket_policy="none")
        assert packed._bucketed is not None and reference._bucketed is None
        tolerance = 128 * np.finfo(np.float64 if x64 else np.float32).eps
        state = packed.init_state()
        for solver, options in (("picard", {"damp": .25}), ("trust_region", {})):
            actual = packed.run(state, 128, tol=1e-6, outer_solver=solver, **options)
            expected = reference.run(state, 128, tol=1e-6, outer_solver=solver, **options)
            assert actual.status == expected.status == RunStatus.CONVERGED
            assert actual.termination_reason == expected.termination_reason
            assert actual.iterations == expected.iterations
            assert actual.failure == expected.failure
            np.testing.assert_array_equal(actual.state.messages == NEG, expected.state.messages == NEG)
            np.testing.assert_allclose(actual.state.messages, expected.state.messages, rtol=tolerance, atol=tolerance)
            assert packed.bfe(actual.state) == pytest.approx(reference.bfe(expected.state), rel=tolerance)
        group = arena.gfe_groups[0]
        key = group.name + ":c"
        replacement = {**state.params, key: state.params[key].at[0].set(np.log([.8, .1, .1]))}
        changed = replace(state, params=replacement)
        assert packed.bfe(changed) == pytest.approx(reference.bfe(changed), rel=tolerance)
        assert packed.bfe(state) == pytest.approx(reference.bfe(state), rel=tolerance)


def test_bucket_controls_and_empty_factor_support():
    arena = sensors(5)
    for kwargs in ({"bucket_policy": "invalid"}, {"stage_unroll_limit": -1}):
        with pytest.raises(ValueError):
            Engine(arena, **kwargs)
    packed = Engine(arena, stage_unroll_limit=0)
    reference = Engine(arena, bucket_policy="none")
    state = packed.init_state()
    key = dict(arena.groups[0].parameter_paths)["logf"]
    empty = replace(state, params={**state.params, key: state.params[key].at[-1].set(NEG)})
    for engine in (packed, reference):
        result = engine.run(empty, 5, tol=1e-8)
        assert result.status == RunStatus.INFEASIBLE
        assert engine.bfe(empty) == float("inf")


def test_failed_sensor_retains_its_real_factor_rank_with_padding():
    arena = sensors(3)
    packed = Engine(arena, stage_unroll_limit=0)
    reference = Engine(arena, bucket_policy="none")
    state = packed.init_state()
    group = arena.gfe_groups[0]
    key = group.name + ":A"
    # Exponentiating this finite log weight overflows in the local solver.
    bad = np.log(np.finfo(state.messages.dtype).max) * 2
    params = {**state.params, key: state.params[key].at[-1, 0, 0].set(bad)}
    changed = replace(state, params=params)
    actual = packed.run(changed, 6, tol=1e-7, outer_solver="picard")
    expected = reference.run(changed, 6, tol=1e-7, outer_solver="picard")
    assert actual.status == expected.status == RunStatus.DIVERGED
    assert actual.iterations == expected.iterations
    assert actual.failure == expected.failure
    assert actual.failure is not None


def test_packed_transition_preserves_each_source_precision_and_ownership():
    from cffg.compiler import _log_of

    # One promoted buffer contains rows calculated at different native precisions.
    a = np.array([0., np.nextafter(np.float32(0), np.float32(1)), .3, .7], np.float32)
    b = np.array([.01, .2, .3, .49], np.float64)
    output = np.empty((2, 4), np.float64)
    for source, target in zip((a, b), output, strict=True):
        original = source.copy()
        expected = np.where(source > 0, np.log(np.maximum(source, np.finfo(source.dtype).tiny)), NEG)
        _log_of(source, out=target)
        np.testing.assert_array_equal(target, expected)
        np.testing.assert_array_equal(source, original)


def test_rebuilt_engine_runs_and_reads_energy_without_retracing():
    first, second = (Engine(sensors(3, positive_channel=True), stage_unroll_limit=0) for _ in range(2))
    warm = first.run(first.init_state(), 128, tol=1e-6)
    assert warm.status == RunStatus.CONVERGED and warm.solver_compilations == 0
    first.bfe(warm.state)

    state = second.init_state()
    group = second.arena.gfe_groups[0]
    key = group.name + ":c"
    goals = state.params[key].at[0].set(np.log([.8, .1, .1]))
    state = replace(state, params={**state.params, key: goals})
    with jax.no_tracing():
        actual = second.run(state, 128, tol=1e-6)
        energy = second.bfe(actual.state)
    assert actual.status == RunStatus.CONVERGED
    assert energy != pytest.approx(first.bfe(warm.state))
