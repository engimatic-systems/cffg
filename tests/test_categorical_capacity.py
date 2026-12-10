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


@pytest.mark.parametrize(("x64", "count"), [(False, 3), (True, 3), pytest.param(True, 33, marks=pytest.mark.slow)])
def test_bucketed_gfe_matches_unpadded_messages_ledger_and_status(x64, count):
    with jax.enable_x64(x64):
        arena = sensors(count)
        packed = Engine(arena, bucket_policy="bucketed")
        reference = Engine(arena, bucket_policy="none")
        assert packed._schedule_program.bucketed and not reference._schedule_program.bucketed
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
    packed = Engine(arena, bucket_policy="bucketed")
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
    packed = Engine(arena, bucket_policy="bucketed")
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
    first, second = (Engine(sensors(3, positive_channel=True), bucket_policy="bucketed") for _ in range(2))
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


@pytest.mark.parametrize("family", ["noisy_max", "additive_logit", "gaussian_affine"])
def test_rewired_parent_roles_reuse_compiled_engine_and_ledger(family):
    from copy import deepcopy
    from test_multiparent_discrete import model
    from test_multiparent_gaussian import gaussian_tree

    if family == "gaussian_affine":
        template, arrays = gaussian_tree()
        # Exchange two same-dimension inputs to separate affine nodes.
        left, right = ("z", "x0"), ("y", "x1")
    else:
        template, arrays, _ = model(family)
        left, right = ("y_factor", "x0"), ("y_factor", "x1")
    edited = deepcopy(template)
    a, b = (template.factors[name].edges[role] for name, role in (left, right))
    for (name, role), edge in ((left, b), (right, a)):
        factor = edited.factors[name]
        edited.factors[name] = replace(factor, edges={**factor.edges, role: edge})

    def setup(t, policy):
        engine = Engine(compile_template(t, arrays=arrays), bucket_policy=policy)
        state = engine.init_state()
        if family == "gaussian_affine":
            state = engine.bind_data(state, {"data": np.array([.4, -.2])})
        assert engine._schedule_program.bucketed == (policy == "bucketed")
        assert engine.schedule.kind == "two_pass"
        return engine, state

    def solve(engine, state):
        result = engine.run(state, 8, tol=1e-8)
        assert result.status == RunStatus.CONVERGED
        return result.state, engine.bfe(result.state)

    before, _ = solve(*setup(template, "bucketed"))
    expected, expected_energy = solve(*setup(edited, "none"))
    fields = ("messages", "g_eta", "g_lam", "ef_eta")
    assert any(not np.array_equal(getattr(before, f), getattr(expected, f)) for f in fields)
    updated, state = setup(edited, "bucketed")
    with jax.no_tracing():
        actual, energy = solve(updated, state)
    assert energy == pytest.approx(expected_energy)
    for field in fields:
        np.testing.assert_allclose(getattr(actual, field), getattr(expected, field), atol=1e-10)


@pytest.mark.parametrize("family", ["noisy_max", "additive_logit"])
def test_bucketed_colony_rewires_parents_without_compiling(family):
    from cffg.colony import Colony
    from test_multiparent_discrete import model
    t, a, _ = model(family, loopy=True)

    def replicas(template):
        colony = Colony(bucket_policy="bucketed")
        for prior in ([.85, .15], [.35, .65]):
            colony.spawn(template, {**a, "prior_a/statistic": np.array(prior)})
        engine, = colony.engines.values()
        assert engine._schedule_program.bucketed and engine.schedule.kind == "colored"
        return colony

    baseline = replicas(t).run(80, tol=1e-8)
    factor = t.factors["y_factor"]
    edges = {**factor.edges, "x0": factor.edges["x2"], "x2": factor.edges["x0"]}
    rewired = replace(t, factors={**t.factors, factor.name: replace(factor, edges=edges)})
    edited = replicas(rewired)
    reference = {i: edited.engines[item.key].run(item.state, 80, tol=1e-8)
                 for i, item in edited.instances.items()}
    with jax.no_tracing():
        actual = edited.run(80, tol=1e-8)
    for i, result in actual.items():
        assert result.status == reference[i].status == RunStatus.CONVERGED
        assert not np.allclose(baseline[i].state.messages, result.state.messages)
        np.testing.assert_allclose(result.state.messages, reference[i].state.messages, atol=1e-8)


def test_active_member_count_changes_inside_a_bucket_under_vmap():
    import equinox as eqx
    from cffg.schedule import BatchStage
    from cffg.schedule_program import make_propagate

    arena = sensors(4)
    engine = Engine(arena)
    state = engine.init_state()
    args = (state.messages, state.g_eta, state.g_lam, state.ef_eta, state.g_obs,
            state.g_mask, state.ef_obs, state.ef_mask, state.params)
    batch = jax.tree.map(lambda x: np.stack((x, x)), args)
    @eqx.filter_jit
    def apply(program, operands):
        return jax.vmap(lambda args: program(*args))(operands)

    def stages(rows, bucketed):
        return make_propagate(arena, (BatchStage("disc", 0, np.array(rows)),), bucketed=bucketed)

    full = apply(stages([0, 1, 2, 3], True), batch)
    reference = apply(stages([3, 2, 0], False), batch)
    changed = stages([3, 2, 0], True)
    with jax.no_tracing():
        edited = apply(changed, batch)
    np.testing.assert_allclose(edited[0], reference[0])
    assert np.any(np.asarray(edited[0]) != np.asarray(full[0]))
