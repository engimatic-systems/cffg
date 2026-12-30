"""Mixed fixed-support phase grouping, trust carry, and public certification."""

from functools import cache
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cffg import Engine, compile_template
from cffg.agents.colony import Colony
from cffg.compiler.compiled import NEG
from cffg.models.tmaze import build_tmaze
from cffg.vm import outer
from cffg.vm.outer_candidate import Candidate
from cffg.vm.outer_batch import ChartCall, ChartKernel, run_phases
from cffg.vm.outer_fixed import _anderson
from cffg.vm.runtime_types import _replace
from test_outer_failures import scalar_arrays, scalar_chart, plan  # noqa: F401


def test_charts_regroup_at_phase_boundaries_without_reordering_results():
    calls = []
    def kernel(name):
        def many(x):
            calls.append((name, tuple(x)))
            return x + 1
        return ChartKernel(lambda x: many(x[None])[0], many)
    a, b = kernel("soft"), kernel("hard")

    def member(i, route):
        value = np.asarray(i)
        for stage in route:
            value = yield ChartCall(stage, (value,))
        return int(value)

    results = run_phases([member(8, [a, b]), member(0, []), member(3, [b, b])])
    assert results == [10, 0, 5]
    assert calls == [("soft", (8,)), ("hard", (3,)), ("hard", (9, 4))]


def test_standalone_map_rejects_speculative_candidate_at_false_boundary(scalar_chart):
    visited = []

    def mapping(arrays):
        value = float(arrays.messages[0])
        visited.append(value)
        return scalar_arrays(2. if value == 0 else 1.), jnp.asarray(0.), jnp.int32(value == 3.)

    def candidate(*args):
        proposed = scalar_arrays(3.)
        return Candidate(proposed, proposed, 0., 1, 1, jnp.array([3., 0.]), True)

    phases = outer.solve_outer(
        scalar_arrays(0.), SimpleNamespace(edges={}), mapping, lambda _: 0., lambda _: False,
        n_iters=4, tol=1e-6, candidate_limit=2,
        kernel_factory=lambda _: plan(), stage_kernel=lambda *_: (ChartKernel(candidate, None), None),
    )
    result = run_phases([phases])[0]
    assert 3. in visited
    assert result.reason.value == "root_converged" and result.iterations == 1
    np.testing.assert_array_equal(result.arrays.messages, [1.])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_anderson_history_uses_only_occupied_singular_vectors(dtype):
    rng = np.random.default_rng(12453)
    ys, rs = rng.normal(size=(2, 6, 16)).astype(dtype)
    rs[:, 1::2] = rs[:, ::2]
    scale = np.linspace(.2, 2., 16).astype(dtype)
    solve = jax.jit(_anderson)
    for n in (2, 4, 6):
        dy, dr = np.diff(ys[-n:], axis=0).T, np.diff(rs[-n:], axis=0).T
        matrix = dr / scale[:, None]
        coeff = np.linalg.lstsq(matrix, rs[-1] / scale, rcond=np.finfo(dtype).eps * max(matrix.shape))[0]
        expect = rs[-1] - (dy + dr) @ coeff
        np.testing.assert_allclose(solve(ys, rs, n, scale), expect,
                                   atol=35*np.finfo(dtype).eps, rtol=35*np.finfo(dtype).eps)
    np.testing.assert_array_equal(solve(ys, np.ones_like(rs), 6, scale), np.ones(16))


@pytest.mark.slow
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_public_colony_mixed_trust_freezes_members_and_preserves_support(monkeypatch, dtype):
    from cffg.vm import outer_kernels

    observed = []
    stage = outer_kernels._stage

    # Observe dispatch even when a previous dtype already built this kernel.
    # Preserve kernel identity within the run so members still batch together.
    @cache
    def record(capacity, trust):
        kernel = stage(capacity, trust)
        def capture(fn, *args):
            result = fn(*args)
            if hasattr(result, "accepted"):
                observed.extend(np.atleast_1d(result.accepted).tolist())
            return result
        return ChartKernel(lambda *args: capture(kernel.one, *args),
                           lambda *args: capture(kernel.many, *args))
    monkeypatch.setattr(outer_kernels, "_stage", record)
    with jax.enable_x64(dtype is np.float64):
        template, arrays = build_tmaze()
        colony = Colony()
        ids = [colony.spawn(template, arrays) for _ in range(5)]
        engine = next(iter(colony.engines.values()))
        prior = engine.arena.member_of["prior"].parameter("statistic")
        for i, mass in enumerate((.5, .7, 1.)):
            state = colony.instances[ids[i]].state
            logp = np.full(8, NEG, dtype=dtype)
            logp[0] = np.log(mass)
            if mass < 1:
                logp[1] = np.log1p(-mass)
            params = {**state.params, prior.key: state.params[prior.key].at[prior.index].set(logp)}
            colony.instances[ids[i]].state = _replace(state, params=params)
        state = colony.instances[ids[3]].state
        colony.instances[ids[3]].state = _replace(state, messages=state.messages.at[0].set(jnp.nan))
        reference = Engine(compile_template(template, arrays=arrays))
        colony.instances[ids[4]].state = reference.run(
            colony.instances[ids[0]].state, 200, tol=1e-10,
        ).require_converged()
        expect = [reference.run(colony.instances[i].state, 10, tol=1e-10, harden_last=10) for i in ids]
        assert not reference._outer_kernels.stages
        found = colony.run(10, tol=1e-10, outer_solver="compiled_trust_region")
        assert any(count > 0 for count in observed)
        assert found[ids[4]].iterations < found[ids[0]].iterations
        eps = np.finfo(dtype).eps
        for i, other in zip(ids, expect, strict=True):
            result = found[i]
            assert (result.status, result.termination_reason, result.failure) == (
                other.status, other.termination_reason, other.failure)
            if i == ids[3]:
                assert result.outer_map_evaluations == 0
                continue
            left, right = np.asarray(result.state.messages), np.asarray(other.state.messages)
            np.testing.assert_array_equal(left == NEG, right == NEG)
            # Compare normalized beliefs; chart offsets are a gauge of the messages.
            for name, marginal in engine.marginals(result.state).items():
                np.testing.assert_allclose(marginal, reference.marginals(other.state)[name],
                                           atol=max(100*eps, 5e-9))
            np.testing.assert_allclose(engine.bfe(result.state), reference.bfe(other.state),
                                       atol=max(100*eps, 5e-9))


def _warm_sensor(engine, state, case):
    if case == "vacuous":
        return state
    eps = np.finfo(state.messages.dtype).eps
    # The symmetric sensor sends a constant uniform message. In this
    # gauge r=-x, scale=|x| and ||J_scaled.T @ r_scaled||=1/|x|.
    value = {"step": -1 / (16 * eps), "stationary": -1 / eps,
             "sparse": NEG, "nonfinite": np.inf}[case]
    rows = engine.arena.message_indices(engine.arena.edges["z"].slot0, 2)
    return _replace(state, messages=state.messages.at[rows].set(jnp.asarray([0., value])))


def _sensor_result(engine, result):
    from cffg.agents.rollout_planning import choose_map_action

    rng = np.random.default_rng(35)
    beliefs, action = None, None
    if result.failure is None:
        beliefs = engine.marginals(result.require_converged())
        action = choose_map_action(beliefs["z"], rng)
    return {
        "termination": (result.status, result.termination_reason, result.failure),
        "steps": (result.iterations, result.accepted_steps, result.rejected_steps),
        "work": (result.outer_map_evaluations, result.trial_evaluations, result.linear_iterations),
        "trace": (result.free_energies, result.message_deltas, result.outer_residual),
        "beliefs": beliefs,
        "action": action,
        "rng": rng.bit_generator.state,
    }


@pytest.mark.parametrize("x64,schedule", [(False, "flood"), (True, "auto")])
def test_active_gradient_floor_survives_reservation_and_reordering(tmp_path, x64, schedule):
    from test_gfe import make_model

    from cffg import load_bundle, save_bundle
    from cffg.compiler import CapacitySpec
    from cffg.vm.outer_chart import OuterArrays, build_outer_chart
    from cffg.vm.runtime_types import OuterTerminationReason, RunStatus

    with jax.enable_x64(x64):
        arrays = dict(A=np.full((2, 2), .5), c=np.full(2, .5), d=np.full(2, .5))
        template = make_model(**arrays)
        path = tmp_path / "sensor.cffgz"
        save_bundle(path, template, arrays)
        model = load_bundle(path)
        reference = Engine.from_template(template, arrays=arrays, schedule=schedule)
        initial = _warm_sensor(reference, reference.init_state(), "step")
        options = dict(tol=0., compute_root_gradient=True)
        host = reference.run(initial, 1, outer_solver="trust_region", **options)
        assert host.status is RunStatus.CONVERGED and host.accepted_steps == 1
        assert host.linear_iterations == 1 and host.trial_evaluations > 0
        assert host.outer_residual == 0. and np.isfinite(host.free_energies).all()
        expected = _sensor_result(reference, host)
        options["outer_solver"] = "compiled_trust_region"
        # One iteration bypasses the candidate prefix. A premature handoff
        # repeats the Krylov solve and three map evaluations on the host.
        tight = reference.run(initial, 1, **options)
        np.testing.assert_equal(_sensor_result(reference, tight), expected)
        cases = ["step", "stationary", "vacuous", "sparse", "nonfinite"]
        baseline = None
        for capacity, order in ((None, cases), (128, cases[::-1]), (128, cases)):
            reserve = CapacitySpec(outer_coordinates=capacity) if capacity else False
            colony = Colony(schedule=schedule, reserve=reserve)
            ids = {name: colony.spawn(model.template, model.arrays) for name in order}
            engine, = colony.engines.values()
            for name, iid in ids.items():
                instance = colony.instances[iid]
                instance.state = _warm_sensor(engine, instance.state, name)
            state = colony.instances[ids["step"]].state
            chart = build_outer_chart(engine.arena, OuterArrays(
                state.messages, state.g_eta, state.g_lam, state.ef_eta,
            ), engine._outer_eliminated)
            assert chart.active_size == (3 if schedule == "auto" else 4)
            assert chart.size == (capacity or chart.active_size)
            assert int(chart.program.tables.active_size) == chart.active_size
            if capacity:
                assert chart.active_size < 16 < chart.size
            results = colony.run(1, **options)
            assert results[ids["nonfinite"]].status is RunStatus.DIVERGED
            stalled = results[ids["stationary"]]
            assert stalled.termination_reason is OuterTerminationReason.STATIONARY_NONROOT
            assert stalled.status is RunStatus.BUDGET_EXHAUSTED
            outcomes = {name: _sensor_result(engine, results[iid]) for name, iid in ids.items()}
            np.testing.assert_equal(outcomes["step"], expected)
            if baseline is not None:
                np.testing.assert_equal(outcomes, baseline)
            baseline = outcomes
