"""Mixed fixed-support phase grouping, trust carry, and public certification."""

from functools import cache
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cffg import Engine, RunStatus, compile_template
from cffg.agents.colony import Colony
from cffg.compiler import CapacitySpec
from cffg.compiler.compiled import NEG
from cffg.models.tmaze import build_tmaze
from cffg.vm import outer
from cffg.vm.outer_candidate import Candidate
from cffg.vm.outer_batch import ChartCall, ChartKernel, run_phases
from cffg.vm.outer_chart import OuterArrays, build_outer_chart
from cffg.vm.outer_fixed import _anderson
from cffg.vm.runtime_types import _replace
from test_gfe import make_model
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
        np.testing.assert_allclose(solve(ys, rs, n, scale, len(scale)), expect,
                                   atol=35*np.finfo(dtype).eps, rtol=35*np.finfo(dtype).eps)
    np.testing.assert_array_equal(solve(ys, np.ones_like(rs), 6, scale, len(scale)), np.ones(16))


def _observe_fixed(monkeypatch, observe):
    from cffg.vm import outer_kernels

    stage = outer_kernels._stage

    # Observe dispatch even when a previous dtype already built this kernel.
    # Preserve kernel identity within the run so members still batch together.
    @cache
    def record(capacity, trust):
        kernel = stage(capacity, trust)
        def capture(fn, *args):
            result = fn(*args)
            if trust is not None:
                observe(args[2], result)
            return result
        return ChartKernel(lambda *args: capture(kernel.one, *args),
                           lambda *args: capture(kernel.many, *args))
    monkeypatch.setattr(outer_kernels, "_stage", record)


@pytest.mark.slow
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_public_colony_mixed_trust_freezes_members_and_preserves_support(monkeypatch, dtype):
    observed = []
    _observe_fixed(monkeypatch, lambda _, r: observed.extend(np.atleast_1d(r.accepted).tolist()))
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
    from cffg import load_bundle, save_bundle
    from cffg.vm.runtime_types import OuterTerminationReason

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


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_anderson_counts_live_rows_and_occupied_differences_per_member(dtype):
    with jax.enable_x64(dtype is np.float64):
        # All members have the same two nonzero differences. A 4 eps direction
        # survives the 2-by-2 cutoff but fails at 16 rows or five differences.
        points, residuals = np.zeros((2, 6, 128), dtype)
        points[-1, 1] = 1
        residuals[-2:, 0] = 1
        residuals[-1, 1] = 4*np.finfo(dtype).eps
        scale = np.ones(128, dtype)
        batch = jax.jit(jax.vmap(_anderson, in_axes=(None, None, 0, None, 0)))
        result = batch(points, residuals, np.array([3, 3, 6]), scale, np.array([2, 16, 2]))
        expected = np.zeros((3, 128), dtype)
        expected[:, 1] = [-1, residuals[-1, 1], residuals[-1, 1]]
        np.testing.assert_array_equal(result, expected)


def _rank_model(schedule):
    """Scheduled elimination needs a second sensor to supply the varying input."""
    from cffg.core import BlobRef, ConstraintKind, ConstraintSpec, FactorSpec, VariableSpec

    arrays = dict(A=np.array([[.75, .25], [.25, .75]]), c=np.full(2, .5), d=np.full(2, .5))
    template = make_model(**arrays)
    if schedule == "auto":
        template.variables.update({name: VariableSpec(name, 2) for name in ("p", "s", "y")})
        template.factors.update(
            prior=FactorSpec("prior", "categorical", {"out": "p"}, param_blobs={"statistic": "d"}),
            tie=FactorSpec("tie", "equality", {"a": "p", "b": "z", "c": "s"}),
            uniform=FactorSpec("uniform", "matrix_cat", {"out": "y", "in": "s"},
                               param_blobs={"matrix": "flat"}),
            target=FactorSpec("target", "categorical", {"out": "y"}, param_blobs={"statistic": "cy"}),
        )
        template.constraints.append(ConstraintSpec(
            ConstraintKind.P_SUBSTITUTION, "uniform", (("substituted_role", "out"),),
        ))
        template.blobs["flat"] = BlobRef("flat", "flat.npy")
        template.blobs["cy"] = BlobRef("cy", "cy.npy")
        arrays["flat"] = np.full((2, 2), .5)
        arrays["cy"] = arrays["c"].copy()
    return template, arrays


def _rank_start(engine, template, schedule, reserve, sign=1):
    """Warm the sensor using ordinary sweeps on the same graph with different parameters."""
    from dataclasses import replace
    from scipy.special import softmax

    def odds(value):
        return softmax([0., value])

    def parameters(**arrays):
        return Engine.from_template(template, arrays=arrays, schedule=schedule,
                                    reserve=reserve).init_state().params

    state = engine.init_state()
    eps = float(np.finfo(state.messages.dtype).eps)
    # D7 derives these warm log odds by inverting the two half steps.
    incoming = sign * 18.95193611918067
    prediction = sign * (3.064264763897208 - 68*eps)
    if schedule == "flood":
        first = parameters(A=np.eye(2), c=odds(0), d=odds(1.5*prediction))
        second = parameters(A=np.eye(2), c=odds(.5*prediction), d=odds(incoming))
    else:
        # The equality relays the first two outgoing messages to opposite sensors.
        first = parameters(A=np.eye(2), flat=np.eye(2), d=odds(0),
                           c=odds(-2*incoming), cy=odds(3*prediction))
        second = parameters(A=np.eye(2), flat=np.eye(2), d=odds(0),
                            c=odds(.5*prediction), cy=odds(incoming))
    warm = engine.step(replace(state, params=first))
    if schedule == "auto":
        warm = engine.step(warm)
    warm = engine.step(replace(warm, params=second))
    return replace(warm, params=state.params)


def _check_rank_proposal(scale, handoff, active_size):
    """Check the actual three points that reached the host, before clipping."""
    assert handoff.history == handoff.accepted == 3
    assert handoff.rejected == 0
    points, residuals = handoff.points[-3:], handoff.residuals[-3:]
    delta_y, delta_r = np.diff(points, axis=0).T, np.diff(residuals, axis=0).T
    matrix = delta_r[:active_size] / scale[:active_size, None]
    rhs = (residuals[-1] / scale)[:active_size]
    eps = np.finfo(matrix.dtype).eps
    coeff, _, rank, singular = np.linalg.lstsq(matrix, rhs, rcond=eps*max(matrix.shape))
    assert rank == 2 and active_size < singular[1]/(eps*singular[0]) < 256
    expected = residuals[-1] - (delta_y + delta_r) @ coeff
    proposed = handoff.shadow - points[-1]
    # Compare the direction used by the trust radius. The unbounded amplitude
    # is ill-conditioned because the smaller singular value is O(eps).
    np.testing.assert_allclose(proposed / np.linalg.norm(proposed),
                               expected / np.linalg.norm(expected), rtol=0, atol=128*eps)
    assert not proposed[active_size:].any()


def _compare_rank_run(engine, actual, reference, *, extra_maps=0):
    assert (actual.status, actual.termination_reason, actual.failure) == (
        reference.status, reference.termination_reason, reference.failure)
    assert (actual.iterations, actual.accepted_steps, actual.rejected_steps,
            actual.trial_evaluations, actual.linear_iterations) == (
        reference.iterations, reference.accepted_steps, reference.rejected_steps,
        reference.trial_evaluations, reference.linear_iterations)
    assert actual.outer_map_evaluations == reference.outer_map_evaluations + extra_maps
    tol = 128*np.finfo(actual.state.messages.dtype).eps
    for name in ("free_energies", "message_deltas", "outer_residual", "outer_merit",
                 "outer_gradient_norm"):
        np.testing.assert_allclose(getattr(actual, name), getattr(reference, name), atol=tol, rtol=tol)
    expected = engine.marginals(reference.state)
    for name, belief in engine.marginals(actual.state).items():
        np.testing.assert_allclose(belief, expected[name], atol=tol, rtol=tol)


@pytest.mark.parametrize("x64,schedule", [
    (False, "flood"), (True, "auto"),
    pytest.param(True, "flood", marks=pytest.mark.slow),
    pytest.param(False, "auto", marks=pytest.mark.slow),
])
def test_reachable_anderson_rank_survives_reservation_and_reordering(monkeypatch, x64, schedule):
    reports = []
    _observe_fixed(monkeypatch, lambda scale, result: reports.append(jax.device_get((scale, result))))
    with jax.enable_x64(x64):
        template, arrays = _rank_model(schedule)
        size = 4 if schedule == "flood" else 6
        eps = np.finfo(np.float64 if x64 else np.float32).eps
        options = dict(tol=1024*eps, compute_root_gradient=True)
        # Each symmetric channel contributes its conditional entropy at the root.
        energy = -.75*np.log(.75) - .25*np.log(.25)
        if schedule == "auto":
            energy += np.log(2.)
        baseline = None
        for width in (size, 256):
            reserve = CapacitySpec(outer_coordinates=width)
            colony = Colony(schedule=schedule, reserve=reserve)
            cases = ("probe", "mirror", "sparse", "empty", "invalid")
            ids = [colony.spawn(template, arrays) for _ in cases]
            engine, = colony.engines.values()
            states = dict(probe=_rank_start(engine, template, schedule, reserve),
                          mirror=_rank_start(engine, template, schedule, reserve, -1),
                          sparse=_warm_sensor(engine, engine.init_state(), "sparse"),
                          empty=engine.init_state(),
                          invalid=_warm_sensor(engine, engine.init_state(), "nonfinite"))
            initial = states["probe"]
            chart = build_outer_chart(engine.arena, OuterArrays(
                initial.messages, initial.g_eta, initial.g_lam, initial.ef_eta,
            ), engine._outer_eliminated)
            assert chart.active_size == size and chart.size == width
            host = engine.run(initial, 5, outer_solver="trust_region", **options)
            if baseline is None:
                baseline = host
            _compare_rank_run(engine, host, baseline)
            reports.clear()
            single = engine.run(initial, 5, outer_solver="compiled_trust_region", **options)
            # The compiled half-step prefix gets one extra independent map check.
            _compare_rank_run(engine, single, baseline, extra_maps=1)
            (scale, handoff), = reports
            _check_rank_proposal(scale, handoff, size)

            for solver in ("trust_region", "compiled_trust_region"):
                finished = engine.run(initial, 7, outer_solver=solver, **options)
                beliefs = engine.marginals(finished.require_converged())
                assert finished.outer_residual <= options["tol"]
                assert np.isfinite(finished.outer_gradient_norm)
                np.testing.assert_allclose(beliefs["z"], [.5, .5], atol=128*eps, rtol=0)
                np.testing.assert_allclose(finished.free_energies[-1], energy, atol=128*eps, rtol=0)

            for order in (cases, cases[::-1]):
                reports.clear()
                for iid, name in zip(ids, order, strict=True):
                    colony.instances[iid].state = states[name]
                found = colony.run(5, outer_solver="compiled_trust_region", **options)
                by_name = {name: found[iid] for iid, name in zip(ids, order, strict=True)}
                _compare_rank_run(engine, by_name["probe"], single)
                assert by_name["invalid"].status is RunStatus.DIVERGED
                assert by_name["empty"].status is RunStatus.CONVERGED
                assert by_name["sparse"].status is RunStatus.CONVERGED
                batched = [(s, r) for s, r in reports if s.ndim == 2]
                assert batched
                checks = 0
                for scales, progress in batched:
                    for i in np.flatnonzero(progress.history == 3):
                        _check_rank_proposal(scales[i], jax.tree.map(lambda x: x[i], progress), size)
                        checks += 1
                assert checks == 2
