"""Executable anchors for the mixed-GFE outer-solver formalism."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cffg.agents.agent import RollingAgent
from cffg.compiler import NEG, compile_template
from cffg.vm.engine import Engine, RunStatus, _replace
from cffg.models import build_factored_corridor
from cffg.models.rollout import build_rollout
from cffg.models.tmaze import build_tmaze
from cffg.vm.outer import (
    OuterArrays,
    _make_trust_kernel,
    build_outer_chart,
    outer_chart_signature,
)


def _categorical_chart(engine: Engine, state) -> np.ndarray:
    """Pack one log-ratio chart per supported categorical message."""
    coordinates = []
    messages = np.asarray(state.messages)
    for edge in sorted(engine.arena.edges.values(), key=lambda edge: edge.name):
        if edge.dim or edge.ef or edge.param_shape:
            continue
        for slot in (edge.slot0, edge.slot1):
            indices = engine.arena.message_indices(slot, edge.card)
            block = messages[indices]
            support = np.flatnonzero(block != NEG)
            if len(support) > 1:
                coordinates.extend(block[support[1:]] - block[support[0]])
    return np.asarray(coordinates)


def _gauge_shift(engine: Engine, state):
    messages = np.asarray(state.messages).copy()
    shifts = np.linspace(-0.25, 0.25, engine.arena.n_slots)
    for edge in engine.arena.edges.values():
        if edge.dim or edge.ef or edge.param_shape:
            continue
        for slot in (edge.slot0, edge.slot1):
            indices = engine.arena.message_indices(slot, edge.card)
            supported = messages[indices] != NEG
            messages[indices[supported]] += shifts[slot]
    return _replace(state, messages=jnp.asarray(messages))


def _undamped_outer_step(engine: Engine, state):
    assert not engine.arena.mu3_groups
    messages, g_eta, g_lam, ef_eta, inner_residual, inner_code, *_ = engine._iter_step(
        state.messages,
        state.g_eta,
        state.g_lam,
        state.g_obs,
        state.g_mask,
        state.ef_eta,
        state.ef_obs,
        state.ef_mask,
        state.params,
        0.0,
        True,
    )
    assert int(inner_code) == 0
    assert np.isfinite(float(inner_residual))
    return _replace(
        state,
        messages=messages,
        g_eta=g_eta,
        g_lam=g_lam,
        ef_eta=ef_eta,
    )


def _outer_residual(engine: Engine, state) -> np.ndarray:
    return (
        _categorical_chart(engine, _undamped_outer_step(engine, state))
        - _categorical_chart(engine, state)
    )


def _checked_d1_fixed_point() -> tuple[Engine, object]:
    k, u = 4, 2
    sensor = np.full((k, k), 0.1 / (k - 1))
    np.fill_diagonal(sensor, 0.9)
    transition_counts = np.stack(
        [
            np.full((k, k), 60.0 / k),
            np.ones((k, k)),
        ]
    )
    template, arrays = build_rollout(
        "outer-residual-d1",
        steps=2,
        d=np.full(k, 1.0 / k),
        A=sensor,
        c=np.full(k, 1.0 / k),
        e=np.full(u, 1.0 / u),
        Bs=np.full((u, k, k), 1.0 / k),
        gfe=False,
        epistemic_b=True,
    )
    arrays["Bc"] = transition_counts
    engine = Engine(compile_template(template, arrays=arrays))
    state = engine.run(
        engine.init_state(), 80, tol=1e-12
    ).require_converged()
    return engine, state


def _checked_tmaze_fixed_point() -> tuple[Engine, object]:
    template, arrays = build_tmaze()
    engine = Engine(compile_template(template, arrays=arrays))
    state = engine.run(
        engine.init_state(), 400, tol=1e-13
    ).require_converged()
    return engine, state


@pytest.mark.slow
def test_packed_outer_residual_is_gauge_invariant_at_checked_fixed_points():
    for engine, state in (_checked_tmaze_fixed_point(), _checked_d1_fixed_point()):
        shifted = _gauge_shift(engine, state)
        np.testing.assert_allclose(
            _categorical_chart(engine, shifted),
            _categorical_chart(engine, state),
            atol=2e-14,
        )
        residual = _outer_residual(engine, state)
        shifted_residual = _outer_residual(engine, shifted)
        np.testing.assert_allclose(shifted_residual, residual, atol=2e-10)
        assert np.max(np.abs(residual), initial=0.0) < 2e-10


@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.parametrize("limit", [0, 2], ids=["cauchy", "cg"])
def test_small_resolved_curvature_still_allows_an_interior_step(x64, limit):
    with jax.enable_x64(x64):
        dtype = jnp.float64 if x64 else jnp.float32
        # J is orthogonal. The root step is -x at every magnitude, but
        # advancing along the residual itself increases the merit.
        magnitude = np.sqrt(np.finfo(dtype).eps) / 4
        for size in (2, 200):
            def rotation(x):
                return jnp.zeros_like(x).at[0].set(-x[1]).at[1].set(x[0])

            kernel = _make_trust_kernel(rotation, size, max_linear_iters=limit)

            def solve(x):
                return kernel(x, jnp.ones_like(x), 1., jnp.zeros_like(x), False)

            x = jnp.zeros(size, dtype).at[0].set(magnitude)
            single = solve(x)
            mapped = jax.vmap(solve)(jnp.stack((x, -x, jnp.zeros_like(x))))
            for index, value in enumerate((x, -x)):
                np.testing.assert_allclose(mapped[0][index], -value, rtol=8*np.finfo(dtype).eps)
                assert mapped[1][index] == pytest.approx(magnitude**2 / 2, rel=1.e-6, abs=0.)
                assert not mapped[3][index] and mapped[5][index]
            np.testing.assert_array_equal(single[0], mapped[0][0])
            np.testing.assert_array_equal(mapped[0][2], 0.)
            assert mapped[1][2] == 0. and mapped[5][2]


def test_matrix_free_trust_kernel_has_single_and_vmap_parity():
    target = jnp.asarray([0.25, -0.5, 0.75])
    kernel = _make_trust_kernel(lambda value: jnp.tanh(value) - target, 3)
    coordinates = jnp.asarray(
        [[1.0, -1.0, 0.2], [-0.4, 0.3, 1.5]]
    )
    scales = jnp.asarray([[1.0, 0.5, 2.0], [0.8, 1.2, 0.7]])
    radii = jnp.asarray([0.35, 1.1])
    accelerated = jnp.zeros_like(coordinates)
    flags = jnp.zeros(2, dtype=bool)

    batched = jax.vmap(kernel)(
        coordinates, scales, radii, accelerated, flags
    )
    sequential = [
        kernel(coordinates[i], scales[i], radii[i], accelerated[i], flags[i])
        for i in range(2)
    ]
    for batched_value, *single_values in zip(batched, *sequential):
        np.testing.assert_allclose(
            batched_value,
            np.stack(single_values),
            rtol=1e-12,
            atol=1e-12,
        )
    np.testing.assert_array_less(
        np.linalg.norm(np.asarray(batched[0]), axis=1),
        np.asarray(radii) + 1e-12,
    )


@pytest.mark.slow
def test_benign_candidate_path_keeps_the_full_root_certificate():
    template, arrays = build_tmaze()
    engine = Engine(compile_template(template, arrays=arrays))
    state = engine.init_state()

    cold = engine.run(state, 400, tol=1e-13)
    warm = engine.run(state, 400, tol=1e-13)
    legacy = engine.run(
        state,
        400,
        tol=1e-13,
        damp=0.5,
        outer_solver="picard",
    )

    assert cold.status is warm.status is legacy.status is RunStatus.CONVERGED
    assert cold.termination_reason.value == "root_converged"
    assert cold.outer_residual < 1e-13
    assert np.isfinite(cold.outer_gradient_norm)
    assert cold.trial_evaluations == cold.linear_iterations == 0
    assert cold.solver_compilations == 1
    assert warm.solver_compilations == 0
    assert warm.outer_map_evaluations == cold.outer_map_evaluations
    for name, marginal in engine.marginals(legacy.state).items():
        np.testing.assert_allclose(
            engine.marginals(cold.state)[name], marginal, atol=2e-12
        )
    np.testing.assert_allclose(
        engine.bfe(cold.state), engine.bfe(legacy.state), atol=2e-12
    )

    params = dict(state.params)
    prior = engine.arena.member_of["prior"].parameter("statistic")
    changed_prior = np.full(8, NEG)
    changed_prior[:2] = np.log([0.8, 0.2])
    params[prior.key] = params[prior.key].at[prior.index].set(changed_prior)
    changed = _replace(state, params=params)
    reused = engine.run(changed, 400, tol=1e-13)

    fresh = Engine(compile_template(template, arrays=arrays))
    reference = fresh.run(
        _replace(fresh.init_state(), params=params), 400, tol=1e-13
    )
    assert reused.status is reference.status is RunStatus.CONVERGED
    assert reused.solver_compilations == 0
    assert reference.solver_compilations == 1
    for name, marginal in fresh.marginals(reference.state).items():
        np.testing.assert_allclose(
            engine.marginals(reused.state)[name], marginal, atol=2e-12
        )
    assert not np.allclose(
        engine.marginals(reused.state)["z0"],
        engine.marginals(cold.state)["z0"],
    )


def test_outer_kernel_cache_keys_exact_support_and_dtype():
    template, arrays = build_tmaze()
    engine = Engine(compile_template(template, arrays=arrays))
    state = engine.init_state()

    def chart(st):
        return build_outer_chart(
            engine.arena,
            OuterArrays(st.messages, st.g_eta, st.g_lam, st.ef_eta),
            engine._outer_eliminated,
        )

    full = chart(state)
    assert engine._outer_kernel_plan(full, state, []).compiled
    assert not engine._outer_kernel_plan(full, state, []).compiled

    block = next(item for item in full.categorical if item.coordinates.size > 1)
    sparse = _replace(
        state,
        messages=state.messages.at[int(block.coordinates[-1])].set(NEG),
    )
    sparse_chart = chart(sparse)
    assert full.support_changed(sparse.messages)
    assert outer_chart_signature(sparse_chart) != outer_chart_signature(full)
    first = engine._outer_kernel_plan(sparse_chart, sparse, [])
    assert first.compiled
    shifted = _replace(state, messages=state.messages.at[int(block.coordinates[0])].set(NEG))
    other = chart(shifted)
    assert outer_chart_signature(other) != outer_chart_signature(sparse_chart)
    second = engine._outer_kernel_plan(other, shifted, [])
    assert second.trust is first.trust and second.root_diagnostics is first.root_diagnostics
    assert other.program is not sparse_chart.program

    float32 = jax.tree_util.tree_map(
        lambda value: (
            value.astype(jnp.float32)
            if jnp.issubdtype(value.dtype, jnp.inexact)
            else value
        ),
        sparse,
    )
    float32_chart = chart(float32)
    assert outer_chart_signature(float32_chart) != outer_chart_signature(
        sparse_chart
    )
    assert engine._outer_kernel_plan(float32_chart, float32, []).compiled


def one_update_corridor_case() -> tuple[Engine, object, np.ndarray]:
    """Freeze the minimal post-conjugate-update state from the retained cycle."""
    length, modes, actions, horizon = 8, 2, 3, 8
    position_prior = np.r_[1.0, np.zeros(length - 1)]
    mode_prior = np.full(modes, 1.0 / modes)
    action_prior = np.full(actions, 1.0 / actions)
    transition_prior = np.full(
        (modes * actions, length, length), 1.0 / length
    )
    sensor = np.eye(length * modes)
    utility = np.zeros(length * modes)
    utility[(length - 1) * modes :] = 3.0
    preference = np.exp(utility - utility.max())
    preference /= preference.sum()

    def builder(*, past, steps, **kwargs):
        return build_factored_corridor(
            past=past,
            steps=steps,
            length=length,
            modes=modes,
            position_prior=position_prior,
            mode_prior=mode_prior,
            observation_matrix=sensor,
            observation_source="state",
            preference=preference,
            actions=action_prior,
            dtype=np.float64,
            gfe=True,
            **kwargs,
        )

    agent = RollingAgent(
        builder,
        horizon,
        learn=("position_transition",),
        priors={"position_transition": transition_prior},
        damp=0.5,
        n_sweeps=400,
        select="sample",
        seed=0,
    )
    alpha = transition_prior.copy()
    alpha[5, 0, 0] += 1.0
    agent.learnables.params["position_transition"]["alpha"] = alpha
    agent.beliefs = {
        "position": position_prior.copy(),
        "mode": np.array([0.0, 1.0]),
    }
    return agent.plan, agent._with_params(agent.plan), alpha


@pytest.mark.slow
def test_one_update_corridor_is_globalized_without_changing_the_equations():
    engine, state, alpha = one_update_corridor_case()
    assert engine.schedule.kind == "mixed"
    assert len(engine.arena.gfe_groups) == 1
    assert len(engine.arena.gfe_groups[0].members) == 8
    assert not engine.arena.gfe_tm_groups

    baseline = np.full_like(alpha, 1.0 / 8.0)
    changed = np.argwhere(alpha != baseline)
    np.testing.assert_array_equal(changed, [[5, 0, 0]])
    np.testing.assert_allclose(alpha[5, 0, 0], 9.0 / 8.0)

    result = engine.run(state, 400, tol=1e-10)
    assert result.status is RunStatus.CONVERGED
    assert result.inner_status is RunStatus.CONVERGED
    assert result.inner_residual < 1e-10
    assert result.outer_residual < 1e-10
    assert np.isfinite(result.outer_merit) and result.outer_merit >= 0.0
    assert np.isfinite(result.outer_gradient_norm)
    assert result.accepted_steps > 0
    assert result.termination_reason.value == "root_converged"
    assert np.isfinite(result.free_energies[-1])

    with pytest.raises(ValueError, match="damp does not apply"):
        engine.run(state, 1, tol=1e-10, damp=0.5)

    legacy = engine.run(
        state, 400, tol=1e-10, damp=0.5, outer_solver="picard"
    )
    assert legacy.status is RunStatus.BUDGET_EXHAUSTED
    assert legacy.inner_status is RunStatus.CONVERGED
    assert 1.5 < legacy.residual < 1.9
    assert legacy.termination_reason.value == "legacy_picard"

    energy_tail = np.asarray(legacy.free_energies[-128:])
    delta_tail = np.asarray(legacy.message_deltas[-128:])
    assert np.isfinite(energy_tail).all() and np.isfinite(delta_tail).all()
    assert np.ptp(energy_tail) > 20.0
    assert delta_tail.min() > 1.0


@pytest.mark.parametrize("schedule", ["auto", "flood"])
@pytest.mark.parametrize("solver", ["trust_region", "compiled_trust_region"])
def test_positive_sensor_candidate_skips_only_the_unrequested_gradient(schedule, solver, monkeypatch):
    # Initial messages are vacuous. The prior and transitions contain log zeros.
    t, a = build_rollout("positive sensor", steps=1, d=np.array([1., 0.]),
                         A=np.array([[.75, .2], [.25, .8]]), c=np.array([.6, .4]),
                         e=np.array([.5, .5]), Bs=np.array([np.eye(2), [[0, 1], [1, 0]]]))
    engine = Engine(compile_template(t, arrays=a), schedule=schedule)
    state = engine.init_state()
    with monkeypatch.context() as patch:
        def forbidden(*args):
            pytest.fail("certified candidate requested the derivative kernel plan")
        patch.setattr(engine, "_outer_kernel_plan", forbidden)
        root = engine.run(state, 128, tol=1e-8, outer_solver=solver)
        # The last damped sweep can be the first certifiable one.
        boundary = engine.run(state, 2 * root.iterations, tol=1e-8, outer_solver=solver)
        assert boundary.iterations == root.iterations and boundary.outer_gradient_norm is None
    exact = engine.run(state, 128, tol=1e-8, outer_solver=solver, compute_root_gradient=True)
    assert root.status is exact.status is RunStatus.CONVERGED
    assert root.termination_reason == exact.termination_reason
    assert root.solver_compilations == 0 and exact.solver_compilations == 1
    assert root.outer_gradient_norm is None and np.isfinite(exact.outer_gradient_norm)
    assert root.outer_merit == pytest.approx(exact.outer_merit, abs=32 * np.finfo(float).eps)
    assert root.outer_residual == exact.outer_residual
    np.testing.assert_array_equal(root.state.messages, exact.state.messages)


def test_replaced_bp_callback_disables_the_root_certificate(monkeypatch):
    from cffg.kernels import rules
    from cffg.vm.outer_certificate import CategoricalRootCertificate

    template, arrays = build_rollout("callback", steps=1, d=np.full(2, .5),
                                     A=np.array([[.75, .2], [.25, .8]]), c=np.full(2, .5),
                                     e=np.full(2, .5), Bs=np.stack([np.eye(2)] * 2))
    engine = Engine(compile_template(template, arrays=arrays))
    assert CategoricalRootCertificate.from_engine(engine) is not None
    original = rules.BP_UPDATES["transition_mixture"]
    monkeypatch.setitem(rules.BP_UPDATES, "transition_mixture", lambda *args: original(*args))
    assert CategoricalRootCertificate.from_engine(engine) is None


def test_float32_batched_candidates_certify_each_member():
    from cffg.agents.colony import Colony

    with jax.enable_x64(False):
        colony = Colony(schedule="flood")
        expected = {}
        for d in ([1., 0.], [0., 1.]):
            template, arrays = build_rollout(
                "colony positive sensor", steps=1, d=np.array(d),
                A=np.array([[.75, .2], [.25, .8]]), c=np.array([.6, .4]),
                e=np.full(2, .5), Bs=np.array([np.eye(2), [[0, 1], [1, 0]]]),
            )
            iid = colony.spawn(template, arrays)
            engine = colony.engines[colony.instances[iid].key]
            expected[iid] = engine.run(colony.instances[iid].state, 128, tol=1e-7,
                                       compute_root_gradient=True)
        same_structure = colony.run(128, tol=1e-7, outer_solver="compiled_trust_region")
        for iid, root in same_structure.items():
            assert root.status is expected[iid].status is RunStatus.CONVERGED
            assert root.outer_gradient_norm is None and root.solver_compilations == 0
            assert np.isfinite(expected[iid].outer_gradient_norm)
            np.testing.assert_allclose(root.state.messages, expected[iid].state.messages,
                                       atol=64 * np.finfo(np.float32).eps, rtol=0)


@pytest.mark.parametrize("family", ["noisy_max", "additive_logit", "gaussian_affine"])
def test_multi_parent_planning_root_checks_binding_certificate(family):
    from cffg.core.ir import ConstraintKind, ConstraintSpec
    from cffg.models.factored import _Graph

    graph = _Graph("multi-parent planning")
    def node(name, kind, edges, **tables):
        graph.factor(name, kind, edges, param_blobs={
            key: graph.blob(name + "/" + key, value) for key, value in tables.items()
        })

    if family == "gaussian_affine":
        node("prior", "categorical", {"out": ("latent", 2)}, statistic=[.6, .4])
    else:
        edges = {"out": ("latent", 2)}
        for i in range(3):
            edge = (f"parent{i}", 2)
            edges[f"x{i}"] = edge
            node(f"prior{i}", "categorical", {"out": edge}, statistic=[.6, .4])
        tables = (dict(leak=[.8, .2], causes=np.tile([[.9, .3], [.1, .7]], (1, 3)))
                  if family == "noisy_max" else dict(bias=[.1, -.1], weights=np.tile(np.eye(2), (1, 3))))
        node("conditional", family, edges, **tables)
    node("sensor", "matrix_cat", {"in": ("latent", 2), "out": ("x", 2)}, matrix=[[.7, .2], [.3, .8]])
    node("goal", "categorical", {"out": ("x", 2)}, statistic=[.3, .7])
    template, _ = graph.materialize()
    template.constraints.append(ConstraintSpec(ConstraintKind.P_SUBSTITUTION, "sensor",
                                                (("substituted_role", "out"),)))
    arrays = dict(graph.arrays)
    if family == "gaussian_affine":
        from cffg.core.compose import merge
        from test_multiparent_gaussian import gaussian_tree
        forest, parameters = gaussian_tree()
        template = merge(template, forest, "sensor and affine forest")
        arrays.update(parameters)
    engine = Engine(compile_template(template, arrays=arrays))
    state = engine.init_state()
    if family == "gaussian_affine":
        state = engine.bind_data(state, {"data": np.array([.2, .7])})
    root = engine.run(state, 128, tol=1e-8)
    assert root.status is RunStatus.CONVERGED
    if family == "additive_logit":
        # Adaptive conditional tilts cannot use the fixed BP sensitivity certificate.
        assert np.isfinite(root.outer_gradient_norm) and root.solver_compilations > 0
    else:
        assert root.outer_gradient_norm is None and root.solver_compilations == 0
