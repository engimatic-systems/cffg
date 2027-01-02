"""Independent categorical facing-pair objectives, derivatives and support faces."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import softmax, xlogy

from cffg.kernels.ef import NEG
from cffg.kernels.interior_gfe import interior_stats


def pack(*tables):
    return tuple(jnp.asarray(np.where(x > 0, np.log(np.where(x > 0, x, 1)), NEG)) for x in tables)


def signed(z, w, a, c):
    r = a @ z
    assert np.all((r[:, None] * w)[c == 0] == 0)
    return np.array([-xlogy(r[:, None] * w, c).sum(),
                     xlogy(r, r).sum() - xlogy(a, a).sum(0) @ z,
                     xlogy(z, z).sum(), xlogy(w, w).sum()])


def objective(z, w, a, c, d, e):
    return signed(z, w, a, c).sum() - xlogy(z, d).sum() - xlogy(w, e).sum()


def optimize(a, c, d, e):
    # Direct independent optimization on two gauge-fixed simplexes.
    def probs(u):
        return softmax(np.r_[u[:len(d)-1], 0.]), softmax(np.r_[u[len(d)-1:], 0.])

    def fun(u):
        return objective(*probs(u), a, c, d, e)

    starts = [np.full(len(d) + len(e) - 2, b) for b in (-4., 0., 4.)]
    best = min((minimize(fun, start, method="BFGS", tol=1e-9) for start in starts), key=lambda s: s.fun)
    return *probs(best.x), best.fun


def binary(dtype):
    return tuple(np.asarray(x, dtype) for x in (np.eye(2), [[.9, .1], [.1, .9]], [.25, .75], [.5, .5]))


solve = jax.jit(interior_stats)


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_golden_predictive_entropy_is_owned_once_and_both_gradients_vanish(dtype):
    with jax.enable_x64(dtype is np.float64):
        a, c, d, e = binary(dtype)
        result = solve(*pack(a, c, d, e))
        assert result.feasible and result.solve.status == 0
        tol = 64*np.finfo(dtype).eps
        z, w = map(np.asarray, (result.solve.solution, result.parent))
        np.testing.assert_allclose([z, w, np.exp(result.prediction)], [d]*3, atol=tol)
        np.testing.assert_allclose(result.terms, signed(z, w, a, c), atol=tol)
        f = objective(z, w, a, c, d, e)
        assert f == pytest.approx(.497796623481236, abs=tol)
        assert f - xlogy(z, z).sum() == pytest.approx(1.06013176810, abs=max(tol, 1.e-11))
        # Check both directions without differentiating the update rule.
        step = np.array([1.e-5, -1.e-5])
        args = tuple(t.astype(float) for t in (a, c, d, e))
        for dz, dw in ((step, 0.), (0., step)):
            grad = (objective(z+dz, w+dw, *args) - objective(z-dz, w-dw, *args))/(2*step[0])
            assert abs(grad) < max(tol, 1.e-8)


def test_implicit_derivative_includes_parent_response_and_is_gauge_invariant():
    a, c, d, e = binary(float)
    la, lc, ld, le = pack(a, c, d, e)
    def response(shift):
        r = solve(la, lc, ld, le.at[1].add(shift))
        return jnp.array([r.solve.solution[1], r.parent[1]])
    # Linearize both independent simplex gradients with respect to the log odds of w.
    hessian = np.array([[2/(d[0]*d[1]), -2*np.log(9)], [-2*np.log(9), 1/(d[0]*d[1])]])
    analytic = np.linalg.solve(hessian, [0., 1.])
    np.testing.assert_allclose(jax.jacrev(response)(0.), analytic, atol=1.e-11)
    np.testing.assert_allclose(jax.jacfwd(response)(0.), analytic, atol=1.e-11)
    shifted = solve(la, lc, ld+80, le-50)
    np.testing.assert_allclose(shifted.solve.solution, d, atol=2.e-13)
    np.testing.assert_allclose(shifted.parent, d, atol=2.e-13)


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_rectangular_stationary_branch_and_original_residual_at_scale(dtype):
    with jax.enable_x64(dtype is np.float64):
        rng = np.random.default_rng(114)
        for k in (3, 80):
            a = rng.dirichlet(np.ones(5), size=k).T.astype(dtype)
            c = rng.dirichlet(np.ones(5), size=4).T.astype(dtype)
            d = rng.dirichlet(np.ones(k)).astype(dtype)
            e = rng.dirichlet(np.ones(4)).astype(dtype)
            result = solve(*pack(a, c, d, e))
            z, w = np.asarray(result.solve.solution), np.asarray(result.parent)
            assert result.solve.status == 0
            assert result.solve.iterations > 0
            r = a @ z
            rho_z = a.T @ (np.log(c) @ w - np.log(r)) + xlogy(a, a).sum(0)
            rho_w = r @ np.log(c)
            tol = 512*np.finfo(dtype).eps
            for rho, belief, prior in ((rho_z, z, d), (rho_w, w, e)):
                delta = np.log(belief/prior) - rho
                assert np.ptp(delta) < tol
            np.testing.assert_allclose(signed(z, w, a, c), result.terms, atol=tol)
            if k == 3:
                zr, wr, value = optimize(*(x.astype(float) for x in (a, c, d, e)))
                np.testing.assert_allclose(z, zr, atol=max(1.e-6, tol))
                np.testing.assert_allclose(w, wr, atol=max(1.e-6, tol))
                assert objective(z, w, a, c, d, e) == pytest.approx(value, abs=tol)
        args = pack(a, c, d, e)
        assert solve(*args, max_iters=0).solve.status == 1
        assert solve(args[0], args[1].at[1, 1].set(jnp.nan), *args[2:]).solve.status == 2


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_structural_zeros_disjoint_support_and_symmetry_breaking(dtype):
    with jax.enable_x64(dtype is np.float64):
        a, c, d, e = binary(dtype)
        hard = solve(*pack(a, a, d, e))
        np.testing.assert_array_equal(hard.solve.solution, [0., 1.])
        np.testing.assert_array_equal(hard.parent, [0., 1.])
        np.testing.assert_array_equal(hard.prediction, [dtype(NEG), 0.])
        empty = solve(*pack(a, a, a[0], a[1]))
        assert not empty.feasible
        np.testing.assert_array_equal(empty.solve.solution, [0., 0.])
        assert np.all(np.isfinite(empty.terms))
        rare = solve(*pack(a, c, d, e)[:2], jnp.array([-1000., 0.], dtype), pack(e)[0])
        assert rare.solve.status == 0 and -600 < rare.prediction[0] < -400
        intense = np.array([[.999, .001], [.001, .999]], dtype)
        branch = solve(*pack(a, intense, e, e))
        assert branch.solve.status == 0 and branch.solve.solution.max() > .94
        assert objective(np.asarray(branch.solve.solution), np.asarray(branch.parent), a, intense, e, e) < \
            objective(e, e, a, intense, e, e)


def facing(a, c, d, e):
    from cffg.core import BlobRef, ConstraintKind, ConstraintSpec, FactorSpec, Template, VariableSpec

    arrays = dict(A=a, C=c, d=d, e=e)
    template = Template(
        "preference",
        variables={name: VariableSpec(name, len(v)) for name, v in {"z": d, "y": a, "w": e}.items()},
        factors={
            "state": FactorSpec("state", "categorical", {"out": "z"}, param_blobs={"statistic": "d"}),
            "prior": FactorSpec("prior", "categorical", {"out": "w"}, param_blobs={"statistic": "e"}),
            "sensor": FactorSpec("sensor", "matrix_cat", {"out": "y", "in": "z"}, param_blobs={"matrix": "A"}),
            "preference": FactorSpec("preference", "matrix_cat", {"out": "y", "in": "w"},
                                     param_blobs={"matrix": "C"}),
        },
        blobs={key: BlobRef(key, key + ".npy") for key in arrays},
        constraints=[
            ConstraintSpec(ConstraintKind.P_SUBSTITUTION, "sensor", (("substituted_role", "out"),)),
            ConstraintSpec(ConstraintKind.MEAN_FIELD, "preference"),
        ],
    )
    return template, arrays


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_both_schedules_reconcile_all_owners_and_reject_undeclared_factorization(dtype):
    from cffg import Engine, compile_template
    from cffg.viz.overlay import derive_schedule_overlay

    with jax.enable_x64(dtype is np.float64):
        a, c, d, e = binary(dtype)
        template, arrays = facing(a, c, d, e)
        arena = compile_template(template, arrays=arrays)
        g, = arena.gfe_groups
        assert set(arena.gfe_x_edges) == {"y"} and g.parent_card == len(e)
        tol = 256*np.finfo(dtype).eps
        for schedule, mode in (("auto", "auto"), ("flood", "picard")):
            engine = Engine(arena, schedule=schedule)
            overlay = derive_schedule_overlay(template, engine)
            assert any(event.source_ref == "factor:preference" and event.source_role == "in"
                       for event in overlay.events)
            state = engine.run(engine.init_state(), 24, tol=tol, outer_solver=mode).require_converged()
            m = engine.marginals(state)
            for name in ("z", "y", "w"):
                np.testing.assert_allclose(m[name], d, atol=tol)
            report = engine.fe_breakdown(state)
            assert engine.bfe(state) == pytest.approx(report.total, abs=tol)
            assert report.total == pytest.approx(.497796623481236, abs=tol)
            assert set((row.owner_kind, row.owner_name) for row in report.entries) == {
                ("factor", "state"), ("factor", "prior"), ("observation_gfe", "sensor"),
                ("edge_entropy", "z"), ("edge_entropy", "w")}
            sensor, = (row for row in report.entries if row.owner_name == "sensor")
            labels = ("extrinsic", "epistemic", "state_negative_entropy", "parent_negative_entropy")
            np.testing.assert_allclose([sensor.components[key] for key in labels], signed(d, d, a, c), atol=tol)
        template.constraints.pop()
        with pytest.raises(ValueError, match="mean_field preference"):
            compile_template(template, arrays=arrays)


def test_real_preference_parent_changes_action_and_reverse_evidence_reaches_context():
    from cffg import Engine, compile_template
    from cffg.core import FactorSpec, VariableSpec, BlobRef

    a, c, _, e = binary(float)
    for p, u in ((.15, .5), (.85, .5), (.5, .2), (.5, .8)):
        d = np.array([1-u, u])
        e = np.array([1-p, p])
        t, arrays = facing(a, c, d, e)
        t.variables["action"] = VariableSpec("action", 2)
        t.factors["state"].edges["out"] = "action"
        t.factors["move"] = FactorSpec("move", "matrix_cat", {"out": "z", "in": "action"},
                                       param_blobs={"matrix": "B"})
        t.blobs["B"] = BlobRef("B", "B.npy")
        arrays["B"] = np.eye(2)
        eng = Engine(compile_template(t, arrays=arrays))
        result = eng.run(eng.init_state(), 32, tol=1.e-9)
        q = eng.marginals(result.require_converged())
        z, w, best = optimize(a, c, d, e)
        np.testing.assert_allclose(q["action"], z, atol=1.e-6)
        np.testing.assert_allclose(q["w"], w, atol=1.e-6)
        assert eng.bfe(result.state) == pytest.approx(best, abs=1.e-8)
        assert (q["action" if u == .5 else "w"][1] > .5) == (p+u > 1)


@pytest.mark.parametrize("reserve", (False, True))
def test_zero_masks_on_host_and_device_distinguish_infeasibility_and_variational_failure(reserve):
    from cffg import Engine, RunStatus, compile_template
    from cffg.vm.runtime_checks import StateChecks
    from cffg.vm.runtime_types import _replace

    a, c, d, e = binary(float)
    for sensor, goal, prior, parent, expected in (
        (a, a, a[1], e, RunStatus.CONVERGED),
        (a, a, a[0], a[1], RunStatus.INFEASIBLE),
        (c, a, d, e, RunStatus.VARIATIONAL_COLLAPSE),
        (a, c, d, a[0], RunStatus.CONVERGED),
    ):
        template, arrays = facing(sensor, goal, prior, parent)
        arena = compile_template(template, arrays=arrays, reserve=reserve)
        eng = Engine(arena, schedule="flood")
        initial = eng.init_state()
        assert StateChecks(arena).has_zero_support(initial) == eng._has_zero_support(initial)
        result = eng.run(initial, 16, tol=1.e-9, outer_solver="picard")
        assert result.status is expected
        if expected is RunStatus.CONVERGED:
            q = eng.marginals(result.state)
            if goal is a:
                np.testing.assert_array_equal(q["z"], a[1])
                np.testing.assert_array_equal(q["w"], a[1])
            else:
                from test_gfe import solve as terminal
                fixed, state = terminal(sensor, goal[:, 0], prior)
                np.testing.assert_allclose(q["z"], fixed.marginals(state)["z"], atol=1.e-9)
                assert eng.bfe(result.state) == pytest.approx(fixed.bfe(state), abs=1.e-9)
        else:
            assert np.isposinf(eng.bfe(result.state))
        poisoned = _replace(initial, messages=initial.messages.at[0].set(jnp.nan))
        assert eng.run(poisoned, 4, tol=1.e-9).status is RunStatus.DIVERGED


def test_colony_distinct_interiors_vmap_and_shared_tied_preferences():
    from cffg import Colony, RunStatus

    a, c, d, e = binary(float)
    colony = Colony()
    inputs = [(a, c, d, e), (a, c, d[::-1], e), (a, np.full_like(c, .5), e, e)]
    ids = [colony.spawn(*facing(*values)) for values in inputs]
    outcomes = colony.run(24, tol=1.e-9, outer_solver="compiled_trust_region")
    for i, expected in zip(ids, (d, d[::-1], e), strict=True):
        assert outcomes[i].status is RunStatus.CONVERGED
        q = colony.marginals(i)
        np.testing.assert_allclose(q["z"], expected, atol=1.e-8)
        np.testing.assert_allclose(q["w"], expected, atol=1.e-8)


def test_conditional_and_terminal_rows_share_a_blob_but_keep_distinct_shapes_and_owners():
    from cffg import Engine, compile_template
    from cffg.core.compose import scoped, merge
    from test_gfe import make_model

    a, c, d, e = binary(float)
    left, arrays = facing(a, c, d, e)
    right = make_model(a, e, e)
    merged = merge(scoped(left, "left"), scoped(right, "right"), "both")
    del merged.blobs["right/A"]
    merged.factors["right/obs"].param_blobs["matrix"] = "left/A"
    params = {f"left/{name}": v for name, v in arrays.items()} | {"right/d": e, "right/c": e}
    arena = compile_template(merged, arrays=params, reserve=True)
    assert sorted(g.parent_card for g in arena.gfe_groups) == [0, 2]
    eng = Engine(arena)
    state = eng.run(eng.init_state(), 16, tol=1.e-9, outer_solver="picard").require_converged()
    q = eng.marginals(state)
    np.testing.assert_allclose(q["left/y"], d, atol=1.e-10)
    np.testing.assert_allclose(q["right/x"], e, atol=1.e-10)
    report = eng.fe_breakdown(state)
    assert {row.owner_name for row in report.entries if row.owner_kind == "observation_gfe"} == {
        "left/sensor", "right/obs"}
    assert report.total == pytest.approx(eng.bfe(state), abs=1.e-9)


def test_all_zero_cavity_is_empty_and_a_zero_preference_column_is_malformed():
    from cffg import compile_template

    a, c, d, e = binary(float)
    empty = solve(*pack(a, c, d, np.zeros_like(e)))
    assert not empty.feasible
    assert np.all(empty.to_parent == NEG) and np.all(empty.to_state == NEG)
    c[:, 1] = 0
    template, arrays = facing(a, c, d, e)
    with pytest.raises(ValueError, match="stochastic"):
        compile_template(template, arrays=arrays)


def test_conditional_preference_returns_evidence_beyond_a_sparse_parent():
    from cffg import Engine, compile_template
    from cffg.core import BlobRef, FactorSpec, VariableSpec

    with jax.enable_x64(True):
        a, c, d, e = binary(float)
        channel = np.array([[.8, .1], [.2, .9], [0., 0.]])
        t, arrays = facing(a, np.column_stack((c, [1., 0.])), d, e)
        t.variables.update(w=VariableSpec("w", 3), u=VariableSpec("u", 2))
        t.factors["prior"].edges["out"] = "u"
        t.factors["parent"] = FactorSpec("parent", "matrix_cat", {"out": "w", "in": "u"},
                                          param_blobs={"matrix": "T"})
        t.blobs["T"] = BlobRef("T", "T.npy")
        arrays["T"] = channel
        eng = Engine(compile_template(t, arrays=arrays))
        state = eng.run(eng.init_state(), 40, tol=1.e-9).require_converged()
        posterior = eng.marginals(state)
        # Eliminate u first. Reconstruct its posterior only on positive support.
        cavity = channel[:2] @ e
        z, w, value = optimize(a, c, d, cavity)
        u = e * (channel[:2].T @ (w / cavity))
        for edge, answer in (("z", z), ("y", a @ z), ("w", np.r_[w, 0.]), ("u", u)):
            np.testing.assert_allclose(posterior[edge], answer, atol=2.e-7)
        assert posterior["w"][-1] == 0
        assert eng.bfe(state) == pytest.approx(value, abs=2.e-8)
