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
