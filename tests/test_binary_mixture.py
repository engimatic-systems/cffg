"""Compare an enclosed shared-covariance channel against exact integration."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import expit

from cffg import Colony, RunStatus
from cffg.kernels import binary_mixture as binary, hybrid_gfe
from cffg.kernels.ef import NEG
from test_gaussian_softplus import quadrature
from test_hybrid_gfe import _prior_template
from test_hybrid_readouts import _converge, _prior_mixture_template


def reference(delta, v):
    def residual(t):
        return 2*t + delta + quadrature(-t-v/2, v)[0] - quadrature(t-v/2, v)[0]

    t = brentq(residual, -50., 50., xtol=1e-14)
    p = expit(t)
    i = sum(w*(-np.log(w)-quadrature(b-v/2, v)[0]) for w, b in ((p, -t), (1-p, t)))
    return p, i


@pytest.mark.parametrize("x64", [False, True])
def test_root_enclosure_budget_and_analytic_tangent(x64):
    with jax.enable_x64(x64):
        solve = jax.jit(binary.solve)
        points = [(1.2, 16.), (-1.2, 16.), (-3., .15), (0., 1e-14), (3., 0.), (6., 50.),
                  (7.922758e-6, 1.6608828e-7), (3.373571255672634e-9, 1.039798418481488e-9)]
        for delta, v in points:
            result = solve(delta, v)
            p, exact = reference(delta, v)
            error = 2e-5 if not x64 else 2e-10
            assert abs(float(result.information.value)-exact) <= error
            assert result.status == 0
            assert abs(p-expit(float(result.log_odds))) <= result.probability_error
            assert min(-delta, -delta/2)-1e-6 <= result.log_odds <= max(-delta, -delta/2)+1e-6
            if v == 0.:
                assert result.information.lower == result.information.upper == 0.
        root = lambda c, d: jax.nn.sigmoid(binary.solve(c, d).log_odds)
        assert root(1.2, 16.) == pytest.approx(.349416535308345, abs=1e-6 if not x64 else 1e-9)
        derivatives = jax.jit(jax.grad(root, argnums=(0, 1)))(1.2, 16.)
        h = 1e-4
        for j, change in enumerate(((h, 0), (0, h))):
            p = [reference(1.2 + sign*change[0], 16. + sign*change[1])[0] for sign in (-1, 1)]
            assert derivatives[j] == pytest.approx((p[1]-p[0])/(2*h), abs=5e-6 if not x64 else 1e-9)
        assert binary.solve(1.2, 16., max_iterations=0).status == 1
        for bad in (-1., np.nan, np.inf):
            assert solve(1.2, bad).status == 2


@pytest.mark.parametrize("logit,variance", [(0., 16.), (2., 16.), (-6., .1), (.1, 1e-12), (0., 0.)])
def test_information_encloses_held_components(logit, variance):
    info = binary.information(jnp.asarray(logit), jnp.asarray(variance))
    p = expit(logit)
    exact = sum(q*(-np.log(q)-quadrature(offset-variance/2, variance)[0])
                for q, offset in ((p, -logit), (1-p, logit)))
    assert float(info.lower)-1e-14 <= exact <= float(info.upper)+1e-14
    assert info.value == pytest.approx(exact, abs=1e-9)
    assert 0 <= info.lower <= info.value <= info.upper
    if logit == 0 and variance == 16:
        assert info.value == pytest.approx(.632720193736867, abs=1e-9)
        assert binary.resolved_order((info.lower, info.upper), (.66, .66)) == -1
        assert binary.resolved_order((info.lower, info.upper), (exact, exact)) is None


def test_shared_predictive_entropy_never_reconstructs_projected_history():
    t, a = _prior_mixture_template(regimes=3, dimension=1)
    a.update(mean=np.array([[-2.], [100.], [2.]]), covariance=np.array([[[1.]], [[5.]], [[1.]]]),
             probability=np.array([.5, 0., .5]))
    engine, state = _converge(t, a)
    row = engine.gaussian_mixture_predictives(state, entropy=True)["mixture"]
    truth = .5*np.log(2*np.pi*np.e) + .632720193736867
    assert row["proper"] and row["entropy_enclosed"]
    assert row["entropy_lower"] <= truth <= row["entropy_upper"]
    assert row["entropy_upper"] < .5*np.log(2*np.pi*np.e*5)
    a["covariance"][2, 0, 0] += 1e-12
    engine, state = _converge(t, a)
    unequal = engine.gaussian_mixture_predictives(state, entropy=True)["mixture"]
    assert unequal["proper"] and not unequal["entropy_enclosed"] and np.isnan(unequal["entropy_upper"])


def test_applied_goal_cost_overcomes_information_only_with_resolved_sign():
    t, a = _prior_template()
    a.update(noise=np.ones((2, 1, 1)), goal_cov=np.array([[2/.66]]))
    colony = Colony()
    ids = [colony.spawn(t, dict(a, mean=np.array([[-r], [r]]))) for r in (0., 2.)]
    results = colony.run(50, tol=1e-8)
    intervals = []
    for i in ids:
        engine = colony.engines[colony.instances[i].key]
        state = results[i].require_converged()
        diagnostic = engine.hybrid_gfe_diagnostics(state)["mixture"]
        ledger = engine.fe_breakdown(state)
        entry, = [e for e in ledger.entries if e.owner_kind == "hybrid_gfe"]
        assert entry.bound_direction == "reported_gfe_lower_bounds_exact"
        assert entry.total == pytest.approx(diagnostic["gfe_lower_bound"], abs=1e-10)
        assert diagnostic["status"] == RunStatus.CONVERGED.value
        intervals.append((entry.total, diagnostic["gfe_upper_bound"]))
    assert binary.resolved_order(*intervals) == -1
    assert intervals[1][0]-intervals[0][1] == pytest.approx(.02727980626313, abs=1e-9)


@pytest.mark.parametrize("x64", [False, True])
def test_selector_is_extrinsic_and_keeps_live_support_at_native_precision(x64):
    with jax.enable_x64(x64):
        dtype = jnp.float64 if x64 else jnp.float32
        tiny = np.log(np.finfo(dtype).tiny)
        incoming = jnp.asarray([[0., 0.], [1.2, 0.], [0., tiny], [0., NEG], [NEG, NEG],
                                [-jnp.inf, 0.], [0., 0.]], dtype=dtype)
        n = len(incoming)
        means = jnp.tile(jnp.array([[[-2.], [2.]]], dtype=dtype), (n, 1, 1))
        noise = jnp.ones((n, 2, 1, 1), dtype=dtype)
        noise = noise.at[-1, 0, 0, 0].add(8*jnp.finfo(dtype).eps)
        args = (incoming, means, noise, jnp.full((n, 1), .3, dtype), jnp.ones((n, 1, 1), dtype))
        diag = jax.jit(hybrid_gfe.prior_diagnostics)(*args)
        selector = jax.jit(hybrid_gfe.prior_update)(*args)[0]
        np.testing.assert_array_equal(diag.status, [0, 0, 0, 0, 2, 0, 0])
        np.testing.assert_array_equal(diag.shared, [1, 1, 1, 1, 0, 1, 0])
        np.testing.assert_allclose(diag.rho[:2, 0], [.349416535308345, .5], atol=2e-6)
        odds = selector[:, 0]-selector[:, 1]
        assert odds[1] == pytest.approx(-1.2, abs=1e-6)
        assert np.isfinite(odds[2]) and odds[2] == pytest.approx(-9.2, abs=2e-5)
        np.testing.assert_array_equal(diag.rho[jnp.array([3, 5])], [[1., 0.], [0., 1.]])
        assert diag.mi_regime_upper[3] == diag.mi_regime_upper[5] == 0.
        # The cavity cancels the goal cost difference, leaving equal weights.
        risk = .5*(np.log(2*np.pi) + 1 + 4 + .3**2)
        exact = risk - np.log(2.) - .632720193736867
        assert diag.total[1] <= exact <= diag.gfe_upper[1]


def test_hundred_dimensional_distance_and_unbalanced_information():
    means = jnp.full((2, 100), .2).at[0].set(-.2)
    covariance = jnp.stack([jnp.eye(100)]*2)
    record = jax.jit(binary.channel)(jnp.zeros(2), means, covariance)
    assert record.squared_distance == pytest.approx(16.)
    info = binary.information(jnp.asarray(92.), record.squared_distance)
    assert info.value == pytest.approx(8*np.exp(-92.), rel=1e-10, abs=0)
    assert info.lower <= info.value <= info.upper


@pytest.mark.slow
@pytest.mark.parametrize("x64", [False, True])
def test_hundred_dimensional_common_goal_offset_does_not_hide_a_choice(x64):
    # The large orthogonal goal contribution cancels analytically in the log odds.
    with jax.enable_x64(x64):
        means = jnp.zeros((1, 2, 100)).at[0, :, 0].set(jnp.array([-2., 2.]))
        goal = jnp.zeros((1, 100)).at[0, 0].set(.3).at[0, 1].set(1e10)
        precision = jnp.broadcast_to(jnp.eye(100), (1, 2, 100, 100))
        diag = jax.jit(hybrid_gfe.prior_diagnostics)(jnp.zeros((1, 2)), means, precision,
                                                     goal, jnp.eye(100)[None])
        assert diag.shared[0] and diag.status[0] == 0
        assert abs(float(diag.rho[0, 0]) - .349416535308345) <= diag.probability_error[0]
        assert float(diag.probability_error[0]) < (1e-9 if x64 else 1e-4)


@pytest.mark.slow
@pytest.mark.parametrize("x64", [False, True])
def test_selector_safeguard_can_accept_a_root_at_a_bracket_end(x64):
    # In the almost coincident limit a rounded proposal can cross the
    # bracket while the sign interval still contains zero.
    with jax.enable_x64(x64):
        dtype = np.float64 if x64 else np.float32
        gap, v = np.meshgrid(np.r_[0., np.geomspace(1e-11, 1e4, 90)], np.r_[0., np.geomspace(1e-20, 1e6, 60)])
        delta, variance = (x.astype(dtype).ravel() for x in (gap, v))
        r = jax.jit(jax.vmap(binary.solve))(delta, variance)
        assert (r.status == 0).all()
        assert (r.information.lower <= r.information.value).all()
        assert (r.information.value <= r.information.upper).all()
