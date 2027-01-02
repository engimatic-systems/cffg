"""Independent stationary objectives for predicted observations and live preferences."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cffg import Engine, compile_template
from cffg.core.ir import BlobRef, ConstraintKind, ConstraintSpec, FactorSpec, Template, VariableSpec


def model(*, factorized, means=(.5, .5), variances=(1.75, 1.75), selector=(1., 0.),
          B=((1.,),), offset=None, noise=None, prior=None, linear=False):
    means = np.asarray(means).reshape(len(selector), -1)
    B = np.asarray(B, float)
    y, w = B.shape
    variables = {"y": VariableSpec("y", dim=y), "w": VariableSpec("w", dim=w),
                 "s": VariableSpec("s", cardinality=len(selector))}
    factors = {
        "prior": FactorSpec("prior", "gaussian", edges={"out": "w"},
                            param_blobs={"mean": "prior", "cov": "cov"}),
        "p": FactorSpec("p", "categorical", edges={"out": "s"}, param_blobs={"statistic": "selector"}),
        "c": FactorSpec("c", "gaussian_linear", edges={"out": "y", "in": "w"},
                        param_blobs={"matrix": "B", "offset": "offset", "cov": "Q"}),
    }
    arrays = dict(B=B, offset=np.zeros(y) if offset is None else np.asarray(offset),
                  Q=np.eye(y) if noise is None else np.asarray(noise),
                  prior=np.zeros(w) if prior is None else np.asarray(prior), cov=np.eye(w),
                  selector=np.asarray(selector), means=means,
                  R=np.asarray(variances)[:, None, None] * np.eye(y))
    if linear:
        variables["z"] = VariableSpec("z", dim=1)
        factors["state"] = FactorSpec("state", "gaussian", edges={"out": "z"},
                                      param_blobs={"mean": "origin", "cov": "scale"})
        arrays.update(origin=np.zeros(1), scale=np.eye(1), A=np.full((*means.shape, 1), .5))
        factors["a"] = FactorSpec("a", "gaussian_mixture_linear",
                                  edges={"out": "y", "in": "z", "selector": "s"},
                                  param_blobs={"matrix": "A", "offset": "means", "cov": "R"})
    else:
        factors["a"] = FactorSpec("a", "gaussian_mixture", edges={"out": "y", "selector": "s"},
                                  param_blobs={"mean": "means", "cov": "R"})
    constraints = [ConstraintSpec(ConstraintKind.P_SUBSTITUTION, "a", (("substituted_role", "out"),))]
    if factorized:
        constraints.append(ConstraintSpec(ConstraintKind.MEAN_FIELD, "c"))
    return Template(name="interior", variables=variables, factors=factors, constraints=constraints,
                    blobs={k: BlobRef(k, k + ".npy") for k in arrays}), arrays


def _entropy(variance):
    return .5 * np.log(2 * np.pi * np.e * variance)


@pytest.mark.parametrize("x64,factorized", [(False, False), (True, True),
                                            pytest.param(False, True, marks=pytest.mark.slow),
                                            pytest.param(True, False, marks=pytest.mark.slow)])
def test_live_gaussian_mean_and_signed_owners(x64, factorized):
    from cffg.viz.overlay import derive_schedule_overlay

    with jax.enable_x64(x64):
        t, a = model(factorized=factorized)
        e = Engine(compile_template(t, arrays=a))
        assert e.arena.gfe_x_edges == {"y"}
        overlay = derive_schedule_overlay(t, e)
        assert any(s.source_ref == "factor:c" and s.source_role == "in" for s in overlay.events)
        tol = 64 * np.finfo(np.float64 if x64 else np.float32).eps
        r = e.run(e.init_state(), 32, tol=tol)
        state = r.require_converged()
        assert np.isfinite(r.free_energies).all()
        np.testing.assert_array_equal(e.marginals(state)["s"], [1., 0.])
        moments = e.gaussian_marginals(state)
        v = .5 if factorized else .9375
        for edge, expected in (("y", (.5, 1.75)), ("w", (.25, v))):
            np.testing.assert_allclose([x.item() for x in moments[edge]], expected, atol=tol)
        d = e.hybrid_gfe_diagnostics(state)["a"]
        assert d["preference"] == ("factorized" if factorized else "coupled")
        # Residual y-w has variance Var(y)+Var(w)-2Cov(y,w).
        risk = .5 * (np.log(2 * np.pi) + .25**2 + 1.75 + v - (0 if factorized else 1.75))
        report = e.fe_breakdown(state)
        rows = {(row.owner_kind, row.owner_name): row for row in report.entries}
        assert set(rows) == {("factor", "prior"), ("factor", "p"), ("hybrid_gfe", "a"),
                             ("edge_entropy", "w"), ("edge_entropy", "s")}
        owner = rows["hybrid_gfe", "a"]
        signed = owner.components
        assert signed["parent_negative_entropy"] == pytest.approx(-_entropy(.5), abs=tol)
        assert signed["goal_risk"] == pytest.approx(risk, abs=tol)
        assert owner.total == pytest.approx(sum(signed.values()), abs=tol)
        assert d["gfe_lower_bound"] == pytest.approx(risk - _entropy(.5), abs=tol)
        assert rows["edge_entropy", "w"].total == pytest.approx(_entropy(v), abs=tol)
        # Independent convolution for the coupled graph. Independence costs Var(y)/4.
        total = .5 * np.log(4 * np.pi) + (.5**2 + 1.75) / 4 + factorized * 1.75 / 4
        assert report.total == pytest.approx(total, abs=tol)
        assert e.bfe(state) == pytest.approx(total, abs=tol)


def objective(p, arrays, factorized):
    """Eliminate w independently. Integrate the physical Gaussian mixture by quadrature."""
    from scipy.integrate import quad
    from scipy.special import rel_entr

    q = np.array([p, 1 - p])
    means, prior = arrays["means"].ravel(), arrays["prior"].item()
    noise = arrays["R"].ravel()
    variance = noise + arrays.get("A", np.zeros_like(noise)).ravel()**2
    m = q @ means
    v = q @ (variance + (means-m)**2)
    if variance[0] == variance[1]:
        def integrand(x):
            density = q @ (np.exp(-.5 * (x-means)**2 / variance) / np.sqrt(2*np.pi*variance))
            return -density * np.log(density) if density else 0.
        h = quad(integrand, -np.inf, np.inf, epsabs=1.e-12, epsrel=1.e-12)[0]
    else:
        h = _entropy(v)
    value = rel_entr(q, arrays["selector"]).sum() + q @ _entropy(noise) - h
    return value + .5 * np.log(4 * np.pi) + ((m-prior)**2 + (1+factorized)*v) / 4


@pytest.mark.parametrize("factorized,noise,prior,schedule", [
    (False, (.75, .75), 1.2, "auto"),
    (True, (.6, 1.7), -.2, "flood"),
    pytest.param(True, (.75, .75), 1.2, "auto", marks=pytest.mark.slow),
    pytest.param(False, (.6, 1.7), -.2, "flood", marks=pytest.mark.slow),
])
def test_joint_selector_and_parent_against_independent_elimination(factorized, noise, prior, schedule):
    from scipy.optimize import minimize_scalar

    with jax.enable_x64(True):
        t, a = model(factorized=factorized, means=(-.8, 1.2), selector=(.6, .4), prior=[prior],
                     variances=noise, linear=True)
        e = Engine(compile_template(t, arrays=a), schedule=schedule)
        result = e.run(e.init_state(), 80, tol=1.e-10, outer_solver="auto" if schedule == "auto" else "picard")
        state = result.require_converged()
        p = float(e.marginals(state)["s"][0])
        opt = minimize_scalar(objective, args=(a, factorized), bounds=(0., 1.), method="bounded",
                              options={"xatol": 1.e-13})
        assert opt.success and p == pytest.approx(opt.x, abs=1.e-7)
        assert int(p < .5) == int(opt.x < .5) == int(prior > 0.)
        assert e.bfe(state) == pytest.approx(opt.fun, abs=2.e-8)
        eps = 1.e-5
        derivative = (objective(p+eps, a, factorized) - objective(p-eps, a, factorized)) / (2*eps)
        assert abs(derivative) < 2.e-7
        pred = e.gaussian_marginal(state, "y")
        w = e.gaussian_marginal(state, "w")
        assert w[0].item() == pytest.approx((pred[0].item() + prior)/2, abs=2.e-8)
        assert w[1].item() == pytest.approx(.5 + (0 if factorized else pred[1].item()/4), abs=2.e-8)
        d = e.hybrid_gfe_diagnostics(state)["a"]
        method = "shared_covariance" if noise[0] == noise[1] else "moment_bound"
        assert d["entropy_method"] == method
        assert d["local_residual"] < 1.e-8
        assert d["gfe_lower_bound"] <= d["gfe_upper_bound"]


def test_signed_feedback_crosses_the_next_ordinary_transition():
    # u -> w with w|u ~ N(u,.5). The exact w site has negative precision -3/7.
    with jax.enable_x64(True):
        t, a = model(factorized=False, variances=(5., 5.))
        t.variables["u"] = VariableSpec("u", dim=1)
        t.factors["prior"] = FactorSpec("prior", "gaussian", edges={"out": "u"},
                                        param_blobs={"mean": "prior", "cov": "cov"})
        t.factors["transition"] = FactorSpec("transition", "gaussian_linear",
                                             edges={"out": "w", "in": "u"},
                                             param_blobs={"matrix": "B", "offset": "offset", "cov": "cov"})
        a["cov"] = np.array([[.5]])
        e = Engine(compile_template(t, arrays=a))
        state = e.run(e.init_state(), 32, tol=1.e-9).require_converged()
        expected = {"u": (.125, .6875), "w": (.25, 1.75), "y": (.5, 5.)}
        for name, (m, p) in e.gaussian_marginals(state).items():
            np.testing.assert_allclose([m.item(), p.item()], expected[name], atol=1.e-9)
        assert e.bfe(state) == pytest.approx(.5 * np.log(4 * np.pi) + 5.25/4, abs=1.e-9)


@pytest.mark.parametrize("x64", [False, True])
def test_signed_vacuous_and_improper_integrals_share_one_device_batch(x64):
    from cffg.kernels import hybrid_gfe
    from cffg.kernels.gaussian_preference import Parent

    with jax.enable_x64(x64):
        # Independent square completion with T = 1 + L, h = 0.
        l = jnp.array([-.5, 0., 1., -1., -2.])
        p = Parent(jnp.ones((len(l), 1, 1)), jnp.zeros((len(l), 1)), l[:, None, None])
        inputs = (jnp.zeros((len(l), 1)), jnp.full((len(l), 1, 1), .5),
                  jnp.full((len(l), 1, 1, 1), 1/1.75), jnp.zeros_like(p.eta), p.matrix)

        @jax.jit
        def compute(cavity):
            d = hybrid_gfe.prior_diagnostics(*inputs, cavity)
            _, _, _, eta, lam, residual, status = hybrid_gfe.prior_update(*inputs, cavity)
            return d, eta[:, 0], lam[:, 0, 0], residual, status

        d, h, L, residual, status = compute(p)
        tol = 64 * jnp.finfo(h.dtype).eps
        np.testing.assert_array_equal(status, [0, 0, 0, 2, 2])
        np.testing.assert_array_equal(d.status, status)
        assert np.isinf(d.total[-2:]).all() and np.isinf(residual[-2:]).all()
        np.testing.assert_allclose(d.total[:3], [1.5-np.log(2)/2, 0., np.log(2)/2], atol=tol)
        covariance = 1 / (L[:3] + l[:3])
        np.testing.assert_allclose(covariance, [9., 2.75, .9375], atol=tol)
        np.testing.assert_allclose(h[:3] * covariance, [1., .5, .25], atol=tol)


@pytest.mark.parametrize("x64", [False, True])
def test_rectangular_rank_loss_partial_cavity_and_directional_derivative(x64):
    from cffg.kernels.gaussian_preference import Parent, conditional, feedback

    with jax.enable_x64(x64):
        y, w = 10, 11
        B = jnp.eye(y, w)
        L = jnp.zeros((w, w)).at[-1, -1].set(2.)
        h = jnp.arange(w) / 20.
        offset = jnp.zeros(y)
        precision = jnp.eye(y)
        cov = 2 * precision
        site = Parent(B, h, L)
        c = conditional(site, offset, precision)
        assert c.proper and not conditional(site._replace(precision=0*L), offset, precision).proper
        mu = jnp.arange(y) / 10.

        def projection(m):
            (e, p), cost, ok = feedback(site, c, offset, precision, m, cov)
            return jnp.linalg.solve(p + L, e + h), cost, ok

        (u, _, ok), (tangent, _, _) = jax.jit(lambda x: jax.jvp(projection, (x,), (x,)))(mu)
        tol = 64 * jnp.finfo(u.dtype).eps
        assert ok
        np.testing.assert_allclose(u, np.r_[mu + h[:-1], h[-1]/2], atol=tol)
        np.testing.assert_allclose(tangent, np.r_[mu, 0.], atol=tol)
        np.testing.assert_allclose(c.curvature, 0., atol=tol)
        np.testing.assert_allclose(c.tilt, h[:-1], atol=tol)


def test_incompatible_beads_and_aliased_parent_fail_before_execution():
    t, a = model(factorized=True, linear=True)
    t.factors["c"] = FactorSpec("c", "gaussian_linear", edges={"out": "y", "in": "z"},
                                param_blobs={"matrix": "B", "offset": "offset", "cov": "Q"})
    # Delete the two leaf factors to leave a legal degree-two graph with aliased parents.
    del t.variables["w"], t.factors["prior"], t.factors["state"]
    with pytest.raises(ValueError, match="distinct parent"):
        compile_template(t, arrays=a)
    t, a = model(factorized=False)
    t.constraints.append(ConstraintSpec(ConstraintKind.MEAN_FIELD, "prior"))
    with pytest.raises(ValueError, match="mean-field"):
        compile_template(t, arrays=a)


def test_permuted_homogeneous_colony_really_batches_the_compiled_chart(monkeypatch):
    from functools import lru_cache

    from cffg import Colony, RunStatus
    from cffg.vm import outer_kernels
    from cffg.vm.outer_batch import ChartKernel

    calls = []
    stage = outer_kernels._stage

    def no_single(*args, **kwargs):
        pytest.fail("fell back to a serial member solve")

    @lru_cache(None)
    def checked(capacity, trust):
        kernel = stage(capacity, trust)

        def many(*args):
            calls.append(jax.tree.leaves(args)[0].shape[0])
            return kernel.many(*args)

        return ChartKernel(no_single, many)

    monkeypatch.setattr(Engine, "run", no_single)
    monkeypatch.setattr(outer_kernels, "_stage", checked)
    with jax.enable_x64(False):
        for order in ((1., -.75, .25), (.25, 1., -.75)):
            colony = Colony()
            keys = [colony.spawn(*model(factorized=False, prior=[p])) for p in order]
            assert len(colony.engines) == 1
            calls.clear()
            results = colony.run(20, tol=1.e-5, outer_solver="compiled_trust_region")
            assert calls and set(calls) == {3}
            for key, p in zip(keys, order, strict=True):
                engine = colony.engines[colony.instances[key].key]
                assert results[key].status is RunStatus.CONVERGED
                m, v = engine.gaussian_marginal(results[key].state, "w")
                assert m.item() == pytest.approx(.25 + p/2, abs=2.e-5)
                assert v.item() == pytest.approx(.9375, abs=2.e-5)
                value = .5*np.log(4*np.pi) + (1.75 + (.5-p)**2)/4
                assert engine.bfe(results[key].state) == pytest.approx(value, abs=2.e-5)


def test_terminal_and_explicit_edge_accounting_agree_within_each_entropy_rule():
    from cffg.kernels import hybrid_gfe
    from cffg.kernels.gaussian_preference import Parent
    from oracles.hybrid_epistemics import Predictive, entropy_quadrature, mi_regime_bounds, mi_regime_hat

    with jax.enable_x64(True):
        # Independent conditional (B=0) collapses to the same leaf preference.
        inputs = (jnp.log(jnp.full((2, 2), .5)), jnp.array([[[-2.], [2.]], [[0.], [0.]]]),
                  jnp.ones((2, 2, 1, 1)), jnp.zeros((2, 1)), jnp.full((2, 1, 1), .66/2))
        parent = Parent(jnp.zeros((2, 1, 1)), inputs[3], jnp.ones((2, 1, 1)))
        terminal = hybrid_gfe.prior_diagnostics(*inputs)
        live = hybrid_gfe.prior_diagnostics(*inputs, parent)
        np.testing.assert_allclose(live.total + _entropy(1), terminal.total, atol=1.e-12)
        difference = {}
        for i in range(2):
            reference = Predictive(np.full(2, .5), np.asarray(inputs[1][i]), np.ones((2, 1, 1)))
            collapsed = mi_regime_hat(reference)
            exact = entropy_quadrature(reference) - _entropy(1)
            if not i:
                np.testing.assert_allclose(mi_regime_bounds(reference), [.52157084, .69314718], atol=5.e-9)
                assert collapsed == pytest.approx(.80471896, abs=5.e-9)
                assert exact == pytest.approx(.632720193736867, abs=1.e-12)
            assert live.mi_regime_estimate[i] == pytest.approx(exact, abs=2.e-12)
            assert live.mi_regime_surrogate[i] == pytest.approx(collapsed, abs=2.e-12)
            for method, information in (("collapse", collapsed), ("shared", float(live.mi_regime_upper[i]))):
                h = _entropy(1) + information
                sensor = -np.log(2) + _entropy(1) - h
                preference = float(live.goal_risk[i]) - h - _entropy(1)
                explicit = sensor + preference + h + _entropy(1)
                absorbed = float(terminal.total[i] + terminal.mi_regime_upper[i]) - information
                assert explicit == pytest.approx(absorbed, abs=2.e-12)
                difference[method] = difference.get(method, 0.) + (-1)**i * absorbed
        assert difference["collapse"] == pytest.approx(.66 - .5*np.log(5), abs=1.e-12)
        exact_gap = .66 - .632720193736867
        lower = float(terminal.total[0] - terminal.gfe_upper[1])
        upper = float(terminal.gfe_upper[0] - terminal.total[1])
        assert lower <= exact_gap <= upper
        assert abs(difference["shared"] - exact_gap) <= upper - lower
        assert difference["collapse"] < 0 < lower


def test_zero_over_zero_extrinsic_score_uses_the_held_density():
    from scipy.integrate import quad
    from cffg.kernels import hybrid_gfe
    from cffg.kernels.gaussian_preference import Parent

    with jax.enable_x64(True):
        # The third component is impossible in both cavities. It still needs
        # an outgoing likelihood for neighbors which exclude their own site.
        le = jnp.array([[0., -jnp.inf, -jnp.inf], [0., 0., -jnp.inf]])
        m = jnp.broadcast_to(jnp.array([-1., 1., 3.])[None, :, None], (2, 3, 1))
        W = jnp.ones((2, 3, 1, 1))
        b, R = jnp.zeros((2, 1)), jnp.ones((2, 1, 1))
        parent = Parent(R, b, R)
        send, *_ = jax.jit(hybrid_gfe.prior_update)(le, m, W, b, R, parent)
        rho = jax.nn.softmax(send + le, axis=-1)
        np.testing.assert_allclose(rho, [[1., 0., 0.], [.5, .5, 0.]], atol=2.e-12)
        # -E log N(y|0,2) grows by 2. The entropy slope grows by 8 at a singleton.
        assert float(send[0, 2] - send[0, 0]) == pytest.approx(6., abs=1.e-12)

        def integral(y):
            u, v = -.5*(y+1)**2, -.5*(y-1)**2
            delta = np.exp(-.5*(y-3)**2) - np.exp(u)
            return -delta * np.logaddexp(u, v) / np.sqrt(2*np.pi)

        contrast = quad(integral, -np.inf, np.inf, epsabs=1.e-11, epsrel=1.e-11)[0]
        assert float(send[1, 2] - send[1, 0]) == pytest.approx(contrast - 2, abs=1.e-10)


@pytest.mark.slow
def test_open_parent_and_unidentified_direction_are_distinct_from_transient_rank_loss():
    from cffg import RunStatus
    from cffg.core.ir import PortRole, PortSpec

    with jax.enable_x64(False):
        for n, supplied in ((1, False), (2, False), (2, True)):
            t, a = model(factorized=False, B=np.eye(1, n))
            if not supplied:
                del t.factors["prior"]
                t.ports["parent"] = PortSpec("parent", "w", PortRole.GLUE)
            e = Engine(compile_template(t, arrays=a))
            result = e.run(e.init_state(), 24, tol=1.e-5)
            if n > 1 and not supplied:
                assert result.status is RunStatus.DIVERGED
                assert not result.free_energies and np.isposinf(e.bfe(result.state))
                continue
            m, v = e.gaussian_marginal(result.require_converged(), "w")
            if supplied:
                np.testing.assert_allclose(m, [.25, 0.], atol=1.e-5)
                np.testing.assert_allclose(v, np.diag([.9375, 1.]), atol=1.e-5)
            else:
                np.testing.assert_allclose(m, [.5], atol=1.e-5)
                np.testing.assert_allclose(v, [[2.75]], atol=1.e-5)
                assert result.free_energies[-1] == pytest.approx(0, abs=1.e-5)


@pytest.mark.parametrize("x64", [False, True])
def test_concentrated_parent_cannot_erase_a_signed_site(x64):
    from cffg.kernels.gaussian_preference import Parent, conditional, feedback

    with jax.enable_x64(x64):
        eye = jnp.eye(1)
        eps = jnp.finfo(eye.dtype).eps
        L = eye / eps**1.5
        h = L[0] / 2
        zero = jnp.zeros(1)
        p = Parent(eye, h, L)
        c = conditional(p, zero, eye)
        (eta, lam), _, proper = feedback(p, c, zero, eye, zero + .5, 1.75 * eye)
        assert proper
        # Scalar U = (L + 1 + P)/(L + 1)^2. Cancel L analytically.
        expected = (1 - .75 * L[0, 0]) / (L[0, 0] + 2.75)
        assert lam.item() == pytest.approx(float(expected), abs=16*eps)
        assert eta.item() == pytest.approx(float(expected)/2, abs=16*eps)
