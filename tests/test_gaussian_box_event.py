"""Binary evidence in both directions through the ordinary Gaussian EP path."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import quad
from scipy.special import log_ndtr

from cffg import Engine, compile_template
from cffg.core import (BlobRef, FactorSpec, MomentProjection, PortRole, PortSpec,
                       Template, VariableSpec, moment_matching)
from cffg.core.factor_axes import FactorAxisMap
from cffg.vm.bundle import load_bundle, save_bundle
from cffg.vm.runtime_types import RunStatus
from test_schedule_program import state_args


def event_model(bounds=((0., np.inf),), weights=None, rho=0., mean=0.):
    n = len(bounds)
    t = Template("event")
    t.variables = {"x": VariableSpec("x", dim=n), "s": VariableSpec("s", cardinality=2)}
    arrays = dict(mean=np.full(n, mean), cov=(1-rho)*np.eye(n)+rho, bounds=np.asarray(bounds))
    t.factors["prior"] = FactorSpec("prior", "gaussian", {"out": "x"},
                                    param_blobs={"mean": "mean", "cov": "cov"})
    if weights is None:
        t.ports["seen"] = PortSpec("seen", "s", PortRole.DATA)
    else:
        arrays["weights"] = np.asarray(weights)
        t.factors["weight"] = FactorSpec("weight", "categorical", {"out": "s"},
                                         param_blobs={"statistic": "weights"})
    t.factors["event"] = FactorSpec("event", "gaussian_box_event", {"in": "x", "selector": "s"},
                                    param_blobs={"bounds": "bounds"})
    t.constraints.append(moment_matching("event", "in", MomentProjection.GAUSSIAN))
    t.blobs = {k: BlobRef(k, k+".npy") for k in arrays}
    return t, arrays


def build(*args, schedule="auto", **kw):
    t, arrays = event_model(*args, **kw)
    return Engine(compile_template(t, arrays=arrays), schedule=schedule)


def test_box_declarations_and_coordinate_changes():
    t, arrays = event_model([(-1., 1.), (0., np.inf)])
    axes = FactorAxisMap(t)
    edit = axes.permute("x", [1, 0], arrays)
    assert_array_equal(edit.arrays["bounds"], arrays["bounds"][::-1])
    with pytest.raises(ValueError, match="outside and inside"):
        axes.permute("s", [1, 0], arrays)
    for invalid in (np.zeros(2), np.array([[2., 1.], [1., 2.]]),
                    np.array([[np.nan, 0.], [0., 1.]])):
        with pytest.raises(ValueError, match="shape|interval"):
            compile_template(t, arrays=dict(arrays, bounds=invalid))
    with jax.enable_x64(False), pytest.raises(ValueError, match="collapse"):
        compile_template(t, arrays=dict(arrays, bounds=np.array([[1., 1.+1e-9], [0., 1.]])))
    with pytest.raises(ValueError, match="binary selector"):
        compile_template(replace(t, variables=dict(t.variables, s=VariableSpec("s", cardinality=3))),
                         arrays=arrays)
    with pytest.raises(ValueError, match="MOMENT_MATCHING"):
        compile_template(replace(t, constraints=[]), arrays=arrays)


@pytest.mark.parametrize("schedule", ["auto", "flood"])
def test_bundle_data_replacement_and_zero_support(tmp_path, schedule):
    from cffg.vm.schedule_program import make_support_check

    path = tmp_path / "binary.cffgz"
    save_bundle(path, *event_model([(-9., 9.)]))
    bundle = load_bundle(path)
    e = Engine(compile_template(bundle.template, arrays=bundle.arrays), schedule=schedule)
    assert e.objective_contract["approximate"] and e.objective_contract["evidence_bound"] is None
    assert e.objective_metadata["event"]["objective"] == "box event EP"
    assert e.has_adaptive_gaussian and not e.has_interval_sites
    original = e.init_state()
    rare = e.bind_data(original, {"seen": 0})
    assert e.run(rare, 1, tol=1e-9).status == RunStatus.BUDGET_EXHAUSTED
    with pytest.warns(RuntimeWarning, match="Gaussian box event EP"):
        result = e.run(rare, 30, tol=1e-9, outer_solver="picard", fallback_solvers=("trust_region",))
    state = result.require_converged()
    assert result.solver_dispatch.approximation == "Gaussian box event EP"
    assert np.isfinite(result.outer_residual) and result.outer_residual < 1e-8
    assert_allclose(e.bfe(state), -(np.log(2)+log_ndtr(-9.)), atol=1e-7)
    assert_array_equal(e.marginals(state)["s"], [1., 0.])
    readout = e.kernel_readouts(state)["event"]
    assert -1 < readout["site_precision"].item() < 0
    mean, covariance = e.gaussian_marginal(state, "x")
    assert_allclose(mean, 0., atol=1e-8)
    assert_allclose(covariance, 1 + 9*np.sqrt(2/np.pi)*np.exp(-40.5)/(2*np.exp(log_ndtr(-9.))),
                    rtol=1e-7)
    assert_allclose(e.gaussian_node_stats(state)["event"]["tilted_covariance"], covariance)
    missing = e.run(e.bind_data(state, {"seen": None}), 30, tol=1e-9).require_converged()
    assert_allclose(e.bfe(missing), 0., atol=1e-8)
    assert_allclose(e.gaussian_marginal(missing, "x")[1], 1., atol=1e-8)
    for bounds, forbidden in [([(1., 1.)], 1), ([(-np.inf, np.inf)], 0)]:
        e = build(bounds, schedule=schedule)
        s = e.bind_data(e.init_state(), {"seen": forbidden})
        assert np.isposinf(e.bfe(s))
        assert jax.jit(make_support_check(e.arena))(s.messages, s.params)
        assert e.run(s, 10).status == RunStatus.INFEASIBLE
        ok = e.run(e.bind_data(s, {"seen": 1-forbidden}), 20, tol=1e-9).require_converged()
        assert_allclose(e.bfe(ok), 0., atol=1e-8)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_narrow_evidence_reverses_a_control_choice(dtype):
    from cffg.agents.colony import Colony

    with jax.enable_x64(dtype == np.float64):
        prior = np.array([.55, .45])
        colony = Colony(reserve=True)
        bounds = (.99, 1.01)
        ids = [colony.spawn(*event_model([bounds], [0., 1.], mean=m)) for m in (0., 1.)]
        e, = colony.engines.values()
        tol = max(1e-9, 128*np.finfo(dtype).eps)
        runs = colony.run(30, tol=tol)
        costs = []
        for m, iid in enumerate(ids):
            state = runs[iid].require_converged()
            costs.append(e.bfe(state))
            z = quad(lambda x: np.exp(-.5*(x-m)**2)/np.sqrt(2*np.pi), *bounds)[0]
            direct = build([bounds], [0., 1.], mean=float(m))
            one = direct.run(direct.init_state(), 30, tol=tol).require_converged()
            assert_allclose([costs[-1], direct.bfe(one)], -np.log(z), atol=tol)
            assert_allclose(e.gaussian_marginal(state, "x")[0],
                            direct.gaussian_marginal(one, "x")[0], atol=tol)
        assert np.argmax(prior) == 0 and np.argmin(costs - np.log(prior)) == 1


@pytest.mark.parametrize("x64", [False, pytest.param(True, marks=pytest.mark.slow)])
def test_narrow_observation_changes_an_upstream_choice_and_then_releases_it(x64):
    from scipy.special import ndtr

    t, a = event_model([(.99, 1.01)])
    t.variables["action"] = VariableSpec("action", cardinality=2)
    t.factors["control"] = FactorSpec("control", "categorical", {"out": "action"},
                                      param_blobs={"statistic": "prior"})
    t.factors["prior"] = FactorSpec("prior", "gaussian_mixture", {"out": "x", "selector": "action"},
                                    param_blobs={"mean": "mean", "cov": "cov"})
    t.blobs["prior"] = BlobRef("prior", "prior.npy")
    a.update(prior=np.array([.55, .45]), mean=np.array([[0.], [1.]]), cov=np.ones((2, 1, 1)))
    masses = a["prior"] * np.diff(ndtr(a["bounds"] - a["mean"]), axis=1).ravel()
    with jax.enable_x64(x64):
        tol = 1e-8 if x64 else 2e-5
        e = Engine(compile_template(t, arrays=a))
        state = e.init_state()
        for seen, expected in [(None, a["prior"]), (1, masses/masses.sum()), (None, a["prior"])]:
            result = e.run(e.bind_data(state, {"seen": seen}), 30, tol=tol)
            state = result.require_converged()
            weights = e.marginals(state)["action"]
            assert np.argmax(weights) == int(seen is not None)
            assert_allclose(weights, expected, atol=tol)
            assert result.outer_residual <= tol
            assert_allclose(e.bfe(state), 0. if seen is None else -np.log(masses.sum()),
                            atol=max(tol, 1e-6))


def test_signed_site_damping_vmap_and_corrupt_cavity():
    e = build([(-1., 1.)], [.75, .25])
    run = e.run(e.init_state(), 20, tol=1e-10)
    state = run.require_converged()
    group, = [g for g in e.arena.gauss_groups if g.s_gather is not None]
    old = replace(state, g_lam=state.g_lam.at[e.arena.g_lam_indices(group.scatter[:, 0], 1)].set(0.))
    full, damped = e.step(old), e.step(old, damp=.25)
    assert_allclose(damped.g_lam, .25*old.g_lam + .75*full.g_lam)
    assert_array_equal(e.gaussian_node_stats(old)["event"]["site_precision"],
                       e.gaussian_node_stats(state)["event"]["site_precision"])
    args = jax.tree.map(lambda a, b: jnp.stack((a, b)), state_args(state), state_args(old))
    mapped = jax.jit(jax.vmap(lambda *a: (e._step(*a, .25, True)[:3], e._bfe(*a))))(*args)
    for i, item in enumerate((state, old)):
        single = e.step(item, damp=.25)
        for batched, expected in zip(mapped[0], state_args(single)[:3], strict=True):
            assert_allclose(batched[i], expected, atol=1e-10)
        assert_allclose(mapped[1][i], e.bfe(item), atol=1e-10)
    incoming = e.arena.g_lam_indices(group.gather[:, 0], 1)
    for value in (0., -1., jnp.nan):
        broken = replace(state, g_lam=state.g_lam.at[incoming].set(value))
        r = e.run(broken, 10)
        assert r.status == RunStatus.DIVERGED
        assert (r.failure.factor, r.failure.reason) == ("event", "improper_cavity")
        assert not e.gaussian_node_stats(broken)["event"]["proper"]


@pytest.mark.slow
@pytest.mark.parametrize("schedule", ["auto", "flood"])
def test_correlated_pair_with_live_selector_evidence(schedule):
    rho = .8
    weights = np.array([.3, .7])
    e = build([(0., np.inf)]*2, weights, rho=rho, schedule=schedule)
    assert "quadrature" in e.objective_metadata["event"]["normalization"]
    state = e.run(e.init_state(), 30, tol=1e-9).require_converged()
    z = .25 + np.arcsin(rho)/(2*np.pi)
    joint = np.array([1-z, z])*weights
    assert_allclose(e.bfe(state), -np.log(joint.sum()), atol=1e-8)
    assert_allclose(e.marginals(state)["s"], joint/joint.sum(), atol=1e-8)
    assert_allclose(e.gaussian_marginal(state, "x")[0],
                    (weights[1]-weights[0])*(1+rho)/(2*np.sqrt(2*np.pi)*joint.sum()), atol=1e-8)
