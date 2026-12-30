"""D15a. Joint solver checks against independently integrated and dense EP laws."""

import jax
import numpy as np
import pytest
from numpy.testing import assert_allclose

from cffg import Engine, RunStatus, compile_template
from cffg.core import (
    BlobRef, FactorSpec, MomentProjection, Template, VariableSpec, moment_matching,
)
from cffg.core.equality_tree import plan_equality_tree
from test_bounded_action_derivation import MEAN, COV, BOX, box_quadrature
from test_gaussian_interval_derivation import project


def restrict(t, arrays, edge, name, coordinate, limits):
    t.blobs[name] = BlobRef(name, f"{name}.npy")
    arrays[name] = np.asarray(limits)
    t.factors[name] = FactorSpec(name, "gaussian_interval", {"in": edge},
                                 param_blobs={"bounds": name}, interval_coordinate=coordinate)
    t.constraints.append(moment_matching(name, "in", MomentProjection.GAUSSIAN))


def box_model(mean, covariance, bounds, order=None):
    n = len(mean)
    branches = [f"x{i}" for i in range(n)]
    t = Template("bounded trajectory")
    t.variables = {k: VariableSpec(k, dim=n) for k in ("x", *branches)}
    plan_equality_tree("x", branches, "fork").install(t.variables, t.factors, t.variables["x"])
    t.factors["prior"] = FactorSpec("prior", "gaussian", {"out": "x"},
                                    param_blobs={"mean": "m", "cov": "P"})
    arrays = {"m": mean, "P": covariance}
    t.blobs = {k: BlobRef(k, f"{k}.npy") for k in arrays}
    for i, j in enumerate(range(n) if order is None else order):
        restrict(t, arrays, branches[i], f"site{i}", int(j), bounds[j])
    return t, arrays


def equicorrelated(n=15, order=None):
    bounds = np.tile([-1., .5], (n, 1))
    bounds[0] = [-1.5, 1.5]
    return box_model(np.zeros(n), .6 + .4 * np.eye(n), bounds, order)


def solve(t, arrays, *, schedule="auto", tol=1e-9):
    engine = Engine(compile_template(t, arrays=arrays), schedule=schedule)
    result = engine.run(engine.init_state(), 100, tol=tol)
    assert result.status is RunStatus.CONVERGED, (result.termination_reason, result.outer_residual,
                                                  result.iterations, result.failure)
    assert result.outer_residual <= tol
    if "site0" in t.factors:
        edge = "x" if "x" in t.variables else "u0"
        action = engine.interval_command(result, edge, (0,))
        assert_allclose(action, engine.gaussian_marginal(result.state, edge)[0][:1], atol=10 * tol)
    assert_allclose(result.free_energies[-1], engine.bfe(result.state), atol=tol)
    return engine, result.state


def test_downstream_rebind_invalidates_bounded_and_unbounded_commands():
    from dataclasses import replace
    from test_gaussian_interval import _overlapping_intervals

    t, arrays = _overlapping_intervals()
    for name in ("drive", "limit"):
        t.variables[name] = VariableSpec(name, dim=2)
    t.factors["plant"].edges["in"] = "drive"
    t.factors["split"] = FactorSpec("split", "equality", {"a": "state", "b": "drive", "c": "limit"})
    restrict(t, arrays, "limit", "action", 1, [-.8, .8])
    engine = Engine(compile_template(t, arrays=arrays), schedule="flood")
    initial = engine.bind_data(engine.init_state(), {"reading": [-1., 1.]})
    result = engine.run(initial, 50, tol=1e-8)
    state = result.require_converged()
    command = engine.interval_command(result, "state", (0, 1))
    assert_allclose(command, engine.gaussian_marginal(state, "state")[0], atol=1e-7)

    impossible = engine.bind_data(state, {"reading": [-2., -1.]})
    assert np.isposinf(engine.bfe(impossible))
    wider = engine.bind_data(state, {"reading": [-1., 1.5]})
    energy = engine.bfe(wider)
    assert np.isfinite(energy)
    # The old mean still fits the wider interval. Even a current ledger
    # value cannot certify the old moments against the new cavity tilt.
    assert 0 < engine.gaussian_marginal(wider, "controls")[0][1] < 1.
    for stale in (replace(result, state=impossible), replace(result, state=wider),
                  replace(result, free_energies=(energy,)),
                  replace(result, state=wider, free_energies=(energy,))):
        for indices in ((1,), (0,), (0, 1)):
            assert np.isnan(engine.interval_command(stale, "state", indices)).all()

    updated = engine.run(wider, 50, tol=1e-8)
    updated.require_converged()
    new_command = engine.interval_command(updated, "state", (0, 1))
    assert np.isfinite(new_command).all() and not np.allclose(new_command, command)


def _integrate_common_component(order):
    from scipy.special import ndtr, roots_hermitenorm

    z, weights = roots_hermitenorm(order)
    center = np.sqrt(.6) * z
    sd = np.sqrt(.4)
    lo, hi = (-1.5 - center) / sd, (1.5 - center) / sd
    mass = ndtr(hi) - ndtr(lo)
    density = (np.exp(-.5 * lo**2) - np.exp(-.5 * hi**2)) / np.sqrt(2 * np.pi)
    others = ndtr((.5 - center) / sd) - ndtr((-1. - center) / sd)
    joint = weights * others**14 / np.sqrt(2 * np.pi)
    evidence = joint @ mass
    return joint @ (mass * center + sd * density) / evidence, -np.log(evidence)


@pytest.mark.slow
def test_equicorrelated_control_and_permutation():
    exact = _integrate_common_component(384)
    assert_allclose(_integrate_common_component(192), exact, rtol=0, atol=1e-12)
    assert_allclose(exact, [-.1967491060, 5.1624353968], rtol=0, atol=1e-10)
    for order in (None, np.random.default_rng(8).permutation(15)):
        engine, state = solve(*equicorrelated(order=order))
        mean, _ = engine.gaussian_marginal(state, "x")
        cost = engine.bfe(state)
        assert_allclose([mean[0], cost], [-.1967518405, 5.1624455570], rtol=0, atol=1e-8)
        assert_allclose([mean[0], cost], exact, rtol=0, atol=2e-5)
        breakdown = engine.fe_breakdown(state)
        assert_allclose(breakdown.total, cost, atol=1e-8)
        assert_allclose(sum(row.total for row in breakdown.entries), cost, atol=1e-8)


def test_d15_pair_at_fixed_point():
    engine, state = solve(*box_model(MEAN, COV, BOX))
    mean, cov = engine.gaussian_marginal(state, "x")
    ep = project(MEAN, COV, BOX, np.float64)
    exact = box_quadrature(MEAN, COV, BOX)
    assert_allclose(mean, ep.mean, atol=1e-8)
    assert_allclose(cov, ep.covariance, atol=1e-8)
    assert_allclose(engine.bfe(state), ep.cost, atol=1e-8)
    assert_allclose(mean, exact.mean, atol=.01)
    assert_allclose(cov, exact.covariance, atol=.01)
    assert_allclose(engine.bfe(state), -np.log(exact.mass), atol=.02)


def chain(n, rho):
    t = Template("correlated control sequence")
    arrays = {"m": np.zeros(1), "P": np.eye(1), "A": np.array([[rho]]),
              "b": np.zeros(1), "Q": np.array([[1. - rho**2]])}
    t.blobs = {k: BlobRef(k, k + ".npy") for k in arrays}
    t.factors["prior"] = FactorSpec("prior", "gaussian", {"out": "u0"},
                                    param_blobs={"mean": "m", "cov": "P"})
    for i in range(n):
        inlet = f"u{i}"
        t.variables[inlet] = VariableSpec(inlet, dim=1)
        leaf = inlet
        if i + 1 < n:
            leaf, outlet = f"bound{i}", f"out{i}"
            for edge in (leaf, outlet):
                t.variables[edge] = VariableSpec(edge, dim=1)
            t.factors[leaf] = FactorSpec(leaf, "equality", {"a": inlet, "b": leaf, "c": outlet})
            t.factors[outlet] = FactorSpec(outlet, "gaussian_linear", {"out": f"u{i+1}", "in": outlet},
                                           param_blobs={"matrix": "A", "offset": "b", "cov": "Q"})
        restrict(t, arrays, leaf, f"site{i}", 0, [0., 1.])
    return t, arrays


@pytest.mark.slow
@pytest.mark.parametrize("n,dtype", [(15, np.float64), (50, np.float32)])
def test_connected_chain(n, dtype):
    from test_gaussian_interval_derivation import integrate_chain

    with jax.enable_x64(dtype == np.float64):
        rho = .6
        tol = max(128 * np.finfo(dtype).eps, 1e-9)
        engine, state = solve(*chain(n, rho), tol=tol)
        covariance = rho ** np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
        ep = project(np.zeros(n), covariance, np.tile([0., 1.], (n, 1)), np.float64)
        moments = engine.gaussian_marginals(state)
        means = np.array([moments[f"u{i}"][0][0] for i in range(n)])
        assert_allclose(means, ep.mean, atol=10 * tol)
        assert_allclose(engine.bfe(state), ep.cost, atol=10 * n * tol)
        assert_allclose(engine.fe_breakdown(state).total, ep.cost, atol=10 * n * tol)
        if n == 15:
            exact = integrate_chain(n, rho, 64)
            assert_allclose(means, exact.mean, atol=.005)
            assert_allclose(engine.bfe(state), exact.cost, atol=.01 * n)


@pytest.mark.slow
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_mixed_colony_with_impossible_and_rare_readings(dtype):
    from cffg.agents.colony import Colony
    from test_gaussian_interval import interval_model

    with jax.enable_x64(dtype == np.float64):
        t, arrays = interval_model("gaussian_range")
        colony = Colony()
        readings = [[.5, .5], [0., 1.], [-1., -.5], None]
        ids = [colony.spawn(t, arrays, observations={"reading": box}) for box in readings]
        engine = next(iter(colony.engines.values()))
        tol = max(128 * np.finfo(dtype).eps, 1e-8)
        results = colony.run(50, tol=tol)
        assert results[ids[0]].status is RunStatus.INFEASIBLE
        assert np.isnan(engine.interval_command(results[ids[0]], "controls", [1])).all()
        from dataclasses import replace
        stale = results[ids[3]]
        changed = engine.bind_data(stale.state, {"reading": [1., 2.]})
        assert np.isnan(engine.interval_command(replace(stale, state=changed), "controls", [1])).all()
        with pytest.raises(RuntimeError):
            results[ids[0]].require_converged()
        healthy = []
        for member, pair in zip(ids[1:], readings[1:], strict=True):
            solo = engine.run(engine.bind_data(engine.init_state(), {"reading": pair}), 50, tol=tol)
            state = results[member].require_converged()
            command = engine.interval_command(results[member], "controls", [1])
            assert_allclose(command, engine.gaussian_marginal(state, "controls")[0][1:], atol=10 * tol)
            assert_allclose(state.g_lam, solo.require_converged().g_lam, atol=tol)
            assert_allclose(engine.bfe(state), engine.bfe(solo.state), atol=tol)
            healthy.append(state)
        batch = jax.tree.map(lambda *values: np.stack(values), *healthy)
        def step(s):
            return engine._iter_step(s.messages, s.g_eta, s.g_lam, s.g_obs, s.g_mask,
                                     s.ef_eta, s.ef_obs, s.ef_mask, s.params, 0., False)
        mapped = jax.jit(jax.vmap(step))(batch)
        for i, s in enumerate(healthy):
            single = step(s)
            for j in (1, 2, 5):
                assert_allclose(mapped[j][i], single[j], atol=tol)
        assert engine.gaussian_marginal(healthy[0], "state")[0][0] > 0
        assert engine.gaussian_marginal(healthy[1], "state")[0][0] < 0


@pytest.mark.slow
@pytest.mark.parametrize("method", ["linearization", "sigma_point"])
def test_adaptive_relinearization_and_two_sensor_learning(method):
    from cffg.kernels import conj
    from cffg.core import LearnableSpec
    from cffg.vm.learn import Learnables
    from nonlinear_fixture import adaptive_pair

    template, arrays = adaptive_pair(method)
    template.learnables["prior"] = LearnableSpec("prior", "niw", ("m", "P"))
    template.variables["state"] = VariableSpec("state", dim=1)
    template.variables["limit"] = VariableSpec("limit", dim=1)
    template.factors["prior"].edges["out"] = "state"
    template.factors["split"] = FactorSpec("split", "equality", {"a": "state", "b": "limit", "c": "x0"})
    restrict(template, arrays, "limit", "restriction", 0, [-np.inf, np.inf])
    original, state = solve(template, arrays)
    prior = original.gaussian_node_stats(state)
    arrays["restriction"] = np.array([.25, 1.])
    active, state = solve(template, arrays)
    stats = active.gaussian_node_stats(state)
    assert active.gaussian_marginal(state, "state")[0][0] > .25
    for name in ("sensor1", "sensor2"):
        assert not np.allclose(prior[name]["matrix"], stats[name]["matrix"])
    learner = Learnables(active, priors={"prior": conj.vague_niw(1)})
    solved = active.run(state, 25, tol=1e-8)
    learner.replace(active, solved)
    assert learner.params["prior"]["mu"][0] > 0.
    assert "frozen" in active.objective_contract["stationarity"]
    assert_allclose(active.fe_breakdown(state).total, active.bfe(state), atol=1e-7)


@pytest.mark.slow
def test_switching_dynamics_receive_box_evidence():
    from test_hybrid_engine import mixlin_template

    t, arrays = mixlin_template()
    t.ports.clear()
    arrays["mx"][:] = 0.
    arrays["A"][:] = 1.
    arrays["b"][:, 0] = [-1., 1.]
    arrays["V"][:] = .25
    restrict(t, arrays, "y", "restriction", 0, [.1, 1.])
    engine, state = solve(t, arrays, tol=1e-7)
    assert engine.marginals(state)["s"][1] > .5
    assert .1 <= engine.gaussian_marginal(state, "y")[0][0] <= 1.
    assert_allclose(engine.fe_breakdown(state).total, engine.bfe(state), atol=1e-7)


@pytest.mark.slow
@pytest.mark.parametrize("n", [50, 500])
def test_long_connected_chain_against_markov_integration(n):
    from time import perf_counter
    from cffg.vm.resource_analysis import state_storage
    from test_gaussian_interval_derivation import integrate_chain

    reference = integrate_chain(n, .6, 32)
    start = perf_counter()
    template, arrays = chain(n, .6)
    engine = Engine(compile_template(template, arrays=arrays))
    result = engine.run(engine.init_state(), 100, tol=1e-7)
    elapsed = perf_counter() - start
    state = result.require_converged()
    moments = engine.gaussian_marginals(state, [f"u{i}" for i in range(n)])
    means = np.asarray([moments[f"u{i}"][0][0] for i in range(n)])
    variances = np.asarray([moments[f"u{i}"][1][0, 0] for i in range(n)])
    energy_error = abs(result.free_energies[-1] - reference.cost)
    print(dict(sites=n, seconds=elapsed, iterations=result.iterations,
               state_bytes=state_storage(state)["state_bytes"],
               mean_error=float(np.max(np.abs(means - reference.mean))),
               variance_error=float(np.max(np.abs(variances - np.diag(reference.covariance)))),
               energy_error=energy_error), flush=True)
    assert_allclose(means, reference.mean, atol=.005)
    assert_allclose(variances, np.diag(reference.covariance), atol=.0025)
    assert energy_error < .01 * n


def test_box_reference_lifts_truncated_moments_and_withholds_unresolved_commands(monkeypatch):
    from pathlib import Path
    from scipy.stats import truncnorm
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    from cstr_box_moments import reference

    mean, cov = np.zeros(2), np.array([[1., .5], [.5, 1.]])
    result = reference(mean, cov, np.array([0]), [[0., 1.]], 3., seed=12, exponent=10, repeats=4)
    oracle = truncnorm(0., 1.)
    assert result["status"] == "converged"
    assert_allclose(result["mean"], [oracle.mean(), .5 * oracle.mean()], atol=1e-5)
    assert_allclose(result["covariance"][1, 1], .75 + .25 * oracle.var(), atol=1e-5)
    assert_allclose(result["entropy"], oracle.entropy(), atol=1e-5)
    assert result["energy"] == 3. - result["log_mass"]
    for box, status in [([[1., 1.]], "infeasible"), ([[0., 1.]], "budget_exhausted")]:
        failure = reference(mean, cov, np.array([0]), box, 0., seed=12, exponent=1, repeats=3)
        assert failure["status"] == status and failure["command"] is None
