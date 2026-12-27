"""Retained planning convergence, initialization, and honest partial-goal scope."""

import jax
import numpy as np
import pytest

from cffg import Engine, RunStatus, compile_template
from cffg.agents.colony import Colony
from cffg.compiler.compiled import NEG
from cffg.vm.runtime_types import _replace
from hybrid_planning_fixture import declared_rule_reference, planning_fixture


@pytest.fixture(scope="module")
def retained():
    template, arrays, observations = planning_fixture()
    engine = Engine(compile_template(template, arrays=arrays))
    initial = engine.bind_data(engine.init_state(), observations)
    return engine, initial, arrays, observations


def assert_reference(engine, result, arrays, observations, *, tolerance=1e-8):
    assert result.status is RunStatus.CONVERGED
    assert result.failure is None
    assert len(result.free_energies) >= 2
    assert np.isfinite(result.free_energies).all()
    reference = declared_rule_reference(arrays, observations)
    marginal = engine.marginals(result.state)
    gaussian = engine.gaussian_marginals(result.state)
    for index in range(len(observations)):
        np.testing.assert_allclose(marginal[f"z{index}"], reference.regimes[index],
                                   rtol=tolerance, atol=tolerance)
    for index in range(len(observations) + 1):
        mean, covariance = gaussian[f"x{index}"]
        np.testing.assert_allclose(mean, reference.means[index], rtol=tolerance, atol=tolerance)
        np.testing.assert_allclose(covariance, reference.covariances[index], rtol=tolerance, atol=tolerance)
    np.testing.assert_allclose(engine.bfe(result.state), reference.energy, rtol=tolerance, atol=10 * tolerance)
    # Fresh undamped flooding is independent of the stopping trace/schedule.
    checked = engine.step(result.state, damp=0., harden=False)
    for field in ("messages", "g_eta", "g_lam"):
        np.testing.assert_allclose(getattr(checked, field), getattr(result.state, field),
                                   rtol=tolerance, atol=10 * tolerance)


def test_retained_hybrid_reaches_independent_moment_and_ledger_fixed_point(retained):
    engine, initial, arrays, observations = retained
    result = engine.run(initial, 200, tol=1e-9)
    assert_reference(engine, result, arrays, observations)
    assert result.iterations == 16
    assert len(result.free_energies) == 2
    damped = engine.run(initial, 200, tol=1e-9, damp=.5)
    assert_reference(engine, damped, arrays, observations)
    assert result.iterations < damped.iterations < 200


@pytest.mark.parametrize("budget,status,finite_entries", [
    (0, RunStatus.BUDGET_EXHAUSTED, 0),
    pytest.param(1, RunStatus.DIVERGED, 0, marks=pytest.mark.slow),
    (14, RunStatus.DIVERGED, 0),
    (15, RunStatus.BUDGET_EXHAUSTED, 1),
])
def test_initialization_is_bounded_and_never_certifies_undefined_energy(retained, budget, status, finite_entries):
    engine, initial, _, _ = retained
    result = engine.run(initial, budget, tol=1e-6)
    assert result.status is status
    assert result.iterations == budget
    assert len(result.free_energies) == finite_entries
    assert result.failure is not None
    if budget in (1, 14):
        assert result.failure.reason == "undefined_objective"


def test_fixed_budget_and_initial_rejections_do_not_start_hidden_retries(retained):
    engine, initial, _, _ = retained
    fixed = engine.run(initial, 17, tol=None)
    assert fixed.status is RunStatus.BUDGET_EXHAUSTED
    assert fixed.iterations == 17
    assert np.isfinite(fixed.free_energies).all()
    hardened = engine.run(initial, 16, tol=1e-9, harden_last=16)
    assert hardened.status is RunStatus.CONVERGED
    assert hardened.iterations == 16  # No delta constraint exists in this model.
    invalid = _replace(initial, g_eta=initial.g_eta.at[0].set(np.nan))
    rejected = engine.run(invalid, 200, tol=1e-6)
    assert rejected.status is RunStatus.DIVERGED
    assert rejected.iterations == 0
    edge = engine.arena.edges["z0"]
    indices = engine.arena.message_indices(edge.slot0, 3)
    empty = _replace(initial, messages=initial.messages.at[indices].set(NEG))
    result = engine.run(empty, 200, tol=1e-6)
    assert result.status is RunStatus.INFEASIBLE
    assert result.iterations == 0


def test_distant_partial_goal_changes_the_first_action_distribution(retained):
    engine, initial, arrays, observations = retained
    baseline = engine.run(initial, 200, tol=1e-9)
    changed = {**observations, "g15": np.array([2.])}
    later = engine.run(engine.bind_data(initial, changed), 200, tol=1e-9)
    assert_reference(engine, later, arrays, changed)
    warm = engine.run(later.state, 5, tol=1e-9)
    assert warm.status is RunStatus.CONVERGED and warm.failure is None
    first = engine.marginals(baseline.state)
    second = engine.marginals(later.state)
    assert abs(first["z0"][0] - second["z0"][0]) > 1e-6
    assert np.max(np.abs(first["z14"] - second["z14"])) > .5
    assert abs(later.free_energies[-1] - baseline.free_energies[-1]) > 100


@pytest.mark.parametrize("dtype", [np.float32, pytest.param(np.float64, marks=pytest.mark.slow)])
@pytest.mark.parametrize("schedule", [pytest.param("auto", marks=pytest.mark.slow), "flood"])
def test_neighboring_noise_and_sparse_actions_have_truthful_results(dtype, schedule):
    with jax.enable_x64(dtype is np.float64):
        template, arrays, observations = planning_fixture(3, dtype, noise_scale=2., habit=[.4, .6, 0.])
        engine = Engine(compile_template(template, arrays=arrays), schedule=schedule)
        initial = engine.bind_data(engine.init_state(), observations)
        result = engine.run(initial, 100, tol=1e-6)
        assert result.status in (RunStatus.CONVERGED, RunStatus.BUDGET_EXHAUSTED)
        if result.status is RunStatus.CONVERGED:
            tolerance = 256 * np.finfo(dtype).eps if dtype is np.float32 else 1e-8
            assert_reference(engine, result, arrays, observations, tolerance=tolerance)
            reference = declared_rule_reference(arrays, observations)
            for index in range(3):
                probabilities = engine.marginals(result.state)[f"z{index}"]
                assert probabilities[2] == 0.
                if dtype is np.float32:
                    # Local log odds have a tighter accuracy check than the solver residual.
                    actual = np.log(float(probabilities[0]) / float(probabilities[1]))
                    expected = np.log(reference.regimes[index, 0] / reference.regimes[index, 1])
                    assert abs(actual - expected) <= 64 * np.finfo(dtype).eps
        else:
            assert result.iterations == 100
            assert result.failure is not None


@pytest.mark.slow
def test_retained_singleton_and_batched_colony_match_individual_engines(retained):
    engine, initial, arrays, observations = retained
    expected = engine.run(initial, 200, tol=1e-9)
    template, _, _ = planning_fixture()
    singleton = Colony()
    identity = singleton.spawn(template, arrays, observations=observations)
    assert_reference(next(iter(singleton.engines.values())), singleton.run(200, tol=1e-9)[identity],
                     arrays, observations)
    colony = Colony()
    inputs = (arrays, {**arrays, "Q": arrays["Q"] * .5})
    identities = [colony.spawn(template, values, observations=observations) for values in inputs]
    results = colony.run(200, tol=1e-9)
    assert len(colony.engines) == 1
    batch_engine = next(iter(colony.engines.values()))
    assert results[identities[0]].iterations == expected.iterations
    for identity, values in zip(identities, inputs):
        assert_reference(batch_engine, results[identity], values, observations)


@pytest.mark.slow
def test_tenfold_horizon_preserves_bounded_initialization_and_fixed_point():
    template, arrays, observations = planning_fixture(150)
    engine = Engine(compile_template(template, arrays=arrays))
    initial = engine.bind_data(engine.init_state(), observations)
    result = engine.run(initial, 200, tol=1e-9)
    assert_reference(engine, result, arrays, observations)
    assert result.iterations == 151
    assert len(result.free_energies) == 2


def test_shared_direction_switch_compared_with_nine_paths():
    from itertools import product
    from scipy.special import softmax
    from scipy.stats import multivariate_normal

    t, a, data = planning_fixture(2)
    engine = Engine(compile_template(t, arrays=a))
    matrix, q, c = a["A"][0], a["Q"][0], a["C"]
    p = q + matrix @ a["P0"] @ matrix.T
    block = np.block([[p, p @ matrix.T], [matrix @ p, q + matrix @ p @ matrix.T]])
    sensor = np.kron(np.eye(2), c)
    noise = sensor @ block @ sensor.T + a["R"].item() * np.eye(2)
    for target, expected, energy in [(0., .0001196458, 233.9275071448), (2., .9699397041, 417.4129580592)]:
        data["g2"] = np.array([target])
        run = engine.run(engine.bind_data(engine.init_state(), data), 30, tol=1e-9)
        first = engine.marginals(run.require_converged())["z0"]
        scores = []
        for b1, b2 in product(a["b"], repeat=2):
            m = matrix @ a["m0"] + b1
            means = sensor @ np.r_[m, matrix @ m + b2]
            scores.append(multivariate_normal.logpdf([0., target], means, noise))
        exact = softmax(scores).reshape(3, 3).sum(1)
        assert first.argmax() == exact.argmax() == (2 if target else 0)
        assert first[2] == pytest.approx(expected, abs=1e-9)
        assert abs(first[2] - exact[2]) < .0003
        assert run.free_energies[-1] == pytest.approx(energy, abs=1e-7)
        assert_reference(engine, run, a, data)


def paired_goal(dtype, tight):
    from cffg.core import BlobRef, FactorSpec, PortRole, PortSpec, Template, VariableSpec

    t = Template("two decisions and two goal channels")
    t.variables = {v: VariableSpec(v, dim=d) for v, d in (("x0", 3), ("x1", 3), ("x2", 3), ("g", 2))}
    t.factors["prior"] = FactorSpec("prior", "gaussian", {"out": "x0"},
                                    param_blobs={"mean": "m", "cov": "P"})
    arrays = dict(m=np.zeros(3), P=.025 * np.eye(3), habit=[.5, .5],
                  A0=np.tile(np.eye(3), (2, 1, 1)), b0=[[.5, -.5, 0.], [-.5, .5, 0.]],
                  Q0=np.tile(.025 * np.eye(3), (2, 1, 1)),
                  A1=np.tile([[1., 1., 0.], [1., -1., 0.], [0., 0., 0.]], (2, 1, 1)), b1=np.zeros((2, 3)),
                  Q1=np.tile(np.eye(3), (2, 1, 1)),
                  C=np.eye(2, 3), offset=np.zeros(2), R=np.diag([1 / tight, 1.]))
    for i in range(2):
        s = f"s{i}"
        t.variables[s] = VariableSpec(s, cardinality=2)
        t.factors[s] = FactorSpec(s, "categorical", {"out": s}, param_blobs={"statistic": "habit"})
        t.factors[f"dyn{i}"] = FactorSpec(
            f"dyn{i}", "gaussian_mixture_linear",
            {"in": f"x{i}", "out": f"x{i+1}", "selector": s},
            param_blobs={"matrix": f"A{i}", "offset": f"b{i}", "cov": f"Q{i}"},
        )
    t.factors["goal"] = FactorSpec("goal", "gaussian_linear", {"in": "x2", "out": "g"},
                                   param_blobs={"matrix": "C", "offset": "offset", "cov": "R"})
    t.ports["g"] = PortSpec("g", "g", PortRole.DATA)
    t.blobs = {k: BlobRef(k, k + ".npy") for k in arrays}
    return t, {k: np.asarray(v, dtype) for k, v in arrays.items()}


@pytest.mark.slow
@pytest.mark.parametrize("dtype,tight", [(np.float32, 1e12), (np.float64, 1e32)])
@pytest.mark.parametrize("schedule", ["auto", "flood"])
def test_tight_goal_sibling_preserves_action_reversal(dtype, tight, schedule):
    from scipy.special import expit

    with jax.enable_x64(dtype is np.float64):
        t, arrays = paired_goal(dtype, tight)
        engine = Engine(compile_template(t, arrays=arrays), schedule=schedule)
        for target in (3., -3.):
            state = engine.bind_data(engine.init_state(), {"g": [0., target]})
            result = engine.run(state, 60, tol=1e-5)
            probabilities = engine.marginals(result.require_converged())["s0"]
            # The sum channel cancels. The difference has means ±1 and
            # variance 2(.025 + .025) + 1 + 1 under either first action.
            expected = expit(2 * target / 2.1)
            np.testing.assert_allclose(probabilities, [expected, 1 - expected],
                                       rtol=256 * np.finfo(dtype).eps)
