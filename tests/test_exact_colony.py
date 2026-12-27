"""Exact schedules remain exact across irrelevant phases and Colony members."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_engine_contracts import assert_result_equal, assert_state_equal, ordinary_case
from test_schedule import unit_categorical

from cffg import Engine, RunStatus, compile_template
from cffg.agents.colony import Colony
from cffg.compiler.compiled import NEG
from cffg.core import (
    BlobRef,
    ConstraintKind,
    ConstraintSpec,
    FactorSpec,
    PortRole,
    PortSpec,
    Template,
    VariableSpec,
)
from cffg.vm.engine import _replace


def gaussian_goal_chain(length=2, mean=0.0):
    template = Template(name="gaussian_goal_chain")
    arrays = {
        "mean": np.array([mean]),
        "prior_cov": np.eye(1),
        "matrix": np.eye(1),
        "offset": np.zeros(1),
        "process_cov": 0.1 * np.eye(1),
        "goal_cov": np.eye(1),
    }
    template.blobs = {
        name: BlobRef(name, f"blobs/{name}.npy") for name in arrays
    }
    template.variables["s0"] = VariableSpec("s0", dim=1)
    template.factors["prior"] = FactorSpec(
        "prior", "gaussian", edges={"out": "s0"},
        param_blobs={"mean": "mean", "cov": "prior_cov"},
    )
    previous = "s0"
    observations = {}
    for index in range(1, length + 1):
        state, goal = f"s{index}", f"g{index}"
        template.variables[state] = VariableSpec(state, dim=1)
        template.variables[goal] = VariableSpec(goal, dim=1)
        transition = f"transition{index}"
        template.factors[transition] = FactorSpec(
            transition, "gaussian_linear", edges={"in": previous, "out": state},
            param_blobs={"matrix": "matrix", "offset": "offset", "cov": "process_cov"},
        )
        if index < length:
            previous, observed = f"s{index}c", f"s{index}o"
            for name in (previous, observed):
                template.variables[name] = VariableSpec(name, dim=1)
            equality = f"equality{index}"
            template.factors[equality] = FactorSpec(
                equality, "equality", edges={"a": state, "b": previous, "c": observed}
            )
        else:
            observed = state
        emission = f"goal{index}"
        template.factors[emission] = FactorSpec(
            emission, "gaussian_linear", edges={"in": observed, "out": goal},
            param_blobs={"matrix": "matrix", "offset": "offset", "cov": "goal_cov"},
        )
        template.ports[goal] = PortSpec(goal, goal, PortRole.DATA)
        observations[goal] = np.array([0.5 + mean])
    return template, arrays, observations


@pytest.mark.parametrize("enabled,length", [
    (False, 2), pytest.param(True, 2, marks=pytest.mark.slow), pytest.param(True, 20, marks=pytest.mark.slow),
])
@pytest.mark.parametrize("tol", [pytest.param(None, marks=pytest.mark.slow), 1e-6])
def test_irrelevant_hardening_preserves_exact_gaussian_result(enabled, length, tol):
    with jax.enable_x64(enabled):
        template, arrays, observations = gaussian_goal_chain(length)
        engine = Engine(compile_template(template, arrays=arrays))
        state = engine.bind_data(engine.init_state(), observations)
        assert not len(engine.arena.delta_pairs)
        reference = engine.run(state, 5, tol=tol)
        assert reference.status is RunStatus.CONVERGED
        assert reference.iterations == 1
        for harden_last in (0, 1, 5):
            actual = engine.run(state, 5, tol=tol, harden_last=harden_last)
            assert_result_equal(actual, reference)
        for invalid in (-1, 6):
            with pytest.raises(ValueError, match="harden_last"):
                engine.run(state, 5, harden_last=invalid)


@pytest.mark.parametrize("size", [pytest.param(1, marks=pytest.mark.slow), 3])
@pytest.mark.parametrize("budget,damp", [pytest.param(0, 0.0, marks=pytest.mark.slow), (5, 0.0), pytest.param(5, 0.5, marks=pytest.mark.slow)])
def test_colony_matches_distinct_gaussian_engines(size, budget, damp):
    colony = Colony()
    references = {}
    for index in range(size):
        template, arrays, observations = gaussian_goal_chain(mean=0.25 * index)
        iid = colony.spawn(template, arrays, observations=observations)
        engine = Engine(compile_template(template, arrays=arrays))
        state = engine.bind_data(engine.init_state(), observations)
        references[iid] = engine.run(state, budget, damp=damp, tol=1e-6)
    assert len(colony.engines) == 1
    actual = colony.run(budget, damp=damp, tol=1e-6)
    for iid, reference in references.items():
        assert_result_equal(actual[iid], reference)
        assert colony.instances[iid].state is actual[iid].state
        assert colony.last_results[iid] is actual[iid]
        if budget and not damp:
            assert actual[iid].status is RunStatus.CONVERGED
            assert actual[iid].iterations == 1


def test_irrelevant_partial_phase_preserves_mixed_convergence_history():
    template, arrays, observations = ordinary_case(0)
    engine = Engine(compile_template(template, arrays=arrays))
    assert engine.schedule.kind == "mixed"
    assert not len(engine.arena.delta_pairs)
    state = engine.bind_data(engine.init_state(), observations)
    reference = engine.run(state, 20, tol=1e-12)
    assert reference.status is RunStatus.CONVERGED
    actual = engine.run(state, 20, tol=1e-12, harden_last=1)
    assert_result_equal(actual, reference)


@pytest.mark.parametrize("failure", ["nonfinite_gaussian", "empty_support"])
def test_exact_colony_preserves_failed_input_and_solves_healthy_peer(failure):
    if failure == "nonfinite_gaussian":
        template, arrays, observations = gaussian_goal_chain()
        status = RunStatus.DIVERGED
    else:
        template = unit_categorical()
        arrays, observations = {"p": np.array([0.2, 0.3, 0.5])}, {}
        status = RunStatus.INFEASIBLE
    colony = Colony()
    rejected, healthy = [
        colony.spawn(template, arrays, observations=observations) for _ in range(2)
    ]
    engine = colony.engines[colony.instances[rejected].key]
    initial = colony.instances[rejected].state
    if failure == "nonfinite_gaussian":
        initial = _replace(initial, g_eta=initial.g_eta.at[0].set(jnp.nan))
    else:
        initial = _replace(initial, messages=jnp.full_like(initial.messages, NEG))
    colony.instances[rejected].state = initial
    references = {
        iid: engine.run(instance.state, 5)
        for iid, instance in colony.instances.items()
    }
    actual = colony.run(5)
    for iid, reference in references.items():
        assert_result_equal(actual[iid], reference)
    assert actual[rejected].status is status
    assert actual[rejected].iterations == 0
    assert_state_equal(actual[rejected].state, initial)
    assert actual[healthy].status is RunStatus.CONVERGED
    assert actual[healthy].iterations == 1


def test_real_delta_phases_and_explicit_colony_full_hardening(monkeypatch):
    template = unit_categorical([ConstraintSpec(ConstraintKind.DELTA, "x")])
    arrays = {"p": np.array([0.2, 0.3, 0.5])}
    engine = Engine(compile_template(template, arrays=arrays))
    state = engine.init_state()
    flags = []
    original = engine._iter_step

    def observe(*args):
        jax.debug.callback(
            lambda flag: flags.append(bool(flag)), args[-1], ordered=True
        )
        return original(*args)

    monkeypatch.setattr(engine, "_iter_step", observe)
    for harden_last in (0, 3, 6):
        flags.clear()
        result = engine.run(state, 6, harden_last=harden_last)
        assert result.status is RunStatus.BUDGET_EXHAUSTED
        jax.effects_barrier()
        assert flags == [False] * (6 - harden_last) + [True] * harden_last
        expected = [0.0, 0.0, 1.0] if harden_last else arrays["p"]
        np.testing.assert_allclose(engine.marginals(result.state)["x"], expected)
    for size in (1, 2):
        colony = Colony()
        ids = [colony.spawn(template, arrays) for _ in range(size)]
        for result in colony.run(6, harden_last=6).values():
            assert_result_equal(result, engine.run(state, 6, harden_last=6))
        for iid in ids:
            np.testing.assert_array_equal(colony.marginals(iid)["x"], [0.0, 0.0, 1.0])


@pytest.mark.parametrize("x64, diagonal", [(True, 1.), (False, .95)])
def test_coupled_delta_members_follow_engine(x64, diagonal):
    template = Template("coupled")
    arrays = {"p": np.array([.6, .4]), "q": np.array([.3, .7]),
              "m": np.array([[diagonal, 1-diagonal], [1-diagonal, diagonal]])}
    template.blobs = {k: BlobRef(k, k + ".npy") for k in arrays}
    for name, prior in zip("xy", "pq"):
        template.variables[name] = VariableSpec(name, 2)
        template.factors[prior] = FactorSpec(prior, "categorical", {"out": name}, param_blobs={"statistic": prior})
        template.constraints.append(ConstraintSpec(ConstraintKind.DELTA, name))
    template.factors["m"] = FactorSpec("m", "matrix_cat", {"in": "x", "out": "y"}, param_blobs={"matrix": "m"})
    with jax.enable_x64(x64):
        colony = Colony()
        ids = [colony.spawn(template, arrays) for _ in range(20)]
        engine = next(iter(colony.engines.values()))
        initial = engine.init_state()
        for invalid in (-1, 21, .5):
            with pytest.raises(ValueError, match="harden_last"):
                colony.run(20, harden_last=invalid)
        for budget, hard in [(20, None), (1, None), (6, 0), (6, 3), (6, 6)]:
            for iid in ids:
                colony.instances[iid].state = initial
            reference = engine.run(initial, budget, tol=1e-6, harden_last=hard)
            results = colony.run(budget, tol=1e-6, harden_last=hard)
            for result in results.values():
                assert result.status is reference.status
                assert result.iterations == reference.iterations
                np.testing.assert_allclose(result.free_energies, reference.free_energies, rtol=1e-5)
                np.testing.assert_allclose(result.state.messages, reference.state.messages, atol=1e-6)
            if budget == 20:
                assert reference.status is RunStatus.CONVERGED
                for belief in colony.marginals(ids[0]).values():
                    np.testing.assert_array_equal(belief, [0., 1.])
