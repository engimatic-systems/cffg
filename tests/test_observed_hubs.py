"""Two conditionals sharing a clamped label admit an exact residual forest."""

import jax
import numpy as np
import pytest

from cffg import Engine, RunStatus, compile_template
from cffg.agents.colony import Colony
from cffg.core import BlobRef, FactorSpec, PortRole, PortSpec, Template, VariableSpec, fan_out
from cffg.core.compose import compose
from cffg.core.model_lint import lint
from cffg.core.serialize import from_json, to_json
from cffg.core.validate import validate


def shared_sensor(first, second):
    def sensor():
        return Template(
            "sensor", variables={k: VariableSpec(k, 2) for k in ("z", "x")},
            factors={"f": FactorSpec("f", "matrix_cat", {"in": "z", "out": "x"},
                                      param_blobs={"matrix": "A"})},
            blobs={"A": BlobRef("A", "A.npy")},
        )

    primary, peer = sensor(), sensor()
    primary.factors["prior"] = FactorSpec("prior", "categorical", {"out": "z"},
                                          param_blobs={"statistic": "D"})
    primary.blobs["D"] = BlobRef("D", "D.npy")
    primary.ports["X"] = PortSpec("X", "x", PortRole.DATA)
    validate(primary)
    taps = {}
    for edge in ("x", "z"):
        primary, (tap,) = fan_out(primary, edge, 1)
        peer.ports[edge] = PortSpec(edge, edge, PortRole.GLUE)
        taps[tap] = edge
    model = compose(primary, peer, taps, name="shared reading")
    arrays = {"a/A": np.asarray(first), "b/A": np.asarray(second), "a/D": np.array([.4, .6])}
    restored = from_json(to_json(model))
    assert to_json(restored) == to_json(model)
    assert lint(restored, arrays=arrays) == ()
    return restored, arrays, restored.factors["a/prior"].edges["out"]


@pytest.mark.parametrize("x64", [False, True])
def test_observation_selects_and_releases_exact_forest(x64):
    with jax.enable_x64(x64):
        f = np.array([[0.9, 0.3], [0.1, 0.7]])
        g = np.array([[0.8, 0.4], [0.2, 0.6]])
        template, arrays, latent = shared_sensor(f, g)
        arena = compile_template(template, arrays=arrays)
        engine = Engine(arena)
        reference = Engine(arena, cut_observed_data=False)
        state = engine.init_state()
        tol = 128 * np.finfo(np.float64 if x64 else np.float32).eps
        for label in (0, None, 1):
            state = engine.bind_data(state, {"a/X": label})
            expected = reference.bind_data(reference.init_state(), {"a/X": label})
            actual = engine.run(state, 100, tol=tol)
            ref = reference.run(expected, 100, tol=tol)
            schedule = engine.schedule_for(state)
            assert schedule.kind == ("colored" if label is None else "two_pass")
            assert ("a/X" in schedule.reason) == (label is not None)
            ledger = engine.fe_breakdown(actual.state)
            assert sum(row.total for row in ledger.entries) == pytest.approx(ledger.total, abs=tol)
            assert actual.status == ref.status == RunStatus.CONVERGED
            assert engine.bfe(actual.state) == pytest.approx(reference.bfe(ref.state), abs=tol)
            beliefs = engine.marginals(actual.state)[latent]
            np.testing.assert_allclose(beliefs, reference.marginals(ref.state)[latent], atol=tol)
            if label is not None:
                joint = [0.4, 0.6] * f[label] * g[label]
                assert actual.iterations == 1
                np.testing.assert_allclose(beliefs, joint / joint.sum(), atol=tol)
                assert engine.bfe(actual.state) == pytest.approx(-np.log(joint.sum()), abs=tol)
            state = actual.state


def test_explicit_schedule_replays_same_bound_model_without_changing_default(tmp_path):
    import json
    from cffg.vm.runtime_types import SolverDispatch

    model, arrays, latent = shared_sensor([[.9, .3], [.1, .7]], [[.8, .4], [.2, .6]])
    engine = Engine.from_template(model, arrays=arrays)
    requirements = dict(mode="bp", schedule="flood", action_edges=[latent], tol=1e-6)
    record = tmp_path / "request.json"
    record.write_text(json.dumps(dict(template=to_json(model), requirements=requirements)))
    saved = json.loads(record.read_text())
    cold = Engine.from_template(from_json(saved["template"]), arrays=arrays)
    current = engine.init_state()
    for reading in (0, 1):
        bound = {"a/X": reading}
        current = engine.bind_data(current, bound)
        auto = engine.plan(current, action_edges=[latent], tol=1e-6)
        flood = engine.plan(current, **requirements)
        replay = cold.plan(cold.bind_data(cold.init_state(), bound), **saved["requirements"])
        assert auto.result.iterations == 1 < flood.result.iterations
        assert "two_pass" in auto.solver_dispatch.reason and "a/X" in auto.solver_dispatch.reason
        assert isinstance(flood.solver_dispatch, SolverDispatch)
        assert flood.solver_dispatch == replay.solver_dispatch
        assert "flood" in flood.solver_dispatch.reason
        for choice in (auto, flood, replay):
            assert choice.objective == "bfe" and choice.evidence_bound is None
            assert choice.status is RunStatus.CONVERGED
            assert choice.free_energy == pytest.approx(auto.free_energy, abs=1e-5)
            np.testing.assert_allclose(choice.action_marginals[latent], auto.action_marginals[latent], atol=1e-5)
        current = auto.result.state
    with pytest.raises(ValueError, match="two_pass schedule unavailable"):
        engine.plan(current, action_edges=[latent], schedule="two_pass")


def test_cost_estimates_do_not_extrapolate_bound_forests_as_colored_sweeps():
    from cffg.vm.estimate import estimate

    t, arrays, _ = shared_sensor(np.eye(2), np.eye(2))
    engine = Engine.from_template(t, arrays=arrays)
    empty = engine.init_state()
    bound = engine.bind_data(empty, {"a/X": 1})
    repeated = estimate(engine, state=bound, repetitions=1, batch_size=2)
    assert repeated.prediction_unit == "two_pass" and repeated.predict_seconds(2) is None
    states = jax.tree.map(lambda *xs: np.stack(xs), bound, empty)
    mixed = estimate(engine, state=states, repetitions=1)
    assert mixed.prediction_unit == "mixed_schedules" and mixed.predict_seconds(2) is None


def test_rebinding_releases_inferred_zeros_but_preserves_impossible_observations():
    template, arrays, latent = shared_sensor(np.eye(2), np.eye(2))
    engine = Engine(compile_template(template, arrays=arrays))
    state = engine.init_state()
    for label in (0, None, 1, 0):
        state = engine.bind_data(state, {"a/X": label})
        result = engine.run(state, 100, tol=1e-8)
        if label is not None:
            assert result.status == RunStatus.CONVERGED
            np.testing.assert_array_equal(engine.marginals(result.state)[latent], np.eye(2)[label])
        state = result.state
    template, arrays, _ = shared_sensor(np.eye(2), np.eye(2)[::-1])
    engine = Engine(compile_template(template, arrays=arrays))
    result = engine.run(engine.bind_data(engine.init_state(), {"a/X": 0}), 100, tol=1e-8)
    assert result.status == RunStatus.INFEASIBLE
    assert result.support_witness is None  # Only the residual graph is a tree.


def test_colony_members_choose_schedules_from_their_own_clamps():
    t, a, _ = shared_sensor([[0.9, 0.3], [0.1, 0.7]], [[0.8, 0.4], [0.2, 0.6]])
    colony = Colony()
    readings = [0, 1, None]
    members = [colony.spawn(t, a, observations={"a/X": x}) for x in readings]
    results = colony.run(80, tol=1e-8)
    for member, label in zip(members, readings, strict=True):
        engine = colony.engines[colony.instances[member].key]
        ref = engine.run(engine.bind_data(engine.init_state(), {"a/X": label}), 80, tol=1e-8)
        assert results[member].status == ref.status == RunStatus.CONVERGED
        assert results[member].iterations == ref.iterations
        np.testing.assert_allclose(results[member].state.messages, ref.state.messages)


def test_rebind_keeps_clamped_hub_beliefs_even_before_propagation():
    from cffg.vm import csp

    t, a, latent = shared_sensor([[.9, .3], [.1, .7]], [[.8, .4], [.2, .6]])
    engine = Engine(compile_template(t, arrays=a))
    state = csp.clamp_edge(engine, engine.init_state(), latent, 0)
    for reading in (1, None, 0):
        state = engine.bind_data(state, {"a/X": reading})
        for candidate in (state, engine.run(state, 0).state):
            np.testing.assert_array_equal(engine.marginals(candidate)[latent], [1., 0.])
        state = engine.run(state, 50, tol=1e-6).require_converged()
        np.testing.assert_array_equal(engine.marginals(state)[latent], [1., 0.])
