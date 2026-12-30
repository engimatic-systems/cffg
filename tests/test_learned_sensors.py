"""A terminal goal changes the score of a prediction, never its training data."""

from dataclasses import replace

import jax
import numpy as np
import pytest
from scipy.special import digamma

from cffg import Colony, Engine, RunStatus, compile_template, goals, load_bundle, save_bundle
from cffg.core.ir import ConstraintKind, LearnableSpec, PortRole, PortSpec
from cffg.vm.engine import _replace
from cffg.vm.learn import Learnables
from test_goal_lowering import chain


def lower(objective, dtype, *, hard=False, tied=False):
    t, points = chain(prewired=False)
    t.learnables["eyes"] = LearnableSpec("eyes", "dirichlet", ("A",))
    if tied:
        for name in ("u", "y"):
            t.variables[name+"2"] = replace(t.variables[name], name=name+"2")
        t.factors["read"] = replace(t.factors["sensor"], name="read", edges={"in": "u2", "out": "y2"})
        t.factors["prior"] = replace(t.factors["habit"], name="prior", edges={"out": "u2"})
        t.ports["measured"] = PortSpec("measured", "y2", PortRole.DATA)
    # Deliberately omit all precision information from the initial point table.
    points["A"] = np.full((2, 2), .5, dtype)
    points["d"] = np.full(2, .5, dtype)
    region = goals.var("seen").one_of([0])
    rule = region.allow(objective=objective) if hard else region.prefer(
        miss_cost=np.log(4), objective=objective)
    result = goals.lower(t, points, bindings={"seen": "y"}, goals={"r": rule}, dtype=dtype)
    assert t.learnables["eyes"].sources is None and not t.constraints
    return result


def oracle(alpha, gfe):
    # Columns have identical means and differ only in precision. BFE uses
    # exp(E log A). GFE scores the expected conditional entropy instead.
    if gfe:
        h = digamma(alpha.sum(0)+1) - digamma(alpha[0]+1)
        weights = np.exp(-h)
        cost = -np.log(weights.mean()) - np.log(2) - np.mean(np.log([.8, .2]))
        return weights / weights.sum(), [.5, .5], cost
    weights = np.exp(digamma(alpha[0]) - digamma(alpha.sum(0)))
    return weights / weights.sum(), [.8, .2], -np.log(weights.mean())


@pytest.mark.parametrize("objective", ["gfe", "bfe"])
@pytest.mark.parametrize("dtype,schedule", [(np.float32, "flood"), (np.float64, "auto")])
def test_live_owner_bundle_single_and_permuted_batch(tmp_path, objective, dtype, schedule):
    gfe = objective == "gfe"
    with jax.enable_x64(dtype is np.float64):
        t, arrays = lower(objective, dtype)
        assert t.factors["sensor"].param_blobs == {"matrix": "A"}
        assert t.learnables["eyes"] == LearnableSpec("eyes", "dirichlet", ("A",), ())
        assert [(c.kind, c.target, c.detail_dict()) for c in t.constraints] == ([
            (ConstraintKind.P_SUBSTITUTION, "sensor",
             {"parameter_uncertainty": "dirichlet", "substituted_role": "out"})
        ] if gfe else [])
        arena = compile_template(t, arrays=arrays)
        plan, = arena.learn_plans
        assert not plan.sources and plan.targets[0].form == ("counts" if gfe else "expected")
        engine = Engine(arena, schedule=schedule)
        colony = Colony(schedule=schedule)
        eps = np.finfo(dtype).eps
        expected = {}
        for row in ([30., 1.], [1., 1.], [1., 30.]):
            alpha = np.array([row, row], dtype)
            live = Learnables(engine, priors={"eyes": alpha})
            path = tmp_path / "live.cffgz"
            save_bundle(path, t, arrays, learnables=live)
            bundle = load_bundle(path)
            member = colony.spawn_bundle(bundle)
            expected[member] = alpha
            start = engine.init_state()
            updated = bundle.learnables.write(engine, dict(start.params))
            result = engine.run(_replace(start, params=updated), 50, tol=1.e-11)
            state = result.require_converged()
            q, y, energy = oracle(alpha.astype(float), gfe)
            tol = max(256*eps, 1.e-9)
            np.testing.assert_allclose(engine.marginals(state)["u"], q, atol=tol)
            np.testing.assert_allclose(engine.marginals(state)["y"], y, atol=tol)
            ledger = engine.fe_breakdown(state)
            assert ledger.total == pytest.approx(energy, abs=tol)
            assert sum(r.total for r in ledger.entries) == pytest.approx(energy, abs=tol)
            sensor, = (r for r in ledger.entries if r.owner_name == "sensor")
            assert ("parameter_aware_epistemic" in sensor.components) == gfe
            assert all(r.bound_direction is None for r in ledger.entries)
        results = colony.run(50, tol=1.e-11, outer_solver="compiled_trust_region")
        assert len(colony.engines) == 1
        for i, alpha in expected.items():
            q, _, energy = oracle(alpha.astype(float), gfe)
            assert results[i].status is RunStatus.CONVERGED
            np.testing.assert_allclose(colony.marginals(i)["u"], q, atol=tol)
            assert results[i].free_energies[-1] == pytest.approx(energy, abs=tol)
            colony.accumulate(i)
            np.testing.assert_array_equal(colony.learnables(i).params["eyes"]["alpha"], alpha)


@pytest.mark.parametrize("objective", ["bfe", "gfe"])
def test_tying_does_not_turn_a_prediction_into_a_reading(objective):
    t, arrays = lower(objective, np.float64, tied=True)
    assert t.learnables["eyes"].sources == ("read",)
    engine = Engine(compile_template(t, arrays=arrays))
    plan, = engine.arena.learn_plans
    assert plan.sources == ("read",)
    assert {target.factor for target in plan.targets} == {"read", "sensor"}
    alpha = np.full((2, 2), 2.)
    learner = Learnables(engine, priors={"eyes": alpha})
    state = engine.init_state()
    state = _replace(state, params=learner.write(engine, dict(state.params)))
    result = engine.run(engine.bind_data(state, {"measured": 1}), 30, tol=1.e-10)
    learner.accumulate(engine, result)
    np.testing.assert_allclose(learner.params["eyes"]["alpha"], alpha + [[0, 0], [.5, .5]])


def test_forbidden_outcome_disambiguates_bfe_and_gfe():
    for objective in ("gfe", "bfe"):
        t, arrays = lower(objective, np.float64, hard=True)
        engine = Engine(compile_template(t, arrays=arrays))
        result = engine.run(engine.init_state(), 30, tol=1.e-10)
        if objective == "gfe":
            assert result.status is RunStatus.VARIATIONAL_COLLAPSE
        else:
            np.testing.assert_array_equal(engine.marginals(result.require_converged())["y"], [1., 0.])


def test_pre_inventory_bundle_cannot_silently_drop_the_sensor_owner(tmp_path):
    import json
    from cffg.vm.bundle import BundleError
    from test_bundle import _write_zip, _zip_contents

    t, points = lower("gfe", np.float64)
    e = Engine(compile_template(t, arrays=points))
    path = tmp_path / "old.cffgz"
    save_bundle(path, t, points, learnables=Learnables(e, priors={"eyes": np.ones((2, 2))}))
    contents = _zip_contents(path)
    manifest = json.loads(contents["manifest.json"])
    manifest["schema_version"] = "1"
    for key in ("blob_arrays", "learning", "blob_paths"):
        del manifest[key]
    contents["manifest.json"] = json.dumps(manifest).encode()
    _write_zip(path, contents)
    with pytest.raises(BundleError, match="unsupported bundle schema"):
        load_bundle(path)
