"""Fixed categorical goal construction through the public template and engine APIs."""

from copy import deepcopy
from dataclasses import replace
from math import log

import jax
import numpy as np
import pytest

from cffg import Engine, compile_template, goals as g, load_bundle, save_bundle
from cffg.core.ir import BlobRef, ConstraintKind, ConstraintSpec, FactorSpec, LearnableSpec
from cffg.core.ir import Expose, PlateSpec, PortRole, PortSpec, Template, VariableSpec
from cffg.core.plates import expand_plates
from cffg.kernels.registry import kernel_for, register_kernel, unregister_kernel


def chain(*, prewired=True):
    t = Template("identity")
    t.variables = {v: VariableSpec(v, 2) for v in ("u", "y")}
    t.factors["habit"] = FactorSpec("habit", "categorical", {"out": "u"}, param_blobs={"statistic": "d"})
    t.factors["sensor"] = FactorSpec("sensor", "matrix_cat", {"in": "u", "out": "y"},
                                     param_blobs={"matrix": "A"})
    arrays = {"A": np.eye(2), "d": np.array([0.8, 0.2])}
    if prewired:
        t.factors["target"] = FactorSpec("target", "categorical", {"out": "y"},
                                         param_blobs={"statistic": "d"})
        t.constraints = [ConstraintSpec(ConstraintKind.P_SUBSTITUTION, "sensor",
                                        (("substituted_role", "out"),))]
    else:
        t.ports["prediction"] = PortSpec("prediction", "y", PortRole.GOAL)
    t.blobs = {k: BlobRef(k, f"{k}.npy") for k in arrays}
    return t, arrays


def binding(prewired=True):
    out = {"edge": "y", "role": "predicted_observation", "labels": {"win": 1, "lose": 0}}
    if prewired:
        out["generator"] = ("sensor", "out")
    return {"outcome": out, "choice": {"edge": "u", "role": "action"}}


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_calibrated_gfe_and_habit_survive_bundle(tmp_path, dtype):
    t, arrays = chain()
    original = deepcopy(t)
    y = g.var("outcome")
    big = 10**375
    rules = {
        "common shift": y.prefer_values({"win": big + 1}, otherwise=big),
        "extra preference": y.one_of(["lose"]).penalize(nats=log(2)),
        "effort": g.var("choice").one_of([0]).penalize(nats=log(4)),
    }
    lowered, points = g.lower(t, arrays, bindings=binding(), goals=rules, dtype=dtype)
    assert lowered.constraints == t.constraints
    assert t == original
    np.testing.assert_array_equal(arrays["d"], [0.8, 0.2])
    assert not np.shares_memory(points["d"], arrays["d"])
    c = np.array([0.8 / 2, 0.2 * np.e])
    c /= c.sum()
    for factor, expected in (("habit", [.5, .5]), ("target", c)):
        row = points[lowered.factors[factor].param_blobs["statistic"]]
        assert row.dtype == dtype
        np.testing.assert_allclose(row, expected, rtol=2 * np.finfo(dtype).eps)

    path = tmp_path / "identity.cffgz"
    save_bundle(path, lowered, points)
    restored = load_bundle(path)
    with jax.enable_x64(dtype is np.float64):
        e = Engine(compile_template(restored.template, arrays=restored.arrays))
        assert len(e.arena.gfe_groups) == 1
        state = e.run(e.init_state(), 80, tol=2e-6 if dtype is np.float32 else 1e-10).require_converged()
        # For Y=U the full GFE is KL(q||habit) + KL(q||c).
        root = np.sqrt(.5 * c)
        atol = 1e-5 if dtype is np.float32 else 1e-8
        np.testing.assert_allclose(e.marginals(state)["u"], root / root.sum(), atol=atol, rtol=0)
        np.testing.assert_allclose(e.bfe(state), -2 * log(root.sum()), atol=atol, rtol=0)


@pytest.mark.parametrize("objective", [None, "bfe"])
def test_open_observation_consumes_only_planning_port(objective):
    t, arrays = chain(prewired=False)
    y = g.var("outcome", labels={"lose": 0, "win": 1})
    lowered, points = g.lower(t, arrays, bindings=binding(False),
                              goals={"select": y.one_of(["win"]).allow(objective=objective)})
    assert t.ports and not lowered.ports
    assert lowered.degree("y") == 2
    assert len(lowered.constraints) == (objective is None)
    assert len(lowered.factors) == len(t.factors) + 1
    (prior,) = [f for f in lowered.factors.values() if f.edges == {"out": "y"}]
    np.testing.assert_array_equal(points[prior.param_blobs["statistic"]], [0, 1])
    if objective == "bfe":
        e = Engine(compile_template(lowered, arrays=points))
        state = e.run(e.init_state(), 16, tol=1e-10).require_converged()
        np.testing.assert_allclose(e.bfe(state), -log(.2), atol=1e-8)


def test_state_prior_shared_with_other_reader_stays_private_and_composition_is_order_independent():
    t, arrays = chain()
    y = g.var("choice")
    links = {"choice": {"edge": "u", "role": "state"}}
    big = 2**120
    rules = {"a": y.prefer_values({1: big + 1}, otherwise=0),
             "b": y.prefer_values({1: -big}, otherwise=0)}
    first, points = g.lower(t, arrays, bindings=links, goals=rules)
    second, reverse = g.lower(t, arrays, bindings=links, goals=dict(reversed(rules.items())))
    assert first == second
    key = first.factors["habit"].param_blobs["statistic"]
    assert first.factors["target"].param_blobs == {"statistic": "d"}
    np.testing.assert_array_equal(points[key], reverse[key])
    expected = np.array([.8, .2 * np.e])
    np.testing.assert_allclose(points[key], expected / expected.sum())


def test_same_physical_edge_cannot_have_opposite_label_bindings():
    t, arrays = chain()
    primary = g.var("choice", labels={"left": 0, "right": 1})
    alias = g.var("alias")
    links = binding() | {"alias": {"role": "action", "edge": "u", "labels": {"left": 1, "right": 0}}}
    with pytest.raises(ValueError, match="inconsistent label orders"):
        g.lower(t, arrays, bindings=links, goals={"one": primary.allow(), "two": alias.allow()})


def test_point_constrained_sensor_and_occupied_goal_factor_are_refused():
    t, arrays = chain()
    for constraint, reason in (
        (ConstraintSpec(ConstraintKind.DELTA, "y"), "point-mass"),
        (ConstraintSpec(ConstraintKind.MEAN_FIELD, "target"), "unconstrained"),
    ):
        copy = deepcopy(t)
        copy.constraints.append(constraint)
        with pytest.raises(ValueError, match=reason):
            g.lower(copy, arrays, bindings=binding(), goals={"one": g.var("outcome").allow()})


@pytest.mark.parametrize("factor_type", ["categorical", "matrix_cat"])
@pytest.mark.parametrize("missing", [True, False])
def test_binding_qualifies_only_needed_executable_kernels(factor_type, missing):
    t, arrays = chain(prewired=False)
    original = kernel_for(factor_type)

    def reversed_rows(template, members, resolved):
        packed = original.binding.pack_params(template, members, resolved)
        return {"logf": packed["logf"][:, ::-1]}

    unregister_kernel(factor_type)
    try:
        if not missing:
            register_kernel(replace(original, binding=replace(original.binding, pack_params=reversed_rows)))
        with pytest.raises(ValueError, match=f"built-in {factor_type}"):
            g.lower(t, arrays, bindings=binding(False), goals={"value": g.var("outcome").allow()})
        if factor_type == "matrix_cat":
            # The action binding makes no claim about any other reader of U.
            g.lower(t, arrays, bindings=binding(False), goals={"cost": g.var("choice").allow()})
    finally:
        unregister_kernel(factor_type)
        register_kernel(original)


def test_compact_fragment_cannot_hide_a_learnable_owner_of_the_target_prior():
    t, arrays = chain(prewired=False)
    fragment = Template("learner", variables={"z": VariableSpec("z", 2)},
                        factors={"base": FactorSpec("base", "categorical", {"out": "z"},
                                                    param_blobs={"statistic": "d"})},
                        blobs={"d": t.blobs["d"]}, ports={"z": PortSpec("z", "z", PortRole.DATA)},
                        learnables={"theta": LearnableSpec("theta", "dirichlet", ("d",))})
    t.plates["sensors"] = PlateSpec(fragment, (2,), (Expose(),))
    rules = {"cost": g.var("choice").allow()}
    with pytest.raises(ValueError, match="expand_plates"):
        g.lower(t, arrays, bindings=binding(False), goals=rules)
    with pytest.raises(ValueError, match="cannot detach learnable"):
        g.lower(expand_plates(t), arrays, bindings=binding(False), goals=rules)


@pytest.mark.parametrize("case,reason", [
    ("underflow", "support"), ("empty", "empty support"), ("learned", "learnable"),
    ("role", "GFE needs"), ("prewired", "explicit generator"), ("owner", "generator"),
    ("conflict", "existing constraint"), ("data", "DATA port"), ("joint", "fully connected"),
    ("simultaneous", "conflicting roles or objectives"), ("dynamic", "fixed statistic"),
    ("labels", "label maps disagree"),
])
def test_incompatible_bindings_refuse_without_editing_inputs(case, reason):
    t, arrays = chain(prewired=case != "data")
    links = binding(case != "data")
    y = g.var("outcome")
    rules = {"purpose": y.allow()}
    if case == "underflow":
        rules["purpose"] = y.one_of(["win"]).penalize(nats=1_000)
    elif case == "empty":
        arrays["d"] = np.array([1.0, 0])
        rules["purpose"] = y.one_of(["win"]).allow()
    elif case == "learned":
        t.learnables["habit_learning"] = LearnableSpec("habit_learning", "dirichlet", ("d",))
    elif case == "role":
        rules["purpose"] = g.var("choice").allow(objective="gfe")
    elif case == "prewired":
        del links["outcome"]["generator"]
    elif case == "owner":
        links["outcome"]["generator"] = ("habit", "out")
    elif case == "conflict":
        rules["purpose"] = y.allow(objective="bfe")
    elif case == "data":
        t.ports["prediction"] = PortSpec("prediction", "y", PortRole.DATA)
    elif case == "joint":
        del t.constraints[:]
        t.variables["z"] = VariableSpec("z", 2)
        t.ports["next"] = PortSpec("next", "z", PortRole.GLUE)
        t.factors["target"] = FactorSpec("target", "matrix_cat", {"in": "y", "out": "z"},
                                         param_blobs={"matrix": "A"})
    elif case == "simultaneous":
        rules["second"] = y.allow(objective="bfe")
    elif case == "dynamic":
        del arrays["d"]
    elif case == "labels":
        rules["purpose"] = g.var("outcome", labels={"win": 0, "lose": 1}).allow()
    original, old_arrays = deepcopy(t), deepcopy(arrays)
    with pytest.raises(ValueError, match=reason):
        g.lower(t, arrays, bindings=links, goals=rules)
    assert original == t
    assert arrays.keys() == old_arrays.keys()
    for k in arrays:
        np.testing.assert_array_equal(arrays[k], old_arrays[k])


@pytest.mark.parametrize("prewired", [True, False])
@pytest.mark.parametrize("objective", [None, "bfe"])
def test_edge_names_infer_the_wired_observation_and_keep_explicit_roles(prewired, objective):
    t, arrays = chain(prewired=prewired)
    t.factors["likelihood"] = replace(t.factors.pop("sensor"), name="likelihood")
    t.constraints.clear()
    original = deepcopy(t)
    labels = {"lose": 0, "win": 1}
    rules = {
        "prefer": g.var("pos", labels=labels).one_of(["win"]).prefer(miss_cost=2, objective=objective),
        "effort": g.var("command").one_of([1]).penalize(nats=.2),
    }
    links = {"pos": "y", "command": {"edge": "u", "role": "action"}}
    full = {**links, "pos": {"edge": "y", "role": "predicted_observation",
                             "generator": ("likelihood", "out")}}
    expected, expected_arrays = g.lower(t, arrays, bindings=full, goals=rules)
    actual, points = g.lower(t, arrays, bindings=links, goals=rules)
    assert t == original and links["pos"] == "y"
    assert expected == actual
    assert bool(actual.constraints) == (objective is None)
    assert points.keys() == expected_arrays.keys()
    for name, value in points.items():
        np.testing.assert_array_equal(value, expected_arrays[name])


def test_short_binding_does_not_guess_among_generators_or_bypass_data_ports():
    t, arrays = chain(prewired=False)
    rules = {"want": g.var("pos").allow()}
    t.ports["prediction"] = PortSpec("prediction", "y", PortRole.DATA)
    with pytest.raises(ValueError, match="DATA"):
        g.lower(t, arrays, bindings={"pos": "y"}, goals=rules)
    del t.ports["prediction"]
    t.variables["z"] = VariableSpec("z", 2)
    t.ports["second"] = PortSpec("second", "z", PortRole.GLUE)
    t.factors["other"] = replace(t.factors["sensor"], name="other", edges={"in": "z", "out": "y"})
    with pytest.raises(ValueError, match="ambiguous generator"):
        g.lower(t, arrays, bindings={"pos": "y"}, goals=rules)
    with pytest.raises(ValueError, match="unknown planning edge"):
        g.lower(t, arrays, bindings={"pos": "missing"}, goals=rules)
