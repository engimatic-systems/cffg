"""Check finite preferences against sums over source assignments in probability space."""

from itertools import product
from math import log

import jax
import numpy as np
import pytest

from cffg import Engine, RunStatus, compile_template, goals as g, load_bundle, save_bundle
from cffg.core.ir import BlobRef, FactorSpec, PortRole, PortSpec, Template, VariableSpec


def independent(**priors):
    template = Template("independent")
    arrays = {}
    for name, p in priors.items():
        template.variables[name] = VariableSpec(name, len(p))
        template.ports[name] = PortSpec(name, name, PortRole.GOAL)
        key = f"prior_{name}"
        template.factors[key] = FactorSpec(key, "categorical", {"out": name},
                                           param_blobs={"statistic": key})
        template.blobs[key] = BlobRef(key, f"{key}.npy")
        arrays[key] = np.array(p)
    return template, arrays


def bindings(*names):
    return {n: {"edge": n, "role": "state"} for n in names}


def run(t, a, dtype):
    engine = Engine(compile_template(t, arrays=a))
    result = engine.run(engine.init_state(), 64, tol=100 * np.finfo(dtype).eps)
    state = result.require_converged()
    return float(engine.bfe(state)), engine.marginals(state)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_joint_boolean_evidence_and_separate_costs(tmp_path, dtype):
    src, a = independent(x=[.75, .25], y=[.6, .4])
    x, y = g.var("x").one_of([1]), g.var("y").one_of([1])
    either, both = g.any_of(x, y), g.all_of(x, y)
    # Two costs on the same verdict add, then normalize once: P(either) = 6/7.
    goals = {"want_either": either.prefer(miss_cost=log(2)),
             "want_either_more": either.prefer(miss_cost=log(3)),
             "avoid_both": both.penalize(nats=log(4))}
    with jax.enable_x64(dtype is np.float64):
        t, points = g.lower(src, a, bindings=bindings("x", "y"), goals=goals, dtype=dtype)
        bundle = tmp_path / "finite.cffgz"
        save_bundle(bundle, t, points)
        restored = load_bundle(bundle)
        fe, marginals = run(restored.template, restored.arrays, dtype)
    weights = np.outer(a["prior_x"], a["prior_y"]) * np.array([[1, 6], [6, 6]]) / 7
    weights *= np.array([[4, 4], [4, 1]]) / 5
    eps = 100 * np.finfo(dtype).eps
    np.testing.assert_allclose(fe, -log(weights.sum()), atol=eps, rtol=0)
    np.testing.assert_allclose(marginals["x"], weights.sum(axis=1) / weights.sum(), atol=eps)
    np.testing.assert_allclose(marginals["y"], weights.sum(axis=0) / weights.sum(), atol=eps)
    assert not t.constraints
    assert set(src.ports) == {"x", "y"}


def enumerate_lowered(t, points):
    """Direct product of serialized native factors, including every latent outcome."""
    edges = list(t.variables)
    joint = np.zeros((2, 2))
    for row in product(*(range(t.variables[e].cardinality) for e in edges)):
        assignment = dict(zip(edges, row, strict=True))
        weight = 1.
        for f in t.factors.values():
            s = {k: assignment[e] for k, e in f.edges.items()}
            arrays = {k: points[n] for k, n in f.param_blobs.items()}
            if f.type == "categorical":
                weight *= arrays["statistic"][s["out"]]
            elif f.type == "matrix_cat":
                weight *= arrays["matrix"][s["out"], s["in"]]
            elif f.type == "equality":
                weight *= len(set(s.values())) == 1
            elif f.type == "table":
                columns = [s[f"x{i}"] for i in range(len(s))]
                weight *= np.any(np.all(arrays["table"] == columns, axis=1))
            else:
                pytest.fail(f"unaccounted native factor {f.type}")
        joint[assignment["x"], assignment["y"]] += weight
    return joint


@pytest.mark.parametrize("copy_probability", [1., 0.])
def test_distinct_correlated_sources_against_exact_joint(copy_probability):
    # Each source has marginal (1/2,1/2) in both experiments.
    src, a = independent(x=[.5, .5], y=[.5, .5])
    del src.ports["x"], src.factors["prior_y"], src.blobs["prior_y"], a["prior_y"]
    p = copy_probability
    transition = np.array([[p, 1-p], [1-p, p]])
    src.factors["transition"] = FactorSpec("transition", "matrix_cat", {"in": "x", "out": "y"},
                                          param_blobs={"matrix": "B"})
    src.blobs["B"] = BlobRef("B", "B.npy")
    a["B"] = transition
    both = g.all_of(g.var("x").one_of([1]), g.var("y").one_of([1]))
    t, points = g.lower(src, a, bindings=bindings("x", "y"),
                        goals={"both": both.prefer(miss_cost=log(3))}, dtype=np.float64)
    joint = enumerate_lowered(t, points)
    expected = .5 * transition.T * np.array([[.25, .25], [.25, .75]])
    np.testing.assert_allclose(joint, expected, atol=1e-14)
    assert -log(joint.sum()) == pytest.approx(-log(.5 if p else .25))
    # The equivalent source-joint tree gives an exact public BFE reference.
    src, a = independent(xy=(.5 * transition.T).ravel())
    xy = g.var("xy")
    both = g.all_of(xy.one_of([2, 3]), xy.one_of([1, 3]))
    bfe, marginals = run(*g.lower(src, a, bindings=bindings("xy"),
                                  goals={"both": both.prefer(miss_cost=log(3))}, dtype=np.float64),
                         np.float64)
    assert bfe == pytest.approx(-log(joint.sum()), abs=1e-12)
    np.testing.assert_allclose(marginals["xy"], (expected / expected.sum()).ravel(), atol=1e-13)


@pytest.mark.parametrize("direction", ["minimize", "maximize"])
def test_affine_coordinates_normalized_over_distinct_values(direction):
    src, a = independent(x=[.25, .75], y=[.8, .2])
    b = bindings("x", "y")
    for field in b.values():
        field.update(labels={"low": 0, "high": 1}, values=[10, 12], units="m")
    x, y = g.var("x"), g.var("y")
    rule = getattr((x + y) * .5, direction)(nats_per_unit=log(3))
    t, points = g.lower(src, a, bindings=b, goals={"number": rule}, dtype=np.float64)
    fe, marginals = run(t, points, np.float64)
    scores = np.array([1., 3., 9.])
    if direction == "minimize":
        scores = scores[::-1]
    weights = np.outer(a["prior_x"], a["prior_y"]) * scores[[[0, 1], [1, 2]]] / scores.sum()
    assert fe == pytest.approx(-log(weights.sum()), abs=1e-12)
    np.testing.assert_allclose(marginals["x"], weights.sum(axis=1)/weights.sum(), atol=1e-13)


def test_hard_contradiction_missing_coordinates_and_units():
    src, a = independent(x=[.75, .25], y=[.6, .4])
    x, y = g.var("x"), g.var("y")
    b = bindings("x", "y")
    for rule, bad_binding, message in [
        (g.all_of(x.one_of([0]), x.one_of([1])).allow(), b, "empty joint support"),
        (g.any_of(x.one_of([1])).allow(objective="gfe"), b, "GFE"),
        ((x+y).minimize(nats_per_unit=1), {"x": {**b["x"], "units": "s"},
                                           "y": {**b["y"], "units": "m"}}, "incompatible units"),
        (x.maximize(nats_per_unit=1), {"x": {**b["x"], "labels": {"low": 0, "high": 1}}},
         "numeric coordinate"),
    ]:
        with pytest.raises(ValueError, match=message):
            g.lower(src, a, bindings=bad_binding, goals={"bad": rule})


def test_impossible_source_support_returns_native_infeasible():
    src, a = independent(x=[1., 0.], y=[.5, .5])
    rule = g.all_of(g.var("x").one_of([1]), g.var("y").one_of([1])).allow()
    t, points = g.lower(src, a, bindings=bindings("x", "y"), goals={"hard": rule})
    engine = Engine(compile_template(t, arrays=points))
    assert engine.run(engine.init_state(), 64).status == RunStatus.INFEASIBLE


def test_aliased_edge_and_normalized_maximize_at_large_numeric_origin():
    src, a = independent(x=[.7, .3])
    b = {"phase": {"edge": "x", "role": "state", "labels": {"rest": 0, "work": 1}},
         "cost": {"edge": "x", "role": "state", "values": [2**60, 2**60 + 1]}}
    cost = g.var("cost")
    # A categorical predicate and a numeric predicate inspect the same source draw.
    both = g.all_of(g.var("phase").one_of(["work"]), cost.at_least(2**60 + 1))
    rule = cost.maximize(nats_per_unit=1)
    t, points = g.lower(src, a, bindings=b, goals={"both": both.prefer(miss_cost=log(2)),
                                                   "maximize": rule}, dtype=np.float64)
    fe, marginal = run(t, points, np.float64)
    weights = a["prior_x"] * np.array([1, 2]) / 3 * np.array([1, np.e]) / (1 + np.e)
    assert fe == pytest.approx(-log(weights.sum()), abs=1e-12)
    np.testing.assert_allclose(marginal["x"], weights / weights.sum(), atol=1e-14)


def test_storage_and_underflow_refused_before_model_changes():
    src, a = independent(x=[.7, .3])
    for member in (False, 1.0):
        bad = g.any_of(g.var("x").one_of([member])).allow()
        with pytest.raises(ValueError, match="integer"):
            g.lower(src, a, bindings=bindings("x"), goals={"bad": bad})
    bad = g.any_of(g.var("x").one_of([1])).prefer(miss_cost=1000)
    with pytest.raises(ValueError, match="(?:support|represent|underflow)"):
        g.lower(src, a, bindings=bindings("x"), goals={"bad": bad}, dtype=np.float32)
    assert set(src.factors) == {"prior_x"}


def test_multiedge_32_by_32_outcome_support_and_normalization():
    src, a = independent(x=np.full(32, 1/32), y=np.full(32, 1/32))
    band = (g.var("x") - g.var("y")).between(-2, 2, closed="both")
    t, points = g.lower(src, a, bindings=bindings("x", "y"), goals={"close": band.allow()})
    with jax.enable_x64(False):
        fe, _ = run(t, points, np.float32)
    # Among 1024 ordered pairs, 32 are equal and 2*(31+30) differ by one or two.
    assert fe == pytest.approx(-log((32 + 2*(31 + 30)) / 32**2), abs=1e-5)


def test_projected_observation_keeps_ordinary_objective_and_protects_substitution():
    from cffg.core.ir import ConstraintKind, ConstraintSpec

    src, a = independent(x=[.25, .75])
    src.variables["y"] = VariableSpec("y", 2)
    del src.ports["x"]
    src.ports["y"] = PortSpec("y", "y", PortRole.GOAL)
    src.factors["sense"] = FactorSpec("sense", "matrix_cat", {"in": "x", "out": "y"},
                                     param_blobs={"matrix": "A"})
    src.blobs["A"] = BlobRef("A", "A.npy")
    a["A"] = np.array([[.9, .3], [.1, .7]])
    b = {"y": {"role": "predicted_observation", "edge": "y"}}
    rule = g.any_of(g.var("y").one_of([1])).prefer(miss_cost=log(3))
    t, points = g.lower(src, a, bindings=b, goals={"want": rule}, dtype=np.float64)
    assert not t.constraints
    fe, _ = run(t, points, np.float64)
    evidence = np.array([.25, .75]) @ a["A"] @ a["prior_x"]
    assert fe == pytest.approx(-log(evidence), abs=1e-12)
    src.constraints.append(ConstraintSpec(ConstraintKind.P_SUBSTITUTION, "sense",
                                          (("substituted_role", "out"),)))
    with pytest.raises(ValueError, match="P-substituted"):
        g.lower(src, a, bindings=b, goals={"want": rule})


@pytest.mark.parametrize("distance", ["quadratic", "linear", "asymmetric"])
def test_distance_likelihood_retains_a_contrast_on_a_remote_domain(distance):
    src, a = independent(x=[.7, .3])
    origin = 2**60
    b = {"x": {"edge": "x", "role": "state", "values": [origin, origin+1]}}
    point = g.var("x").near(0)
    if distance == "linear":
        goal = point.prefer(loss="linear", nats_per_unit=1)
        delta = -1.
    else:
        goal = point.prefer(sd=2**30 if distance == "quadratic" else (1., 2**30))
        delta = -(2*origin + 1) / (2*origin)
    t, arrays = g.lower(src, a, bindings=b, goals={"remote": goal}, dtype=np.float64)
    fe, _ = run(t, arrays, np.float64)
    weights = np.array([1., np.exp(delta)])
    assert fe == pytest.approx(-log(a["prior_x"] @ (weights / weights.sum())), abs=1e-12)
