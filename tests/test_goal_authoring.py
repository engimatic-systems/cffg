"""Categorical sample authoring and its contract with a graph-bound domain."""

from dataclasses import FrozenInstanceError
from math import log
import subprocess
import sys

import numpy as np
import pytest

from cffg import goals as g
from cffg.core import GoalSpec


def test_public_authoring_and_probability_export_without_jax():
    subprocess.run([sys.executable, "-c", """
import sys
import importlib.abc

class NoRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'jax', 'jaxlib', 'equinox'}:
            raise AssertionError(fullname)

sys.meta_path.insert(0, NoRuntime())
import cffg
assert 'goals' in dir(cffg)
g = cffg.goals
from cffg import goals
assert g is goals
rule = g.var('sensor', labels={'yes': 1, 'no': 0}).allow(objective='gfe')
assert isinstance(rule, g.CategoricalRule)
assert rule.name == 'sensor' and rule.objective == 'gfe'
assert rule.probabilities().tolist() == [0.5, 0.5]
assert callable(g.lower)
assert 'cffg.goals.lowering' not in sys.modules
"""], check=True)


def test_membership_and_fixed_costs_have_opposite_charge_events():
    labels = {("ch", 8): 2, -19: 0, "go home": 1}
    mode = g.var("robot/1/mode", labels=labels)
    region = mode.one_of(["go home", -19, -19])
    np.testing.assert_array_equal(mode.allow().probabilities(), np.full(3, 1 / 3, np.float32))
    np.testing.assert_array_equal(region.allow().probabilities(), [0.5, 0.5, 0])
    miss = region.prefer(miss_cost=log(4), objective="gfe")
    hit = region.penalize(nats=log(4), objective="bfe")
    np.testing.assert_allclose(miss.probabilities(dtype="float64"), np.array([4, 4, 1]) / 9)
    np.testing.assert_allclose(hit.probabilities(dtype=np.float64), np.array([1, 1, 4]) / 6)
    assert (miss.name, miss.objective, hit.objective) == ("robot/1/mode", "gfe", "bfe")
    assert mode.allow().objective is None
    assert region.penalize(nats=np.uint8(3))._utilities_for_domain(3) == (-3, -3, 0)


def test_utilities_in_stored_order_preserve_one_nat_between_large_integers():
    base = 2**60
    labels = {"moving": 2, "idle": 0, "docked": 1}
    spec = g.var("mode", labels=labels).prefer_values(
        {"docked": base + 1, "idle": float(base)}, otherwise=-np.inf
    )
    raw = spec._utilities_for_domain(3, labels=dict(reversed(labels.items())))
    assert raw == (float(base), base + 1, -np.inf) and type(raw[1]) is int
    for dtype in (np.float32, np.float64):
        reference = GoalSpec.from_utilities([0, 1, -np.inf]).probabilities(dtype)
        np.testing.assert_array_equal(spec.probabilities(dtype=dtype), reference)
        assert spec.probabilities(dtype=dtype).dtype == dtype


def test_domain_can_be_resolved_at_binding_time():
    rule = g.var("mode").one_of([8]).allow()
    with pytest.raises(ValueError, match="label map|coordinates"):
        rule.probabilities()
    assert rule._utilities_for_domain(2, labels={8: 0, 7: 1}) == (0, -np.inf)
    assert rule._utilities_for_domain(9) == (-np.inf,) * 8 + (0,)
    with pytest.raises(ValueError, match="out of range"):
        rule._utilities_for_domain(8)
    rule = g.var("mode", labels={"a": 0, "b": 1}).one_of(["b"]).allow()
    with pytest.raises(ValueError, match="disagree"):
        rule._utilities_for_domain(2, labels={"a": 1, "b": 0})
    with pytest.raises(ValueError, match="cardinality"):
        rule._utilities_for_domain(3)
    with pytest.raises(ValueError, match="integer"):
        g.var("mode").one_of([True]).allow()._utilities_for_domain(2)


def test_rules_snapshot_input_maps_members_and_coordinates():
    labels = {"b": 0, "a": 1}
    members = ["b"]
    utilities = {"a": 9}
    coords = np.array([10, 9])
    mode = g.var("mode", labels=labels)
    region = mode.one_of(iter(members))
    values_rule = mode.prefer_values(utilities, otherwise=3)
    bands_rule = mode.prefer_bands(coords, cuts=[10], utilities=[-1, 1])
    labels.clear()
    members.clear()
    utilities.clear()
    coords[:] = 0
    assert region.allow()._utilities_for_domain(2) == (0, -np.inf)
    assert values_rule._utilities_for_domain(2) == (3, 9)
    assert bands_rule._utilities_for_domain(2) == (1, -1)
    with pytest.raises(FrozenInstanceError):
        values_rule.objective = "gfe"
    exported = values_rule.probabilities()
    exported[:] = 1
    assert exported.tolist() != values_rule.probabilities().tolist()


def test_repeated_band_coordinates_preserve_sparse_float32_support_at_scale():
    base = 2**60
    coordinates = [base + 1, base, base + 2, base + 1] * 1024
    rule = g.var("sample").prefer_bands(
        coordinates, cuts=[base + 1, base + 2], utilities=[-np.inf, 0, log(2)]
    )
    expected = np.tile([1 / 4096, 0, 2 / 4096, 1 / 4096], 1024)
    p = rule.probabilities()
    assert p.dtype == np.float32
    np.testing.assert_array_equal(p, expected)
    with pytest.raises(ValueError, match="cardinality"):
        rule._utilities_for_domain(4095)


def test_finite_rare_goal_is_refused_if_subnormal_or_zero_in_target_dtype():
    mode = g.var("mode", labels={"rare": 0, "common": 1, "impossible": 2})
    for rare in (-88, -150):
        rule = mode.prefer_values({"rare": rare, "common": 0}, otherwise=-np.inf)
        with pytest.raises(ValueError, match="support"):
            rule.probabilities(dtype=np.float32)
        p = rule.probabilities(dtype=np.float64)
        np.testing.assert_allclose(p, [np.exp(rare), 1, 0], atol=0)
    with pytest.raises(ValueError, match="float32 or float64"):
        mode.allow().probabilities(dtype=np.float16)


def test_invalid_declarations_fail_before_graph_execution():
    for labels in ({}, {"a": 0, "b": 0}, {"a": 0, "b": 2}, {"a": False}, ["a"]):
        with pytest.raises(ValueError):
            g.var("mode", labels=labels)
    mode = g.var("mode", labels={"x": 0})
    with pytest.raises(ValueError, match="unknown label"):
        mode.one_of(["unknown"]).allow()
    with pytest.raises(ValueError, match="member"):
        mode.one_of([])
    with pytest.raises(ValueError, match="finite utility"):
        mode.prefer_values({"x": -np.inf}, otherwise=0)
    with pytest.raises(ValueError, match="finite utility"):
        g.var("mode").prefer_values({}, otherwise=-np.inf)
    with pytest.raises(ValueError, match="cardinality"):
        mode.prefer_bands([1, 2], cuts=[], utilities=[0])
    with pytest.raises(ValueError, match="objective"):
        mode.allow(objective="GFE")
    for cost in (-1, np.inf, -np.inf, np.nan, True):
        with pytest.raises(ValueError):
            mode.one_of(["x"]).prefer(miss_cost=cost)
        with pytest.raises(ValueError):
            mode.one_of(["x"]).penalize(nats=cost)
