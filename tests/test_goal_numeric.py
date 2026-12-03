"""Sample-level truth and scores, independent of graph normalization."""
from dataclasses import FrozenInstanceError
import math
import subprocess
import sys

import numpy as np
import pytest

from cffg import goals as g


def test_band_scores_share_the_open_boundary_but_not_its_truth():
    x = g.var("temperature")
    for closed, expected in (("left", (True, False)), ("right", (False, True)),
                             ("both", (True, True)), ("neither", (False, False))):
        band = x.between(18, 22, closed=closed)
        assert tuple(band.truth({"temperature": v}) for v in (18, 22)) == expected
        assert band.prefer(sd=2).log_weight({"temperature": 22}) == 0
    band = x.between(18, 22)
    for region in (band, x.at_least(18), x.at_most(22)):
        assert region.truth({}) is None and region.allow().log_weight({}) is None
    row = {"temperature": 22}
    assert band.allow().log_weight(row) == -math.inf
    assert band.prefer(miss_cost=3).log_weight(row) == -3
    assert band.penalize(nats=3).log_weight(row) == 0
    assert band.penalize(nats=3).log_weight({"temperature": 20}) == -3
    assert x.at_least(22).truth(row) and x.at_most(22).truth(row)
    assert x.between(22, 22, closed="both").truth(row)
    assert x.between(-math.inf, math.inf).truth(row)


def test_affine_projection_matches_matrices_and_host_scores():
    flow, inlet, outlet = (g.var(n) for n in ("flow", "inlet", "outlet"))
    expression = g.vector(2 * flow[0] + inlet - outlet + 1, -flow[1] + 3)
    point = expression.near([2, 5])
    covariance = np.array([[4, 1], [1, 2]], dtype=np.float32)
    rule = point.prefer(cov=covariance, objective="bfe")
    covariance[:] = 9
    sample = {"flow": np.array([2, -1], np.float32), "inlet": 3, "outlet": 1}
    assert expression.sample_values(sample) == (7, 4)
    coefficients, intercept = expression.affine({"flow": 2, "inlet": 1, "outlet": 1})
    np.testing.assert_array_equal(coefficients["flow"], [[2, 0], [0, -1]])
    np.testing.assert_array_equal(coefficients["inlet"], [[1], [0]])
    np.testing.assert_array_equal(coefficients["outlet"], [[-1], [0]])
    np.testing.assert_array_equal(intercept, [1, 3])
    # d=(5,-1), inverse covariance = [[2,-1],[-1,4]] / 7.
    assert rule.log_weight(sample) == pytest.approx(-64 / 14)
    assert rule.log_weight({"flow": [2, None], "inlet": 3, "outlet": 1}) is None
    assert point.truth({"flow": [2, None], "inlet": 3, "outlet": 1}) is False
    assert (rule.names, rule.objective) == (("flow", "inlet", "outlet"), "bfe")
    with pytest.raises(FrozenInstanceError):
        rule.parameter = 0


def test_numeric_distances_and_signed_utilities_in_nats():
    x = g.var("x")
    band = x.between(18, 22)
    for sample, score in ((17, -.5), (26, -.5), (18, 0), (22, 0)):
        assert band.prefer(sd=(1, 4)).log_weight({"x": sample}) == score
    assert x.at_least(30).prefer(loss="linear", nats_per_unit=.1).log_weight({"x": 25}) == -.5
    assert x.near(3).prefer(sd=2).log_weight({"x": -1}) == -2
    assert x.minimize(nats_per_unit=.2).log_weight({"x": -5}) == 1
    assert x.maximize(nats_per_unit=.2).log_weight({"x": -5}) == -1
    region = g.any_of(x.between(0, 1), x.at_least(4))
    assert region.prefer(sd=2).log_weight({"x": 3}) == -.125
    assert region.prefer(sd=2).log_weight({"x": 1}) == 0
    assert region.allow().log_weight({"x": 1}) == -math.inf


def test_same_tick_joint_truth_partial_readings_and_timing_eligibility():
    dock = g.var("mode", labels={"moving": 0, "docked": 1}).one_of(["docked"])
    ready = g.var("charge").at_least(80)
    both, either = g.all_of(dock, ready), g.any_of(dock, ready)
    assert both.truth({"mode": "moving"}) is False and either.truth({"mode": "moving"}) is None
    assert either.truth({"mode": "docked"}) is True and both.truth({"mode": "docked"}) is None
    assert both.prefer(miss_cost=3).log_weight({"mode": "moving", "charge": 0}) == -3
    assert both.penalize(nats=3).log_weight({"mode": "docked", "charge": 80}) == -3
    assert dock.allow().truth_scores == (0, -math.inf)
    assert dock.prefer(miss_cost=2).truth_scores == (0, -2)
    assert dock.penalize(nats=2).truth_scores == (-2, 0)
    assert dock.penalize(nats=0).log_weight({}) == 0
    assert g.var("grade", labels={"pass": 0}).prefer_values({"pass": 4}, otherwise=0).log_weight({}) == 4
    assert g.var("any").allow().log_weight({}) == 0
    assert g.var("any").allow().region.truth({}) is True
    assert both.allow().always(over=g.episode()).rule.region is both
    with pytest.raises(ValueError):
        ready.prefer(sd=1).always(over=g.episode())
    for region in (both, either, g.any_of(ready, g.var("other").near(2))):
        with pytest.raises(ValueError, match="distance"):
            region.prefer(sd=1)


def test_delta_uses_immediately_previous_reading_and_keeps_integer_differences():
    x = g.var("x")
    v = 2**60
    change = x.delta().near(1)
    assert change.truth({"x": v + 1}, previous={"x": v})
    assert change.truth({"x": v + 1}) is None
    assert change.truth({"x": v + 1}, previous={"x": None}) is None
    assert x.between(v, v + 1).truth({"x": v + 1}) is False
    assert g.vector(x.delta(), x).sample_values({"x": 42}) == (None, 42)
    with pytest.raises(ValueError, match="previous|single-slice"):
        x.delta().affine({"x": 1})
    with pytest.raises(ValueError, match="previous"):
        (x.delta() + 1).delta()
    with pytest.raises(ValueError, match="single-slice"):
        g.vector(x.delta(), x).affine({"x": 1})


def test_large_affine_origin_keeps_half_unit_distance_and_exact_export():
    x = g.var("x")
    base = 2**60
    expr = x + base + .5
    matrices, offset = expr.affine({"x": 1}, exact=True)
    assert 2 * offset[0] == 2 * base + 1 and matrices["x"][0, 0] == 1
    goal = expr.near(base + 1).prefer(sd=.25)
    assert goal.log_weight({"x": .5}) == 0
    assert goal.log_weight({"x": 0.0}) == -2
    assert not goal.region.truth({"x": 0.0})
    # Scalar division before squaring keeps the finite cost at opposite extreme means.
    assert x.near(-1e308).prefer(sd=1e308).log_weight({"x": 1e308}) == -2
    point = x.near((-1e308, 0))
    assert point.prefer(sd=1e308).log_weight({"x": (1e308, 0)}) == -2
    tiny = point.prefer(loss="linear", nats_per_unit=1e-308)
    assert tiny.log_weight({"x": (1e308, 0)}) == pytest.approx(-2)


def test_large_vector_projection_and_unresolved_covariance():
    d = 4096
    x = g.var("x")
    v = np.arange(d, dtype=np.float32)
    projection = x[d-1] - x[0]
    a, offset = projection.affine({"x": d})
    assert a["x"].shape == (1, d) and np.count_nonzero(a["x"]) == 2
    assert (a["x"] @ v + offset).item() == projection.sample_values({"x": v})[0] == d - 1
    target = x.near((0, 0))
    for invalid in ([[1, 1], [1, 1]], [[1, 2], [2, 1]], [[1, 0], [1, 1]],
                    [[1, np.nan], [np.nan, 1]], [[1, 0, 0], [0, 1, 0]]):
        with pytest.raises(ValueError, match="covariance"):
            target.prefer(cov=invalid)
    c = np.array([[1, np.nextafter(np.float32(1), np.float32(0))],
                  [np.nextafter(np.float32(1), np.float32(0)), 1]], dtype=np.float32)
    with pytest.raises(ValueError, match="input precision"):
        target.prefer(cov=c)
    assert target.prefer(cov=[[1e-24, 0], [0, 1e24]]).log_weight({"x": (1e-12, 1e12)}) == pytest.approx(-1)


def test_invalid_numeric_forms_and_dimensions():
    x = g.var("x")
    for lo, hi, closed in ((2, 1, "both"), (2, 2, "left"), (np.nan, 1, "left"),
                            (-math.inf, -math.inf, "both"), (0, 1, "middle")):
        with pytest.raises(ValueError):
            x.between(lo, hi, closed=closed)
    for args in ({}, {"sd": 0}, {"cov": [[1]]}, {"miss_cost": -1}, {"sd": 1, "miss_cost": 1},
                 {"sd": (1, 2, 3)}, {"sd": (1, np.inf)}, {"nats_per_unit": 1},
                 {"loss": "linear"}, {"loss": "mystery", "nats_per_unit": 1}):
        with pytest.raises(ValueError):
            x.near(1).prefer(**args)
    with pytest.raises(ValueError):
        x.near(1).prefer(sd=1, objective="wrong")
    with pytest.raises(ValueError):
        (x * x)
    with pytest.raises(ValueError):
        x[-1]
    with pytest.raises(ValueError, match="index"):
        x[2].affine({"x": 2})
    with pytest.raises(ValueError, match="dimension"):
        (x + g.var("y")).sample_values({"x": [1, 2], "y": 1})
    with pytest.raises(ValueError, match="scalar"):
        x.at_most(1).allow().log_weight({"x": [0, 1]})
    with pytest.raises(ValueError):
        x.minimize(nats_per_unit=1).log_weight({"x": np.inf})


def test_host_numeric_api_has_no_jax_import():
    subprocess.run([sys.executable, "-c", """
import sys
sys.modules['jax'] = None
sys.modules['equinox'] = None
from cffg import goals as g
rule = g.vector(g.var('x')[0], g.var('y')).near([1, 2]).prefer(cov=[[1,0],[0,4]])
assert abs(rule.log_weight({'x':[2], 'y':4}) + 1) < 1e-14
"""], check=True)

def test_binding_units_follow_the_actual_affine_coordinates_and_count_source():
    from cffg.goals.numeric import validate_numeric_units

    x, pos, temp = map(g.var, ("x", "pos", "temp"))
    fields = {"x": {"units": ("m", "K"), "dim": 2}, "pos": {"units": "m", "dim": 1},
              "temp": {"units": "K"}}
    rule = (2 * x[0] - pos + 1).delta().at_most(3).allow()
    validate_numeric_units(rule, fields)
    validate_numeric_units(x[1].near(8).prefer(sd=2), fields)
    count = (x[0] + temp).at_least(2).count().at_least(3).allow().per_window(over=g.episode())
    with pytest.raises(ValueError, match="incompatible units"):
        validate_numeric_units(count, fields)
    validate_numeric_units(count, {"x": fields["x"]})
    with pytest.raises(ValueError, match="unit count"):
        validate_numeric_units(rule, {"x": {"units": ["m"], "dim": 2}})
    vector = g.vector(pos, temp).near([1, 2])
    validate_numeric_units(vector.prefer(cov=[[3, 1], [1, 2]]), fields)
    with pytest.raises(ValueError, match="incompatible units"):
        validate_numeric_units(vector.prefer(sd=1), fields)

def test_repeated_missing_labels_are_completed_consistently_in_nested_boolean_rules():
    import itertools

    a = g.var("a", labels={"red": 0, "green": 1})
    b = g.var("b", labels={"off": 0, "on": 1})
    red, green = a.one_of(["red"]), a.one_of(["green"])
    off, on = b.one_of(["off"]), b.one_of(["on"])
    assert a.one_of(["green", "red"]).truth({}) is True
    assert g.any_of(red, green).truth({}) is True
    assert g.all_of(red, green).truth({}) is False
    equal = g.any_of(g.all_of(red, off), g.all_of(green, on))
    unequal = g.any_of(g.all_of(red, on), g.all_of(green, off))
    for region in (equal, unequal, g.any_of(equal, unequal), g.all_of(equal, unequal)):
        for a_value, b_value in itertools.product((None, "red", "green"), (None, "off", "on")):
            observed = {"a": a_value, "b": b_value}
            values = {region.truth({"a": i, "b": j}) for i, j in itertools.product(
                (a_value,) if a_value else ("red", "green"),
                (b_value,) if b_value else ("off", "on"))}
            expected = values.pop() if len(values) == 1 else None
            assert region.truth(observed) is expected
    with pytest.raises(ValueError, match="conflicting label maps"):
        g.any_of(red, g.var("a", labels={"red": 1, "green": 0}).one_of(["red"]))
    x = g.var("raw")
    assert g.any_of(x.at_most(0), x.at_least(0)).truth({}) is True


def test_unknown_boolean_categories_skip_irrelevant_axes():
    # A Cartesian product would require 1024**12 completions.
    domains = {n: i for i, n in enumerate(range(1024))}
    fields = [g.var(f"x{i}", labels=domains) for i in range(12)]
    covered = [g.any_of(v.one_of(range(512)), v.one_of(range(512, 1024))) for v in fields]
    assert g.all_of(*covered).truth({}) is True

def test_binding_supplies_domain_for_partial_verdicts_and_scoped_count():
    from cffg.goals.authoring import specialize_domains

    a = g.var("a")
    region = g.any_of(a.one_of(["x"]), a.one_of(["y"]))
    monitor = region.count().at_least(2).allow().per_window(over=g.episode())
    assert region.truth({}) is None
    fixed = specialize_domains(monitor, {"a": {"labels": {"y": 1, "x": 0}}})
    assert fixed.count.region.truth({}) is True
    assert monitor.count.region.truth({}) is None
    gap = g.all_of(a.one_of([0]), a.one_of([1])).allow()
    assert specialize_domains(gap, {}, {"a": ("discrete", 2)}).log_weight({}) == -math.inf
    with pytest.raises(ValueError, match="integer"):
        specialize_domains(a.one_of([True]).allow(), {}, {"a": ("discrete", 2)})
    with pytest.raises(ValueError, match="unknown label"):
        specialize_domains(monitor, {"a": {"labels": {"x": 0, "z": 1}}})

def test_missing_named_scalar_resolves_joint_intervals_points_and_real_endpoint_gaps():
    x = g.var("x")
    assert x.at_most(math.inf).truth({}) is True
    assert g.all_of(x.between(-2, 0), x.between(0, 2)).truth({}) is False
    assert g.all_of(x.between(-2, 0, closed="both"), x.near(0)).truth({}) is None
    assert g.all_of(x.between(-2, 0), x.near(0)).truth({"x": [None]}) is False
    negative = x.between(-math.inf, 0)
    positive = x.between(0, math.inf, closed="neither")
    assert g.any_of(negative, positive).truth({}) is None
    assert g.any_of(negative, positive, x.near(0)).truth({}) is True
    assert g.any_of(negative, x.near(0)).truth({"x": 1}) is False

    for lo, hi in ((1., np.nextafter(1., 2.)), (2**80, 2**80 + 1)):
        inside = x.between(lo, hi, closed="neither")
        outside = g.any_of(x.at_most(lo), x.at_least(hi))
        assert outside.truth({}) is None  # Real points lie strictly between the two cuts.
        assert g.any_of(inside, outside).truth({}) is True
        assert g.all_of(inside, outside).truth({}) is False


def test_joint_scalar_partition_preserves_partial_feedback_and_affine_unknowns():
    import itertools
    x, y = g.var("x"), g.var("y")
    label = g.var("mode", labels={"A": 0, "B": 1})
    low = x.at_most(0)
    high = x.between(0, math.inf, closed="neither")
    a, b = label.one_of(["A"]), label.one_of(["B"])
    match = g.any_of(g.all_of(low, a), g.all_of(high, b))
    different = g.any_of(g.all_of(low, b), g.all_of(high, a))
    for rule in (match, g.any_of(match, different), g.all_of(match, different)):
        for v, m in itertools.product((None, 0, 1), (None, "A", "B")):
            complete = {
                rule.truth({"x": i, "mode": j})
                for i in ((-1, 0, 1) if v is None else (v,))
                for j in (("A", "B") if m is None else (m,))
            }
            assert rule.truth({"x": v, "mode": m}) is (complete.pop() if len(complete) == 1 else None)
    assert g.any_of(low, y.at_least(0)).truth({}) is None
    for expr in ((x - y), x.delta(), x[0]):
        assert g.any_of(expr.at_least(0), expr.at_most(0)).truth({}) is None
    assert x.delta().at_most(math.inf).truth({"x": 5}) is None
    # A known whole-domain union can still decide a larger, partly unsupported formula.
    assert g.any_of(low, high, (x-y).near(2)).truth({}) is True
