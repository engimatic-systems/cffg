"""Native progress factors, terminal preferences and committed-prefix admission."""

from copy import deepcopy
from itertools import product
from math import log

import jax
import numpy as np
import pytest

from cffg import Engine, compile_template, goals as g, load_bundle, save_bundle
from cffg.core.ir import BlobRef, ConstraintKind, ConstraintSpec, FactorSpec
from cffg.core.ir import PortRole, PortSpec, Template, VariableSpec
from cffg.goals.forecast import forecast_cutoffs, lower_forecasts
from cffg.goals.timing import GoalProgress


def independent(p, name="x"):
    t = Template("ordinary")
    arrays, edges = {}, []
    for i, chance in enumerate(p):
        e = f"{name}{i}"
        edges.append(e)
        t.variables[e] = VariableSpec(e, 2)
        t.factors[e] = FactorSpec(e, "categorical", {"out": e}, param_blobs={"statistic": e})
        t.blobs[e] = BlobRef(e, f"{e}.npy")
        t.ports[e] = PortSpec(e, e, PortRole.GOAL)
        arrays[e] = np.array([1 - chance, chance])
    return t, arrays, {name: {"role": "action", "edges": edges}}


def lower(t, arrays, bindings, rule, *, progress=None, dtype=np.float64):
    goals = {"trip": rule}
    boundary = GoalProgress(goals) if progress is None else progress
    return lower_forecasts(t, arrays, bindings=bindings, goals=goals, progress=boundary, dtype=dtype)


def exact_tree(t, arrays, dtype=np.float64):
    with jax.enable_x64(dtype is np.float64):
        engine = Engine(compile_template(t, arrays=arrays), schedule="two_pass")
        state = engine.run(engine.init_state(), 64, tol=128 * np.finfo(dtype).eps).require_converged()
        return {k: np.asarray(v) for k, v in engine.marginals(state).items()}, float(engine.bfe(state))


def path_law(p, score):
    joint = np.zeros((2,) * len(p))
    for outcomes in product((0, 1), repeat=len(p)):
        mass = np.prod([q if hit else 1 - q for q, hit in zip(p, outcomes, strict=True)])
        joint[outcomes] = mass * score(outcomes)
    return joint.sum(axis=tuple(range(1, len(p)))) / joint.sum(), -log(joint.sum())


@pytest.mark.parametrize("method", ["eventually", "always", "enter_and_hold", "sample", "entry"])
def test_native_action_and_one_terminal_bfe_match_all_paths(method):
    p = [.2, .65, .4]
    t, a, b = independent(p)
    x = g.var("x").one_of([1])
    window = g.next_steps(4)
    if method in ("sample", "entry"):
        rule = x.count(by=method).at_least(2).prefer(miss_cost=log(3)).per_window(over=window)
    elif method == "enter_and_hold":
        rule = x.prefer(miss_cost=log(3)).enter_and_hold(by_step=2, over=window)
    else:
        rule = getattr(x.prefer(miss_cost=log(3)), method)(over=window)
    # An executed false at t=1 leaves three modeled successors. The deadline
    # remains absolute and the prefix includes only the executed tick.
    progress = GoalProgress({"trip": rule}, baseline={"x": 1}).advance({"x": 0})
    prefix = progress.state_dict()
    out, points = lower(t, a, b, rule, progress=progress)

    def weight(path):
        sequence = (0, *path)
        hit = {"eventually": any(sequence), "always": all(sequence),
               "enter_and_hold": all(path), "sample": sum(sequence) >= 2,
               "entry": sum(not old and new for old, new in zip(sequence, path)) >= 2}[method]
        return .75 if hit else .25

    m, energy = exact_tree(out, points)
    expected, fe = path_law(p, weight)
    np.testing.assert_allclose(m["x0"], expected, atol=2e-10)
    assert energy == pytest.approx(fe, abs=2e-10)
    assert prefix == progress.state_dict()
    assert not out.constraints
    assert len([f for k, f in out.factors.items() if k not in t.factors and f.type == "categorical"]) == 1


def test_open_or_short_horizon_prices_only_irrevocable_outcome():
    t, a, b = independent([.25])
    r = g.var("x").one_of([1])
    for rule, reason, expected in [
        (r.penalize(nats=log(4)).eventually(over=g.episode()), "open_episode", [12/13, 1/13]),
        (r.prefer(miss_cost=log(4)).always(over=g.next_steps(3)), "window_exceeds_horizon", [3/7, 4/7]),
        (r.prefer(miss_cost=log(4)).enter_and_hold(by_step=1, over=g.episode()),
         "open_episode", [3/7, 4/7]),
    ]:
        p = GoalProgress({"trip": rule})
        assert forecast_cutoffs({"trip": rule}, p, 1) == {"trip": reason}
        out, points = lower(t, a, b, rule, progress=p)
        m, _ = exact_tree(out, points)
        np.testing.assert_allclose(m["x0"], expected)
        prior, = [points[f.param_blobs["statistic"]] for k, f in out.factors.items()
                  if k not in t.factors and f.type == "categorical"]
        np.testing.assert_allclose(prior[2], 1 / (2 + .25))


def test_exact_joint_source_distinguishes_persistent_and_alternating_fair_paths():
    # Both slices have exactly [1/2,1/2] in either world. Contract the actual
    # lowered joint, including the equality on the interior first step. This
    # oracle is separate from any Bethe approximation on the resulting loop.
    t, a, b = independent([.5])
    t.variables["next"] = VariableSpec("next", 2)
    del t.ports["x0"]
    t.ports["next"] = PortSpec("next", "next", PortRole.GOAL)
    t.factors["law"] = FactorSpec("law", "matrix_cat", {"in": "x0", "out": "next"},
                                   param_blobs={"matrix": "law"})
    t.blobs["law"] = BlobRef("law", "law.npy")
    b["x"]["edges"].append("next")
    r = g.var("x").one_of([1]).allow().eventually(over=g.next_steps(2))
    for matrix, chance in [(np.eye(2), .5), (np.eye(2)[::-1], 1.)]:
        out, arrays = lower(t, {**a, "law": matrix}, b, r)
        ids = {edge: i for i, edge in enumerate(out.variables)}
        operands = []
        for f in out.factors.values():
            if f.type == "equality":
                tensor = np.zeros((2, 2, 2))
                tensor[0, 0, 0] = tensor[1, 1, 1] = 1
                roles = ("a", "b", "c")
            else:
                roles = {"categorical": ("out",), "matrix_cat": ("out", "in"),
                         "transition_mixture": ("selector", "out", "in")}[f.type]
                tensor = arrays[next(iter(f.param_blobs.values()))]
            operands.extend((tensor, [ids[f.edges[k]] for k in roles]))
        assert np.einsum(*operands, [], optimize="greedy") == pytest.approx(chance)


def test_joint_labelled_predicates_and_sparse_hard_goal_survive_bundle(tmp_path):
    t, a, b = independent([.5])
    other, aa, bb = independent([.25], name="y")
    for field in ("variables", "ports", "blobs", "factors"):
        getattr(t, field).update(getattr(other, field))
    b["x"]["labels"] = {"off": 0, "on": 1}
    both = g.all_of(g.var("x").one_of(["on"]), g.var("y").one_of([1]))
    rule = both.allow().eventually(over=g.next_steps(1))
    source = deepcopy(t)
    out, points = lower(t, a | aa, b | bb, rule, dtype=np.float32)
    path = tmp_path / "monitor.cffgz"
    save_bundle(path, out, points)
    restored = load_bundle(path)
    m, energy = exact_tree(restored.template, restored.arrays, dtype=np.float32)
    np.testing.assert_allclose(m["x0"], [0, 1], atol=1e-6)
    assert energy == pytest.approx(-log(.125), abs=2e-5)
    assert t == source
    disjunction = g.any_of(g.var("x").one_of(["on"]), g.var("y").one_of([1]))
    rule = disjunction.allow().eventually(over=g.next_steps(1))
    out, points = lower(t, a | aa, b | bb, rule, dtype=np.float32)
    m, energy = exact_tree(out, points, dtype=np.float32)
    np.testing.assert_allclose(m["x0"], [.2, .8], atol=2e-6)
    assert energy == pytest.approx(-log(.625), abs=2e-5)


def test_count_minimize_charged_once_and_unknown_boundaries_refused():
    t, a, b = independent([.5, .5])
    event = g.var("x").one_of([1])
    count = event.count(by="sample").minimize(nats_per_unit=log(2)).per_window(over=g.next_steps(2))
    out, arrays = lower(t, a, b, count)
    m, energy = exact_tree(out, arrays)
    ref, fe = path_law([.5, .5], lambda path: .5**sum(path) / 1.75)
    np.testing.assert_allclose(m["x0"], ref)
    assert energy == pytest.approx(fe)
    rule = event.count(by="entry").at_least(2).allow().per_window(over=g.next_steps(3))
    p = GoalProgress({"trip": rule}, baseline={"x": 0}).advance({})
    with pytest.raises(ValueError, match="forecast.joint.*uncertain committed progress"):
        lower(t, a, b, rule, progress=p)
    p = p.close()
    finished, _ = lower(t, a, b, rule, progress=p)
    assert finished == t


def test_source_ownership_binding_and_goal_fail_before_editing_model():
    t, a, b = independent([.5])
    x = g.var("x", labels={"off": 0, "on": 1})
    event = x.one_of(["on"]).allow().always(over=g.next_steps(1))
    with pytest.raises(ValueError, match="forecast.joint.*no registered GFE"):
        lower(t, a, b, x.one_of(["off"]).allow(objective="gfe").always(over=g.next_steps(1)))
    with pytest.raises(ValueError, match="label maps disagree"):
        lower(t, a, {"x": dict(b["x"], labels={"on": 0, "off": 1})}, event)
    bad = g.var("x").one_of([7]).allow().always(over=g.next_steps(1))
    with pytest.raises(ValueError, match="out of range"):
        lower(t, a, b, bad)
    t.ports["x0"] = PortSpec("x0", "x0", PortRole.DATA)
    with pytest.raises(ValueError, match="slice 1.*DATA"):
        lower(t, a, b, event)
    del t.ports["x0"]
    t.variables["y"] = VariableSpec("y", 2)
    t.factors["sensor"] = FactorSpec("sensor", "matrix_cat", {"in": "x0", "out": "y"},
                                     param_blobs={"matrix": "sensor"})
    t.blobs["sensor"] = BlobRef("sensor", "sensor.npy")
    t.ports["y"] = PortSpec("y", "y", PortRole.GOAL)
    t.constraints.append(ConstraintSpec(ConstraintKind.P_SUBSTITUTION, "sensor",
                                        (("substituted_role", "out"),)))
    with pytest.raises(ValueError, match="substituted output"):
        lower(t, a | {"sensor": np.eye(2)}, {"x": {"role": "predicted_observation", "edges": ["y"]}}, event)


def test_low_count_threshold_saturates_on_long_horizon():
    t, a, b = independent([.5] * 96)
    c = g.var("x").one_of([1]).count(by="entry").at_least(2).allow().per_window(over=g.next_steps(96))
    out, arrays = lower(t, a, b, c)
    widths = [v.cardinality for v in out.variables.values()]
    assert max(widths) <= 5
    assert sum(arr.nbytes for arr in arrays.values()) < 100_000


def test_stale_declaration_and_unmodelled_open_count_grade():
    t, a, b = independent([.5])
    event = g.var("x").one_of([1])
    future = event.allow().eventually(over=g.episode())
    stale = GoalProgress({"trip": event.allow().always(over=g.episode())})
    with pytest.raises(ValueError, match="different goal declaration"):
        lower(t, a, b, future, progress=stale)
    # Every candidate count can still change. The only realized output is the
    # neutral pending score; an unreachable grade must not lose device support.
    rule = event.count().maximize(nats_per_unit=1000).per_window(over=g.episode())
    out, arrays = lower(t, a, b, rule)
    m, energy = exact_tree(out, arrays)
    np.testing.assert_allclose(m["x0"], [.5, .5])
    assert energy == pytest.approx(0, abs=1e-10)


def test_one_step_lookahead_retains_exact_count_cuts_beyond_float_range():
    t, a, b = independent([.5])
    n = 1 << 2048
    count = g.var("x").one_of([1]).count()
    for region_rule in (count.at_least(n).prefer(miss_cost=log(3)),
                        count.at_most(n - 1).penalize(nats=log(3))):
        rule = region_rule.per_window(over=g.next_steps(n))
        out, points = lower(t, a, b, rule)
        m, energy = exact_tree(out, points)
        # With only n-1 ticks left, a first miss decides both predicates.
        # A first hit leaves either predicate pending, at zero log weight.
        np.testing.assert_allclose(m["x0"], [.25, .75])
        assert energy == pytest.approx(-log(2 / 7))
        assert max(v.cardinality for v in out.variables.values()) == 3


@pytest.mark.parametrize("method", ["eventually", "always", "enter_and_hold", "sample", "entry", "grade"])
def test_split_window_costs_share_terminal_normalization_and_exact_tree(method):
    p = [.25, .50]
    t, a, b = independent(p)
    w = g.next_steps(2)

    def declare(cost):
        region = g.var("x").one_of([1])
        if method == "grade":
            return region.count().minimize(nats_per_unit=cost).per_window(over=w)
        if method in ("sample", "entry"):
            return region.count(by=method).at_least(1).prefer(miss_cost=cost).per_window(over=w)
        if method == "enter_and_hold":
            return region.prefer(miss_cost=cost).enter_and_hold(by_step=2, over=w)
        return getattr(region.prefer(miss_cost=cost), method)(over=w)

    def native(goals):
        progress = GoalProgress(goals, baseline={"x": 0})
        out, points = lower_forecasts(t, a, bindings=b, goals=goals, progress=progress,
                                      dtype=np.float64)
        owners = [f for k, f in out.factors.items() if k not in t.factors and f.type == "categorical"]
        assert len(owners) == 1
        return exact_tree(out, points)

    split = {"first": declare(1), "second": declare(2)}
    m, fe = native(split)
    single, combined_fe = native({"combined": declare(3)})
    weights = np.exp(-3 * np.arange(3)) if method == "grade" else np.exp([-3., 0.])
    weights /= weights.sum()

    def score(path):
        if method == "grade":
            return weights[sum(path)]
        if method == "always":
            hit = all(path)
        elif method == "enter_and_hold":
            hit = path[-1] == 1
        else:
            hit = any(path)
        return weights[int(hit)]

    expected_q, expected_fe = path_law(p, score)
    np.testing.assert_allclose(m["x0"], single["x0"], atol=1e-12)
    np.testing.assert_allclose(m["x0"], expected_q, atol=1e-10)
    assert fe == pytest.approx(combined_fe, abs=1e-12)
    assert fe == pytest.approx(expected_fe, abs=1e-10)
    # Each declaration keeps its own executed cost at the end of the window.
    feedback = {"x": int(method == "grade")}
    records = GoalProgress(split, baseline={"x": 0}).advance(feedback).advance(feedback).records
    scale = 2 if method == "grade" else 1
    assert [records[name]["log_weight"] for name in split] == [-scale, -2 * scale]


def test_shared_count_preserves_each_identifiable_cost_on_a_partial_window():
    t, a, b = independent([.5])
    count = g.var("x").one_of([1]).count()
    window = g.next_steps(2)
    goals = {"distance": count.near(.5).prefer(sd=1).per_window(over=window),
             "amount": count.maximize(nats_per_unit=1).per_window(over=window)}
    out, points = lower_forecasts(t, a, bindings=b, goals=goals, progress=GoalProgress(goals),
                                  dtype=np.float64)
    # After a miss, final count 0 or 1 has the same quadratic cost 1/8.
    # After a hit that cost is pending. The amount is pending on either path.
    q, fe = exact_tree(out, points)
    expected = np.exp([-.125, 0.])
    np.testing.assert_allclose(q["x0"], expected / expected.sum())
    assert fe == pytest.approx(log(2))


def test_equal_bound_predicates_with_different_entry_baselines_keep_separate_verdicts():
    t, a, b = independent([.4])
    b["alias"] = b["x"]
    goals = {k: g.var(k).one_of([1]).count(by="entry").at_least(1).prefer(miss_cost=log(2))
             .per_window(over=g.next_steps(1)) for k in b}

    def forecast(baseline):
        return lower_forecasts(t, a, bindings=b, goals=goals, dtype=np.float64,
                               progress=GoalProgress(goals, baseline=baseline))

    shared, _ = forecast({"x": 0, "alias": 0})
    separate, points = forecast({"x": 0, "alias": 1})
    def owners(template):
        return sum(f.type == "categorical" for k, f in template.factors.items() if k not in t.factors)

    assert owners(shared) == 1
    assert owners(separate) == 2
    # The alias always misses. Its factor contributes 1/3 to the evidence.
    q, fe = exact_tree(separate, points)
    np.testing.assert_allclose(q["x0"], [3/7, 4/7])
    assert fe == pytest.approx(-log(1.4 / 9))
