"""Public D12 compositions and independent, literal path integrals."""

from dataclasses import replace
from itertools import product

import jax
import numpy as np
import pytest
from scipy.special import expit, roots_hermitenorm

from cffg import Engine, Learnables, RollingAgent, RunStatus
from cffg.core import (
    CarrySpec, ClockSpec, Component, ConstraintKind, ConstraintSpec, EventSource,
    LearnableSpec, PortRole, PortSpec, Rate, Template, TickCursor, VariableSpec, validate,
)
from cffg.core.compose import bond, merge, scoped
from cffg.core.serialize import from_json, to_json
from cffg.kernels import conj
from test_multiparent_gaussian import factor


def equality(t, a, name, *edges):
    factor(t, a, name, "equality", dict(zip("abc", edges, strict=True)))


def chain(length=1, *, bank=(2., -2.), mass=(.5, .5), variances=(1., 1.),
          lines=((0., 0.), (0., 0.)), shift=0.):
    t, a = Template("recurrent"), {}

    def wire(name, *, discrete=False, port=None):
        t.variables[name] = VariableSpec(name, 2) if discrete else VariableSpec(name, dim=1)
        if port:
            t.ports[name] = PortSpec(name, name, port)
        return name

    z, x = wire("z", discrete=True), wire("x", port=None if bank else PortRole.GLUE)
    factor(t, a, "mode", "categorical", {"out": z}, statistic=mass)
    if bank:
        selector = wire("index", discrete=True)
        prior = wire("source", discrete=True)
        equality(t, a, "labels", z, selector, prior)
        z = prior
        factor(t, a, "bank", "gaussian_mixture", {"out": x, "selector": selector},
               mean=np.asarray(bank)[:, None], cov=np.asarray(variances)[:, None, None])
    for i in range(length):
        first = wire(f"input{i}")
        drive = wire(f"drive{i}")
        equality(t, a, f"continuous{i}", x, first, drive)
        dest = wire(f"dest{i}", discrete=True)
        gate = f"gate{i}"
        factor(t, a, gate, "recurrence_link", {"in": z, "out": dest, "drive": drive},
               weights=np.array(lines)[:, :1, None], offsets=np.array(lines)[:, 1:])
        t.constraints.append(ConstraintSpec(ConstraintKind.HYBRID, gate))
        selector, z = wire(f"sel{i}", discrete=True), wire(f"label{i}", discrete=True)
        equality(t, a, f"categorical{i}", dest, selector, z)
        x = wire(f"next{i}")
        factor(t, a, f"motion{i}", "gaussian_mixture_linear",
               {"out": x, "in": first, "selector": selector}, matrix=np.ones((2, 1, 1)),
               offset=[[shift], [-shift]], cov=np.full((2, 1, 1), .25))
    if bank:
        t.ports[z] = PortSpec(z, z, PortRole.DATA)
        t.ports[x] = PortSpec(x, x, PortRole.GLUE)
        t.carries["joint"] = CarrySpec("joint", ("mode", "state"), "bank", x)
    else:
        read = wire("reading", port=PortRole.DATA)
        factor(t, a, "sensor", "gaussian_linear", {"out": read, "in": x},
               matrix=[[1.]], offset=[0.], cov=[[.25]])
        action = wire("action", discrete=True, port=PortRole.GLUE)
        factor(t, a, "decision", "matrix_cat", {"in": z, "out": action}, matrix=[[.9, .1], [.1, .9]])
    t.learnables["pg"] = LearnableSpec("pg", "pg_weights", ("gate0/weights", "gate0/offsets"))
    t.learnables["dynamics"] = LearnableSpec(
        "dynamics", "component_mniw", ("motion0/matrix", "motion0/offset", "motion0/cov"))
    validate(t)
    return t, a


def test_declared_region_rejects_incomplete_and_ambiguous_ownership():
    from cffg.kernels.packing import CompileError

    t, a = chain(2)
    with pytest.raises(CompileError, match="cannot split a joint association"):
        Engine.from_template(replace(t, constraints=t.constraints[:1]), arrays=a)
    with pytest.raises(CompileError, match="duplicate hybrid separator"):
        Engine.from_template(replace(t, constraints=t.constraints * 2), arrays=a)
    with pytest.raises(ValueError, match="requires a recurrence_link"):
        validate(replace(t, constraints=[ConstraintSpec(ConstraintKind.HYBRID, "motion0")]))
    plain = replace(t, constraints=[], carries={})
    assert not Engine.from_template(plain, arrays=a).arena.hybrid_regions


def test_point_constraints_condition_every_sibling_of_marked_selector():
    from cffg.vm import csp

    # Force the less convenient label 1 at either end of the first link.
    # Its probabilities before clamping are .6 and .75, respectively.
    t, a = chain(2, mass=(.4, .6), lines=((0., -np.log(3.)),)*2, shift=.5)
    for name in ("branch", "seen"):
        t.variables[name] = VariableSpec(name, 2)
    t.ports["seen"] = PortSpec("seen", "seen", PortRole.DATA)
    link = t.factors["gate1"]
    t.factors["gate1"] = replace(link, edges={**link.edges, "in": "branch"})
    equality(t, a, "fork", "label0", "branch", "seen")

    source = ("z", "source", "index")
    destination = ("dest0", "sel0", "label0", "branch", "seen")
    model, arrays, cases = Template("copies"), {}, {}
    for hard, edge in product((True, False), source + destination):
        name = f"copy{len(cases)}"
        cases[name] = hard, edge
        fixed = [ConstraintSpec(ConstraintKind.DELTA, edge)] if hard else []
        copy = replace(t, constraints=t.constraints + fixed, learnables={}, carries={})
        model = merge(model, scoped(copy, name), "copies")
        arrays.update({f"{name}/{k}": v for k, v in a.items()})
    e = Engine.from_template(model, arrays=arrays, schedule="flood")
    state = e.init_state()
    for name, (hard, edge) in cases.items():
        if not hard:
            state = csp.clamp_edge(e, state, f"{name}/{edge}", 1)
    result = e.run(state, 80, tol=1.e-7, harden_last=32)
    state = result.require_converged()
    pairs, marginals = e.recurrence_pair_beliefs(state), e.marginals(state)
    entries = e.fe_breakdown(state).entries
    for name, (_, edge) in cases.items():
        prior = [0., 1.] if edge in source else [.4, .6]
        following = [.25, .75] if edge in source else [0., 1.]
        cost = -np.log(.6 if edge in source else .75)
        subtotal = sum(item.total for item in entries if item.owner_name.startswith(name + "/"))
        assert subtotal == pytest.approx(cost), name
        pair = pairs[f"{name}/gate0"]
        np.testing.assert_allclose(pair["pair_probability"], np.outer(prior, following), atol=1.e-7)
        for sibling in source + destination:
            np.testing.assert_allclose(marginals[f"{name}/{sibling}"], prior if sibling in source else following,
                                       atol=1.e-7, err_msg=f"{name}/{sibling}")
        mean, cov = e.gaussian_marginal(state, f"{name}/x")
        np.testing.assert_allclose(mean, [-2. if edge in source else -.4], atol=1.e-7)
        np.testing.assert_allclose(cov, [[1. if edge in source else 4.84]], atol=1.e-7)


def test_failed_region_preserves_only_literal_support_and_isolates_healthy_neighbor():
    from cffg.vm.runtime_types import _replace

    t, a = chain(mass=(1., 0.))
    pair = merge(scoped(t, "bad"), scoped(t, "good"), "pair")
    arrays = {f"{p}/{k}": v for p in ("bad", "good") for k, v in a.items()}
    e = Engine.from_template(pair, arrays=arrays)
    initial = e.bind_data(e.init_state(), {"bad/label0": 1})
    state = e.run(initial, 64, tol=1.e-7).require_converged()
    addr = e.arena.member_of["bad/motion0"].parameter("cov")
    precision = state.params[addr.key].at[addr.index].multiply(-1.)
    broken = _replace(state, params={**state.params, addr.key: precision})
    np.testing.assert_array_equal(e.recurrence_pair_beliefs(state)["bad/gate0"]["pair_support"],
                                  [[False, True], [False, False]])
    for read in (e.gaussian_node_stats, lambda s: e.gaussian_node_stats(s, centered=True),
                 e.recurrence_pair_beliefs, e.recurrence_weight_stats, e.gaussian_mixture_predictives):
        before = read(state)
        after = read(broken)
        assert after.keys() == before.keys()
        for name, fields in before.items():
            changed = name.startswith("bad/")
            assert fields["proper"] and bool(after[name]["proper"]) != changed
            for key, value in fields.items():
                if key == "proper":
                    continue
                actual = after[name][key]
                assert value.shape == actual.shape and value.dtype == actual.dtype
                if changed and value.dtype.kind != "b":
                    assert np.isnan(actual).all(), (name, key)
                else:
                    np.testing.assert_array_equal(actual, value, err_msg=f"{name}/{key}")


def test_joint_endpoint_ledger():
    t, a = chain()
    e = Engine.from_template(from_json(to_json(t)), arrays=a)
    state = e.bind_data(e.init_state(), {"label0": 0})
    result = e.run(state, 40, tol=1e-8)
    state = result.require_converged()
    assert e.objective_contract["approximate"]
    assert e.bfe(state) == pytest.approx(np.log(2))
    assert e.fe_breakdown(state).total == pytest.approx(np.log(2))
    assert e.gaussian_marginal(state, "x")[1][0, 0] == pytest.approx(5)
    prediction = e.gaussian_mixture_predictives(state, entropy=True)
    np.testing.assert_allclose(prediction["bank"]["component_mean"][:, 0], [2., -2.])
    motion = prediction["motion0"]
    assert motion["proper"] and motion["entropy_enclosed"]
    np.testing.assert_array_equal(motion["weight"], [1., 0.])
    np.testing.assert_allclose(motion["covariance"], [[5.25]])


LINES = np.asarray([[[.2, -.1], [-.1, .1]], [[.25, .2], [-.15, -.1]]])


def coupled(shared=True):
    parts, arrays = [], {}
    for label, p, shift, lines in zip("AB", (.6, .55), (.1, .8), LINES):
        t, a = chain(bank=None, mass=(p, 1 - p), shift=shift, lines=lines)
        component = Component("control", ("read",), command="action", outputs=("label0",),
                              parameters=tuple(t.learnables), learn=Rate(), renew=Rate())
        t.clock = ClockSpec((EventSource("read", "reading"),), components=(component,))
        parts.append(scoped(t, label))
        arrays.update({f"{label}/{k}": v for k, v in a.items()})
    graph = merge(*parts, "coupled")
    source = Template("uncertain")
    for name in ("a", "b"):
        source.variables[name] = VariableSpec(name, dim=1)
        source.ports[name] = PortSpec(name, name, PortRole.GLUE)
    if shared:
        source.variables["value"] = VariableSpec("value", dim=1)
        equality(source, arrays, "both", "a", "b", "value")
    for edge in ("value",) if shared else ("a", "b"):
        factor(source, arrays, "prior_" + edge, "gaussian", {"out": edge}, mean=[0.], cov=[[1.]])
    graph = merge(graph, source, graph.name)
    for name in "AB":
        bond(graph, name + "/x", name.lower())
    validate(graph)
    return graph, arrays


@pytest.fixture(scope="module")
def composed():
    """Reuse lowerings. Each trial binds independent evidence and learner state."""
    from functools import cache

    @cache
    def model(shared, schedule):
        t, a = coupled(shared)
        return Engine.from_template(t, arrays=a, schedule=schedule), a

    return model


@pytest.mark.parametrize("shared,schedule", [(True, "auto"), (False, "flood")])
def test_coupling(composed, shared, schedule):
    e, _ = composed(shared, schedule)
    for value, expected in [(-1.5, .87227), (1.5, .14250)]:
        observations = {"A/reading": [value], "B/reading": [0.]}
        result = e.run(e.bind_data(e.init_state(), observations), 96, tol=1e-7)
        state = result.require_converged()
        assert e.marginals(state)["B/label0"][0] == pytest.approx(expected if shared else .51624, abs=.005)
        assert e.decode(state)["B/action"] == int(shared and value > 0)


def learning(e, arrays, labels=("",)):
    priors = {}
    for label in labels:
        eta = np.concatenate([arrays[label + "gate0/weights"],
                              arrays[label + "gate0/offsets"][..., None]], axis=-1)
        priors[label + "pg"] = conj.PGWeights(eta, np.broadcast_to(np.eye(2), (*eta.shape, 2)))
        priors[label + "dynamics"] = tuple(
            conj.MNIW(np.array([[1., bias]]), np.eye(2), np.eye(1), 4.)
            for bias in arrays[label + "motion0/offset"][:, 0])
    return Learnables(e, priors)


@pytest.mark.parametrize("sign", (-1., 1.))
def test_equal_singletons_opposite_pg_credit(sign):
    from test_clock import packet

    t, a = chain(bank=(2.*sign, -2.*sign))
    t.clock = ClockSpec((EventSource("regime", "label0"),), components=(
        Component("learn", ("regime",), parameters=("pg", "dynamics"), learn=Rate()),))
    e = Engine.from_template(t, arrays=a)
    learner = learning(e, a)
    step = e.run_tick(e.init_state(), TickCursor(), 64, tol=1e-7,
                      events=(packet("regime", 1, 0),), learner=learner)
    state = step.result.require_converged()
    pair = e.recurrence_pair_beliefs(state)["gate0"]
    np.testing.assert_allclose(pair["pair_probability"], [[.5, 0.], [.5, 0.]])
    np.testing.assert_allclose(pair["drive_mean"], [0.], atol=1e-10)
    np.testing.assert_allclose(pair["drive_second"], [[5.]])
    slope = step.learner.params["pg"]["eta"]
    np.testing.assert_allclose(slope[:, 0], [[.5*sign, .25], [-.5*sign, .25]])
    np.testing.assert_array_equal(learner.params["dynamics"]["nu"], step.learner.params["dynamics"]["nu"])
    retry = e.run_tick(step.state, step.cursor, 64, tol=1e-7, learner=step.learner,
                       events=(packet("regime", 1, 0),))
    assert retry.result is None and retry.learner is step.learner
    pred = e.run_tick(state, step.cursor, 64, tol=1e-7, learner=step.learner)
    pred.result.require_converged()
    np.testing.assert_array_equal(pred.learner.params["pg"]["eta"], slope)
    assert pred.cursor.carries


def quadrature(a, shared, repeat=1):
    """Enumerate both binary paths at each prior node, integrating out both y's."""
    from hybrid_separator_reference import recurrence_increments

    x, w = roots_hermitenorm(96)
    weighted = np.zeros((2, 2, 3, 3))
    for r, s, i, j in product(range(2), repeat=4):
        score = w.copy()
        for u, (p, source, dest, b, reading) in enumerate(
            [(.6, r, s, .1, a), (.55, i, j, .8, 0.)]
        ):
            if not shared and u == 0:
                continue
            slope, offset = LINES[u, source]
            z = (-1)**dest
            score *= (p if source == 0 else 1-p) * expit(z * (slope*x + offset))
            score *= np.exp(-((reading - x - z*b)**2) * (repeat if u == 0 else 1))
        y = (x + (-1)**j * .8) / 2
        h = np.array([x, y, np.ones_like(x)])
        weighted[i, j] += (h * score) @ h.T
        weighted[i, j, 1, 1] += .125 * score.sum()
    mass = weighted[..., -1, -1].sum()
    energy = -np.log(mass / np.sqrt(2*np.pi) / np.pi) if shared else None
    weighted /= mass
    pair = weighted[..., -1, -1]
    lines = LINES[1]
    second = weighted.sum(1)[:, (0, 2)][:, :, (0, 2)]
    c = np.sqrt(np.einsum("ia,iab,ib->i", lines, second, lines) / pair.sum(1))
    eta, precision = recurrence_increments(pair, weighted[..., :2, -1], weighted[..., :2, :2], c)
    return weighted, eta, precision, energy


def check_credit(e, step, value, shared):
    from test_regime_learning import _augmented

    state = step.result.require_converged()
    weighted, linear, quadratic, energy = quadrature(value, shared)
    if shared:
        assert step.result.free_energies[-1] == pytest.approx(energy, abs=.001)
        twice = quadrature(value, True, repeat=2)[0][..., 2, 2]
        assert abs(twice[:, 0].sum() - weighted[:, 0, 2, 2].sum()) > .05
    row = e.recurrence_pair_beliefs(state)["B/gate0"]
    pair = row["pair_probability"]
    m = row["pair_mean"]
    second = row["pair_covariance"] + m[..., :, None] * m[..., None, :]
    np.testing.assert_allclose(pair, weighted[..., 2, 2], atol=.005)
    np.testing.assert_allclose(pair[..., None] * m, weighted[..., :2, 2], atol=.01)
    np.testing.assert_allclose(pair[..., None, None] * second, weighted[..., :2, :2], atol=.01)
    current, prior = step.learner.params, step.learner.initial_params

    def delta(leaf):
        return (current["B/pg"][leaf] - prior["B/pg"][leaf])[:, 0]

    np.testing.assert_allclose(delta("eta"), linear, atol=.01)
    np.testing.assert_allclose(delta("precision"), quadratic, atol=.01)
    regression = _augmented(current["B/dynamics"]) - _augmented(prior["B/dynamics"])
    np.testing.assert_allclose(regression, weighted.sum(0)[:, [1, 0, 2]][:, :, [1, 0, 2]], atol=.01)
    count = current["B/dynamics"]["nu"] - prior["B/dynamics"]["nu"]
    np.testing.assert_allclose(count, weighted[..., 2, 2].sum(0), atol=.005)
    assert step.commands["B/action"] == int(shared and value > 0)
    assert e.decode(state)["B/action"] == step.commands["B/action"]


@pytest.mark.parametrize("shared", [True, False])
def test_independent_integral_and_causal_updates(composed, shared, tmp_path):
    from test_clock import packet

    e, a = composed(shared, "auto")
    learner = learning(e, a, ("A/", "B/"))
    for value in (-1.5, 1.5):
        events = (packet("A/read", 1, [value]), packet("B/read", 1, [0.]))
        direct = e.run_tick(e.init_state(), TickCursor(), 96, tol=1e-7, learner=learner, events=events)
        check_credit(e, direct, value, shared)
        agent = RollingAgent.from_engine(e, learner=learner, command="B/action", n_iters=96, tol=1e-7)
        step = agent.run_tick(events=events)
        assert step.cursor == direct.cursor
        check_credit(e, step, value, shared)
        assert agent.propose().command == direct.commands["B/action"]
        path = tmp_path / "rolling.npz"
        agent.checkpoint(path)
        restored = RollingAgent.from_engine(e, learner=learner, command="B/action", n_iters=96, tol=1e-7)
        restored.restore(path)
        assert restored.propose() == agent.propose()
        assert restored.boundary() == agent.boundary()


def test_f32_flood_preserves_credit_and_does_not_train_the_predicted_peer():
    from test_clock import packet

    with jax.enable_x64(False):
        t, a = coupled()
        t.factors = dict(reversed(t.factors.items()))
        e = Engine.from_template(t, arrays=a, schedule="flood")
        learner = learning(e, a, ("A/", "B/"))
        both = [packet("A/read", 1, [-1.5]), packet("B/read", 1, [0.])]
        state = e.init_state()
        solved = e.run_tick(state, TickCursor(), 96, tol=1e-5, learner=learner, events=both)
        check_credit(e, solved, -1.5, True)
        alone = e.run_tick(state, TickCursor(), 96, tol=1e-5, learner=learner, events=both[:1])
        assert alone.result.require_converged().messages.dtype == np.float32
        for owner in ("B/pg", "B/dynamics"):
            for key, value in learner.params[owner].items():
                np.testing.assert_array_equal(alone.learner.params[owner][key], value)
        # The first flood has no ledger yet. Stop after it becomes defined.
        partial = e.run_tick(state, TickCursor(), 4, tol=1e-5, learner=learner, events=both)
        assert partial.result.status == RunStatus.BUDGET_EXHAUSTED
        assert partial.state is state and partial.learner is learner


def replicated(length, copies):
    from cffg.core import PlateSpec

    t, a = chain(length, lines=LINES[0], shift=.1)
    return Template("parallel", plates={"unit": PlateSpec(replace(t, learnables={}), (copies,))}), a


def test_multi_input_regression_order_and_tied_source_statistics():
    from cffg.core.recurrence_tree import RecurrenceOwners

    t, a = chain(mass=(.75, .25))
    for name in ("control", "disturbance"):
        t.variables[name] = VariableSpec(name, dim=1)
        t.ports[name] = PortSpec(name, name, PortRole.DATA)
    factor(t, a, "motion0", "gaussian_switched_affine",
           {"out": "next0", "x0": "control", "x1": "input0", "x2": "disturbance",
            "selector": "sel0"},
           matrix=[[[2., 1., -1.]], [[-1., 1., 3.]]], offset=[[0.], [0.]], cov=[[[.25]], [[.25]]])
    t.factors["gate0"] = replace(t.factors["gate0"], recurrence_owners=RecurrenceOwners(((0,), (0,))))
    a["gate0/weights"], a["gate0/offsets"] = np.zeros((1, 1)), np.zeros(1)
    e = Engine.from_template(t, arrays=a, reserve=True)
    initial = e.bind_data(e.init_state(), {"control": [.5], "disturbance": [-.1]})
    state = e.run(initial, 64, tol=1e-7).require_converged()
    law = e.gaussian_node_stats(state, centered=True)["motion0"]
    np.testing.assert_allclose(law["mean"], [[2.1, .5, 1., -.1], [.2, .5, 1., -.1]])
    np.testing.assert_allclose(law["cov_yx"], [[[0., 4., 0.]]] * 2)
    assert not e._hybrid.credit(("control", "disturbance"))
    row = e.recurrence_weight_stats(state)["gate0"]
    np.testing.assert_allclose(row["quadratic"], [[[1.25, .25], [.25, .25]]])


def test_forward_prediction_refits_pg_before_the_continuous_reading():
    t, a = chain(2, lines=LINES[1], shift=.8)
    del t.ports["next1"]
    t.variables["reading"] = VariableSpec("reading", dim=1)
    t.ports["reading"] = PortSpec("reading", "reading", PortRole.DATA)
    factor(t, a, "sensor", "gaussian_linear", {"out": "reading", "in": "next1"},
           matrix=[[1.]], offset=[0.], cov=[[.25]])
    e = Engine.from_template(t, arrays=a)
    forecasts, observed = [], []
    for value in (2., -1.):
        state = e.run(e.bind_data(e.init_state(), {"reading": [value]}), 64, tol=1e-6).require_converged()
        observed.append(e.gaussian_marginal(state, "next1")[0][0])
        row = e.gaussian_mixture_predictives(state)["motion1"]
        assert row["proper"]
        forecasts.append(np.r_[row["log_weight"], row["component_mean"][:, 0]])
    assert observed[0] - observed[1] > 2.
    np.testing.assert_allclose(*forecasts, atol=1e-10)


def attach_sensor(t, a):
    t.variables.update({x: VariableSpec(x, dim=1) for x in ("mix", "extra")})
    t.factors["bank"] = replace(t.factors["bank"], edges={"out": "mix", "selector": "index"})
    equality(t, a, "attach", "x", "extra", "mix")
    factor(t, a, "sensor", "gaussian", {"out": "extra"}, mean=[0.], cov=[[1.]])


def test_gaussian_exterior_divides_the_full_tilt_and_owns_one_entropy():
    t, a = chain()
    attach_sensor(t, a)
    e = Engine.from_template(t, arrays=a)
    result = e.run(e.init_state(), 96, tol=1e-7)
    state = result.require_converged()
    # N(±2,1)*N(0,1) yields ±1 with variance .5. The Gaussian
    # projection is N(0,1.5) and the outgoing precision is 2/3-1.
    slot = e.arena.hybrid_regions[0].slots[0][1]
    assert state.g_lam[e.arena.g_lam_indices(slot, 1)][0, 0] == pytest.approx(-1/3)
    expected = .5 * np.log(4 * np.pi) + 1.
    assert e.bfe(state) == pytest.approx(expected)
    report = e.fe_breakdown(state)
    assert sum(x.total for x in report.entries) == pytest.approx(expected)
    assert [x.owner_name for x in report.entries if x.bound_direction] == ["gate0"]


def test_bundle_and_rolling_restart_preserve_the_joint_bank(tmp_path):
    from cffg import save_bundle, load_bundle
    from test_clock import packet

    t, a = chain(shift=2.)
    t.clock = ClockSpec((EventSource("regime", "label0"),), components=(
        Component("learn", ("regime",), parameters=("pg",), learn=Rate()),))
    engine = Engine.from_template(t, arrays=a)
    path = tmp_path / "graph.cffgz"
    save_bundle(path, t, a, learnables=learning(engine, a))
    bundle = load_bundle(path)
    rebuilt = Engine.from_template(bundle.template, arrays=bundle.arrays)
    assert rebuilt.arena.hybrid_regions == engine.arena.hybrid_regions
    first = RollingAgent.from_engine(rebuilt, learner=bundle.learnables)
    pending = first.run_tick()
    pending.result.require_converged()
    records = np.array(first.cursor.carries[0][-1])
    np.testing.assert_allclose(records, [[-np.log(2), 2., 5.25], [-np.log(2), -2., 5.25]])
    second = RollingAgent.from_engine(rebuilt, learner=bundle.learnables)
    first.checkpoint(tmp_path / "bank.npz")
    second.restore(tmp_path / "bank.npz")
    for agent in (first, second):
        feedback = agent.run_tick(events=[packet("regime", 2, 0)])
        feedback.result.require_converged()
        np.testing.assert_allclose(agent.learnables.params["pg"]["eta"][:, 0, 0], [.5, -.5])
    assert first.boundary() == second.boundary()


def test_hybrid_clamps_and_improper_active_channel_rollback():
    from cffg.vm.runtime_types import _replace
    from test_clock import packet

    t, a = chain(mass=(1., 0.))
    t.clock = ClockSpec((EventSource("regime", "label0"),))
    e = Engine.from_template(t, arrays=a)
    cursor, initial = TickCursor(), e.init_state()
    first = e.run_tick(initial, cursor, 64, tol=1e-6, events=[packet("regime", 1, 1)])
    state = first.result.require_converged()
    pair = e.recurrence_pair_beliefs(state)["gate0"]
    np.testing.assert_array_equal(pair["pair_support"], [[False, True], [False, False]])
    next_step = e.run_tick(state, first.cursor, 64, tol=1e-6, events=[packet("regime", 2, 0)])
    pair = e.recurrence_pair_beliefs(next_step.result.require_converged())["gate0"]
    np.testing.assert_array_equal(pair["pair_support"], [[False, False], [True, False]])
    addr = e.arena.member_of["motion0"].parameter("cov")
    broken = _replace(initial, params={**initial.params, addr.key: -initial.params[addr.key]})
    bad = e.run_tick(broken, cursor, 64, tol=1e-6, events=[packet("regime", 1, 0)])
    assert bad.result.status == RunStatus.DIVERGED
    assert bad.state is broken and bad.cursor is cursor and not bad.events


def test_ten_plated_chains_match_single_and_colony_members_on_active_coordinates():
    from cffg import Colony

    with jax.enable_x64(False):
        panel, values = replicated(10, 10)
        e = Engine.from_template(panel, arrays=values, reserve=True, schedule="flood")
        data = {f"unit/{i}/label9": i % 2 for i in range(10)}
        result = e.run(e.bind_data(e.init_state(), data), 64, tol=1e-5)
        state = result.require_converged()
        assert e.arena.reserved_layout and len(e.arena.hybrid_regions) == 10
        assert e.objective_contract["history_projection"]
        single = panel.plates["unit"].fragment
        group = Colony()
        ids = [group.spawn(single, values, observations={"label9": i}) for i in (0, 1)]
        results = group.run(64, tol=1e-5)
        for uid in ids:
            results[uid].require_converged()
        expected = 5 * sum(r.free_energies[-1] for r in results.values())
        assert result.free_energies[-1] == pytest.approx(expected, abs=3.e-4)
        marginal = e.marginals(state)
        for i in range(10):
            np.testing.assert_allclose(marginal[f"unit/{i}/dest5"], group.marginals(ids[i % 2])["dest5"],
                                       atol=3.e-5)


def test_plated_joint_banks_roll_and_restore_with_distinct_support(tmp_path):
    from test_clock import packet

    t, a = replicated(1, 3)
    t.clock = ClockSpec(tuple(EventSource(f"r{i}", f"unit/{i}/label0") for i in range(3)))
    engine = Engine.from_template(t, arrays=a, reserve=True)
    agent, resumed = (RollingAgent.from_engine(engine, n_iters=64) for _ in range(2))
    def observations(tick):
        return [packet(f"r{i}", tick, (i + tick) % 2) for i in range(3)]

    first = agent.run_tick(events=observations(1))
    first.result.require_converged()
    assert len(first.cursor.carries) == 3
    path = tmp_path/"plated.npz"
    agent.checkpoint(path)
    resumed.restore(path)
    for model in (agent, resumed):
        step = model.run_tick(events=observations(2))
        beliefs = engine.recurrence_pair_beliefs(step.result.require_converged())
        for i in range(3):
            active = np.zeros((2, 2), bool)
            active[(i+1) % 2, i % 2] = True
            np.testing.assert_array_equal(beliefs[f"unit/{i}/gate0"]["pair_support"], active)
    assert resumed.boundary() == agent.boundary()


def cold_compile(length, copies, dtype):
    """Time one whole Engine iteration controller in a fresh cache-disabled process."""
    import json
    from time import perf_counter

    from cffg.vm.compiled_iteration import controller_for, _host_outcome
    from cffg.vm.iteration_tolerance import tolerance
    from test_hybrid_chain import inventory

    if jax.config.jax_enable_compilation_cache:
        raise RuntimeError("disable the persistent JAX cache for a cold measurement")
    with jax.enable_x64(dtype == np.float64):
        t, a = replicated(length, copies)
        e = Engine.from_template(t, arrays=a, schedule="flood")
        data = {f"unit/{i}/label{length-1}": i % 2 for i in range(copies)}
        state = e.bind_data(e.init_state(), data)
        jax.block_until_ready(state)
        program = controller_for(e).program
        args = state, tolerance(dtype, 1e-5 if dtype == np.float32 else 1e-7), 0.
        options = dict(n_iters=96, harden_last=0, defer_hard=False)
        t0 = perf_counter()
        lowered = type(program)._single.lower(program, *args, **options)
        t1 = perf_counter()
        executable = lowered.compile()
        t2 = perf_counter()
        answer = jax.block_until_ready(executable(program, *args, **options))
        t3 = perf_counter()
        facts = jax.device_get(answer)
        outcome = _host_outcome(facts.state, facts)
        print(json.dumps(dict(length=length, copies=copies, dtype=np.dtype(dtype).name,
                              backend=jax.default_backend(), jax=jax.__version__,
                              lowering=t1-t0, xla=t2-t1, first_call=t3-t2,
                              operations=inventory(lowered), reason=outcome.reason.name,
                              iterations=int(facts.count), residual=float(facts.residual))), flush=True)
        if t2 - t1 >= 10.:
            raise SystemExit("cold XLA compile gate failed")
        if outcome.reason.name != "FE_STATIONARY":
            raise SystemExit("cold solve did not converge")


if __name__ == "__main__":
    import sys

    cold_compile(int(sys.argv[1]), int(sys.argv[2]), np.dtype(sys.argv[3]).type)
