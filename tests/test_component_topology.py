"""Separate solves, a disjoint union and a connected tree using public composition."""

from dataclasses import replace
from functools import reduce
from time import perf_counter

import jax
import numpy as np
import pytest

from cffg import Colony, Engine, RunStatus, compile_template
from cffg.core import (
    BlobRef, ClockSpec, Event, EventId, EventSource, FactorSpec, PortRole, PortSpec,
    Template, TickCursor, VariableSpec, fan_out,
)
from cffg.core.compose import compose, merge, scoped
from cffg.core.serialize import from_json, to_json
from cffg.vm.resource_analysis import state_storage
from cffg.vm.runtime_types import InferenceError, SupportWitness


def channel(card, accuracy):
    result = np.full((card, card), (1. - accuracy) / (card - 1))
    np.fill_diagonal(result, accuracy)
    return result


def sensor(card, *, linked=False):
    variables = {k: VariableSpec(k, card) for k in ("x", "y")}
    factors = {
        "sensor": FactorSpec("sensor", "matrix_cat", {"in": "x", "out": "y"},
                             param_blobs={"matrix": "A"}),
    }
    ports = {"read": PortSpec("read", "y", PortRole.DATA)}
    if linked:
        variables["origin"] = VariableSpec("origin", card)
        ports["origin"] = PortSpec("origin", "origin", PortRole.GLUE)
        factors["link"] = FactorSpec("link", "matrix_cat", {"in": "origin", "out": "x"},
                                      param_blobs={"matrix": "L"})
    else:
        factors["prior"] = FactorSpec("prior", "categorical", {"out": "x"},
                                       param_blobs={"statistic": "D"})
    return Template(
        "sensor", variables=variables, factors=factors, ports=ports,
        blobs={k: BlobRef(k, f"{k}.npy") for k in ("A", "L" if linked else "D")},
    )


def field(i, name):
    return f"bank/c{i}/{name}" if i else f"root/{name}"


def network(count, card=2, *, link=None, accuracy=.9, order=None):
    """A common namespace keeps data addresses stable across wiring and permutation."""
    root = sensor(card)
    nodes = list(range(1, count)) if order is None else list(order)
    leaf = sensor(card, linked=link is not None)
    bank = reduce(lambda a, b: merge(a, b, "sensors"), (scoped(leaf, f"c{i}") for i in nodes))
    bonds = {}
    if link is not None:
        root, ports = fan_out(root, "x", count - 1)
        bonds = dict(zip(ports, (f"c{i}/origin" for i in nodes), strict=True))
    model = compose(root, bank, bonds, name="sensors", scope_a="root", scope_b="bank")
    arrays = {field(i, "A"): channel(card, accuracy) for i in range(count)}
    for i in range(count):
        if i and link is not None:
            arrays[field(i, "L")] = channel(card, link)
        else:
            arrays[field(i, "D")] = np.full(card, 1. / card)
    return model, arrays


def bindings(values):
    return {field(i, "read"): value for i, value in enumerate(values)}


def eliminate(arrays, values):
    """Condition independent leaves given the root. Keep the normalized edge joints."""
    prior = arrays["root/D"]
    root = prior.copy()
    branches = {}
    for i, value in enumerate(values):
        sensor_matrix = arrays[field(i, "A")]
        likelihood = np.ones(len(prior)) if value is None else sensor_matrix[value]
        if not i:
            root *= likelihood
            continue
        if field(i, "L") in arrays:
            weights = arrays[field(i, "L")] * likelihood[:, None]
        else:
            weights = arrays[field(i, "D")][:, None] * likelihood[:, None]
        normalizer = weights.sum(axis=0)
        root *= normalizer
        branches[i] = np.divide(weights, normalizer, out=np.zeros_like(weights), where=normalizer > 0)
    evidence = root.sum()
    assert evidence > 0
    root /= evidence
    joints = {i: probs * root for i, probs in branches.items()}
    marginals = [root, *(joint.sum(axis=1) for joint in joints.values())]
    return -np.log(evidence), marginals, joints


def contribution(q, potential=1.):
    live = q > 0.
    f = np.broadcast_to(potential, q.shape)
    assert (f[live] > 0).all()
    return np.sum(q[live] * np.log(q[live] / f[live]))


def reference(model, arrays, values):
    total, states, pairs = eliminate(arrays, values)
    terms, marginals = {}, {}
    for i, (q, value) in enumerate(zip(states, values, strict=True)):
        x, y, a = field(i, "x"), field(i, "y"), arrays[field(i, "A")]
        joint = (a if value is None else np.eye(len(q))[:, value, None]) * q
        marginals[x], marginals[y] = q, joint.sum(axis=1)
        terms["factor", field(i, "sensor")] = contribution(joint, a)
        terms["edge_entropy", x] = -contribution(q)
        if field(i, "D") in arrays:
            terms["factor", field(i, "prior")] = contribution(q, arrays[field(i, "D")])
        else:
            terms["factor", field(i, "link")] = contribution(pairs[i], arrays[field(i, "L")])
    # Each wire carries the root marginal. Equality has only diagonal mass.
    for name, factor in model.factors.items():
        if factor.type == "equality":
            terms["factor", name] = contribution(states[0])
            for edge in factor.edges.values():
                marginals[edge] = states[0]
                terms["edge_entropy", edge] = -contribution(states[0])
    assert total == pytest.approx(sum(terms.values()), abs=1e-10)
    return total, marginals, terms


def solve(engine, values, initial=None):
    state = engine.init_state() if initial is None else initial
    state = engine.bind_data(state, bindings(values))
    return engine.run(state, 128, tol=2e-6 if state.messages.dtype == np.float32 else 1e-11)


def verify(engine, model, arrays, result, values):
    state = result.require_converged()
    eps = np.finfo(state.messages.dtype).eps
    total, known, terms = reference(model, arrays, values)
    actual = engine.marginals(state)
    assert actual.keys() == known.keys()
    for name, expected in known.items():
        np.testing.assert_allclose(actual[name], expected, atol=128 * eps, rtol=0, err_msg=name)
    ledger = engine.fe_breakdown(state)
    rows = {(r.owner_kind, r.owner_name): r.total for r in ledger.entries}
    assert len(rows) == len(ledger.entries)
    assert rows.keys() == terms.keys()
    for key, expected in terms.items():
        assert rows[key] == pytest.approx(expected, abs=128 * eps), key
    for value in (ledger.total, engine.bfe(state), result.free_energies[-1], sum(rows.values())):
        assert value == pytest.approx(total, abs=32 * len(rows) * eps)
    return actual, rows


@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.parametrize("schedule", ["auto", "flood"])
@pytest.mark.parametrize("card,link", [(2, .9), (3, .72), (5, 1.)])
def test_informative_copy_changes_remote_beliefs_and_clears(x64, schedule, card, link):
    with jax.enable_x64(x64):
        model, arrays = network(4, card, link=link)
        engine = Engine(compile_template(model, arrays=arrays), schedule=schedule)
        values = (None, 1, None, None)
        result = solve(engine, values)
        actual, _ = verify(engine, model, arrays, result, values)
        if card == 2:
            assert actual[field(0, "x")][1] == pytest.approx(.82)
            assert actual[field(2, "x")][1] == pytest.approx(.756)
            assert engine.bfe(result.state) == pytest.approx(np.log(2), abs=1e-6)
        empty = (None,) * len(values)
        cleared = solve(engine, empty, result.state)
        marginals, _ = verify(engine, model, arrays, cleared, empty)
        for p in marginals.values():
            np.testing.assert_allclose(p, 1. / card, atol=1e-6)
        more = (0, 1, 0, None)
        verify(engine, model, arrays, solve(engine, more, cleared.state), more)


def independent(values, monkeypatch):
    """Independent state per solve and per vmapped Colony member, with one compiled shape."""
    from test_engine_contracts import record_compiled_batches

    batches = record_compiled_batches(monkeypatch)
    single = sensor(2)
    arrays = {"A": channel(2, .9), "D": np.full(2, .5)}
    engine = Engine(compile_template(single, arrays=arrays))
    colony = Colony(schedule="flood")
    ids = [colony.spawn(single, arrays, observations={"read": v}) for v in values]
    batch = colony.run(24, tol=1e-6)
    assert len(batches) == 1 and len(batches[0][0]) == len(ids)
    marginals, terms, total = {}, {}, 0.
    for i, (iid, value) in enumerate(zip(ids, values, strict=True)):
        bound = engine.bind_data(engine.init_state(), {"read": value})
        local = engine.run(bound, 24, tol=1e-6).require_converged()
        assert batch[iid].status is RunStatus.CONVERGED
        rows = engine.fe_breakdown(local)
        by_member = colony.marginals(iid)
        assert rows.total == pytest.approx(batch[iid].free_energies[-1], abs=2e-6)
        total += rows.total
        for edge, p in engine.marginals(local).items():
            np.testing.assert_allclose(p, by_member[edge], atol=2e-6)
            marginals[field(i, edge)] = p
        for row in rows.entries:
            terms[row.owner_kind, field(i, row.owner_name)] = row.total
    return marginals, terms, total


SIZES = [2, pytest.param(32, marks=pytest.mark.slow), pytest.param(128, marks=pytest.mark.slow)]


@pytest.mark.parametrize("count", SIZES)
@pytest.mark.parametrize("x64", [False, True])
def test_disjoint_union_and_neutral_tree_match_independent_solves(count, x64, monkeypatch):
    with jax.enable_x64(x64):
        values = [None if i % 3 == 0 else i % 2 for i in range(count)]
        known, terms, total = independent(values, monkeypatch)
        eps = np.finfo(np.float64 if x64 else np.float32).eps
        for link in (None, .5, .9):
            model, arrays = network(count, link=link)
            start = perf_counter()
            engine = Engine(compile_template(model, arrays=arrays))
            compiled = perf_counter()
            result = solve(engine, values)
            state = result.require_converged()
            ready = perf_counter()
            actual, rows = verify(engine, model, arrays, result, values)
            size = state_storage(state)["state_bytes"]
            print(f"{count=} {link=} {x64=} bytes={size} build_ms={1000*(compiled-start):.2f} "
                  f"first_run_ms={1000*(ready-compiled):.2f}")
            if link is None:
                assert rows == pytest.approx(terms, abs=128 * eps)
            if link in (None, .5):
                for edge, p in known.items():
                    np.testing.assert_allclose(actual[edge], p, atol=128 * eps)
                assert engine.bfe(state) == pytest.approx(total, abs=32 * count * eps)
            replay = solve(engine, values)
            assert replay.free_energies == result.free_energies
            np.testing.assert_array_equal(state.messages, replay.state.messages)
            flipped, points = network(count, link=link, order=reversed(range(1, count)))
            if link is None:
                # Reverse all scopes, including the root, without changing addresses.
                flipped = replace(flipped,
                                  variables=dict(reversed(flipped.variables.items())),
                                  factors=dict(reversed(flipped.factors.items())),
                                  ports=dict(reversed(flipped.ports.items())))
            other = Engine(compile_template(flipped, arrays=points))
            rerun = solve(other, values)
            repeated, reordered = verify(other, flipped, points, rerun, values)
            assert reordered == pytest.approx(rows, abs=128 * eps)
            for name, p in actual.items():
                np.testing.assert_allclose(repeated[name], p, atol=128 * eps, rtol=0.)


def test_neutral_conditional_columns_preserve_distinct_sparse_priors():
    values = (1, None, 2, 0)
    priors = [np.roll([.6, .4, 0.], i) for i in range(len(values))]
    outputs = []
    for link in (None, 1/3):
        model, arrays = network(len(values), 3, link=link)
        for i, p in enumerate(priors):
            if field(i, "D") in arrays:
                arrays[field(i, "D")] = p
            else:
                arrays[field(i, "L")] = np.repeat(p[:, None], 3, axis=1)
        e = Engine(compile_template(model, arrays=arrays))
        r = solve(e, values)
        actual, _ = verify(e, model, arrays, r, values)
        outputs.append((r.free_energies[-1], [actual[field(i, "x")] for i in range(len(values))]))
    np.testing.assert_allclose(outputs[0][0], outputs[1][0])
    np.testing.assert_allclose(outputs[0][1], outputs[1][1])


@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.parametrize("link", [None, .9])
@pytest.mark.parametrize("schedule", ["flood", "auto"])
def test_impossible_component_rolls_back_whole_joint_and_isolates_members(x64, link, schedule):
    with jax.enable_x64(x64):
        model, arrays = network(3, link=link)
        impossible = np.array([[1., 1.], [0., 0.]])
        arrays[field(1, "A")] = impossible
        sources = tuple(EventSource(f"sensor{i}", field(i, "read")) for i in range(3))
        model = replace(model, clock=ClockSpec(sources))
        e = Engine(compile_template(model, arrays=arrays), schedule=schedule)

        def run(state, cursor, readings):
            tick = cursor.tick + 1
            events = [Event(EventId(s.name, 0, tick), tick, tick, value)
                      for s, value in zip(sources, readings, strict=True) if value is not None]
            return e.run_tick(state, cursor, 80, events=events)

        start = run(e.init_state(), TickCursor(), (0, 0, 0))
        assert start.result.status is RunStatus.CONVERGED
        bad = run(start.state, start.cursor, (1, 1, 1))
        failure = bad.result
        assert bad.state is start.state and bad.cursor is start.cursor and not bad.events
        assert failure.status is RunStatus.INFEASIBLE
        assert failure.failure.reason == "empty_support"
        assert failure.failure.phase == "initialization"
        assert failure.failure.factor == field(1, "sensor")
        assert failure.support_witness == SupportWitness(
            "local", (field(1, "sensor"),), ((field(1, "read"), 1),)
        )
        with pytest.raises(InferenceError):
            failure.require_converged()
        assert np.isposinf(e.bfe(failure.state))
        report = e.fe_breakdown(failure.state)
        assert [(r.owner_kind, r.owner_name) for r in report.entries] == [
            ("support", "empty_exact_support")
        ]
        print(f"{schedule=} {link=} global={failure.status.value} attribution={failure.failure!r}")
        recovered = run(bad.state, bad.cursor, (1, None, 1))
        assert recovered.cursor.tick == 2
        verify(e, model, arrays, recovered.result, (1, None, 1))

        population = Colony(schedule=schedule)
        for i in range(3):
            a = {"A": arrays[field(i, "A")], "D": np.full(2, .5)}
            population.spawn(sensor(2), a, observations={"read": 1})
            individual = Engine(compile_template(sensor(2), arrays=a), schedule=schedule)
            result = individual.run(individual.bind_data(individual.init_state(), {"read": 1}), 20, tol=1e-6)
            assert result.status is (RunStatus.INFEASIBLE if i == 1 else RunStatus.CONVERGED)
        results = population.run(20, tol=1e-6)
        assert [r.status for r in results.values()] == [
            RunStatus.CONVERGED, RunStatus.INFEASIBLE, RunStatus.CONVERGED
        ]
        for iid, result in results.items():
            if result.status is RunStatus.CONVERGED:
                assert result.support_witness is None
                np.testing.assert_allclose(population.marginals(iid)["x"], [.1, .9], atol=2e-6)
            else:
                assert result.support_witness == SupportWitness("local", ("sensor",), (("read", 1),))


@pytest.mark.parametrize("x64,schedule", [(False, "flood"), (True, "auto")])
@pytest.mark.parametrize("link", [1., .5])
def test_forest_witness_survives_export_reordering_and_rebinding(x64, schedule, link):
    with jax.enable_x64(x64):
        model, arrays = network(3, link=link, accuracy=1., order=[2, 1])
        restored = from_json(to_json(model))
        e = Engine(compile_template(restored, arrays=arrays), schedule=schedule)
        for readings in ((0, None, None), (None, 1, None), (0, 1, None)):
            # Enumerate the two binary states before and after the link.
            mass = sum(.5 * arrays[field(1, "L")][y, x]
                       for x in range(2) for y in range(2)
                       if readings[0] in (None, x) and readings[1] in (None, y))
            result = solve(e, readings)
            if mass:
                assert result.support_witness is None
                assert np.exp(-e.bfe(result.require_converged())) == pytest.approx(mass)
                continue
            assert result.status is RunStatus.INFEASIBLE and result.failure.factor is None
            proof = result.support_witness
            assert proof.kind == "joint"
            assert dict(proof.observations) == {field(0, "read"): 0, field(1, "read"): 1}
            assert set(proof.factors) <= model.factors.keys()
            assert {field(0, "sensor"), field(1, "sensor"), field(1, "link")} <= set(proof.factors)
            # The declared equality and identity relations must connect both readings.
            reached = {model.ports[field(0, "read")].variable}
            for _ in proof.factors:
                for name in proof.factors:
                    variables = set(model.factors[name].edges.values())
                    if variables & reached:
                        reached |= variables
            assert model.ports[field(1, "read")].variable in reached
        if link == 1.:
            old = solve(e, (1, 1, None)).require_converged()
            stale = solve(e, (0, 0, None), old)
            assert stale.failure.factor is None
            assert stale.support_witness == SupportWitness("trajectory")
            solve(e, (0, 0, None)).require_converged()
            invalid = replace(old, messages=old.messages.at[0].set(np.nan))
            rejected = e.run(invalid, 20)
            assert rejected.status is RunStatus.DIVERGED and rejected.support_witness is None


@pytest.mark.parametrize("x64", [False, True])
def test_vacuous_data_and_small_positive_likelihood_have_support(x64):
    with jax.enable_x64(x64):
        model, arrays = network(2)
        mass = 1e-200 if x64 else 1e-30
        arrays[field(1, "A")] = np.array([[1., 1.], [mass, mass]])
        e = Engine(compile_template(model, arrays=arrays))
        for readings in ((None, None), (None, 1)):
            result = solve(e, readings)
            assert result.support_witness is None
            expected = 0. if readings[1] is None else -np.log(mass)
            eps = np.finfo(result.state.messages.dtype).eps
            assert e.bfe(result.require_converged()) == pytest.approx(
                expected, abs=32 * eps * max(1., expected)
            )


@pytest.mark.parametrize("count,link", [(33, None), (33, .5), (33, .9),
                                        pytest.param(330, None, marks=pytest.mark.slow)])
@pytest.mark.parametrize("x64", [False, True])
def test_local_impossibility_in_large_forests(count, link, x64, monkeypatch):
    from cffg.vm import tree_map

    durations = []
    explain = tree_map.explain_support

    def measured(*args):
        start = perf_counter()
        result = explain(*args)
        durations.append(perf_counter() - start)
        return result

    monkeypatch.setattr(tree_map, "explain_support", measured)
    with jax.enable_x64(x64):
        model, arrays = network(count, link=link)
        arrays[field(1, "A")] = np.array([[1., 1.], [0., 0.]])
        e = Engine(compile_template(model, arrays=arrays))
        for value in (0, 1, 1):
            result = solve(e, (0, value) + (None,) * (count - 2))
            if not value:
                assert not durations and result.support_witness is None
                result.require_converged()
                continue
            assert result.status is RunStatus.INFEASIBLE
            assert result.failure.phase == "initialization"
            assert result.support_witness == SupportWitness(
                "local", (field(1, "sensor"),), ((field(1, "read"), 1),)
            )
        assert len(durations) == 2
        print(f"{count=} {x64=} {link=} explain_seconds={durations}")
