"""Compare held actions with a fixed controller and different sensor wiring."""

from dataclasses import replace
from itertools import product
from math import fsum
from time import perf_counter

import jax
import numpy as np
import pytest
from scipy.special import digamma
from test_clock import packet
from test_component_topology import channel, contribution, field, network, reference, sensor

from cffg import Engine, Learnables, RollingAgent, RunStatus, compile_template, save_bundle
from cffg.core import (
    AgentSpec, BeliefBinding, BlobRef, ClockSpec, Component, EventSource, Execution,
    FactorSpec, LearnableSpec, PortRole, PortSpec, Rate, Template, TickCursor, VariableSpec,
    fan_out,
)
from cffg.core.compose import scoped
from cffg.vm.resource_analysis import state_storage
from cffg.vm.runtime_types import InferenceError


PRIOR = np.array([.60, .40])
TRANSITIONS = np.stack([channel(2, .94), channel(2, .06)])
PREFERENCE = np.array([.95, .05])
HABIT = np.array([80., 80.])


def timing(count):
    sources = tuple(EventSource(f"s{i}", field(i, "read")) for i in range(count))
    clocks = tuple(Component(f"c{i}", (f"s{i}",), sense=Rate(1 + i % 4)) for i in range(count))
    if count > 1:
        sources += (EventSource("copy", copy_of="s1"),)
    return ClockSpec(sources, "applied",
                     (*clocks, Component("motor", renew=Rate(3)),
                      Component("counts", parameters=("habit",), learn=Rate(2))))


def windows(count, link, *, reverse=False, contradiction=False):
    """One plant owns the applied action. Each other state is a fresh local latent."""
    order = reversed(range(1, count)) if reverse else None
    if count == 1:
        bank = scoped(sensor(2), "root")
        arrays = {"root/A": channel(2, .9), "root/D": PRIOR}
    else:
        bank, arrays = network(count, link=link, order=order)
    if contradiction:
        arrays[field(1, "A")] = np.array([[1., 1.], [0., 0.]])
    del bank.factors["root/prior"], bank.blobs["root/D"], arrays["root/D"]
    pairs = []
    for planning in (True, False):
        t = Template("plan") if planning else bank
        points = {"D": PRIOR, "B": TRANSITIONS, "E": HABIT / HABIT.sum()}
        if planning:
            points["C"] = PREFERENCE
            t.variables["root/x"] = VariableSpec("root/x", 2)
            t.factors["target"] = FactorSpec(
                "target", "categorical", {"out": "root/x"}, param_blobs={"statistic": "C"})
        for key in points:
            t.blobs[key] = BlobRef(key, f"{key}.npy")
        t.variables["prev"] = VariableSpec("prev", 2)
        t.variables["u"] = VariableSpec("u", 2)
        t.factors["start"] = FactorSpec("start", "categorical", {"out": "prev"},
                                         param_blobs={"statistic": "D"})
        t.factors["habit"] = FactorSpec("habit", "categorical", {"out": "u"},
                                         param_blobs={"statistic": "E"})
        t.factors["move"] = FactorSpec(
            "move", "transition_mixture", {"in": "prev", "selector": "u", "out": "root/x"},
            param_blobs={"matrices": "B"})
        t.learnables["habit"] = LearnableSpec("habit", "dirichlet", ("E",), ("habit",))
        boundary = (BeliefBinding("plant", ("plant",), "start", "root/x"),)
        if planning:
            t.agent = AgentSpec("u", boundary)
        else:
            t, (port,) = fan_out(t, "u", 1)
            t.ports.pop(port)
            t.ports["applied"] = PortSpec("applied", port, PortRole.DATA)
            t.agent = AgentSpec("u", boundary, "applied", "root/read")
            t.clock = timing(count)
            points.update(arrays)
        pairs.append((t, points))
    return pairs


def start(pairs, *, select="map", seed=19):
    return RollingAgent.from_templates(plan=pairs[0], filter=pairs[1], priors={"habit": HABIT},
                                       select=select, seed=seed)


def forecast(p, alpha):
    effect = TRANSITIONS @ p
    weight = np.exp(digamma(alpha) - digamma(alpha.sum())) * (effect @ PREFERENCE)
    return weight / weight.sum(), -np.log(weight.sum())


def exact_feedback(model, points, p, alpha, applied, values):
    """Integrate out local sensors, then smooth the explicitly unrolled transition."""
    matrix = points["B"][applied]
    predicted = matrix @ p
    sensors = replace(model, factors={k: v for k, v in model.factors.items() if k.startswith("root/")})
    total, marginals, rows = reference(sensors, {**points, "root/D": predicted}, values)
    after = marginals["root/x"]
    joint = matrix * p * (after / predicted)[:, None]
    previous = joint.sum(axis=0)
    habit = digamma(alpha.sum()) - digamma(alpha[applied])
    rows.pop(("factor", "root/prior"))
    rows["factor", "start"] = contribution(previous, p)
    rows["edge_entropy", "prev"] = -contribution(previous)
    rows["factor", "move"] = contribution(joint, matrix)
    rows["factor", "habit"] = habit
    rows["factor", "u/_fanout/eq0"] = 0.
    for name in ("u", "u/_fanout/peer"):
        rows["edge_entropy", name] = 0.
    return after, total + habit, rows


def unrolled(applied, link, cue):
    """Exhaust the short state histories independently of the rolling filter."""
    mass = np.zeros(2)
    for path in product(range(2), repeat=len(applied) + 1):
        weight = PRIOR[path[0]]
        for i, u in enumerate(applied, 1):
            weight *= TRANSITIONS[u, path[i], path[i-1]]
            if i == 2:
                weight *= .5 if link is None else (channel(2, .9) @ channel(2, link))[cue, path[i]]
        mass[path[-1]] += weight
    return mass / mass.sum(), -np.log(mass.sum())


def restart(agent, pairs, directory, *, legacy=False):
    import json

    path = directory / "boundary.npz"
    agent.checkpoint(path)
    if legacy:
        # The first clocked format stored only the outstanding command.
        with np.load(path, allow_pickle=False) as archive:
            data = dict(archive)
        for key in ("rolling:proposal", "rolling:digest", "checkpoint_fields"):
            data.pop(key)
        data["checkpoint_fields"] = json.dumps(sorted([*data, "checkpoint_fields"]))
        np.savez(path, **data)
    paths = []
    for i, (t, arrays) in enumerate(pairs):
        learner = Learnables(Engine(compile_template(t, arrays=arrays)), priors={"habit": HABIT})
        target = directory / f"window-{i}.cffgz"
        save_bundle(target, t, arrays, learnables=learner)
        paths.append(target)
    resumed = RollingAgent.from_bundles(*paths, select=agent.select, seed=188)
    resumed.restore(path)
    assert resumed.cursor == agent.cursor
    assert resumed.rng.bit_generator.state == agent.rng.bit_generator.state
    np.testing.assert_array_equal(agent.belief, resumed.belief)
    np.testing.assert_array_equal(resumed.learnables.params["habit"]["alpha"],
                                  agent.learnables.params["habit"]["alpha"])
    return resumed


def trace(pairs, link, cue, directory, *, select="map", legacy=False):
    """The controller never sees the reference computations or other agents' actions."""
    model, points = pairs[1]
    agent = start(pairs, select=select)
    control = start(pairs, select=select)
    p, alpha, pending = PRIOR, HABIT.copy(), np.zeros(2)
    rng = np.random.default_rng(19)
    applied, requests, evidence = [], [], 0.
    actual = packet("s1", 2, cue)
    tape = [[], [actual], [packet("copy", 3, cue, capture=2, origin=actual.id)], []]
    tolerance = 2e-5 if not jax.config.jax_enable_x64 else 1e-10
    for tick, events in enumerate(tape, 1):
        request = agent.propose()
        expected = control.propose()
        assert request.command == expected.command and request.tick == tick - 1
        if (tick - 1) % 3:
            assert request.held and request.command == applied[-1]
            assert request.free_energy is None
        else:
            q, cost = forecast(p, alpha)
            wanted = rng.choice(2, p=q) if select == "sample" else int(q.argmax())
            assert wanted == request.command
            np.testing.assert_allclose(request.probabilities, q, atol=tolerance)
            assert request.free_energy == pytest.approx(cost, abs=tolerance)
        assert agent.rng.bit_generator.state == rng.bit_generator.state
        if tick == 2:
            assert agent.cursor.phase.deferred and not agent.decision_due
            agent = restart(agent, pairs, directory, legacy=legacy)
            assert agent.act() == request.command
        requests.append(request.command)
        u = 1 - request.command if tick == 4 else request.command
        applied.append(u)
        for runtime in (agent, control):
            runtime.observe(u, events=events)
            if events:
                cursor = runtime.cursor
                runtime.observe(u, events=events)
                assert runtime.cursor is cursor
        assert agent.cursor == control.cursor and agent.cursor.execution.requested == request.command
        assert agent.cursor.execution.applied == u
        assert agent.rng.bit_generator.state == control.rng.bit_generator.state == rng.bit_generator.state
        values = [None] * 32
        if tick == 2:
            values[1] = cue
        p, total, rows = exact_feedback(model, points, p, alpha, u, values)
        result = agent.last_filter_result
        ledger = agent.filter.fe_breakdown(result.require_converged())
        terms = {(r.owner_kind, r.owner_name): r.total for r in ledger.entries}
        assert terms == pytest.approx(rows, abs=tolerance)
        assert ledger.total == pytest.approx(total, abs=4*tolerance)
        # Entropies of fan-out wires cancel analytically. Bound the native reduction
        # separately and accumulate the signed rows accurately across ticks.
        eps = np.finfo(result.state.messages.dtype).eps
        assert abs(ledger.total - fsum(terms.values())) <= 8 * eps * fsum(map(abs, terms.values()))
        evidence += fsum(cost for key, cost in terms.items() if key != ("factor", "habit"))
        known, exact = unrolled(applied, link, cue)
        assert evidence == pytest.approx(exact, abs=8*tolerance)
        np.testing.assert_allclose(p, known, atol=tolerance)
        np.testing.assert_allclose(agent.belief, known, atol=tolerance)
        np.testing.assert_array_equal(agent.belief, control.belief)
        assert agent.filter_energy == control.filter_energy
        pending[u] += 1
        if tick % 2 == 0:
            alpha += pending
            pending[:] = 0
        for runtime in (agent, control):
            np.testing.assert_array_equal(runtime.learnables.params["habit"]["alpha"], alpha)
            assert bool(runtime.cursor.phase.deferred) == bool(tick % 2)
        if tick == 3:
            assert agent.decision_due
            agent = restart(agent, pairs, directory)
    return requests, evidence


@pytest.mark.parametrize("x64", (False, True))
def test_remote_reversal_only_after_renewal_and_only_when_connected(tmp_path, x64):
    with jax.enable_x64(x64):
        independent, baseline = trace(windows(32, None), None, 1, tmp_path)
        neutral, score = trace(windows(32, .5), .5, 1, tmp_path)
        linked, _ = trace(windows(32, .9), .9, 1, tmp_path)
        changed, _ = trace(windows(32, .9), .9, 0, tmp_path)
        permuted, _ = trace(windows(32, .9, reverse=True), .9, 1, tmp_path, legacy=True)
        assert independent == neutral == changed == [0, 0, 0, 0]
        assert baseline == pytest.approx(score, abs=1e-5)
        assert linked == permuted == [0, 0, 0, 1]


def test_seeded_draws_only_at_decisions_survive_checkpoint(tmp_path):
    trace(windows(32, .9), .9, 1, tmp_path, select="sample")


@pytest.mark.parametrize("x64", (False, True))
@pytest.mark.parametrize("link", [None, .5, .9])
def test_impossible_branch_is_atomic_and_independent_actuator_survives(tmp_path, x64, link):
    with jax.enable_x64(x64):
        pairs = windows(32, link, contradiction=True)
        joint = start(pairs, select="sample")
        isolated = start(windows(1, None), select="sample")
        u = joint.act()
        assert isolated.act() == u
        for agent in (joint, isolated):
            agent.observe(u, events=[])
        assert joint.act() == isolated.act()
        cursor, belief = joint.cursor, joint.belief.copy()
        previous, energy = joint.last_filter_result, joint.filter_energy
        before = joint.learnables.params["habit"]["alpha"].copy()
        rng = joint.rng.bit_generator.state
        impossible = [packet("s1", 2, 1)]
        with pytest.raises(InferenceError) as error:
            joint.observe(u, events=impossible)
        assert error.value.result.status is RunStatus.INFEASIBLE
        assert joint.cursor is cursor and joint.last_filter_result is previous
        assert joint.filter_energy == energy and joint.rng.bit_generator.state == rng
        np.testing.assert_array_equal(joint.learnables.params["habit"]["alpha"], before)
        np.testing.assert_array_equal(joint.belief, belief)
        restored = restart(joint, pairs, tmp_path)
        with pytest.raises(InferenceError):
            restored.observe(u, events=impossible)
        with pytest.raises(ValueError, match="feedback changed"):
            restored.observe(u, events=[])
        assert restored.cursor == cursor and restored.tick == 1
        isolated.observe(u, events=[])
        assert isolated.tick == 2 and isolated.last_filter_result.status is RunStatus.CONVERGED
        np.testing.assert_array_equal(isolated.learnables.params["habit"]["alpha"],
                                      HABIT + 2 * np.eye(2)[u])


def cyclic_network(count):
    """An extra compatibility factor closes one loop through the shared root."""
    model, points = network(count, link=.78, accuracy=.81)
    taps = []
    for i in (1, 2):
        model, (name,) = fan_out(model, field(i, "x"), 1)
        taps.append(name)
    taps = [model.ports.pop(name).variable for name in taps]
    model.factors["compatibility"] = FactorSpec(
        "compatibility", "matrix_cat", {"in": taps[0], "out": taps[1]}, param_blobs={"matrix": "K"})
    model.blobs["K"] = BlobRef("K", "K.npy")
    points["K"] = channel(2, .73)
    return model, points


def enumerate_cycle(points, readings):
    # Other unobserved leaves integrate to one, so only eight paths remain.
    p = np.zeros((3, 2))
    for x in product(range(2), repeat=3):
        weight = points["root/D"][x[0]] * points["K"][x[2], x[1]]
        for i in (1, 2):
            weight *= points[field(i, "L")][x[i], x[0]]
        for i, y in enumerate(readings):
            if y is not None:
                weight *= points[field(i, "A")][y, x[i]]
        p[np.arange(3), x] += weight
    z = p[0].sum()
    return p / z, -np.log(z)


@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.parametrize("schedule", ["auto", "flood"])
def test_cycle_records_bethe_error_against_cold_enumeration(x64, schedule):
    with jax.enable_x64(x64):
        records = []
        for size in (3, 32):
            model, points = cyclic_network(size)
            engine = Engine(compile_template(model, arrays=points), schedule=schedule)
            scores = []
            tol = 2e-6 if not x64 else 1e-11
            for readings in ((None,) * 3, (None, 1, 1)):
                truth, exact = enumerate_cycle(points, readings)
                data = {field(i, "read"): y for i, y in enumerate(readings)}
                cold = engine.bind_data(engine.init_state(), data)
                result = engine.run(cold, 250, tol=tol, damp=.2)
                state = result.require_converged()
                one = engine.step(state, damp=0.)
                residual = float(np.max(np.abs(one.messages - state.messages)))
                q = engine.marginals(state)
                local = np.stack([q[field(i, "x")] for i in range(3)])
                error = np.max(np.abs(local - truth))
                ledger = engine.fe_breakdown(state)
                assert {r.owner_kind for r in ledger.entries} == {"edge_entropy", "factor"}
                signed = fsum(r.total for r in ledger.entries)
                assert signed == pytest.approx(ledger.total, abs=64 * size * np.finfo(state.messages.dtype).eps)
                assert np.isfinite(signed) and residual <= 64 * tol
                scores.append((signed, exact))
            cost, expected = np.subtract(scores[1], scores[0])
            # This ferromagnetic loop has a nonzero, reproducible approximation error.
            assert 0 < error < .1 and 0 < abs(cost - expected) < .2
            print(f"{size=} {x64=} {schedule=} status={result.status.value} {residual=:g} "
                  f"max_marginal_error={error:.8f} signed_FE={signed:.8f} "
                  f"conditional_FE={cost:.8f} exact_conditional_FE={expected:.8f}")
            records.append((cost, error))
        np.testing.assert_allclose(records[0], records[1], atol=16 * tol, rtol=0)


def test_disjoint_clocked_bank_matches_one_actuator_and_independent_members(monkeypatch):
    from cffg import Colony
    from test_engine_contracts import record_compiled_batches

    batches = record_compiled_batches(monkeypatch)
    separate, bank = start(windows(1, None)), start(windows(32, None))
    other = Colony(schedule="flood")
    ids = [other.spawn(sensor(2), {"D": np.full(2, .5), "A": channel(2, .9)}) for _ in range(31)]
    for tick in range(1, 5):
        action = separate.act()
        assert bank.act() == action
        data = {i: (tick+i) % 2 for i in range(32) if tick % (1+i % 4) == 0}
        events = [packet(f"s{i}", tick, value) for i, value in data.items()]
        separate.observe(action, events=events[:1])
        for i, iid in enumerate(ids, 1):
            other.bind(iid, {"read": data.get(i)})
        independent = other.run(32, tol=1e-8)
        bank.observe(action, events=events)
        assert len(batches[-1][0]) == len(ids)
        np.testing.assert_allclose(separate.belief, bank.belief, atol=1e-10)
        q = bank.filter.marginals(bank.last_filter_result.require_converged())
        for i, iid in enumerate(ids, 1):
            assert independent[iid].status is RunStatus.CONVERGED
            np.testing.assert_allclose(q[field(i, "x")], other.marginals(iid)["x"], atol=1e-10)
        # A sum is valid exactly here because the Template factorizes over these blocks.
        expected = separate.filter_energy + fsum(r.free_energies[-1] for r in independent.values())
        assert bank.filter_energy == pytest.approx(expected, abs=1e-10)
        np.testing.assert_array_equal(bank.learnables.params["habit"]["alpha"],
                                      separate.learnables.params["habit"]["alpha"])


@pytest.mark.slow
@pytest.mark.parametrize("x64", [True, False])
@pytest.mark.parametrize("count", [32, 320])
@pytest.mark.parametrize("link", [None, .5, .9])
def test_hundred_tick_control_cost_and_trace(count, link, x64):
    with jax.enable_x64(x64):
        benchmark(count, link, x64)


def benchmark(count, link, x64):
    import json

    eps = np.finfo(np.float64 if x64 else np.float32).eps
    belief_error = cost_error = 0.

    begin = perf_counter()
    pairs = windows(count, link)
    agent = start(pairs, select="sample")
    model, _ = pairs[1]
    engines = agent.plan, agent.filter
    programs = tuple(e._schedule_program for e in engines)
    p, alpha, delta = PRIOR, HABIT.copy(), np.zeros(2)
    rng = np.random.default_rng(19)
    sizes, times = [], []
    started = perf_counter()
    for step in range(100):
        tick = step + 1
        events = [packet(f"s{i}", tick, (i//4 + tick) % 2)
                  for i in range(count) if tick % (1 + i % 4) == 0]
        t0 = perf_counter()
        command = agent.act()
        applied = 1 - command if tick % 13 == 0 else command
        agent.observe(applied, events=events)
        times.append(perf_counter() - t0)
        assert (agent.plan, agent.filter) == engines
        assert all(e._schedule_program is program for e, program in zip(engines, programs, strict=True))
        assert agent.tick == tick and agent.last_filter_result.status is RunStatus.CONVERGED

        # Forward elimination in log space avoids tiny products at large fan-out.
        if step % 3 == 0:
            probs, _ = forecast(p, alpha)
            expected_action = rng.choice(2, p=probs)
        assert command == expected_action
        assert rng.bit_generator.state == agent.rng.bit_generator.state
        expected_action = applied
        logp = np.log(TRANSITIONS[applied] @ p)
        channel_matrix = channel(2, .9)
        branch = channel_matrix @ channel(2, .5 if link is None else link)
        for event in events:
            logp += np.log((channel_matrix if event.id.source == "s0" else branch)[event.value])
        log_z = np.logaddexp.reduce(logp)
        p = np.exp(logp - log_z)
        belief_error = max(belief_error, np.max(np.abs(agent.belief - p)))
        expected_cost = digamma(alpha.sum()) - digamma(alpha[applied]) - log_z
        cost_error = max(cost_error, abs(agent.filter_energy - expected_cost))
        delta[applied] += 1
        if tick % 2 == 0:
            alpha += delta
            delta[:] = 0
        np.testing.assert_array_equal(agent.learnables.params["habit"]["alpha"], alpha)
        if tick in (5, 50, 99, 100):
            states = (agent.last_plan_result.state, agent.last_filter_result.state)
            sizes.append(sum(state_storage(state)["state_bytes"] for state in states)
                         + len(json.dumps(agent.cursor.checkpoint(model.clock)).encode())
                         + agent.belief.nbytes + alpha.nbytes)
    assert max(sizes) - min(sizes) < 16 * count + 512
    print(f"{count=} {link=} {x64=} {belief_error=:.3g} {cost_error=:.3g} "
          f"rebuilds=0 build_ms={1000*(started-begin):.2f} first_ms={1000*times[0]:.2f} median_ms={1000*np.median(times[4:]):.2f} "
          f"p95_ms={1000*np.percentile(times[4:], 95):.2f} peak_sample_bytes={max(sizes)}")
    # A joint ledger reduces O(count) signed terms. The root uses a tree of copies.
    assert belief_error < 64 * eps * np.ceil(np.log2(count))
    assert cost_error < 32 * eps * count
