"""Wave 1.5. Couple physical time, event ownership, learning and action choice."""

from dataclasses import replace

import jax
import numpy as np
import pytest
from scipy.special import softmax

from cffg import Engine, Learnables, RollingAgent, RunStatus, compile_template, save_bundle, set_params
from cffg.core import ClockSpec, Component, EventSource, Execution, Rate, TerminationGate, TickCursor
from cffg.vm.runtime_types import InferenceError
from test_clock import packet
from test_component_schedules import ledger
from test_connected_decisions import (
    HABIT, PRIOR, exact_feedback, forecast, restart, start, windows,
)
from test_context_planning import controller, preference
from test_two_rate_credit import expanded, model
from test_gaussian_agent import window
from test_interior_gfe import optimize


def at_eight(tables, cue, tmp_path):
    """The slow transition stays fixed through tick 24. The motor renews every tick."""
    p, t, d, b, a = tables
    c, e = preference(a.dtype)
    tol = 512*np.finfo(a.dtype).eps

    def make():
        return controller(tables, (c, e), period=24, priors={"B": 4*b, "T": 4*t})

    agent = make()
    joint = np.outer(p, d).astype(float)
    history, chosen = [], []
    expected_counts = 4*b.astype(float)
    for tick in range(1, 25):
        proposal = agent.propose()
        assert not proposal.held
        command = proposal.command
        chosen.append(command)
        if tick == 9:
            # Directly optimize both simplexes for every regime and action.
            mass = joint.sum(1)
            weights = np.zeros(b.shape[:2])
            for r, u in np.ndindex(weights.shape):
                prior = b[r, u] @ (joint[r]/mass[r])
                *_, cost = optimize(a.astype(float), c.astype(float), prior, e[:, r].astype(float))
                weights[r, u] = mass[r]*np.exp(-cost)
            q = softmax(np.log(weights.sum(0)))
            # Finite-difference BFGS in the independent reference uses double precision.
            np.testing.assert_allclose(proposal.probabilities, q, atol=max(tol, 2*np.sqrt(np.finfo(float).eps)), rtol=0)
            print(f"{a.dtype.name} cue={cue} P(command 1)={proposal.probabilities[1]:.8f}")
            assert command == q.argmax()
        value = cue if tick == 8 else None
        events = [] if value is None else [packet("reading", tick, value)]
        history.append((b[:, command], value))
        joint = np.einsum("rji,ri->rj", b[:, command], joint)
        if value is not None:
            joint *= a[value]
        joint /= joint.sum()
        agent.observe(command, events=events)
        result = agent.last_filter_result
        assert result.status is RunStatus.CONVERGED
        assert result.phases.observed == (() if value is None else ("reading",))
        assert result.period_complete == (tick == 24)
        np.testing.assert_allclose(result.joint, joint, atol=tol, rtol=0)
        if tick == 8:
            path = tmp_path/"after-reading.npz"
            agent.checkpoint(path)
            agent = make()
            agent.restore(path)
            assert agent.tick == 8 and agent.parent_periods == 0
    end, pairs, cost = expanded(np.outer(p, d), history, a, "two_pass")
    np.testing.assert_allclose(end, joint, atol=tol, rtol=0)
    np.testing.assert_allclose(t @ end, agent.current_joint, atol=tol, rtol=0)
    assert result.free_energy == pytest.approx(cost, abs=tol)
    assert agent.credit_totals["T"] == (1, 0, 0)
    if cue is not None:
        # A two-tick lag leaves transitions six through eight eligible at the cue.
        for i in (5, 6, 7):
            expected_counts[:, chosen[i]] += pairs[i]
    np.testing.assert_allclose(agent.concentrations["B"].reshape(b.shape), expected_counts, atol=tol, rtol=0)
    return chosen


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_fast_motor_can_change_inside_one_slow_period(dtype, tmp_path):
    with jax.enable_x64(dtype is np.float64):
        tables = model(dtype)
        absent = at_eight(tables, None, tmp_path)
        present = at_eight(tables, 1, tmp_path)
        assert absent[:8] == present[:8] == [0]*8
        assert (absent[8], present[8]) == (0, 1)


def interrupted(link, *, contradiction=False):
    plan, (t, points) = windows(3, link, contradiction=contradiction)
    gate = TerminationGate((("left", 24), ("right", 24)), observed="s2")
    clock = ClockSpec((*t.clock.sources, EventSource("cut", kind="stop")), "applied", (
        Component("local", ("s0",)),
        Component("remote", ("s1",), sense=Rate(2), infer=Rate(2)),
        Component("other", ("s2",), sense=Rate(3), infer=Rate(3)),
        Component("renew", after=("local",), gate=gate, infer="ending"),
        Component("learn", parameters=("habit",), learn=Rate(3)),
    ))
    return plan, (replace(t, clock=clock), points)


def compare_plant(link, tmp_path, tol):
    pairs = interrupted(link)
    template, arrays = pairs[1]
    rolling = start(pairs)
    engine = Engine(compile_template(template, arrays=arrays))
    learner = Learnables(engine, priors={"habit": HABIT})
    cursor = TickCursor()
    p, alpha, pending = PRIOR.copy(), HABIT.copy(), np.zeros(2)
    remote = packet("s1", 8, 1)
    delivered = {
        3: [packet("s2", 3, None)],
        8: [remote, packet("cut", 8, True)],
        9: [packet("copy", 9, 1, capture=8, origin=remote.id)],
        12: [packet("s2", 12, 1)],
    }
    choices = []
    trace = []
    errors = []
    for tick in range(1, 13):
        request = rolling.propose()
        assert request.held == (tick not in (1, 9))
        if request.held:
            assert request.free_energy is None and request.command == choices[-1]
        else:
            q, cost = forecast(p, alpha)
            # The rolling planner stops when the FE change reaches 1e-10.
            np.testing.assert_allclose(request.probabilities, q, atol=max(tol, 1e-10), rtol=0)
            assert request.free_energy == pytest.approx(cost, abs=max(tol, 1e-10))
            assert request.command == q.argmax()
            choices.append(request.command)
        if tick == 6:
            assert rolling.cursor.remaining == 19 and rolling.cursor.phase.deferred
            rolling = restart(rolling, pairs, tmp_path)
            assert rolling.propose().command == request.command
        u = request.command
        primitive = 1-u if tick == 11 else u
        executed = Execution(u, primitive, requested=request.command)
        events = delivered.get(tick, [])
        initial = engine.init_state()
        params = set_params(engine, initial.params, {"start": {"statistic": p}})
        outcome = engine.run_tick(replace(initial, params=params), cursor, 60, events=events[::-1],
                                  execution=executed, learner=learner, tol=1e-12)
        cursor, learner = outcome.cursor, outcome.learner
        rolling.observe(executed, events=events)
        if events:
            rolling.observe(executed, events=events)
        assert rolling.cursor == cursor and cursor.execution == executed
        phases = outcome.phases
        assert ("remote" in phases.infer) == (tick % 2 == 0)
        assert ("other" in phases.infer) == (tick % 3 == 0)
        observed = {8: ("s1",), 12: ("s2",)}.get(tick, ())
        assert phases.observed == observed
        assert rolling.decision_due == (tick in (8, 12))
        assert cursor.phase.interval.disposition == {8: "interrupted", 12: "completed"}.get(tick)
        values = [None, 1 if tick == 8 else None, 1 if tick == 12 else None]
        p, total, terms = exact_feedback(template, arrays, p, alpha, primitive, values)
        actual = rolling.last_filter_result
        assert actual.status is outcome.result.status is RunStatus.CONVERGED
        for runtime, state in ((rolling.filter, actual.state), (engine, outcome.state)):
            posterior = runtime.marginals(state)["root/x"]
            rows = ledger(runtime, state)
            cost = runtime.fe_breakdown(state).total
            np.testing.assert_allclose(posterior, p, atol=tol, rtol=0)
            assert rows == pytest.approx(terms, abs=tol)
            assert cost == pytest.approx(total, abs=tol)
            errors.append((max(abs(posterior - p)), max(abs(rows[k] - terms[k]) for k in rows),
                           abs(cost - total)))
        pending[primitive] += 1
        if tick % 3 == 0:
            alpha += pending
            pending.fill(0)
        np.testing.assert_array_equal(rolling.learnables.params["habit"]["alpha"], alpha)
        np.testing.assert_array_equal(learner.params["habit"]["alpha"], alpha)
        trace.append((cursor.tick, cursor.remaining, rolling.decision_due))
    q_error, row_error, fe_error = np.max(errors, axis=0)
    print(f"link={link} choices={choices} posterior={q_error:.3g} row={row_error:.3g} FE={fe_error:.3g}")
    return choices, trace


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_sibling_rates_held_option_and_restart_across_topologies(dtype, tmp_path):
    with jax.enable_x64(dtype is np.float64):
        tol = 256*np.finfo(dtype).eps
        independent, trace = compare_plant(None, tmp_path, tol)
        neutral, baseline = compare_plant(.5, tmp_path, tol)
        connected, causal = compare_plant(.9, tmp_path, tol)
        assert independent == neutral == [0, 0]
        assert connected == [0, 1]
        assert trace == baseline == causal
        assert compare_affine(tmp_path, tol) == trace


def compare_affine(tmp_path, tol):
    """Same nonzero resume phase, with Gaussian motor and continuous evidence."""
    plan = tmp_path/"plan.cffgz"
    filt = tmp_path/"sensor.cffgz"
    bare = tmp_path/"single.cffgz"
    save_bundle(plan, *window(True))
    template, arrays = window(False)
    save_bundle(bare, template, arrays)
    gate = TerminationGate((("left", 24), ("right", 24)))
    clock = ClockSpec((EventSource("analog", "reading"), EventSource("cut", kind="stop")),
                      components=(Component("sensor", ("analog",), sense=Rate(2), infer=Rate(2)),
                                  Component("motor", gate=gate, infer="ending")))
    save_bundle(filt, replace(template, clock=clock), arrays)
    agent = RollingAgent.from_bundles(plan, filt)
    original = RollingAgent.from_bundles(plan, bare)
    mean, cov = arrays["m"], arrays["P"]
    a, b = arrays["A"], arrays["B"]
    trace = []
    for tick in range(1, 13):
        preview = {"target": [.5]}
        command = agent.propose(preview)
        reference = original.propose(preview)
        assert command.status is reference.status is RunStatus.CONVERGED
        assert command.held == (tick not in (1, 9))
        if not command.held:
            np.testing.assert_array_equal(command.command, reference.command)
            assert command.free_energy == reference.free_energy
        else:
            np.testing.assert_allclose(command.command, previous, atol=tol, rtol=0)
        if tick == 6:
            assert agent.cursor.remaining == 19 and not agent.decision_due
            path = tmp_path/"held.npz"
            agent.checkpoint(path)
            agent = RollingAgent.from_bundles(plan, filt)
            agent.restore(path)
            np.testing.assert_array_equal(agent.propose(preview).command, command.command)
        primitive = [.1 if tick <= 8 else -.25]
        previous = primitive
        value = [tick/10] if tick in (2, 8, 10) else None
        events = [] if value is None else [packet("analog", tick, value)]
        if tick in (8, 12):
            events.append(packet("cut", tick, True))
        execution = Execution(int(tick > 8), primitive)
        agent.observe(execution, events=events)
        original.observe(primitive, value)
        if events:
            agent.observe(execution, events=events)
        assert agent.cursor.execution.primitive == tuple(primitive)
        assert agent.filter_energy == original.filter_energy
        mean, cov = a @ mean + b @ primitive, a @ cov @ a.T + arrays["Q"]
        cost = 0.
        if value is not None:
            variance = cov[0, 0] + arrays["R"][0, 0]
            residual = value[0] - mean[0]
            gain = cov[:, 0] / variance
            mean = mean + gain*residual
            cov = cov - np.outer(gain, cov[0])
            cost = .5*(np.log(2*np.pi*variance) + residual**2/variance)
        for x, y, expected in zip(agent.belief, original.belief, (mean, cov), strict=True):
            np.testing.assert_array_equal(x, y)
            np.testing.assert_allclose(x, expected, atol=tol, rtol=tol)
        assert agent.filter_energy == pytest.approx(cost, abs=tol, rel=tol)
        trace.append((agent.tick, agent.cursor.remaining, agent.decision_due))
    return trace


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_impossible_sibling_aborts_an_interruption_in_both_paths(dtype, tmp_path):
    with jax.enable_x64(dtype is np.float64):
        pairs = interrupted(.9, contradiction=True)
        template, arrays = pairs[1]
        rolling = start(pairs)
        engine = Engine(compile_template(template, arrays=arrays))
        learner = Learnables(engine, priors={"habit": HABIT})
        u = rolling.act()
        action = Execution(u, u, u)
        live = engine.run_tick(engine.init_state(), TickCursor(), 60, events=[],
                               execution=action, learner=learner)
        rolling.observe(action, events=[])
        assert live.cursor == rolling.cursor and rolling.propose().held
        events = [packet("cut", 2, True), packet("s1", 2, 1)]
        initial = engine.init_state()
        params = set_params(engine, initial.params, {"start": {"statistic": rolling.belief}})
        prior = replace(initial, params=params)
        token = engine.boundary(prior, live.cursor, learner=live.learner)
        failed = engine.run_tick(prior, live.cursor, 60, events=events,
                                 execution=action, learner=live.learner, expected=token)
        assert engine.boundary(failed).revision == token.revision
        assert failed.cursor is live.cursor and failed.state is prior
        assert failed.learner is live.learner and failed.phases.ending is None
        before = rolling.belief.copy()
        previous = rolling.boundary()
        assert previous.held
        for replay in (False, True):
            if replay:
                rolling = restart(rolling, pairs, tmp_path)
            with pytest.raises(InferenceError) as exc:
                rolling.observe(action, events=events)
            assert exc.value.result.status is failed.result.status is RunStatus.INFEASIBLE
            facts = rolling.boundary()
            assert facts.cutoff != previous.cutoff and facts.evidence == previous.evidence
            assert facts.failure == exc.value.result.failure
            with pytest.raises(ValueError, match="stale"):
                rolling.observe(action, events=events, expected=previous)
            assert rolling.boundary() == facts
            np.testing.assert_array_equal(rolling.belief, before)
            assert rolling.cursor == live.cursor and rolling.cursor.remaining == 23
            assert not rolling.decision_due
            np.testing.assert_array_equal(rolling.learnables.params["habit"]["alpha"], HABIT)
