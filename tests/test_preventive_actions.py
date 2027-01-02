"""Finite shared-action choices against independent sigmoid-normal integrals."""

from dataclasses import replace

import jax
import numpy as np
import pytest
from scipy.special import expit, roots_hermitenorm

from cffg import Colony, Engine, RollingAgent, RunStatus, goals
from cffg.core import CarrySpec, ClockSpec, EventSource, PlateSpec, PortRole, PortSpec, Template, VariableSpec
from cffg.core.clock import Execution
from cffg.vm.runtime_types import _replace
from test_recurrent_regions import attach_sensor, chain, equality, factor


def preventive(*, offsets=(0., 0.), slopes=(1., 1.), steps=2, cost=np.log(9.)):
    t, a = chain(steps, bank=(0., 0.), variances=(.0625, .0625))
    t.carries.clear()
    t.learnables.clear()
    t.variables["u"] = VariableSpec("u", dim=1)
    t.ports["motor"] = PortSpec("motor", "u", PortRole.DATA)
    factor(t, a, "motion0", "gaussian_switched_affine",
           {"out": "next0", "x0": "input0", "x1": "u", "selector": "sel0"},
           matrix=np.ones((2, 1, 2)), offset=np.array(offsets)[:, None],
           cov=np.full((2, 1, 1), .0625))
    a[f"gate{steps-1}/weights"][:, 0, 0] = slopes
    if steps == 2:
        t.variables["seen"] = VariableSpec("seen", 2)
        t.variables["branch"] = VariableSpec("branch", 2)
        t.ports["seen"] = PortSpec("seen", "seen", PortRole.DATA)
        second = t.factors["gate1"]
        t.factors["gate1"] = replace(second, edges={**second.edges, "in": "branch"})
        equality(t, a, "junction", "label0", "branch", "seen")
    terminal = f"label{steps-1}"
    t.ports[terminal] = replace(t.ports[terminal], role=PortRole.GOAL)
    rule = goals.var("regime").one_of([1]).prefer(miss_cost=cost)
    return goals.lower(t, a, bindings={"regime": terminal}, goals={"terminal": rule},
                       dtype=np.float64 if jax.config.x64_enabled else np.float32)


GRID = np.arange(-2., 3.)[:, None]


def objective(rows, offsets, slopes):
    """Integrate the physical sigmoid under x1|u,i, before seeing a goal."""
    x, weights = roots_hermitenorm(64)
    value = rows + np.asarray(offsets)
    argument = value[..., None] + np.sqrt(.125) * x
    risk = expit(argument * np.asarray(slopes)[:, None]) @ (weights / np.sqrt(2*np.pi))
    return -np.log(.9 - .8*risk.mean(axis=1)), risk


@pytest.mark.parametrize("x64", (True, False))
def test_prevention_vanishes_with_state_independent_gate(x64):
    with jax.enable_x64(x64):
        for slope in (1., 0.):
            t, a = preventive(slopes=(slope, slope))
            e = Engine.from_template(t, arrays=a)
            state = e.init_state()
            decision = e.plan(state, action_edges="u", candidates=GRID)
            assert decision.status == RunStatus.CONVERGED and decision.mode == "shared"
            assert not decision.action_marginals and decision.evidence_bound is None
            expected, risk = objective(GRID, (0., 0.), (slope, slope))
            np.testing.assert_allclose(decision.scores, expected, atol=.006)
            if slope:
                assert risk[0, 0] < risk[-1, 0]
                np.testing.assert_array_equal(decision.command, [-2.])
                assert decision.free_energy == min(decision.scores)
                assert e.bfe(decision.result.require_converged()) == pytest.approx(
                    decision.free_energy, abs=2.e-5)
            else:
                np.testing.assert_allclose(decision.scores, np.log(2), atol=4.e-6)
            assert not np.asarray(state.g_mask).any()


@pytest.mark.parametrize("x64", (True, False))
def test_one_command_beats_averaging_the_two_conditional_commands(x64):
    with jax.enable_x64(x64):
        pair = (1., -1.)
        t, a = preventive(offsets=pair, slopes=pair)
        e = Engine.from_template(t, arrays=a, schedule="flood", reserve=True)
        expected, risk = objective(GRID, pair, pair)
        commands = []
        state = e.init_state()
        for i in range(2):
            single = e.plan(e.bind_data(state, {"seen": i}), action_edges="u", candidates=GRID)
            assert single.status == RunStatus.CONVERGED
            commands.append(single.command)
            np.testing.assert_array_equal(single.command, GRID[np.argmin(risk[:, i])])
        mean = np.mean(commands, axis=0)
        np.testing.assert_array_equal(mean, [0.])
        for grid in (GRID, GRID[::-1]):
            decision = e.plan(state, action_edges=["u"], candidates=grid)
            assert decision.status == RunStatus.CONVERGED
            np.testing.assert_allclose(decision.scores, expected, atol=.006)
            np.testing.assert_array_equal(decision.command, [-2.])
            assert decision.free_energy < decision.scores[2] - .2
            assert expected[0] == pytest.approx(min(expected))
            assert risk[0].mean() < risk[2].mean() - .1


def test_two_plated_inputs_share_one_decision_and_match_colony():
    t, a = preventive()
    panel = Template("parallel", plates={"unit": PlateSpec(t, (2,))})
    e = Engine.from_template(panel, arrays=a, schedule="flood", reserve=True)
    decision = e.plan(e.init_state(), action_edges=["unit/0/u", "unit/1/u"], candidates=GRID)
    state = decision.result.require_converged()
    assert e.arena.reserved_layout
    for i in range(2):
        np.testing.assert_array_equal(e.gaussian_marginal(state, f"unit/{i}/u")[0], decision.command)
    colony = Colony()
    ids = [colony.spawn(t, a, observations={"motor": u}) for u in GRID]
    results = colony.run(100, tol=1e-7)
    for k in ids:
        results[k].require_converged()
    np.testing.assert_allclose(decision.scores, [2 * results[k].free_energies[-1] for k in ids],
                               atol=1.e-7)


def test_sparse_source_and_signed_exterior_are_admissible():
    t, a = preventive(slopes=(0., 0.))
    a["bank/mean"] = np.array([[2.], [-2.]])
    a["bank/cov"] = np.ones((2, 1, 1))
    attach_sensor(t, a)
    for mass in ([.5, .5], [0., 1.]):
        a["mode/statistic"] = np.asarray(mass)
        e = Engine.from_template(t, arrays=a)
        decision = e.plan(e.init_state(), action_edges="u", candidates=GRID)
        state = decision.result.require_converged()
        expected = .5 * np.log(4 * np.pi) + 1. + np.log(2.)
        np.testing.assert_allclose(decision.scores, expected, atol=2.e-6)
        slot = e.arena.hybrid_regions[0].slots[0][1]
        precision = state.g_lam[e.arena.g_lam_indices(slot, 1)][0, 0]
        assert precision == pytest.approx(-1/3 if mass[0] else 1., abs=1.e-6)
        if not mass[0]:
            assert not e.recurrence_pair_beliefs(state)["gate0"]["pair_support"][0].any()


def test_exhaustion_failed_tilt_or_nonfinite_member_cannot_publish(monkeypatch):
    with pytest.raises(ValueError, match="finite"):
        preventive(cost=np.nan)
    t, a = preventive()
    e = Engine.from_template(t, arrays=a)
    initial = e.init_state()
    addr = e.arena.member_of["motion0"].parameter("cov")
    broken = _replace(initial, params={**initial.params, addr.key: -initial.params[addr.key]})

    def check(state, n, status):
        decision = e.plan(state, action_edges="u", candidates=GRID, n_iters=n)
        assert decision.status == decision.result.status == status
        assert decision.command is None and not decision.scores and np.isinf(decision.free_energy)
        assert decision.result.failure is not None and not np.asarray(state.g_mask).any()

    check(initial, 1, RunStatus.BUDGET_EXHAUSTED)
    check(broken, 100, RunStatus.DIVERGED)
    solve = e.run
    calls = []

    def miss_one(*args, **kwargs):
        outcome = solve(*args, **kwargs)
        outcome.require_converged()
        calls.append(outcome)
        return replace(outcome, free_energies=(np.nan,)) if len(calls) == 3 else outcome

    monkeypatch.setattr(e, "run", miss_one)
    check(initial, 100, RunStatus.DIVERGED)
    assert len(calls) == len(GRID)


def test_invalid_grids_and_ambiguous_solver_options_are_refused():
    with jax.enable_x64(False):
        t, a = preventive()
        e = Engine.from_template(t, arrays=a)
        initial = e.init_state()
        for table in ([], [1., 2.], [[1., 0.]], [[np.nan]], [[1.e100]], [[1.], [1. + 1.e-10]]):
            with pytest.raises(ValueError, match="commands|table"):
                e.plan(initial, action_edges="u", candidates=table)
        for edge in ("seen", "next1"):
            with pytest.raises(ValueError, match="input"):
                e.plan(initial, action_edges=edge, candidates=GRID)
        for settings in (dict(tol=None), dict(n_iters=-1), dict(mode="exact"),
                         dict(max_paths=5), dict(outer_solver="trust_region")):
            with pytest.raises(ValueError):
                e.plan(initial, action_edges="u", candidates=GRID, **settings)


def test_fifty_one_commands_twenty_transitions_same_active_scores():
    with jax.enable_x64(False):
        t, a = preventive(steps=20)
        rows = np.linspace(-2., 2., 51)[:, None]
        scores = []
        for reserve in (False, True):
            e = Engine.from_template(t, arrays=a, schedule="flood", reserve=reserve)
            decision = e.plan(e.init_state(), action_edges="u", candidates=rows, mode="shared")
            assert decision.status == RunStatus.CONVERGED
            np.testing.assert_array_equal(decision.command, rows[0])
            assert len(decision.scores) == len(rows)
            scores.append(decision.scores)
        np.testing.assert_allclose(*scores, atol=2.e-5)


def test_clocked_planning_respects_carried_prior_after_override_and_restart(tmp_path):
    t, a = preventive()
    t.clock = ClockSpec((EventSource("label", "seen"),), action_port="motor")
    t.carries["joint"] = CarrySpec("joint", ("label", "position"), "bank", "next1")
    e = Engine.from_template(t, arrays=a)
    agent = RollingAgent.from_engine(e, n_iters=100, tol=1.e-7)

    def check(agent):
        before = agent.boundary()
        choice = e.plan(agent.state, cursor=agent.cursor, action_edges="u", candidates=GRID)
        choice.result.require_converged()
        for u, score in zip(GRID, choice.scores, strict=True):
            preview = agent.forecast(Execution(u, u), expected=before)
            preview.result.require_converged()
            assert score == pytest.approx(preview.result.free_energies[-1], abs=2.e-7)
        assert before == agent.boundary()
        return choice

    first = check(agent)
    np.testing.assert_array_equal(first.command, [-2.])
    agent.observe(GRID[-1], events=()).result.require_converged()
    agent.checkpoint(tmp_path / "override.npz")
    replay = RollingAgent.from_engine(e, n_iters=100, tol=1.e-7)
    replay.restore(tmp_path / "override.npz")
    second = check(replay)
    assert replay.tick == 1
    assert second.scores[2] > first.scores[2] + .2
    with pytest.raises(ValueError, match="scheduled learner"):
        e.plan(replay.state, cursor=replay.cursor, action_edges="u", candidates=GRID, learner=object())
