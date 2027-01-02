"""Commanded sensing with an unobserved mode and an explicit GFE ledger."""

from dataclasses import replace

import jax
import numpy as np
import pytest
from scipy.special import softmax

from cffg import Engine, RollingAgent, RunStatus, compile_template, save_bundle
from cffg.core import (
    ConstraintKind, ConstraintSpec, HybridFilterSpec, HybridPlanSpec, ModelError,
    PortRole, PortSpec, Template, VariableSpec, fan_out,
)
from cffg.vm.runtime_types import InferenceError
from test_multiparent_gaussian import factor


CHANNEL = np.array([[.875, .125], [.125, .875]])


def window(plan, cost=.5, *, channel=CHANNEL, horizon=1, gains=(.25, 1.), habit=None):
    t, a = Template("forecast" if plan else "measurement"), {}
    t.variables.update(x0=VariableSpec("x0", dim=1), z=VariableSpec("z", dim=1),
                       a=VariableSpec("a", cardinality=2), s=VariableSpec("s", cardinality=2))
    factor(t, a, "prior", "gaussian", {"out": "x0"}, mean=[0.], cov=[[1.]])
    n = horizon - 1 if plan else 0
    for i in range(n):
        name = f"x{i+1}"
        t.variables[name] = VariableSpec(name, dim=1)
        factor(t, a, f"delay{i}", "gaussian_linear", {"in": f"x{i}", "out": name},
               matrix=[[.5]], offset=[0.], cov=[[.75]])
    factor(t, a, "channel", "matrix_cat", {"in": "a", "out": "s"}, matrix=channel)
    factor(t, a, "sensor", "gaussian_mixture_linear",
           {"in": f"x{n}", "out": "z", "selector": "s"},
           matrix=np.reshape(gains, (2, 1, 1)), offset=[[0.], [0.]], cov=[[[1.]], [[1/16]]])
    args = (("level",), "prior", ("idle", "probe"))
    if plan:
        factor(t, a, "cost", "categorical", {"out": "a"},
               statistic=softmax([0., -cost]) if habit is None else habit)
        factor(t, a, "goal", "gaussian", {"out": "z"}, mean=[0.], cov=[[2.]])
        t.constraints.append(ConstraintSpec(ConstraintKind.P_SUBSTITUTION, "sensor",
                                            detail=(("substituted_role", "out"),)))
        t.agent = HybridPlanSpec(*args, "a", ())
    else:
        t.variables["y"] = VariableSpec("y", dim=1)
        factor(t, a, "reading", "gaussian_linear", {"in": "z", "out": "y"},
               matrix=[[1.]], offset=[0.], cov=[[.25]])
        t.ports["command"] = PortSpec("command", "a", PortRole.DATA)
        t.ports["value"] = PortSpec("value", "y", PortRole.DATA)
        t.agent = HybridFilterSpec(*args, "z", "sensor", "command", "value")
    return t, a


def pair(directory, **kw):
    paths = directory / "plan.cffgz", directory / "filter.cffgz"
    for path, planning in zip(paths, (True, False), strict=True):
        save_bundle(path, *window(planning, **kw))
    return paths


def oracle(cost):
    # Both modes forecast N(0,17/16). Only information about the hidden
    # continuous input distinguishes them. The command changes mode odds.
    prior = softmax([0., -cost])
    gain = .5 * np.log((17 / 16) / np.array([1., 1 / 16]))
    unnormalized = CHANNEL * prior * np.exp(gain[:, None])
    joint = unnormalized / unnormalized.sum()
    a, s = joint.sum(0), joint.sum(1)
    risk = .5 * np.log(4 * np.pi) + 17 / 64
    hx = .5 * np.log(2 * np.pi * np.e)
    terms = {
        "prior": 0., "x0": hx, "a": -a @ np.log(a), "s": -s @ np.log(s),
        "cost": a @ np.log(a / prior),
        "channel": np.sum(joint * np.log(joint / CHANNEL)),
        "sensor": risk + s @ np.log(s) - hx - s @ gain,
    }
    return a, s, risk - np.log(unnormalized.sum()), terms


def fresh(planning, belief, **kw):
    t, a = window(planning, **kw)
    a["prior/mean"], a["prior/cov"] = belief
    return Engine(compile_template(t, arrays=a), schedule="flood")


def check_filter(agent, applied, reading, **kw):
    engine = fresh(False, agent.belief, **kw)
    state = engine.bind_data(engine.init_state(), {"command": applied, "value": reading})
    reference = engine.run(state, 100, tol=2e-5)
    reference.require_converged()
    result = agent.observe(applied, reading, tick=agent.tick)
    for actual, expected in zip(result, engine.gaussian_marginal(reference.state, "z"), strict=True):
        np.testing.assert_allclose(actual, expected, atol=3e-5)
    assert agent.filter_energy == pytest.approx(reference.free_energies[-1], abs=3e-5)
    return result


@pytest.mark.parametrize("x64", [False, pytest.param(True, marks=pytest.mark.slow)])
def test_sensing_reversal_and_signed_owners_survive_restart_and_override(tmp_path, x64):
    with jax.enable_x64(x64):
        for cost in (.5, 1.5):
            paths = pair(tmp_path, cost=cost)
            agent = RollingAgent.from_bundles(*paths, tol=2e-5)
            assert agent.planning_dispatch.effective_mode == "bp"
            assert "local" in agent.planning_dispatch.reason
            assert agent.planning_dispatch.requested_mode == "auto"
            assert agent.plan.objective_contract["approximate"]
            assert agent.plan.objective_metadata["sensor"]["evidence_bound"] is None
            initial = agent.belief
            decision = agent.propose()
            assert decision.command == agent.act() == int(cost == .5)
            assert decision.solver_dispatch == agent.planning_dispatch
            assert decision.objective == "gfe" and decision.evidence_bound is None
            assert agent.filter_energy is None
            for a, b in zip(agent.belief, initial, strict=True):
                np.testing.assert_array_equal(a, b)
            q, modes, total, terms = oracle(cost)
            np.testing.assert_allclose(decision.probabilities, q, atol=2e-6)
            assert decision.free_energy == pytest.approx(total, abs=2e-5)
            direct = fresh(True, initial, cost=cost)
            plan = direct.plan(direct.init_state(), action_edges="a", tol=1e-9 if x64 else 1e-6)
            assert plan.objective == "gfe" and plan.mode == "bp"
            assert plan.status == decision.status == RunStatus.CONVERGED
            np.testing.assert_allclose(plan.action_marginals["a"], q, atol=2e-6)
            for engine, result in ((agent.plan, agent.last_plan_result), (direct, plan.result)):
                ledger = engine.fe_breakdown(result.state)
                assert ledger.total == pytest.approx(total, abs=2e-5)
                assert len(ledger.entries) == len(terms)
                assert {v.owner_name: v.total for v in ledger.entries} == pytest.approx(terms, abs=2e-5)
                d = engine.hybrid_gfe_diagnostics(result.state)["sensor"]
                assert d["entropy_method"] == "shared_covariance"
                np.testing.assert_allclose(d["rho"], modes, atol=2e-6)
                assert d["mi_regime_estimate"] == pytest.approx(0., abs=2e-6)
                assert d["gfe_lower_bound"] <= terms["sensor"] + 2e-5
                assert d["gfe_upper_bound"] >= terms["sensor"] - 2e-5
                assert d["gfe_upper_bound"] - d["gfe_lower_bound"] < 2e-4
            point = tmp_path / "state"
            agent.checkpoint(point)
            restored = RollingAgent.from_bundles(*paths, tol=2e-5)
            restored.restore(point)
            replay = restored.propose()
            assert replay.objective == decision.objective and replay.solver_dispatch == decision.solver_dispatch
            np.testing.assert_array_equal(decision.probabilities, replay.probabilities)
            assert restored.last_plan_result is None
            posterior = check_filter(restored, 1 - decision.command, [.75])
            np.testing.assert_allclose(posterior[0], [.75 * 17 / 21], atol=2e-5)
            np.testing.assert_allclose(posterior[1], [[17 / 84]], atol=2e-5)
            restored.checkpoint(point)
            agent.restore(point)
            assert agent.filter_energy == restored.filter_energy
            assert agent.last_plan_result is None
            next_decision = agent.propose()
            # The changed carry breaks the shared predictive covariance.
            diagnostic = agent.plan.hybrid_gfe_diagnostics(agent.last_plan_result.state)["sensor"]
            assert diagnostic["entropy_method"] == "moment_bound"
            direct = fresh(True, posterior, cost=cost)
            ref = direct.plan(direct.init_state(), action_edges="a", tol=1e-9 if x64 else 1e-6)
            np.testing.assert_allclose(next_decision.probabilities, ref.action_marginals["a"], atol=2e-5)
            assert next_decision.free_energy == pytest.approx(ref.free_energy, abs=3e-5)
            applied = 1 - next_decision.command
            pred = check_filter(agent, applied, None)
            # A dropped reading has no likelihood. Only the actual command
            # enters the predicted mixture, never the reweighted plan.
            mean = CHANNEL[:, applied] @ np.array([.25, 1.]) * posterior[0]
            np.testing.assert_allclose(pred[0], mean, atol=2e-5)
            assert agent.filter_energy == pytest.approx(0., abs=2e-5)



@pytest.mark.parametrize("x64,horizon", [(False, 1), pytest.param(True, 10, marks=pytest.mark.slow)])
def test_damped_rolling_matches_direct_device_messages(tmp_path, x64, horizon):
    with jax.enable_x64(x64):
        paths = pair(tmp_path, horizon=horizon)
        args = dict(n_sweeps=150, tol=2e-5, damp=.4, outer_solver="picard")
        agent = RollingAgent.from_bundles(*paths, **args)
        assert agent.act() == 1
        result = agent.last_plan_result
        direct = agent.plan.run(agent.plan.init_state(), 150, damp=.4, outer_solver="picard", tol=2e-5)
        direct.require_converged()
        assert result.iterations == direct.iterations > 1
        assert result.residual == direct.residual
        for field in ("messages", "g_eta", "g_lam"):
            np.testing.assert_array_equal(getattr(result.state, field), getattr(direct.state, field))
        d = agent.propose()
        assert d.command == 1 and d.objective == "gfe"
        np.testing.assert_allclose(d.probabilities, oracle(.5)[0], atol=1e-4)
        assert d.free_energy == direct.free_energies[-1]
        agent.checkpoint(tmp_path / "pending")
        wrong = RollingAgent.from_bundles(*paths, **dict(args, damp=.2))
        with pytest.raises(ValueError, match="incompatible"):
            wrong.restore(tmp_path / "pending")
        assert wrong.tick == 0 and wrong._request is None
        check_filter(agent, 0, [.5])


def test_substitution_admission_is_not_a_solver_or_observation_fallback(tmp_path):
    paths = pair(tmp_path)
    for method in ("exact", "paired"):
        with pytest.raises(ValueError, match="substitution"):
            RollingAgent.from_bundles(*paths, planner=method)
    with pytest.raises(ValueError, match="outer_solver"):
        RollingAgent.from_bundles(*paths, outer_solver="misspelt")
    engine = RollingAgent.from_bundles(*paths).plan
    for damp in (.5, 1., np.nan):
        with pytest.raises(ValueError, match="damp"):
            engine.run(engine.init_state(), 5, damp=damp)
        with pytest.raises(ValueError, match="damp"):
            RollingAgent.from_bundles(*paths, damp=damp)
    with pytest.raises(ValueError, match="fallback"):
        RollingAgent.from_bundles(*paths, allow_budget_fallback=True)
    t, a = window(False)
    t.constraints = window(True)[0].constraints
    with pytest.raises((ValueError, ModelError), match="substitut|Gaussian control"):
        save_bundle(paths[1], t, a)
        RollingAgent.from_bundles(*paths)


def test_fixed_support_conflict_and_unshared_filter_rank_are_distinct(tmp_path):
    with jax.enable_x64(False):
        paths = pair(tmp_path, channel=np.eye(2), habit=[1., 0.])
        agent = RollingAgent.from_bundles(*paths, tol=2e-5)
        np.testing.assert_array_equal(agent.propose().probabilities, [1., 0.])
        assert agent.observe(1, [.75])[0] == pytest.approx([.75 * 17 / 21], abs=2e-5)

        # Incompatible hard support in the planned observation channel.
        t, a = window(True, channel=np.eye(2), habit=[1., 0.])
        t, (tap,) = fan_out(t, "s", 1)
        del t.ports[tap]
        factor(t, a, "observed", "categorical", {"out": tap}, statistic=[0., 1.])
        save_bundle(paths[0], t, a)
        agent = RollingAgent.from_bundles(*paths)
        with pytest.raises(InferenceError) as conflict:
            agent.act()
        assert conflict.value.result.status is RunStatus.INFEASIBLE
        assert agent.tick == 0 and agent._request is None

        # A zero gain is a valid substituted prediction. A real reading
        # has incompatible backward supports across these live components.
        agent = RollingAgent.from_bundles(*pair(tmp_path, gains=(0., 1.)), tol=2e-5)
        chosen = agent.act()
        with pytest.raises(InferenceError) as failure:
            agent.observe(chosen, [.75])
        assert failure.value.result.status is RunStatus.UNSUPPORTED
        assert agent.tick == 0 and agent._request == chosen
        with pytest.raises(ValueError, match="feedback changed"):
            agent.observe(chosen, None)


def several(tmp_path):
    paths = pair(tmp_path)
    t, a = window(False)
    spec = t.agent
    t, (tap,) = fan_out(replace(t, agent=None), "z", 1)
    t.agent = replace(spec, posterior=t.factors["sensor"].edges["out"])
    del t.ports[tap]
    t.variables["u"] = VariableSpec("u", dim=1)
    factor(t, a, "other", "gaussian_linear", {"in": tap, "out": "u"},
           matrix=[[1.]], offset=[0.], cov=[[1.]])
    t.ports["extra"] = PortSpec("extra", "u", PortRole.DATA)
    save_bundle(paths[1], t, a)
    return paths, {k: {"role": "predicted_observation", "data": k} for k in ("value", "extra")}


@pytest.mark.slow
def test_partial_feedback_is_locked_across_retry_without_charging_the_plan(tmp_path, monkeypatch):
    paths, bindings = several(tmp_path)
    agent = RollingAgent.from_bundles(*paths, bindings=bindings)
    decision = agent.propose()
    before = agent.belief
    actual = 1 - decision.command

    def fail(*args, **options):
        raise ArithmeticError("retry")

    monkeypatch.setattr(agent.filter, "run", fail)
    with pytest.raises(ArithmeticError):
        agent.observe(actual, {"extra": [.5]})
    assert agent.tick == 0 and agent.filter_energy is None
    for a, b in zip(agent.belief, before, strict=True):
        np.testing.assert_array_equal(a, b)
    agent.checkpoint(tmp_path / "locked")
    restored = RollingAgent.from_bundles(*paths, bindings=bindings)
    restored.restore(tmp_path / "locked")
    assert restored.propose().objective == "gfe"
    with pytest.raises(ValueError, match="feedback changed"):
        restored.observe(decision.command, {"extra": [.5]})
    with pytest.raises(ValueError, match="feedback changed"):
        restored.observe(actual, {"extra": [.5], "value": [0.]})
    mean, cov = restored.observe(actual, {"extra": [.5]})
    np.testing.assert_allclose(mean, [.5 * 17 / 33], atol=1e-8)
    np.testing.assert_allclose(cov, [[17 / 33]], atol=1e-8)



def persistent_windows(root):
    from test_regime_control import regime_window

    paths = root / "plan", root / "filter"
    t, a = regime_window(True)
    t, (tap,) = fan_out(t, "s", 1)
    del t.ports[tap]
    t.variables["probe"] = VariableSpec("probe", dim=1)
    factor(t, a, "forecast", "gaussian_mixture", {"selector": tap, "out": "probe"},
           mean=[[-2.], [2.]], cov=[[[1.]], [[1.]]])
    factor(t, a, "goal", "gaussian", {"out": "probe"}, mean=[0.], cov=[[3.]])
    t.constraints.append(ConstraintSpec(ConstraintKind.P_SUBSTITUTION, "forecast",
                                        detail=(("substituted_role", "out"),)))
    save_bundle(paths[0], t, a)
    save_bundle(paths[1], *regime_window(False))
    return paths


@pytest.mark.slow
def test_latent_regime_information_stays_in_the_plan_until_a_real_cue(tmp_path):
    from test_regime_control import histories, merge

    paths = persistent_windows(tmp_path)
    agent = RollingAgent.from_bundles(*paths)
    preview = {"reading": [.1]}
    decision = agent.propose(preview)
    assert decision.objective == "gfe" and decision.approximation == "imm_one_step_history_merge"
    np.testing.assert_allclose(decision.command, [0.], atol=1e-8)
    info = agent.plan.hybrid_gfe_diagnostics(agent.last_plan_result.state)["forecast"]
    assert info["mi_regime_exact_lower"] <= .632720193736867 <= info["mi_regime_exact_upper"]
    np.testing.assert_allclose(agent.regime_belief.probabilities, [.5, .5])
    agent.observe([-.2], [1.7])
    paths_ref, evidence = histories([(0, .5, -1.5, .2), (1, .5, 1.5, .2)], -.2, 1.7)
    expected = merge(paths_ref)
    np.testing.assert_allclose(agent.regime_belief.probabilities, [r[1] for r in expected])
    assert agent.filter_energy == pytest.approx(evidence)
    second = agent.propose(preview)
    assert second.command[0] < -.5
    agent.checkpoint(tmp_path / "receipt")
    other = RollingAgent.from_bundles(*paths)
    other.restore(tmp_path / "receipt")
    replay = other.propose(preview)
    assert replay.objective == "gfe" and replay.solver_dispatch == second.solver_dispatch
    assert replay.free_energy == second.free_energy
    np.testing.assert_array_equal(replay.command, second.command)


def dynamic_windows(root, step=2):
    from cffg import goals as g

    paths = pair(root)
    t, a = window(True)
    t.constraints.clear()
    save_bundle(paths[0], t, a)
    fields = {"signal": {"role": "predicted_observation", "data": "value", "edges": ["z"],
                         "generators": [("sensor", "out")]}}
    aim = g.var("signal").near(0.).prefer(sd=1., objective="gfe").at_step(
        step, over=g.next_steps(4)
    )
    return paths, dict(bindings=fields, goals={"sense": aim}, tol=1e-5)


@pytest.mark.parametrize("step", [2, pytest.param(1, marks=pytest.mark.slow)])
def test_restore_reads_the_active_goal_layout_not_the_initial_ledger(tmp_path, step):
    with jax.enable_x64(False):
        paths, options = dynamic_windows(tmp_path, step)
        with pytest.raises(ValueError, match="substitution"):
            RollingAgent.from_bundles(*paths, planner="paired", **options)
        agent = RollingAgent.from_bundles(*paths, **options)
        for tick in range(3):
            active = tick + 1 == step
            dispatch = agent.planning_dispatch
            if active:
                assert dispatch.effective_mode == "bp" and "local" in dispatch.reason
            else:
                assert dispatch is None
            decision = agent.propose()
            assert decision.objective == ("gfe" if active else "bfe")
            assert decision.command == int(active)
            assert agent.plan.has_gfe == active
            agent.checkpoint(tmp_path / "cut")
            fresh_agent = RollingAgent.from_bundles(*paths, **options)
            fresh_agent.restore(tmp_path / "cut")
            replay = fresh_agent.propose()
            assert (replay.command, replay.objective, replay.free_energy, replay.solver_dispatch) == (
                decision.command, decision.objective, decision.free_energy, decision.solver_dispatch
            )
            assert fresh_agent.planning_dispatch == decision.solver_dispatch
            fresh_agent.observe(replay.command, {"signal": None})
            agent = fresh_agent


@pytest.mark.slow
@pytest.mark.parametrize("factorized", [False, True])
def test_live_preference_window_restores_only_actual_feedback(tmp_path, factorized):
    with jax.enable_x64(False):
        t, a = window(True)
        del t.blobs["goal/mean"], a["goal/mean"]
        t.variables["parent"] = VariableSpec("parent", dim=1)
        factor(t, a, "context", "gaussian", {"out": "parent"}, mean=[0.], cov=[[1.]])
        factor(t, a, "goal", "gaussian_linear", {"out": "z", "in": "parent"},
               matrix=[[1.]], offset=[0.], cov=[[1.]])
        if factorized:
            t.constraints.append(ConstraintSpec(ConstraintKind.MEAN_FIELD, "goal"))
        paths = tmp_path / "plan.cffgz", tmp_path / "filter.cffgz"
        save_bundle(paths[0], t, a)
        save_bundle(paths[1], *window(False))
        agent = RollingAgent.from_bundles(*paths, tol=2.e-5)
        decision = agent.propose()
        q, _, total, _ = oracle(.5)
        np.testing.assert_allclose(decision.probabilities, q, atol=2.e-5)
        assert decision.free_energy == pytest.approx(total + factorized * 17/64, abs=2.e-5)
        checkpoint = tmp_path / "pending"
        agent.checkpoint(checkpoint)
        restored = RollingAgent.from_bundles(*paths, tol=2.e-5)
        restored.restore(checkpoint)
        assert restored.propose().free_energy == decision.free_energy
        posterior = check_filter(restored, 0, [.75])
        np.testing.assert_allclose(posterior[0], [.75 * 17/21], atol=2.e-5)
