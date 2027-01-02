"""Known-selector control, conjugate feedback and transactional restart."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os
import subprocess
import sys
from textwrap import dedent

import jax
import numpy as np
import pytest

from cffg import Engine, FailureDiagnostic, RollingAgent, RunStatus, compile_template, save_bundle
from cffg.kernels import conj
from cffg.core import (
    BlobRef, FactorSpec, HybridFilterSpec, HybridPlanSpec, LearnableSpec, ModelError,
    PortRole, PortSpec, Template, VariableSpec, validate,
)
from cffg.core.compose import scoped
from cffg.core.serialize import from_json, structure_hash, to_json
from cffg.vm.learn import Learnables
from cffg.vm.params import set_params
from cffg.vm.runtime_types import InferenceError, RunResult


INITIAL_COV = np.array([[1., .6], [.6, 1.]])
VARIANCE = .3
SENSOR = np.array([[1., 0.]])
OFFSETS = np.array([[.5, 0.], [-.5, .25]])
NOISE = np.eye(2) * .2
COMMANDS = ("left", "right")


def window(plan, *, habit=(1., 0.), horizon=1, learning=True):
    model = Template("preview" if plan else "feedback")
    arrays = {
        "m": np.zeros(2), "P": INITIAL_COV, "A": np.broadcast_to(np.eye(2), (2, 2, 2)),
        "b": OFFSETS, "Q": np.broadcast_to(NOISE, (2, 2, 2)),
        "H": SENSOR, "offset": np.zeros(1), "R": np.array([[VARIANCE]]),
    }
    model.variables["x0"] = VariableSpec("x0", dim=2)
    model.factors["prior"] = FactorSpec("prior", "gaussian", {"out": "x0"},
                                      param_blobs={"mean": "m", "cov": "P"})
    for step in range(horizon):
        following, action = f"x{step+1}", f"a{step}"
        model.variables[following] = VariableSpec(following, dim=2)
        model.variables[action] = VariableSpec(action, cardinality=2)
        motion = f"motion{step}"
        model.factors[motion] = FactorSpec(
            motion, "gaussian_mixture_linear",
            {"in": f"x{step}", "out": following, "selector": action},
            param_blobs={"matrix": "A", "offset": "b", "cov": "Q"},
        )
        if plan:
            arrays["habit"] = np.asarray(habit)
            choice = f"habit{step}"
            model.factors[choice] = FactorSpec(choice, "categorical", {"out": action},
                                               param_blobs={"statistic": "habit"})
    model.variables["y"] = VariableSpec("y", dim=1)
    model.factors["readout"] = FactorSpec(
        "readout", "gaussian_linear", {"in": f"x{horizon}", "out": "y"},
        param_blobs={"matrix": "H", "offset": "offset", "cov": "R"},
    )
    coordinates = ("x", "velocity")
    if plan:
        model.ports["goal"] = PortSpec("goal", "y", PortRole.DATA)
        model.agent = HybridPlanSpec(coordinates, "prior", COMMANDS, "a0", ("goal",))
    else:
        model.ports["action"] = PortSpec("action", "a0", PortRole.DATA)
        model.ports["sensor"] = PortSpec("sensor", "y", PortRole.DATA)
        model.agent = HybridFilterSpec(coordinates, "prior", COMMANDS, "x1", "motion0", "action", "sensor")
    if learning:
        sources = () if plan else ("motion0",)
        model.learnables["motion"] = LearnableSpec("motion", "component_mniw", ("A", "b", "Q"), sources)
    model.blobs = {name: BlobRef(name, name + ".npy") for name in arrays}
    return model, arrays


def pair(root, *, habit=(1., 0.), horizon=1, learning=True, prior_shift=0.):
    paths = root / "plan.cffgz", root / "filter.cffgz"
    priors = [
        conj.MNIW(np.column_stack((np.eye(2), b + prior_shift)), np.eye(3), 5 * NOISE, 5.)
        for b in OFFSETS
    ]
    for plan, path in zip((True, False), paths, strict=True):
        model, arrays = window(plan, habit=habit, horizon=horizon if plan else 1, learning=learning)
        learner = None
        if learning:
            engine = Engine(compile_template(model, arrays=arrays))
            learner = Learnables(engine, priors={"motion": priors})
        save_bundle(path, model, arrays, learnables=learner)
    return paths, priors


def manual(engine, state_prior, data, learner, *, budget=100):
    state = engine.init_state()
    mean, cov = state_prior
    params = set_params(engine, learner.write(engine, state.params), {
        "prior": {"mean": mean, "cov": cov},
    })
    result = engine.run(engine.bind_data(replace(state, params=params), data), budget, tol=1e-7)
    result.require_converged()
    return result


def analytic_update(mean, cov, arm, observed):
    next_mean = mean + OFFSETS[arm]
    next_cov = cov + NOISE
    joint_mean = np.r_[next_mean, mean]
    joint_cov = np.block([[next_cov, cov], [cov, cov]])
    sensor = np.array([[1., 0., 0., 0.]])
    link = joint_cov @ sensor.T
    variance = (sensor @ link)[0, 0] + VARIANCE
    joint_mean += link[:, 0] * (observed - next_mean[0]) / variance
    joint_cov -= link @ link.T / variance
    return joint_mean, joint_cov


def assert_payload_equal(left, right):
    assert left.keys() == right.keys()
    for key in left:
        np.testing.assert_array_equal(left[key], right[key], err_msg=key)


def test_hybrid_declarations_round_trip_and_reject_hidden_filter_state():
    for plan in (True, False):
        model, _ = window(plan)
        assert from_json(to_json(model)).agent == model.agent
        expanded = scoped(model, "trajectory")
        validate(expanded)
        assert expanded.agent.prior == "trajectory/prior"
        assert expanded.agent.commands == COMMANDS
        candidate = replace(model.agent, commands=COMMANDS[::-1])
        assert structure_hash(replace(model, agent=candidate)) != structure_hash(model)
        if not plan:
            assert expanded.agent.selector_port == "trajectory/action"
            with pytest.raises(ModelError, match="categorical DATA"):
                validate(replace(model, agent=replace(model.agent, selector_port="sensor")))
            model.variables["hidden"] = VariableSpec("hidden", cardinality=2)
            model.factors["regime"] = FactorSpec("regime", "categorical", {"out": "hidden"},
                                               param_blobs={"statistic": "habit"})
            model.blobs["habit"] = BlobRef("habit", "habit.npy")
            model.ports["external"] = PortSpec("external", "hidden", PortRole.GLUE)
            with pytest.raises(ModelError, match="cannot carry a hidden regime"):
                validate(model)


@pytest.mark.parametrize("x64", [False, pytest.param(True, marks=pytest.mark.slow)])
def test_zero_support_override_matches_manual_kalman_and_selected_arm_learning(tmp_path, x64):
    with jax.enable_x64(x64):
        paths, priors = pair(tmp_path)
        agent = RollingAgent.from_bundles(*paths)
        previous = agent.belief
        before = agent.learnables.state_dict()
        preview = {"goal": [1.]}
        expected_plan = manual(agent.plan, previous, preview, agent.learnables)
        proposal = agent.propose(preview)
        assert proposal.command == 0 and proposal.status is RunStatus.CONVERGED
        np.testing.assert_array_equal(proposal.probabilities, [1., 0.])
        np.testing.assert_array_equal(proposal.probabilities, agent.plan.marginals(expected_plan.state)["a0"])
        assert proposal.free_energy == pytest.approx(expected_plan.free_energies[-1], rel=2e-6)
        assert proposal.planner == 'exact' and proposal.objective == 'negative_log_evidence'
        assert_payload_equal(before, agent.learnables.state_dict())

        expected_filter = manual(agent.filter, previous, {"action": 1, "sensor": [.5]}, agent.learnables)
        if x64:
            flood = Engine(agent.filter.arena, schedule="flood")
            flooded = manual(flood, previous, {"action": 1, "sensor": [.5]}, agent.learnables)
            for scheduled, synchronous in zip(
                agent.filter.gaussian_marginal(expected_filter.state, "x1"),
                flood.gaussian_marginal(flooded.state, "x1"), strict=True,
            ):
                np.testing.assert_allclose(scheduled, synchronous, atol=1e-10)
        actual = agent.observe(1, [.5], tick=proposal.tick)
        assert agent.tick == 1
        joint_mean, joint_cov = analytic_update(*previous, 1, .5)
        expected = priors[1].update_centered(joint_mean[None], joint_cov[None], np.ones(1))
        for got, wanted, modeled in zip(
            actual, (joint_mean[:2], joint_cov[:2, :2]),
            agent.filter.gaussian_marginal(expected_filter.state, "x1"), strict=True,
        ):
            np.testing.assert_array_equal(got, modeled)
            np.testing.assert_allclose(got, wanted, atol=2e-6)
        for field, values in agent.learnables.params["motion"].items():
            np.testing.assert_array_equal(values[0], getattr(priors[0], field))
            np.testing.assert_allclose(values[1], getattr(expected, field), atol=2e-6)

        after = agent.learnables.state_dict()
        with pytest.raises(ValueError, match="outstanding decision tick"):
            agent.observe(1, [.5], tick=proposal.tick)
        assert_payload_equal(after, agent.learnables.state_dict())

        agent.propose({"goal": None})
        before_mean, before_cov = agent.belief
        matrix = agent.learnables.rollover("motion", "matrix")[1]
        offset = agent.learnables.rollover("motion", "offset")[1]
        noise = agent.learnables.rollover("motion", "cov")[1]
        next_mean, next_cov = agent.observe(1, None, tick=1)
        np.testing.assert_allclose(next_mean, matrix @ before_mean + offset, atol=2e-6)
        np.testing.assert_allclose(next_cov, matrix @ before_cov @ matrix.T + noise, atol=2e-6)
        assert_payload_equal(after, agent.learnables.state_dict())


def test_feedback_retry_keeps_evidence_identity_and_two_agents_are_independent(tmp_path, monkeypatch):
    paths, _ = pair(tmp_path, habit=(.4, .6))
    a = RollingAgent.from_bundles(*paths, select="sample", seed=22)
    b = RollingAgent.from_bundles(*paths, select="sample", seed=22)
    preview = {"goal": [.5]}
    decision = a.propose(preview)
    assert b.propose(preview).command == decision.command
    before = a.learnables.state_dict()
    rng_state = a._rng.bit_generator.state

    def fail(engine, result):
        raise ValueError("injected learner validation failure")

    with monkeypatch.context() as fault:
        fault.setattr(a.learnables, "accumulate", fail)
        with pytest.raises(ValueError, match="injected learner"):
            a.observe(1, [.5], tick=0)
    assert a.tick == 0 and a._rng.bit_generator.state == rng_state
    assert_payload_equal(before, a.learnables.state_dict())
    assert a.propose(preview).command == decision.command
    assert a._rng.bit_generator.state == rng_state
    with pytest.raises(ValueError, match="feedback changed"):
        a.observe(1, [.6], tick=0)

    pending = tmp_path / "retry.npz"
    a.checkpoint(pending)
    restored = RollingAgent.from_bundles(*paths, select="sample", seed=99)
    restored.restore(pending)
    assert restored.propose(preview).command == decision.command
    with pytest.raises(ValueError, match="feedback changed"):
        restored.observe(0, [.5], tick=0)
    for agent in (a, restored):
        agent.observe(1, [.5], tick=0)
    assert_payload_equal(a.learnables.state_dict(), restored.learnables.state_dict())
    assert_payload_equal(before, b.learnables.state_dict())
    assert b.tick == 0
    # Learning one arm rotates its informative line. Ordinary BP cannot
    # collapse the two ranges, even though the preview has a finite density.
    for agent in (a, restored):
        with pytest.raises(InferenceError) as refused:
            manual(agent.plan, agent.belief, preview, agent.learnables)
        assert refused.value.result.status is RunStatus.UNSUPPORTED
        assert refused.value.result.failure.factor == "motion0"
        assert agent._rng.bit_generator.state == rng_state
    assert a.propose(preview).command == restored.propose(preview).command
    assert a.propose(preview).planner == "exact"
    assert a._rng.bit_generator.state == restored._rng.bit_generator.state


def test_marked_hold_uses_actual_action_and_stays_pending(tmp_path, monkeypatch):
    paths, _ = pair(tmp_path, learning=False)
    with pytest.raises(ValueError, match="requires an initial command"):
        RollingAgent.from_bundles(*paths, on_failure="hold")
    agent = RollingAgent.from_bundles(*paths, planner="bp", on_failure="hold", initial_command=0)
    diagnostic = FailureDiagnostic("iteration_budget", None, "soft", 1)
    monkeypatch.setattr(agent.plan, "run", lambda state, *args, **kwargs: RunResult(
        state, RunStatus.BUDGET_EXHAUSTED, 1, (), (), np.inf, failure=diagnostic,
    ))
    preview = {"goal": [-.5]}
    first = agent.propose(preview)
    assert first.held and first.command == 0 and first.free_energy is None
    assert first.status is RunStatus.BUDGET_EXHAUSTED and first.failure == diagnostic
    assert agent.propose(preview) == first
    agent.observe(1, None, tick=0)
    second = agent.propose(preview)
    assert second.held and second.command == 1 and second.tick == 1
    path = tmp_path / "hold.npz"
    agent.checkpoint(path)
    other = RollingAgent.from_bundles(*paths, planner="bp", on_failure="hold", initial_command=0)
    other.restore(path)
    assert other.propose(preview) == second
    other.observe(1, None, tick=1)
    other.reset_episode()
    assert other.episode_tick == 0 and other.tick == 2
    assert other.learnables.plans == {}
    monkeypatch.setattr(other.plan, "marginals", lambda *args: {"a0": np.array([np.nan, 0.])})
    invalid = other.propose(preview)
    assert invalid.held and invalid.command == 0 and invalid.status is RunStatus.DIVERGED
    assert invalid.failure.reason == "invalid_action_readout"


@pytest.mark.slow
def test_longer_plan_and_both_restart_cuts_in_fresh_process(tmp_path):
    paths, _ = pair(tmp_path, habit=(.4, .6), horizon=10)
    agent = RollingAgent.from_bundles(*paths, n_sweeps=160, select="sample", seed=91)
    first = {"goal": [.4]}
    second = {"goal": [-.2]}
    first_decision = agent.propose(first)
    agent.checkpoint(tmp_path / "pending.npz")
    agent.observe(1, [.5], tick=0)
    agent.checkpoint(tmp_path / "committed.npz")
    with pytest.raises(InferenceError) as incompatible:
        manual(agent.plan, agent.belief, second, agent.learnables, budget=160)
    assert incompatible.value.result.status is RunStatus.UNSUPPORTED
    prepared = agent._prepared(agent.plan, agent._p, second, {})
    manual_plan = agent.plan.plan_hybrid(prepared)
    expected = agent.propose(second)
    assert first_decision.planner == "paired" and expected.planner == "exact"
    assert expected.free_energy == manual_plan.free_energy
    agent.observe(0, [.25], tick=1)
    agent.checkpoint(tmp_path / "golden.npz")
    script = dedent(f"""\
        from cffg import RollingAgent

        for cut in ('pending', 'committed'):
            agent = RollingAgent.from_bundles(
                'plan.cffgz', 'filter.cffgz', n_sweeps=160, select='sample', seed=83,
            )
            agent.restore(cut + '.npz')
            if cut == 'pending':
                first = agent.propose({first!r})
                assert first.command == {first_decision.command}
                agent.observe(1, [.5], tick=0)
            decision = agent.propose({second!r})
            assert decision.command == {expected.command}
            assert decision.free_energy == {expected.free_energy}
            agent.observe(0, [.25], tick=1)
            agent.checkpoint(cut + '-resume.npz')
    """)
    env = {**os.environ, "JAX_ENABLE_X64": str(int(jax.config.jax_enable_x64))}
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, env=env, check=True, timeout=120)
    with np.load(tmp_path / "golden.npz", allow_pickle=False) as reference:
        for name in ("pending-resume", "committed-resume"):
            with np.load(tmp_path / (name + ".npz"), allow_pickle=False) as resumed:
                assert_payload_equal(dict(reference), dict(resumed))


def test_affine_filter_sensor_learns_one_concurrent_feedback_and_restores(tmp_path):
    from test_gaussian_agent import window as affine_window

    paths = tmp_path / "plan.cffgz", tmp_path / "filter.cffgz"
    save_bundle(paths[0], *affine_window(True))
    model, arrays = affine_window(False)
    model.learnables["sensor"] = LearnableSpec("sensor", "mniw", ("H", "z", "R"), ("sensor",))
    prior = conj.MNIW(np.column_stack((arrays["H"], arrays["z"])), np.eye(4), 4 * arrays["R"], 4.)
    fit_engine = Engine(compile_template(model, arrays=arrays))
    save_bundle(paths[1], model, arrays, learnables=Learnables(fit_engine, priors={"sensor": prior}))
    agent = RollingAgent.from_bundles(*paths)
    agent.propose({"target": [2.]})
    before = agent.learnables.state_dict()
    assert agent.tick == 0

    def feedback():
        try:
            return agent.observe([-.5], [.5], tick=0)
        except ValueError as error:
            return error

    with ThreadPoolExecutor(max_workers=2) as workers:
        completed = [workers.submit(feedback) for _ in range(2)]
        outcomes = [future.result(timeout=30) for future in completed]
    assert sum(isinstance(result, ValueError) for result in outcomes) == 1
    assert any("outstanding decision tick" in str(result) for result in outcomes)
    state_mean = np.array([.3, .15, 0.])
    state_cov = np.array([[.24, .12, 0.], [.12, .96, 0.], [0., 0., 1.]])
    np.testing.assert_allclose(agent.belief[0], state_mean, atol=2e-6)
    np.testing.assert_allclose(agent.belief[1], state_cov, atol=2e-6)
    joint_cov = np.pad(state_cov, ((1, 0), (1, 0)))
    expected = prior.update_centered(np.r_[.5, state_mean][None], joint_cov[None], np.ones(1))
    for field, value in agent.learnables.params["sensor"].items():
        np.testing.assert_allclose(value, getattr(expected, field), atol=2e-6)
    assert agent.tick == 1
    assert agent.learnables.params["sensor"]["nu"] == 5
    assert before.keys() == agent.learnables.state_dict().keys()

    checkpoint = tmp_path / "affine-learning.npz"
    agent.checkpoint(checkpoint)
    other = RollingAgent.from_bundles(*paths)
    other.restore(checkpoint)
    assert_payload_equal(agent.learnables.state_dict(), other.learnables.state_dict())
    for restored in (agent, other):
        restored.propose({"target": [0.]})
        restored.observe([.2], [.1], tick=1)
    assert_payload_equal(agent.learnables.state_dict(), other.learnables.state_dict())
    np.testing.assert_array_equal(agent.belief[0], other.belief[0])


def test_checkpoint_rejects_other_priors_and_altered_rng_before_commit(tmp_path):
    from cffg.agents._gaussian_agent_checkpoint import _digest

    paths, _ = pair(tmp_path, habit=(.5, .5))
    other_root = tmp_path / "other"
    other_root.mkdir()
    other_paths, _ = pair(other_root, habit=(.5, .5), prior_shift=.125)
    with pytest.raises(ValueError, match="same immutable filter prior"):
        RollingAgent.from_bundles(paths[0], other_paths[1])
    first = RollingAgent.from_bundles(*paths, select="sample", seed=90)
    different = RollingAgent.from_bundles(*other_paths, select="sample", seed=90)
    first.propose({"goal": [.5]})
    path = tmp_path / "agent.npz"
    first.checkpoint(path)
    with pytest.raises(ValueError, match="incompatible Gaussian agent checkpoint"):
        different.restore(path)
    with np.load(path, allow_pickle=False) as checkpoint:
        arrays = {k: checkpoint[k] for k in checkpoint.files}
    meta = json.loads(str(arrays.pop("metadata")))
    meta.pop("digest")
    meta["rng"]["state"]["inc"] = 2
    meta["digest"] = _digest(meta, arrays)
    np.savez(path, metadata=np.asarray(json.dumps(meta)), **arrays)
    rng = first._rng.bit_generator.state
    with pytest.raises(ValueError, match="invalid selection RNG"):
        first.restore(path)
    assert first._rng.bit_generator.state == rng
    assert first.tick == different.tick == 0
    first.observe(1, [.5], tick=0)


def enumerated_preview(agent, target, horizon):
    from itertools import product
    from scipy.special import logsumexp
    from scipy.stats import norm

    a, b, q = (agent.learnables.rollover("motion", key) for key in ("matrix", "offset", "cov"))
    scores = []
    for choices in product(range(2), repeat=horizon):
        m, p = agent.belief
        for u in choices:
            m = a[u] @ m + b[u]
            p = a[u] @ p @ a[u].T + q[u]
        scores.append(norm.logpdf(target, m[0], np.sqrt(p[0, 0] + VARIANCE)) - horizon * np.log(2.))
    evidence = logsumexp(scores)
    return np.exp(np.asarray(scores) - evidence).reshape(2, -1).sum(1), -evidence


@pytest.mark.parametrize("x64", [True, False])
def test_live_exact_decisions_before_and_after_applied_override(tmp_path, x64):
    with jax.enable_x64(x64):
        for horizon in (1, 2, 3):
            paths, _ = pair(tmp_path, habit=(.5, .5), horizon=horizon)
            for target in (-2., 2.):
                agent = RollingAgent.from_bundles(*paths)
                for tick in (0, 1):
                    expected, fe = enumerated_preview(agent, target, horizon)
                    proposal = agent.propose({"goal": [target]})
                    assert proposal.planner == "exact" and proposal.command == int(expected.argmax())
                    np.testing.assert_allclose(proposal.probabilities, expected, atol=2e-6)
                    assert proposal.free_energy == pytest.approx(fe, rel=2e-6)
                    if tick == 0:
                        if horizon == 2:
                            assert expected[0] == pytest.approx(.735322 if target > 0 else .264678, abs=1e-6)
                        agent.observe(1 - proposal.command, [.5], tick=0)


def test_live_thirteen_step_dispatch_exposes_path_budget_and_hold(tmp_path):
    paths, _ = pair(tmp_path, habit=(.5, .5), horizon=13)
    preview = {"goal": [2.]}
    for policy in ({}, {"on_failure": "hold", "initial_command": 1}):
        agent = RollingAgent.from_bundles(*paths, **policy)
        first = agent.propose(preview)
        assert first.planner == "paired" and first.objective == "variational_free_energy"
        assert "8192 supported action paths" in first.solver_dispatch.reason
        assert "share A and Q" in first.solver_dispatch.reason
        agent.observe(0, [1.2], tick=0)
        for name in ("matrix", "cov"):
            a, b = agent.learnables.rollover("motion", name)
            assert not np.allclose(a, b)
        before = agent.learnables.state_dict()
        if policy:
            decision = agent.propose(preview)
            assert decision.held and decision.command == 0 and decision.objective is None
            assert decision.failure.reason == "path_budget"
        else:
            with pytest.raises(InferenceError) as limited:
                agent.propose(preview)
            assert limited.value.result.failure.reason == "path_budget"
            error = limited.value.__cause__
            assert error.path_count == 8192 and "4096" in str(error) and "shared A and Q" in str(error)
        assert agent.tick == 1
        assert_payload_equal(before, agent.learnables.state_dict())


def test_solver_budget_and_compatibility_checkpoint_are_explicit(tmp_path):
    paths, _ = pair(tmp_path, habit=(.5, .5), horizon=2)
    preview = {"goal": [2.]}
    for options, reason in ((dict(planner="exact", max_paths=3), "path_budget"),
                            (dict(planner="paired", n_sweeps=1), "iteration_budget")):
        agent = RollingAgent.from_bundles(*paths, **options)
        with pytest.raises(InferenceError) as error:
            agent.propose(preview)
        assert error.value.result.status is RunStatus.BUDGET_EXHAUSTED
        assert error.value.result.failure.reason == reason and agent.tick == 0
    legacy = RollingAgent.from_bundles(*paths, planner="bp")
    decision = legacy.propose(preview)
    legacy.checkpoint(tmp_path / "old.npz")
    with np.load(tmp_path / "old.npz") as saved:
        assert json.loads(str(saved["metadata"]))["version"] == 2
    other = RollingAgent.from_bundles(*paths, planner="bp")
    other.restore(tmp_path / "old.npz")
    assert other.propose(preview).command == decision.command
    current = RollingAgent.from_bundles(*paths)
    with pytest.raises(ValueError, match="incompatible"):
        current.restore(tmp_path / "old.npz")
    current.propose(preview)
    current.checkpoint(tmp_path / "current.npz")
    changed = RollingAgent.from_bundles(*paths, max_paths=4)
    with pytest.raises(ValueError, match="incompatible"):
        changed.restore(tmp_path / "current.npz")


def test_numerical_plan_failure_never_consumes_a_sample(tmp_path, monkeypatch):
    paths, _ = pair(tmp_path, habit=(.5, .5), learning=False)
    agent = RollingAgent.from_bundles(*paths, select="sample")
    preview = {"goal": [1.]}
    state = agent._prepared(agent.plan, agent._p, preview, {})
    plan = agent.plan.plan_hybrid(state)
    rng = agent._rng.bit_generator.state
    for bad in (replace(plan, log_evidence=np.inf),
                replace(plan, action_probabilities={"a0": np.array([.2, .1])})):
        monkeypatch.setattr(agent.plan, "plan_hybrid", lambda *args, **kwargs: bad)
        with pytest.raises(InferenceError) as invalid:
            agent.propose(preview)
        assert invalid.value.result.status is RunStatus.DIVERGED
        assert agent._rng.bit_generator.state == rng and agent.tick == 0


def test_automatic_plan_provenance_and_explicit_budget_fallback(tmp_path):
    from cffg.vm.hybrid_goal_planning import PathLimitExceeded

    paths, _ = pair(tmp_path, habit=(.5, .5), horizon=2)
    agent = RollingAgent.from_bundles(*paths)
    preview = {"goal": [2.]}
    state = agent._prepared(agent.plan, agent._p, preview, {})
    exact = agent.plan.plan(state, action_edges=["a0"])
    assert exact.mode == "exact" and exact.evidence_bound == "exact"
    decision = agent.propose(preview)
    np.testing.assert_allclose(exact.action_marginals["a0"], decision.probabilities, rtol=1e-14)
    assert decision.solver_dispatch == exact.solver_dispatch
    agent.checkpoint(tmp_path / "pending.npz")
    other = RollingAgent.from_bundles(*paths)
    other.restore(tmp_path / "pending.npz")
    assert other.propose(preview).solver_dispatch == decision.solver_dispatch
    agent.observe(0, [1.2], tick=0)
    state = agent._prepared(agent.plan, agent._p, preview, {})
    with pytest.raises(PathLimitExceeded):
        agent.plan.plan(state, action_edges=["a0"], max_paths=3)
    fallback = agent.plan.plan(state, action_edges=["a0"], max_paths=3, allow_budget_fallback=True)
    assert fallback.mode == "bp" and fallback.evidence_bound is None
    assert fallback.path_count == exact.path_count == 4
    assert "path budget" in fallback.solver_dispatch.reason
    assert "shared A and Q" in fallback.solver_dispatch.reason
    for options in ({"mode": "paired"}, {"mode": "exact"}, {"mode": "bp"}):
        with pytest.raises(ValueError, match="allow_budget_fallback"):
            agent.plan.plan(state, action_edges=["a0"], allow_budget_fallback=True, **options)
        with pytest.raises(ValueError, match="allow_budget_fallback"):
            RollingAgent.from_bundles(*paths, planner=options["mode"], allow_budget_fallback=True)
    direct = agent.plan.run(state, 100, tol=1e-7)
    assert fallback.status is direct.status
    if direct.status is RunStatus.CONVERGED:
        np.testing.assert_allclose(fallback.action_marginals["a0"], agent.plan.marginals(direct.state)["a0"])


def test_automatic_plan_routes_non_chain_models():
    from test_gaussian_agent import window as continuous
    from test_agent_spec import _two_block_builder

    for (template, arrays), name in [(continuous(True), "x"),
                                    (_two_block_builder(past=0, steps=1), "choice")]:
        engine = Engine(compile_template(template, arrays=arrays))
        result = engine.plan(engine.init_state(), action_edges=[name])
        assert result.mode == "bp" and "topology" in result.solver_dispatch.reason
        assert result.status is RunStatus.CONVERGED and name in result.action_marginals


def test_branching_hybrid_uses_message_passing_and_retains_dispatch(tmp_path):
    paths, _ = pair(tmp_path, habit=(.5, .5), learning=False)
    model, arrays = window(True, habit=(.5, .5), learning=False)
    for name in ("left", "right", "other"):
        model.variables[name] = VariableSpec(name, dim=2)
    model.variables["second"] = VariableSpec("second", cardinality=2)
    model.variables["sensor2"] = VariableSpec("sensor2", dim=1)
    model.factors["split"] = FactorSpec("split", "equality", {"a": "x0", "b": "left", "c": "right"})
    model.factors["motion0"].edges["in"] = "left"
    model.factors["motion1"] = replace(model.factors["motion0"], name="motion1",
                                       edges={"in": "right", "out": "other", "selector": "second"})
    model.factors["habit1"] = replace(model.factors["habit0"], name="habit1", edges={"out": "second"})
    model.factors["sensor2"] = replace(model.factors["readout"], name="sensor2",
                                       edges={"in": "other", "out": "sensor2"})
    model.ports["extra"] = PortSpec("extra", "sensor2", PortRole.DATA)
    model.agent = replace(model.agent, preview_ports=("goal", "extra"))
    save_bundle(paths[0], model, arrays)
    agent = RollingAgent.from_bundles(*paths)
    data = {"goal": [1.], "extra": None}
    expected = agent.plan.run(agent._prepared(agent.plan, agent._p, data, {}), 100, tol=1e-7)
    decision = agent.propose(data)
    assert decision.planner == "bp" and decision.evidence_bound is None
    assert "branching" in decision.solver_dispatch.reason
    np.testing.assert_allclose(decision.probabilities, agent.plan.marginals(expected.require_converged())["a0"])
    checkpoint = tmp_path / "branch.npz"
    agent.checkpoint(checkpoint)
    other = RollingAgent.from_bundles(*paths, planner="auto")
    other.restore(checkpoint)
    assert other.propose(data).solver_dispatch == decision.solver_dispatch


def test_plated_hybrid_bundles_resolve_scoped_actions_and_replay_override(tmp_path):
    from cffg.core import PlateSpec
    from cffg.core.gaussian_agent import scoped as scope_bindings

    paths = tmp_path/"plan.cffgz", tmp_path/"filter.cffgz"
    for planning, target in zip((True, False), paths):
        t, arrays = window(planning, learning=False)
        spec = scope_bindings(t.agent, lambda name: f"unit/0/{name}")
        if planning:
            spec = replace(spec, preview_ports=("unit/0/goal", "unit/1/goal"))
        copies = 2 if planning else 1
        plate = PlateSpec(replace(t, agent=None), (copies,), per_copy_blobs=("m", "P"))
        for name in plate.per_copy_blobs:
            value = arrays.pop(name)
            arrays.update({f"unit/{i}/{name}": value for i in range(copies)})
        save_bundle(target, Template("paired", agent=spec, plates={"unit": plate}), arrays)

    agent, resumed = (RollingAgent.from_bundles(*paths) for _ in range(2))
    preview = {"unit/0/goal": [1.], "unit/1/goal": [0.]}
    proposal = agent.propose(preview)
    assert proposal.command == 0
    path = tmp_path/"pending.npz"
    agent.checkpoint(path)
    resumed.restore(path)
    assert resumed.propose(preview).free_energy == proposal.free_energy
    mean, cov = analytic_update(np.zeros(2), INITIAL_COV, 1, .25)
    for model in (agent, resumed):
        m, v = model.observe(1, [.25], tick=0)
        np.testing.assert_allclose(m, mean[:2], atol=1e-7)
        np.testing.assert_allclose(v, cov[:2, :2], atol=1e-7)
    assert resumed.boundary() == agent.boundary()
