"""Analytic sensor novelty and one shared preference stage have separate clocks."""

from dataclasses import replace
from functools import partial

import jax
import numpy as np
import pytest
from scipy.special import betaln, digamma

from cffg import Colony, Engine, RollingAgent, RunStatus, compile_template
from cffg.compiler import CompileError
from cffg.models.rollout import build_rollout

A = np.array([[1., 30.], [1., 30.]])
BETA = np.array([4., 2.])
C = np.array([.85, .15])
HABIT = np.array([.48, .52])


def model(prior=(1., 0.)):
    return partial(build_rollout, "permutation", d=np.asarray(prior), c=C, e=HABIT,
                   A=np.full((2, 2), .5), Bs=np.array([np.eye(2), np.eye(2)[::-1]]))


def agent(sensor=True, goal=True, *, prior=(1., 0.)):
    return RollingAgent(model(prior), 1, learn_a=sensor, learn_goal=goal,
                        initial_counts=A.copy(), initial_goal_counts=BETA.copy(), n_sweeps=100)


def oracle(alpha, beta):
    # Every command predicts n=(1/2,1/2). The uncertainty term, not the
    # mean, separates the columns. The shared C owner pays a single beta ratio.
    h = (np.log(2) if alpha is None else
         digamma(alpha.sum(axis=0)+1) - digamma(alpha[0]+1))
    raw = HABIT * np.exp(-h)
    cross = (-np.mean(np.log(C)) if beta is None else
             betaln(*beta) - betaln(*(beta + .5)))
    return raw/raw.sum(), -np.log(raw.sum()) - np.log(2) + cross


@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.parametrize("sensor,goal", [(True, False), (False, True), (True, True)])
def test_independent_and_joint_rolling_updates(tmp_path, x64, sensor, goal):
    with jax.enable_x64(x64):
        a = agent(sensor, goal)
        q, energy = oracle(A if sensor else None, BETA if goal else None)
        tol = 1.e-8 if x64 else 4.e-5
        choice = a.propose()
        assert choice.status is RunStatus.CONVERGED
        np.testing.assert_allclose(choice.probabilities, q, atol=tol)
        assert choice.action == q.argmax() == (0 if sensor else 1)
        assert choice.free_energy == pytest.approx(energy, abs=tol)
        assert a._pending_goal_priors is None
        a.abandon()
        for _ in range(3):
            assert a.act() == choice.action
        if goal:
            np.testing.assert_array_equal(a.goal_counts, BETA)
            np.testing.assert_allclose(a._pending_goal_priors["Cc"], BETA + .5, atol=tol)
        if sensor:
            np.testing.assert_array_equal(a.counts, A)

        # Execute the opposite control. Its deterministic transition selects
        # the only column allowed to contribute a statistic.
        command = 1 - a.propose().action
        a.observe(command, 1)
        np.testing.assert_array_equal(a.belief, np.eye(2)[command])
        assert a.boundary().status == RunStatus.CONVERGED.value
        score = digamma(A[:, command].sum()) - digamma(A[1, command]) if sensor else np.log(2)
        assert a.filter_energy == pytest.approx(score, abs=tol)
        after = A.copy()
        after[1, command] += 1
        if sensor:
            np.testing.assert_array_equal(a.counts, after)
        if goal:
            np.testing.assert_array_equal(a.goal_counts, BETA)
            np.testing.assert_allclose(a._pending_goal_priors["Cc"], BETA + .5, atol=tol)
        path = tmp_path / "committed.npz"
        a.checkpoint(path)
        b = agent(sensor, goal)
        b.restore(path)
        assert b.boundary() == a.boundary()
        for actor in (a, b):
            actor.propose()
            actor.abandon()
            for _ in range(2):
                actor.reset_episode()
                if goal:
                    np.testing.assert_allclose(actor.goal_counts, BETA + .5, atol=tol)
                    assert actor._pending_goal_priors is None
                if sensor:
                    np.testing.assert_array_equal(actor.counts, after)
        assert a.boundary() == b.boundary()


def test_feedback_failure_before_publication_and_legacy_retry(tmp_path, monkeypatch):
    a = agent()
    a.act()
    a.propose()
    path = tmp_path / "retry.npz"

    def fail(*args, **kwargs):
        raise ValueError("refuse trial")

    with monkeypatch.context() as fault:
        fault.setattr(a.learnables, "accumulate", fail)
        with pytest.raises(ValueError, match="refuse trial"):
            a.observe(1, 1)
    assert a.tick == 0
    np.testing.assert_array_equal(a.counts, A)
    np.testing.assert_array_equal(a.goal_counts, BETA)
    np.testing.assert_allclose(a._pending_goal_priors["Cc"], BETA + .5)
    a.checkpoint(path)
    b = agent()
    b.restore(path)
    assert a.boundary() == b.boundary()
    with pytest.raises(ValueError, match="feedback changed"):
        b.observe(0, 1)
    for actor in (a, b):
        actor.observe(1, 1)
        np.testing.assert_array_equal(actor.counts, A + [[0, 0], [0, 1]])
    assert a.boundary() == b.boundary()

    a.checkpoint(path)
    with np.load(path, allow_pickle=False) as fields:
        old = {k: fields[k] for k in ("belief", "tick", "episode_tick", "rng_state",
                                       "goal:prior:Cc", "goal:pending:Cc")}
    np.savez(path, counts=a.counts, **old)
    restored = agent()
    restored.restore(path)
    restored.reset_episode()
    np.testing.assert_allclose(restored.goal_counts, BETA + .5)
    np.testing.assert_array_equal(restored.counts, a.counts)
    restored.checkpoint(path)
    with np.load(path, allow_pickle=False) as fields:
        bad = dict(fields)
    bad["goal:prior:Cc"][0] = 0
    np.savez(path, **bad)
    before = restored.boundary()
    with pytest.raises(ValueError, match="positive"):
        restored.restore(path)
    assert restored.boundary() == before
    assert restored.propose().status is RunStatus.CONVERGED


@pytest.mark.parametrize("x64", [False, True])
def test_hundred_real_replans_and_a_missing_reading(x64):
    with jax.enable_x64(x64):
        a = agent(prior=(.5, .5))
        for _ in range(100):
            a.act()
        np.testing.assert_array_equal(a.counts, A)
        np.testing.assert_array_equal(a.goal_counts, BETA)
        a.observe(1, None)
        np.testing.assert_allclose(a.belief, [.5, .5], atol=1.e-6)
        assert a.filter_energy == pytest.approx(0, abs=1.e-6)
        a.reset_episode()
        np.testing.assert_allclose(a.goal_counts, BETA + .5, atol=4.e-5)
        np.testing.assert_array_equal(a.counts, A)


@pytest.mark.parametrize("x64,reserve", [(True, False), (False, True)])
def test_joint_three_member_jit_matches_signed_host_ledger(x64, reserve):
    with jax.enable_x64(x64):
        batch = Colony(schedule="flood", reserve=reserve)
        expected = {}
        tol = 1.e-8 if x64 else 5.e-5
        for alpha, beta in ((A[:, ::-1], BETA), (np.ones_like(A), BETA[::-1]), (A, BETA)):
            t, data = model()(steps=1, learned_a=True, learned_c=True, c_counts=beta, learn=("A",))
            data["Ac"] = alpha
            engine = Engine(compile_template(t, arrays=data), schedule="auto")
            result = engine.run(engine.init_state(), 80, tol=1.e-10)
            state = result.require_converged()
            ledger = engine.fe_breakdown(state)
            q, score = oracle(alpha, beta)
            assert ledger.total == pytest.approx(score, abs=tol)
            assert sum(row.total for row in ledger.entries) == pytest.approx(score, abs=tol)
            np.testing.assert_allclose(engine.goal_prior_updates(state)["Cc"], beta + .5, atol=tol)
            np.testing.assert_allclose(engine.marginals(state)["u1"], q, atol=tol)
            expected[batch.spawn(t, data)] = q, score
        results = batch.run(80, tol=1.e-10, outer_solver="compiled_trust_region")
        assert len(batch.engines) == 1
        for i, (q, score) in expected.items():
            assert results[i].status is RunStatus.CONVERGED
            assert results[i].free_energies[-1] == pytest.approx(score, abs=tol)
            np.testing.assert_allclose(batch.marginals(i)["u1"], q, atol=tol)


def test_functional_tilt_still_requires_a_fixed_preference():
    with pytest.raises(ValueError, match="functional mu3"):
        model()(steps=1, learned_a=True, learned_c=True, mu3=True)
    t, data = model()(steps=1, learned_a=True, learned_c=True, c_counts=BETA)
    bead = t.constraints[-1]
    t.constraints[-1] = replace(bead, detail=tuple(sorted(
        (*bead.detail, ("parameter_message", "mu3_is_v1")))))
    with pytest.raises(CompileError, match="functional mu3"):
        compile_template(t, arrays=data)


def test_structural_charge_survives_large_common_goal_cost():
    import jax.numpy as jnp
    from cffg.kernels.rules import gfe_goal_structural_stats

    # One float32 ulp at the common cost exceeds the structural term.
    with jax.enable_x64(False):
        terms, predictions = gfe_goal_structural_stats(
            jnp.log(jnp.full((1, 2), .5)), jnp.full((1, 2, 2), .5),
            jnp.full((1, 2), .5), jnp.full((1, 2), -1.e10))
        np.testing.assert_allclose(terms, [.5 - 2*np.log(2)], atol=2.e-6)
        np.testing.assert_allclose(predictions, [[.5, .5]], atol=2.e-6)
