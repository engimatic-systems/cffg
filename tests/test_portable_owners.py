"""A saved posterior supplies live parameters to each consuming window."""

import jax
import numpy as np
import pytest

from cffg import Engine, RollingAgent, compile_template, load_bundle, save_bundle
from cffg.agents.colony import Colony, _batch_signature
from cffg.vm.learn import Learnables
from cffg.vm.runtime_types import InferenceError, _replace
from test_agent import K, builder
from test_changing_transition_learning import model, OWNER
from test_learning_schema import _categorical


def archive(path, t, a, name, initial, posterior):
    e = Engine(compile_template(t, arrays=a))
    learner = Learnables(e, priors={name: initial})
    learner.params[name]["alpha"] = posterior.copy()
    save_bundle(path, t, a, learnables=learner)
    return load_bundle(path)


@pytest.mark.parametrize("shared", [True, False])
def test_rolling_uses_sensor_history_and_rewinds(tmp_path, shared):
    paths = tmp_path / "p", tmp_path / "f"
    prior = np.ones((K, K))
    counts = prior + np.eye(K) * 8
    for past, path in enumerate(paths):
        t, a = builder(past=past, steps=1, learned_a=shared and not past,
                       learn=("A",) if shared or past else ())
        if t.learnables:
            archive(path, t, a, "A", prior, counts if past else prior)
        else:
            save_bundle(path, t, a)
    agent = RollingAgent.from_bundles(*paths, select="map")
    np.testing.assert_array_equal(agent.counts, counts)
    agent.observe(1, 1)
    np.testing.assert_allclose(agent.counts.sum(), counts.sum() + 1)
    agent.checkpoint(tmp_path / "used.npz")
    other = RollingAgent.from_bundles(*paths, select="map")
    other.restore(tmp_path / "used.npz")
    for item in (agent, other):
        item.observe(1, 2)
    np.testing.assert_array_equal(agent.counts, other.counts)
    np.testing.assert_array_equal(agent.belief, other.belief)


@pytest.mark.parametrize("x64", [False, True])
def test_opposite_counts_and_concentration_batch(tmp_path, x64):
    with jax.enable_x64(x64):
        t, a = _categorical()
        colony = Colony(schedule="flood")
        items = []
        for i, counts in enumerate(([1., 9.], [90., 10.], [9., 1.])):
            b = archive(tmp_path / str(i), t, a, "q", np.ones(2), np.asarray(counts))
            items.append(colony.spawn_bundle(b))
        assert len(colony.engines) == 1
        assert len({_batch_signature(inst.state) for inst in colony.instances.values()}) == 1
        results = colony.run(20, tol=1e-6)
        engine = next(iter(colony.engines.values()))
        for i in items:
            state = engine.init_state()
            st = _replace(state, params=colony.learnables(i).write(engine, state.params))
            ref = engine.run(st, 20, tol=1e-6)
            np.testing.assert_allclose(colony.marginals(i)["x"], engine.marginals(ref.require_converged())["x"])
            np.testing.assert_allclose(results[i].free_energies[-1], ref.free_energies[-1], atol=1e-6)
        assert colony.marginals(items[0])["x"][0] < .5 < colony.marginals(items[1])["x"][0]
        assert not np.allclose(colony.marginals(items[1])["x"], colony.marginals(items[2])["x"])
        before = colony.learnables(items[0]).expected("q").copy()
        colony.accumulate(items[2])
        with pytest.raises(ValueError, match="fresh"):
            colony.accumulate(items[2])
        np.testing.assert_array_equal(before, colony.learnables(items[0]).expected("q"))
        colony.save_bundle(items[2], tmp_path / "saved")
        fresh = colony.spawn_bundle(tmp_path / "saved")
        colony.run(20, tol=1e-6)
        for i in (fresh, items[2]):
            colony.accumulate(i)
        np.testing.assert_allclose(colony.learnables(fresh).expected("q"),
                                   colony.learnables(items[2]).expected("q"))


def test_colony_gfe_uses_sparse_counts_at_original_concentration(tmp_path):
    t, a = model(0., sparse=True)(past=0, steps=1, learn=(OWNER,), epistemic_b=True)
    engine = Engine(compile_template(t, arrays=a))
    initial = Learnables(engine).params[OWNER]["alpha"]
    colony = Colony()
    for scale in (20., 1.):
        bundle = archive(tmp_path / str(scale), t, a, OWNER, initial, scale * initial)
        i = colony.spawn_bundle(bundle)
        state = engine.init_state()
        params = bundle.learnables.write(engine, state.params)
        ref = engine.run(_replace(state, params=params), 100, tol=1e-6)
        result = colony.run(100, tol=1e-6)[i]
        np.testing.assert_allclose(engine.bfe(result.require_converged()), engine.bfe(ref.require_converged()))
        np.testing.assert_array_equal(colony.learnables(i).params[OWNER]["alpha"] == 0, initial == 0)


def test_permuted_members_refuse_nonconverged_learning(tmp_path):
    from cffg import RunStatus
    from cffg.compiler.compiled import NEG
    import jax.numpy as jnp

    t, a = _categorical()
    bundle = archive(tmp_path / "shared", t, a, "q", np.ones(2), np.array([9., 1.]))
    for order in (("ok", "bad", "empty"), ("empty", "ok", "bad")):
        colony = Colony(schedule="flood")
        ids = {label: colony.spawn_bundle(bundle) for label in order}
        for label, value in (("bad", np.nan), ("empty", NEG)):
            inst = colony.instances[ids[label]]
            inst.state = _replace(inst.state, messages=jnp.full_like(inst.state.messages, value))
        results = colony.run(20, tol=1e-6)
        assert results[ids["empty"]].status is RunStatus.INFEASIBLE
        assert results[ids["bad"]].status is RunStatus.DIVERGED
        colony.accumulate(ids["ok"])
        for label in ("bad", "empty"):
            with pytest.raises(InferenceError):
                colony.accumulate(ids[label])
            np.testing.assert_array_equal(colony.learnables(ids[label]).expected("q"), [.9, .1])
