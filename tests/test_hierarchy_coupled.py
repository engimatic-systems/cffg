"""Independent two-rate windows and action-conditioned learning."""

from dataclasses import replace

import jax
import numpy as np
import pytest

from cffg import Engine, compile_template
from cffg.core import BlobRef, ConstraintKind, ConstraintSpec, FactorSpec, Template, VariableSpec
from cffg.hierarchy import Hierarchy
from cffg.models.rollout import build_rollout
from test_hierarchy import tables


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_transition_posteriors_commit_on_their_own_clocks(tmp_path, dtype):
    with jax.enable_x64(dtype is np.float64):
        p, t, d, b, a = tables(dtype)
        controlled = np.stack((b, b[:, ::-1]))
        def build():
            return Hierarchy.from_tables(
                p, t, d, controlled, a, thickness=2, initial_parent_counts=10*t,
                initial_child_counts=10*controlled, preferences=[.9, .1],
            )

        h = build()
        h.preview(1, action=1).require_converged()
        assert h.child_ticks == h.parent_periods == 0
        first = h.step(1, action=1).require_converged()
        posterior = h.child_learnables.expected("B")[:2]
        expected = np.einsum("rij,rj->ri", posterior, first.joint)
        np.testing.assert_allclose(h.preview(None, action=0).joint, expected, atol=32*np.finfo(dtype).eps)
        np.testing.assert_array_equal(h.child_statistics[:2], 0)
        np.testing.assert_array_equal(h.parent_learnables.params["T"]["alpha"], 10*t)
        path = tmp_path / "learned.cffgz"
        h.save_bundle(path)
        restored = Hierarchy.load_bundle(path)
        direct = build()
        direct.restore(h.checkpoint())
        for obs, action in [(None, 0), (0, 1)]:
            ref = h.step(obs, action=action).require_converged()
            for other in restored, direct:
                actual = other.step(obs, action=action).require_converged()
                np.testing.assert_array_equal(actual.joint, ref.joint)
                assert actual.ledger == ref.ledger
        assert h.child_ticks == 3 and h.parent_periods == 1
        for run in h, restored, direct:
            child = run.child_learnables.params["B"]["alpha"]
            parent = run.parent_learnables.params["T"]["alpha"]
            np.testing.assert_allclose(child, (10*controlled).reshape(child.shape) + h.child_statistics)
            np.testing.assert_allclose(parent, 10*t + h.parent_statistics)
            np.testing.assert_allclose(child.sum() - (10*controlled).sum(dtype=float), 3, atol=1e-6)
            np.testing.assert_allclose(parent.sum() - (10*t).sum(dtype=float), 1, atol=1e-6)
        assert restored.act() == h.act()


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("schedule", ["auto", "flood"])
def test_unrolled_two_rate_graph(missing, schedule):
    p, t, d, b, a = tables()
    controlled = np.stack((b, b[:, ::-1]))
    h = Hierarchy.from_tables(p, t, d, controlled, a, thickness=2)
    # Matrix products integrate the slow transition between fast ticks 2 and 3.
    zero = np.zeros((2, 2))
    blocks = np.stack([np.block([[m[0], zero], [zero, m[1]]]) for m in controlled])
    model, arrays = build_rollout("unrolled", steps=3, past=3, d=np.outer(p, d).ravel(),
                                  A=np.tile(a, (1, 2)), c=np.ones(2)/2,
                                  e=np.ones(2)/2, Bs=blocks)
    model.factors["tm3"] = replace(model.factors["tm3"], param_blobs={"matrices": "slow"})
    model.blobs["slow"] = BlobRef("slow", "slow.npy")
    arrays["slow"] = blocks @ np.kron(t, np.eye(2))
    engine = Engine(compile_template(model, arrays=arrays), schedule=schedule)
    data = {}
    total = 0
    for i, (obs, action) in enumerate([(0, 1), (0, 0), (1, 0)], 1):
        reading = None if missing else obs
        prior = h.period_prior
        result = h.step(reading, action=action).require_converged()
        if missing:
            np.testing.assert_allclose(result.parent, prior, atol=1e-12)
        if result.period_complete or i == 3:
            total += result.free_energy
        data.update({f"obs{i}": reading, f"act{i}": action})
    state = engine.bind_data(engine.init_state(), data)
    state = engine.run(state, 60, tol=1e-10).require_converged()
    np.testing.assert_allclose(engine.marginals(state)["zm3"], result.joint.ravel(), atol=1e-9)
    np.testing.assert_allclose(engine.bfe(state), total, atol=1e-9)


def test_slow_evidence_drives_action_and_actual_command_conditions_filter():
    good = np.array([[.95, .95], [.05, .05]])
    moves = np.array([[good, good[::-1]], [good[::-1], good]])
    for prior, best in (([.9, .1], 0), ([.1, .9], 1), ([0, 1], 1)):
        run = Hierarchy.from_tables(prior, np.eye(2), [.5, .5], moves, np.eye(2),
                                    thickness=3, preferences=[.95, .05])
        assert run.act() == best
        executed = 1 - best
        result = run.step(None, action=executed).require_converged()
        np.testing.assert_allclose(result.parent, prior)
        np.testing.assert_allclose(result.child, np.asarray(prior) @ moves[executed, :, :, 0])
        assert not np.isnan(result.log_cavity).any()
        assert run.act() == best
        with pytest.raises(ValueError, match="executed action"):
            run.step(1)
    # New evidence can reverse a previous choice without restarting the clock.
    run = Hierarchy.from_tables([.6, .4], np.eye(2), [.5, .5], moves, np.eye(2),
                                thickness=3, preferences=[.95, .05])
    assert run.act() == 0
    run.step(1, action=0).require_converged()
    assert run.act() == 1


def hybrid_window():
    """Two fast controlled readings share a single latent slow regime."""
    t = Template("one slow period")
    arrays = {}

    def factor(name, kind, edges, **params):
        refs = {}
        for role, value in params.items():
            key = name + "_" + role
            refs[role] = key
            arrays[key] = np.asarray(value, float)
            t.blobs[key] = BlobRef(key, key + ".npy")
        t.factors[name] = FactorSpec(name, kind, edges, param_blobs=refs)

    t.variables["slow"] = VariableSpec("slow", 2)
    factor("context", "categorical", {"out": "slow"}, statistic=[.6, .4])
    factor("share", "equality", {"a": "slow", "b": "r0", "c": "r1"})
    for i in range(2):
        r, u, s, x, y, g = (f"{a}{i}" for a in "rusxyg")
        for v in (r, u, s):
            t.variables[v] = VariableSpec(v, 2)
        for v in (x, y, g):
            t.variables[v] = VariableSpec(v, dim=1)
        factor(f"control{i}", "categorical", {"out": u}, statistic=[.8, .2] if i == 0 else [.5, .5])
        factor(f"select{i}", "transition_mixture", {"out": s, "in": r, "selector": u},
               matrices=[np.eye(2), np.eye(2)[::-1]])
        factor(f"input{i}", "gaussian", {"out": x}, mean=[0.], cov=[[1.]])
        owner = f"reading{i}"
        factor(owner, "gaussian_mixture_linear", {"in": x, "out": y, "selector": s},
               matrix=[[[.5]], [[.5]]], offset=[[-1.], [1.]], cov=[[[.75]], [[.75]]])
        factor(f"goal{i}", "gaussian", {"out": g}, mean=[-1.], cov=[[.5]])
        factor(f"link{i}", "gaussian_linear", {"in": g, "out": y},
               matrix=[[1.]], offset=[0.], cov=[[.5]])
        t.constraints.append(ConstraintSpec(ConstraintKind.P_SUBSTITUTION, owner,
                                            (("substituted_role", "out"),)))
    return t, arrays


@pytest.mark.parametrize("schedule", ["auto", "flood"])
def test_bidirectional_hybrid_window(schedule):
    template, arrays = hybrid_window()
    actions = []
    for target in (-1., 1.):
        arrays["goal0_mean"] = np.array([target])
        engine = Engine(compile_template(template, arrays=arrays), schedule=schedule)
        state = engine.run(engine.init_state(), 100, tol=1e-8).require_converged()
        marginals = engine.marginals(state)
        assert np.isfinite(engine.bfe(state))
        mean, _ = engine.gaussian_marginals(state)["g1"]
        assert -1 < mean[0] < 0
        actions.append(marginals["u1"])
        assert (marginals["slow"][0] > .6) == (target < 0)
    assert np.argmax(actions[0]) != np.argmax(actions[1])
