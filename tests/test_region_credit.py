"""D25 §§2, 6. A normalized message alone loses scale and the order of learning."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import digamma, softmax

from cffg import Engine, Learnables, set_params
from cffg.core import LearnableSpec
from region_reference import encode, read
from test_component_topology import bindings, network
from test_region_accounting import split_tree
from test_sensing_information import make_engine


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_scale_gradient_matches_full_score_and_conditional_counts(dtype):
    with jax.enable_x64(dtype is np.float64):
        d = np.array([.5, .25, .25], dtype)
        first = np.array([0., .5, 1.], dtype)
        t, a = split_tree(d, first, np.full(3, .5, dtype))
        e = make_engine(t, a, dtype)
        state = e.bind_data(e.init_state(), {"left": 1, "right": 1})
        eps = np.finfo(dtype).eps

        def score(theta):
            table = np.repeat(np.array([[1-theta], [theta]], dtype), 3, axis=1)
            params = set_params(e, state.params, {"channel_right": {"matrix": table}})
            solved = e.run(replace(state, params=params), 12, tol=64*eps).require_converged()
            return e.bfe(solved), e.node_beliefs(solved)["channel_right"]

        def costs(theta):
            likelihood = theta * jnp.asarray(first)
            scale = likelihood.sum()
            return jnp.stack([-jnp.log((likelihood/scale) @ d), -jnp.log(scale)])

        for theta in (.25, .5, .75):
            value, counts = score(theta)
            mass = d*first*theta
            np.testing.assert_allclose(counts, [[0., 0., 0.], mass/mass.sum()], atol=128*eps)
            np.testing.assert_allclose(value, costs(dtype(theta)).sum(), atol=128*eps)
            target = -counts[1].sum()/theta
            for derivative in (jax.jacfwd(costs), jax.jit(jax.jacfwd(costs))):
                np.testing.assert_allclose(derivative(dtype(theta)), [0., target], atol=128*eps)
            h = eps**(1/3)
            numeric = (score(theta+h)[0] - score(theta-h)[0])/(2*h)
            # Central truncation O(h²/theta³) and roundoff O(eps/h).
            assert numeric == pytest.approx(target, abs=4*h*h/theta**3 + 32*eps/h)


@pytest.mark.parametrize("x64", [False, True])
def test_exterior_credit_invalidates_a_tied_summary_and_requires_ordered_replay(x64):
    with jax.enable_x64(x64):
        dtype = np.float64 if x64 else np.float32
        t, a = network(2, accuracy=.5)
        a["root/D"] = np.array([1., 0.])
        t.learnables["A"] = LearnableSpec("A", "dirichlet", ("root/A", "bank/c1/A"),
                                          change_hazard=.5)
        e = Engine.from_template(t, arrays=a)
        initial = Learnables(e, {"A": np.ones((2, 2))})
        owner = "bank/c1/sensor"
        axes = {"bank/c1/x": 2}
        evidence = {"bank/c1/read:0": 0}
        tol = 128*np.finfo(dtype).eps

        def evaluate(bank, y):
            raw = e.init_state()
            state = e.bind_data(replace(raw, params=bank.write(e, raw.params)), bindings([y, 0]))
            return e.run(state, 12, tol=tol)

        def replay(bank, history):
            result = bank.copy()
            for y in history:
                step = evaluate(result, y)
                q = e.node_beliefs(step.require_converged())["root/sensor"]
                np.testing.assert_allclose(q, np.outer(np.eye(2)[y], [1., 0.]), atol=tol)
                result.accumulate(e, step, exclude_sources=(owner,))
            return result

        def summary(bank):
            version = {"A": bank.params["A"]["alpha"].tolist()}
            payload = encode(bank.rollover("A")[0], axes, [owner], evidence=evidence,
                             versions=version, conditional={"row": 0})
            return payload, version

        old, v0 = summary(initial)
        p0, _, _ = read(old, axes, evidence=evidence, versions=v0)
        np.testing.assert_allclose(p0, [.5, .5])
        after = replay(initial, [0])
        fresh, v1 = summary(after)
        with pytest.raises(ValueError, match="stale"):
            read(old, axes, evidence=evidence, versions=v1)
        np.testing.assert_allclose(after.predicted_transition_counts("A")[:, 0], [14/11, 10/11])
        log_l = np.array([digamma(14/11) - digamma(24/11), -1.])
        p1, correction, row = read(fresh, axes, evidence=evidence, versions=v1)
        np.testing.assert_allclose(p1, softmax(log_l), atol=tol)
        assert correction == pytest.approx(-np.log(np.exp(log_l).sum()), abs=tol)
        returned = evaluate(after, 1).require_converged()
        counts = np.zeros((2, 2))
        counts[row["conditional"]["row"]] = p1
        np.testing.assert_allclose(e.node_beliefs(returned)[owner], counts, atol=tol)
        # Re-expanding the old observation contributes no second learning event.
        assert summary(after) == (fresh, v1)
        checkpoint = initial.copy()
        checkpoint.load_state_dict(after.state_dict(), exact=True)

        def alpha(bank):
            table = bank.params["A"]["alpha"]
            np.testing.assert_allclose(table[:, 1], [1., 1.])
            return table[:, 0]

        # After 0 then 1, the retain/reset weights are 2/5 and 3/5.
        # Matching the mixture's mean 2/5 and variance 3/50 gives Beta(6/5, 9/5).
        ab = alpha(replay(initial, [0, 1]))
        np.testing.assert_allclose(ab, [6/5, 9/5])
        np.testing.assert_array_equal(alpha(replay(checkpoint, [1])), ab)
        np.testing.assert_allclose(alpha(replay(initial, [1, 0])), ab[::-1])
        b_only = alpha(replay(initial, [1]))
        np.testing.assert_allclose(b_only, [1., 2.])
        np.testing.assert_allclose(ab - (alpha(after)-alpha(initial)), [1/5, 9/5])
        assert not np.allclose(ab - (alpha(after)-alpha(initial)), b_only)
