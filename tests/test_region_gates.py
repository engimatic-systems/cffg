"""D25 §3. Normalized inactive laws, gate evidence and elapsed transitions."""

from itertools import product

import numpy as np
import pytest
from scipy.special import rel_entr

from cffg.core import FactorSpec, PortRole, VariableSpec
from region_reference import entropy
from test_sensing_information import add_channel, make_engine, prior_model


def branch_model(copies):
    """Query enumerates (state, selector). Each branch owns an unequal latent alphabet."""
    model, arrays = prior_model(np.full(4, .25))
    model.factors["fork"] = FactorSpec("fork", "equality", {"a": "query", "b": "l", "c": "r"})
    for branch, edge in enumerate(("l", "r")):
        model.variables[edge] = VariableSpec(edge, 4)
        # The selected branch emits with probability 1/4 on a match and 1 otherwise.
        active = np.array([.25, .75]) if branch == 0 else np.array([.25, .25, .5])
        dormant = copies if branch == 0 else 1
        transition = np.zeros((len(active)+1+dormant, 4))
        for j, (state, choice) in enumerate(product(range(2), repeat=2)):
            if choice != branch:
                transition[-dormant:, j] = 1/dormant
            elif choice == state:
                transition[:len(active), j] = active
            else:
                transition[len(active), j] = 1
        success = np.ones(len(transition))
        success[1:len(active)] = 0
        hidden = f"h{branch}"
        add_channel(model, arrays, hidden, edge, transition)
        add_channel(model, arrays, f"r{branch}", hidden, np.stack([1-success, success]),
                    port_role=PortRole.DATA)
    return model, arrays


def test_split_dormant_states_preserve_conditional_selector_entropy():
    selector = np.full((2, 2), .5)
    likelihood = np.array([[.25, 1.], [1., .25]])
    mass = selector*likelihood
    z = mass.sum(1)
    optimal = mass/z[:, None]
    np.testing.assert_allclose(optimal, [[.2, .8], [.8, .2]])
    for count in (1, 2, 100):
        engine = make_engine(*branch_model(count), float)
        state = engine.bind_data(engine.init_state(), {"r0": 1, "r1": 1})
        state = engine.run(state, 24, tol=1e-10).require_converged()
        joint = engine.marginals(state)["query"].reshape(2, 2)
        np.testing.assert_allclose(joint, .5*optimal)
        assert engine.bfe(state) == pytest.approx(np.log(8/5))
        conditional = entropy(joint)-entropy(joint.sum(1))
        assert conditional == pytest.approx(entropy(optimal[0]))
        assert conditional < entropy(joint.sum(0))
    for trial, expected in ((optimal, np.log(8/5)), (selector, np.log(2))):
        direct = rel_entr(trial, mass).sum(1)
        np.testing.assert_allclose(direct, rel_entr(trial, optimal).sum(1) - np.log(z))
        assert direct.mean() == pytest.approx(expected)
    # Two inactive copies each given unit mass bias the second branch.
    invalid = mass[0] * [1, 2]
    np.testing.assert_allclose(invalid/invalid.sum(), [1/9, 8/9])
    assert invalid.sum() == pytest.approx(9/8)
    # With neither branch supported at state 1, even an optimal selector
    # cannot keep positive probability there.
    blocked = mass.copy()
    blocked[1] = 0
    cost = rel_entr(optimal, blocked).sum(1)
    assert cost[0] == pytest.approx(np.log(8/5)) and np.isposinf(cost[1])


def test_gap_with_survival_and_reset_matches_summing_applied_paths():
    prior = np.array([.5, .5])
    stop = np.array([.9, .1])
    reset = np.array([.3, .7])
    move = np.array([[[.85, .15], [.2, .8]], [[.1, .9], [.75, .25]]])
    # An observed stop selects the pre-reset state. An imposed stop never does.
    stopped = prior*stop
    np.testing.assert_allclose(stopped/stopped.sum(), [.9, .1])
    assert -np.log(stopped.sum()) == pytest.approx(np.log(2))
    imposed = np.outer(prior, reset)
    np.testing.assert_allclose(imposed.sum(1), prior)
    assert -np.log(imposed.sum()) == pytest.approx(0.)
    silent = prior*(1-stop)
    np.testing.assert_allclose(silent/silent.sum(), [.1, .9])
    assert -np.log(silent.sum()) == pytest.approx(np.log(2))
    # Integrating both unknown outcomes is neutral. A fixed endogenous wake
    # or a second flag derived from the same stop cannot add evidence.
    for motor in move:
        kernel = stop[:, None]*reset + (1-stop[:, None])*motor
        np.testing.assert_allclose(kernel.sum(1), 1.)
    law = np.stack([1-stop, stop], axis=1)
    joint = prior[:, None, None] * law[:, :, None] * np.eye(2)
    np.testing.assert_allclose(joint[:, 1, 1], stopped)
    np.testing.assert_allclose(joint[:, 0, 0], silent)
    np.testing.assert_allclose(joint.sum((1, 2)), prior)
    assert not np.allclose(joint[:, 1, 1], prior*stop**2)
    for actions in ((), (0, 1), (1, 0)):
        # Survival during the gap, followed by a fresh reading at its endpoint.
        end = np.array([.8, .15])
        propagated = prior
        for action in actions:
            propagated = (propagated*(1-stop)) @ move[action]
        direct = np.zeros(2)
        for path in product(range(2), repeat=len(actions)+1):
            weight = prior[path[0]]
            for source, target, action in zip(path[:-1], path[1:], actions, strict=True):
                weight *= (1-stop[source])*move[action, source, target]
            direct[path[-1]] += weight*end[path[-1]]
        np.testing.assert_allclose(propagated*end, direct)
        if actions:
            assert direct.sum() < (prior @ move[actions[0]] @ move[actions[1]]) @ end
        else:
            np.testing.assert_allclose(direct, prior*end)
