"""Physical policy enumeration, pruning and execution at the D17 boundary."""

from itertools import product

import numpy as np
import pytest

from cffg.contingent_search import BranchLookupError, BranchStatus, ContingentSearch, SearchStatus
from cffg_domains.experiments import behavioral_epistemics as cue


def enumerate_policies(depth, prior, sensor, transitions, preference):
    """Score every full binary commitment by multiplying joint state masses."""
    histories = [h for layer in range(depth + 1) for h in product(range(2), repeat=layer)]
    count = 2 ** len(histories)
    codes = np.arange(count)
    masses = {(): np.broadcast_to(prior, (count, len(prior)))}
    loss = np.zeros(count)
    for index, history in enumerate(histories):
        actions = (codes >> (len(histories) - index - 1)) & 1
        predicted = np.einsum("nij,nj->ni", transitions[actions], masses.pop(history))
        for o in range(2):
            joint = predicted * sensor[o]
            loss -= joint.sum(axis=-1) * np.log(preference[o])
            if len(history) < depth:
                masses[(*history, o)] = joint
    winner = int(np.argmin(loss))
    return loss[winner], {h: (winner >> (len(histories) - i - 1)) & 1
                          for i, h in enumerate(histories)}


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_commitment_matches_exhaustive_physical_policy_enumeration(dtype, depth):
    model = ContingentSearch(d=[.47, .53], A=[[.8, .12], [.2, .88]],
                             Bs=[[[.99, .05], [.01, .95]], [[.28, .64], [.72, .36]]],
                             c=[.76, .24], depth=depth, dtype=dtype)
    loss, actions = enumerate_policies(depth, model.initial, model.sensor, model.transitions, model.goals)
    plan = model.solve()
    assert plan.status is SearchStatus.OPTIMAL
    assert {h: plan.action(h) for h in plan.branches} == actions
    assert plan.loss_bounds == (plan.expected_loss, plan.expected_loss)
    assert plan.expected_loss == pytest.approx(loss, rel=8 * np.finfo(dtype).eps)


@pytest.mark.parametrize("excluded", [True, False])
def test_skipped_rare_observation_replans_at_unit_reach(excluded):
    # State 0 gives either a routine report or a rare warning. The warning
    # identifies state 1, whose next transition reaches a third report.
    B = np.array([[[.99, 0., 0., 0.], [.01, 0., 0., 0.],
                   [0., 1., 1., 0.], [0., 0., 0., 1.]]])
    c = [0.5, 0.5, 0, 0] if excluded else [.45, .45, .1, 0]
    model = ContingentSearch(d=[1, 0, 0, 0], A=np.eye(4), Bs=B, c=c, depth=1)
    plan = model.solve(prune_prob_tol=.02)
    assert plan.status is SearchStatus.PARTIAL and plan.expected_loss is None
    with pytest.raises(BranchLookupError) as skipped:
        plan.action([1])
    assert skipped.value.status is BranchStatus.UNEXPANDED
    with pytest.raises(BranchLookupError) as impossible:
        plan.action([3])
    assert impossible.value.status is BranchStatus.UNREACHABLE
    continuation = plan.replan_from([1])
    if excluded:
        assert plan.loss_bounds[1] == np.inf
        assert continuation.status is SearchStatus.INFEASIBLE
        assert model.solve().status is SearchStatus.INFEASIBLE
    else:
        assert continuation.status is SearchStatus.OPTIMAL
        assert continuation.action() == 0
        assert continuation.expected_loss == pytest.approx(-np.log(.1))
        assert plan.loss_bounds[0] <= model.solve().expected_loss <= plan.loss_bounds[1]


def test_budget_ties_and_unresolved_support():
    neutral = ContingentSearch(d=[.5, .5], A=[[.5, .5], [.5, .5]], Bs=[np.eye(2)] * 2,
                               c=[.5, .5], depth=3)
    result = neutral.solve()
    assert all(branch.action == 0 for branch in result.branches.values())
    assert result.expected_loss == pytest.approx(4 * np.log(2))
    stopped = neutral.solve(max_nodes=5)
    assert stopped.status is SearchStatus.BUDGET_EXHAUSTED and stopped.expanded_actions == 5
    with pytest.raises(ValueError, match="budget_exhausted"):
        stopped.action()
    extreme = ContingentSearch(d=[1., 1e-200], A=[[1., 1.], [0., 1e-200]],
                               Bs=np.eye(2)[None], c=[1, 0], depth=1)
    with pytest.raises(FloatingPointError, match="unresolved"):
        extreme.solve()


def test_deep_paid_cue_pays_for_an_observation_before_irreversible_commitment():
    task = cue.CueTask(cue_quality=.9, reward_utility=4., cue_cost=2.8)
    preferences = cue.goal_statistic(task)
    model = ContingentSearch(d=cue.initial_state(), Bs=cue.transition_stack(),
                             A=cue.observation_matrix(task), c=preferences, depth=4)
    plan = model.solve()
    assert sum(len(preferences) ** t for t in range(5)) > 256
    assert plan.status is SearchStatus.OPTIMAL
    assert plan.dominated_actions > 0
    assert plan.action() == cue.CHECK_CUE
    assert plan.action([cue.CUE_LEFT]) == cue.GO_LEFT
    assert plan.action([cue.CUE_RIGHT]) == cue.GO_RIGHT
    assert -5 * np.log(preferences[cue.NEUTRAL]) - plan.expected_loss == pytest.approx(.4)


def test_depth_six_with_single_supported_reading():
    plan = ContingentSearch(d=[1], A=[[0], [1]], Bs=[[[1]]], c=[0, 1], depth=6).solve()
    assert plan.expanded_actions == 7 and plan.expected_loss == 0
    assert plan.action((1,) * 6) == 0
