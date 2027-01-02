"""D25 §§1–2. One calibrated subtree, its normalized replacement and its return."""

from dataclasses import replace

import jax
import numpy as np
import pytest
from scipy.special import rel_entr, xlogy

from cffg import RunStatus, set_params
from cffg.core import FactorSpec, PortRole, VariableSpec
from region_reference import delta, encode, entropy, log_weights, outgoing, read, signed
from test_sensing_information import add_channel, make_engine, prior_model


def split_tree(prior, first, second):
    t, a = prior_model(prior)
    t.factors["split"] = FactorSpec("split", "equality", {"a": "query", "b": "l", "c": "r"})
    for name, parent, likelihood in (("left", "l", first), ("right", "r", second)):
        t.variables[parent] = VariableSpec(parent, len(prior))
        add_channel(t, a, name, parent, np.stack([1-likelihood, likelihood]), port_role=PortRole.DATA)
    return t, a


def reduced_tree(prior, likelihood):
    t, a = prior_model(prior)
    t.factors["summary"] = FactorSpec("summary", "categorical", {"out": "query"},
                                     param_blobs={"statistic": "weights"})
    a["weights"] = likelihood/likelihood.sum()
    return t, a


def owners(prior, q, left, right):
    h = entropy(q)
    return {
        ("factor", "prior"): rel_entr(q, prior).sum(),
        ("factor", "split"): -h,
        ("factor", "channel_left"): -h - xlogy(q, left).sum(),
        ("factor", "channel_right"): -h - xlogy(q, right).sum(),
        ("edge_entropy", "query"): h,
        ("edge_entropy", "l"): h,
        ("edge_entropy", "r"): h,
    }


@pytest.mark.parametrize("dtype,schedule", [(np.float32, "flood"), (np.float64, "auto")])
@pytest.mark.parametrize("copies,theta", [(1, .5), (100, 2.**-90)])
def test_each_owner_and_single_scale_across_swaps_and_rebinds(dtype, schedule, copies, theta):
    with jax.enable_x64(dtype is np.float64):
        prior = np.tile([.5, .25, .25], copies) / copies
        first = np.tile([0., .5, 1.], copies)
        second = np.full_like(first, theta)
        full = make_engine(*split_tree(prior, first, second), dtype, schedule)
        reduced = make_engine(*reduced_tree(prior, first), dtype, schedule)
        state, compact = full.init_state(), reduced.init_state()
        tol = 256*np.finfo(dtype).eps
        prev = None
        axes = {"query": len(prior)}
        for index, value in enumerate((1, 0, None, 1)):
            evidence = {"left": value, "right": 1}
            state = full.run(full.bind_data(state, evidence), 24, tol=tol).require_converged()
            left = np.ones_like(first) if value is None else (first if value else 1-first)
            mass = prior*left*second
            q, cost = mass/mass.sum(), -np.log(mass.sum())
            resident = signed(full, state)
            assert resident == pytest.approx(owners(prior, q, left, second), abs=tol, rel=tol)
            np.testing.assert_allclose(full.marginals(state)["query"], q, atol=tol, rtol=tol)
            assert full.bfe(state) == pytest.approx(cost, abs=tol, rel=tol)
            assert cost == pytest.approx(-np.log(prior @ left) - np.log(theta))

            # Recover conditional sensor counts, including a free far end.
            conditional = np.stack([1-first, first])
            if value is not None:
                conditional[:] = np.eye(2)[value, :, None]
            kept = {("factor", "prior"), ("edge_entropy", "query")}
            record = encode(log_weights(left*second), axes, sorted(resident.keys()-kept),
                            evidence=evidence, versions={"theta": theta},
                            conditional=conditional.tolist())
            normalized, scale, row = read(record, axes, evidence=evidence, versions={"theta": theta})
            np.testing.assert_allclose(np.asarray(row["conditional"])*q,
                                       full.node_beliefs(state)["channel_left"], atol=tol)
            params = set_params(reduced, compact.params, {"summary": {"statistic": normalized}})
            compact = reduced.run(replace(compact, params=params), 24, tol=tol).require_converged()
            np.testing.assert_allclose(reduced.marginals(compact)["query"], q, atol=tol, rtol=tol)
            for engine, solved, factor in ((full, state, "split"), (reduced, compact, "summary")):
                cavity = outgoing(engine, solved, "query", factor)
                np.testing.assert_allclose(cavity, normalized, atol=tol, rtol=tol)
                assert not cavity[left == 0].any()
            parked = signed(reduced, compact)
            assert parked == pytest.approx({**{key: resident[key] for key in kept},
                                            ("factor", "summary"): rel_entr(q, normalized).sum()},
                                           abs=tol, rel=tol)
            assert scale == pytest.approx(-np.log((left*second).sum()))
            parked["scale", "summary"] = scale
            discharged = sum(resident[tuple(key)] for key in row["replaces"])
            assert discharged == pytest.approx(parked["factor", "summary"]+scale, abs=tol, rel=tol)
            if not index and copies == 1:
                assert reduced.bfe(compact) == pytest.approx(np.log(4), abs=tol)
                assert cost == pytest.approx(np.log(16/3))
            for current in (resident, parked, resident, parked):
                assert sum(current.values()) == pytest.approx(cost, abs=tol, rel=tol)
                if prev is not None:
                    previous, old_cost = prev
                    assert delta(previous, current) == pytest.approx(cost-old_cost, abs=tol*max(1, cost))
                prev = current, cost


def test_vacuous_identity_message_still_requires_a_fresh_node_term():
    prior = np.array([.5, .5])
    t, a = prior_model(prior)
    add_channel(t, a, "copy", "query", np.eye(2), port_role=PortRole.DATA)
    engine = make_engine(t, a, float)
    state = engine.init_state()
    records = []
    for d in (prior, np.array([1., 0.]), prior):
        params = set_params(engine, state.params, {"prior": {"statistic": d}})
        state = engine.run(replace(state, params=params), 10, tol=1e-9).require_converged()
        terms = signed(engine, state)
        np.testing.assert_allclose(outgoing(engine, state, "query", "channel_copy"), prior)
        assert terms["factor", "channel_copy"] == pytest.approx(-entropy(d))
        assert terms["edge_entropy", "query"] == pytest.approx(entropy(d))
        assert engine.bfe(state) == pytest.approx(0.)
        records.append(terms)
    stale = records[0]["factor", "channel_copy"] + records[1]["edge_entropy", "query"]
    assert stale == pytest.approx(-np.log(2))
    assert delta(records[0], records[1]) == pytest.approx(0.)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_empty_intersections_and_failed_solves_never_inherit_a_cached_score(dtype):
    with jax.enable_x64(dtype is np.float64):
        d = np.array([1., 0., 0.], dtype)
        left = np.array([0., .5, 1.], dtype)
        t, a = split_tree(d, left, np.zeros(3, dtype))
        engine = make_engine(t, a, dtype, "flood")
        tol = 128*np.finfo(dtype).eps
        state = engine.run(engine.init_state(), 24, tol=tol).require_converged()
        with pytest.raises(ValueError, match="impossible"):
            encode(log_weights(a["right"][1]), {"query": 3}, ["right"],
                   evidence={"right": 1}, versions={}, conditional=[])
        for binding in ({"right": 1}, {"left": 1}):
            failed = engine.run(engine.bind_data(state, binding), 24, tol=tol)
            assert failed.status is RunStatus.INFEASIBLE
            assert np.isposinf(engine.bfe(failed.state))
        old = engine.bfe(state)
        fixed = engine.run(state, 1, tol=None)
        assert fixed.status is RunStatus.BUDGET_EXHAUSTED
        assert engine.bfe(fixed.state) == pytest.approx(old, abs=tol)
        damaged = replace(state, messages=state.messages.at[0].set(np.nan))
        divergent = engine.run(damaged, 24, tol=tol)
        assert divergent.status is RunStatus.DIVERGED and not np.isfinite(divergent.residual)
