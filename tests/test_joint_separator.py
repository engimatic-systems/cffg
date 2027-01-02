"""D25 §4. The two incoming cavities and a later action need a joint interface."""

import jax
import numpy as np
import pytest
from scipy.special import rel_entr

from cffg import Colony
from cffg.core import (BlobRef, ClockSpec, EventSource, FactorSpec, PortRole, PortSpec,
                       Template, TickCursor, VariableSpec)
from region_reference import encode, entropy, log_weights, outgoing, read, signed
from test_action_intervals import round_trip
from test_clock import packet
from test_engine_contracts import record_compiled_batches
from test_sensing_information import add_channel, make_engine

MATCH = np.array([[.9, .1], [.1, .9]])
FAIR = np.array([.5, .5])
AXES = {"x": 2, "y": 2}


def model(cost, b, summary=None):
    """Full report on two binary edges or its unary replacement on the pair."""
    t, a = Template("recall"), {}

    def prior(name, edge, probs):
        t.variables[edge] = VariableSpec(edge, len(probs))
        t.factors[name] = FactorSpec(name, "categorical", {"out": edge}, param_blobs={"statistic": name})
        a[name] = probs

    def copy(parent, left, right):
        for edge in (left, right):
            t.variables[edge] = VariableSpec(edge, t.variables[parent].cardinality)
        name = f"split_{parent}"
        t.factors[name] = FactorSpec(name, "equality", {"a": parent, "b": left, "c": right})

    def report(name, x, selector, success):
        t.variables[name] = VariableSpec(name, 2)
        t.factors[name] = FactorSpec(name, "transition_mixture", {"out": name, "in": x,
                                     "selector": selector}, param_blobs={"matrices": name})
        a[name] = np.stack([1-success, success], axis=1)
        t.ports[name] = PortSpec(name, name, PortRole.DATA)

    if summary is None:
        prior("px", "x", FAIR)
        prior("py", "y", b)
        copy("x", "xr", "read")
        copy("y", "yr", "predict")
        report("match", "xr", "yr", MATCH.T)
        x, y = np.arange(2), np.arange(2)
    else:
        prior("joint", "pair", np.outer(FAIR, b).ravel())
        copy("pair", "interface", "use")
        copy("use", "read", "predict")
        prior("report", "interface", summary.ravel())
        x, y = np.unravel_index(np.arange(4), (2, 2))
    add_channel(t, a, "seen", "read", np.eye(2)[:, x], port_role=PortRole.DATA)
    prior("command", "action", FAIR)
    restore = .5 + (4*y - cost)/8
    report("ok", "predict", "action", np.stack([1-restore, restore]))
    t.blobs = {name: BlobRef(name, name+".npy") for name in a}
    return t, a


def separator(sign):
    evidence = {"report:0": sign}
    likelihood = MATCH if sign else 1-MATCH
    return encode(log_weights(likelihood), AXES, ["match"], evidence=evidence,
                  versions={"accuracy": .9}, conditional={"match": sign})


@pytest.mark.parametrize("dtype,schedule", [(np.float64, "auto"), (np.float32, "flood")])
def test_joint_state_keeps_outgoing_cavities_signed_scale_and_action(dtype, schedule):
    with jax.enable_x64(dtype is np.float64):
        tol = 128*np.finfo(dtype).eps
        for sign in (1, 0):
            likelihood = MATCH if sign else 1-MATCH
            payload = separator(sign)
            identity = dict(evidence={"report:0": sign}, versions={"accuracy": .9})
            table, scale, _ = read(payload, AXES, **identity)
            assert scale == pytest.approx(-np.log(2))
            with pytest.raises(ValueError, match="stale"):
                read(payload, {"y": 2, "x": 2}, **identity)
            for cost, seen, b in ((3, None, FAIR), (1, None, FAIR), (3, 1, FAIR),
                                  (3, 1, np.array([.8, .2]))):
                a = FAIR if seen is None else FAIR*np.eye(2)[seen]
                mass = np.outer(a, b)*likelihood
                joint = mass/mass.sum()
                px, py = joint.sum(1), joint.sum(0)
                restore = .5 + (4*py[1]-cost)/8
                uniform = np.array_equal(b, FAIR)
                if uniform:
                    expected = (6-cost)/8 if seen is None else (23 if sign else 7)/40
                    assert restore == pytest.approx(expected)
                if seen is None:
                    np.testing.assert_allclose([px, py], [FAIR, FAIR])
                    assert (restore > .5) == (cost == 1)
                elif uniform:
                    assert (restore > .5) == bool(sign)
                    assert mass.sum()/2 == pytest.approx(1/8)

                full = make_engine(*model(cost, b), dtype, schedule)
                compact = make_engine(*model(cost, b, table), dtype, schedule)
                data = {"seen": seen, "ok": 1}
                live = full.bind_data(full.init_state(), dict(match=sign, **data))
                live = full.run(live, 32, tol=tol).require_converged()
                reduced = compact.bind_data(compact.init_state(), data)
                reduced = compact.run(reduced, 32, tol=tol).require_converged()
                for engine, state, correction in ((full, live, 0.), (compact, reduced, scale)):
                    assert engine.bfe(state)+correction == pytest.approx(-np.log(mass.sum()/2), abs=tol)
                    policy = engine.marginals(state)["action"]
                    np.testing.assert_allclose(policy, [1-restore, restore], atol=tol)
                    assert policy.argmax() == int(restore > .5)
                np.testing.assert_allclose(full.node_beliefs(live)["match"][sign], joint, atol=tol)
                np.testing.assert_allclose(compact.marginals(reduced)["pair"], joint.ravel(), atol=tol)
                # The outgoing message excludes its own input, even at X=0 after seeing X=1.
                for edge, raw, direct in (("xr", table @ b, likelihood @ b),
                                          ("yr", table.T @ a, likelihood.T @ a)):
                    np.testing.assert_allclose(outgoing(full, live, edge, "match"), raw/raw.sum(), atol=tol)
                    np.testing.assert_allclose(raw/raw.sum(), direct/direct.sum(), atol=tol)
                before = signed(full, live)
                separate = before["edge_entropy", "xr"] + before["edge_entropy", "yr"]
                after = signed(compact, reduced)["edge_entropy", "interface"]
                assert after == pytest.approx(entropy(joint), abs=tol)
                assert after-separate == pytest.approx(-rel_entr(joint, np.outer(px, py)).sum(), abs=tol)


def test_repeated_evidence_and_fresh_opposite_report_have_distinct_credit():
    payload = separator(1)
    clock = ClockSpec((EventSource("report", "match"),))
    first = packet("report", 1, 1, seq=0)
    prior = TickCursor().stage(clock, [first])
    cursor = round_trip(prior.cursor, clock)
    replay = cursor.stage(clock, [first])
    assert replay.retry and not replay.writes and replay.cursor is cursor
    identity = {"report:0": 1}
    versions = {"accuracy": .9}
    table, scale, _ = read(payload, AXES, evidence=identity, versions=versions)
    q = table[1]/table[1].sum()
    np.testing.assert_allclose(q, [.1, .9])
    new = cursor.stage(clock, [packet("report", 2, 0, seq=1)])
    fresh = {**identity, "report:1": new.writes["match"]}
    with pytest.raises(ValueError, match="stale"):
        read(payload, AXES, evidence=fresh, versions=versions)
    likelihood = table*np.exp(-scale)*(1-MATCH)
    np.testing.assert_allclose(likelihood, .09)
    np.testing.assert_allclose(likelihood[1]/likelihood[1].sum(), FAIR)


def test_joint_separator_in_a_compiled_batch(monkeypatch):
    colony = Colony(schedule="flood", reserve=True)
    members = []
    for sign in (1, 0):
        table, _, _ = read(separator(sign), AXES, evidence={"report:0": sign}, versions={"accuracy": .9})
        member = colony.spawn(*model(3, FAIR, table))
        colony.bind(member, {"seen": 1, "ok": 1})
        members.append(member)
    batches = record_compiled_batches(monkeypatch)
    solved = colony.run(32, tol=1e-8)
    assert [len(lanes) for lanes, _ in batches] == [2]
    for member, restore in zip(members, (23/40, 7/40), strict=True):
        engine = colony.engines[colony.instances[member].key]
        state = solved[member].require_converged()
        assert engine.marginals(state)["action"][1] == pytest.approx(restore)
        assert engine.bfe(state)-np.log(2) == pytest.approx(np.log(8))
