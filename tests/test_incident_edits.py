"""Whole-neighborhood edits checked by replay and the resulting observable laws."""

from dataclasses import replace
import json

import jax
import numpy as np
import pytest

from cffg import Colony, Engine, compile_template
from cffg.agents.structure_operators import (
    AddRegime, MergeStates, PruneGaussianInput, PruneState, RejectedEdit,
    SplitState, StructuralCandidate, propose_operator,
)
from cffg.agents.structure_proposals import ProposalError, replay_proposal
from cffg.compiler import CapacitySpec
from cffg.core import BlobRef, Chain, FactorSpec, PlateSpec, Template, VariableSpec
from test_dirichlet_param_edges import _tied_sequence
from test_goal_rolling import _windows
from test_multiparent_discrete import model as compact
from test_multiparent_gaussian import factor, gaussian_tree
from test_structure_operators import candidate, mixture


def edited(source, op, reserve=True):
    models = {"fit": source}
    proposal = propose_operator("fit", models, op, reserve=reserve)
    assert isinstance(proposal, StructuralCandidate), proposal
    t, a = replay_proposal(json.loads(json.dumps(proposal.record)), models, inputs=proposal.inputs)
    return t, a


def evidence(model, data=None, reserve=False):
    t, a = model
    engine = Engine(compile_template(t, arrays=a, reserve=reserve))
    state = engine.bind_data(engine.init_state(), data or {})
    result = engine.run(state, 120, tol=1e-5)
    result.require_converged()
    return result.free_energies[-1]


@pytest.mark.parametrize("x64", [True, False])
def test_multi_sensor_rolling_edit_moves_both_transition_axes_once(x64):
    with jax.enable_x64(x64):
        t, a = _windows(3, dtype=np.float64 if x64 else np.float32)(past=1, steps=1)
        a["B"][0] = np.eye(2)
        inputs = dict(actual0=1, actual1=0, actual2=1, applied=0)
        op = SplitState("a0", 1, .25)
        new, out = edited((t, a), op)
        assert new.agent == t.agent and new.ports == t.ports
        assert {new.variables[k].cardinality for k in ("z", "z0", "a0", "b0")} == {3}
        np.testing.assert_allclose(out["d"], [.6, .1, .3])
        np.testing.assert_array_equal(out["A"], a["A"][:, [0, 1, 1]])
        expected = a["B"][:, [0, 1, 1]][:, :, [0, 1, 1]].copy()
        expected[:, 1] *= .25
        expected[:, 2] *= .75
        np.testing.assert_array_equal(out["B"], expected)
        original = evidence((t, a), inputs)
        assert evidence((new, out), inputs, True) == pytest.approx(original, abs=2e-5)
        _, recovered = edited((new, out), MergeStates("z0", 1, 2))
        for key, values in a.items():
            np.testing.assert_allclose(recovered[key], values, rtol=2*np.finfo(values.dtype).eps)
        tight = compile_template(t, arrays=a)
        limit = CapacitySpec(message_values=tight.n_message_values)
        error = propose_operator("fit", {"fit": (t, a)}, op, reserve=limit)
        assert isinstance(error, RejectedEdit) and "capacity" in error.detail
        assert a["B"].shape == (2, 2, 2)


def test_joint_parameter_carriers_follow_the_whole_table():
    t, a, _ = _tied_sequence("transition_mixture")
    new, arrays = edited((t, a), SplitState("z0", 0, .2))
    assert arrays["alpha0"].shape == (2, 4, 4)
    for name in ["theta", "leaf0", "leaf1", "leaf2", "leaf3"]:
        assert new.variables[name].cardinality == 32
    np.testing.assert_allclose(arrays["alpha0"].sum(axis=1), a["alpha0"].sum(axis=1)[:, [0, 1, 2, 0]])
    _, restored = edited((new, arrays), MergeStates("zo1", 0, 3))
    np.testing.assert_allclose(restored["alpha0"], a["alpha0"])


def test_chain_alias_rewrites_compact_schema_and_each_private_table(hmm_slice):
    t = Template("history", plates={
        "s": PlateSpec(hmm_slice, (10,), (Chain("tail", "head"),), per_copy_blobs=("B",))
    })
    a = {"A": np.array([[.5, .3, .8], [.5, .7, .2]])}
    for i in range(10):
        a[f"s/{i}/B"] = np.roll(np.eye(3), i, axis=0)
    proposed = propose_operator("m", {"m": (t, a)}, SplitState("s/4/z_in", 1), reserve=True)
    assert isinstance(proposed, StructuralCandidate)
    new, out = replay_proposal(proposed.record, {"m": (t, a)}, inputs=proposed.inputs)
    assert new.plates["s"].fragment.ports == hmm_slice.ports and not new.variables
    for i in range(10):
        key = f"s/{i}/B"
        orig = a[key]
        expect = orig[[0, 1, 2, 1]][:, [0, 1, 2, 1]]
        expect[[1, 3]] *= .5
        np.testing.assert_array_equal(out[key], expect)
    out["A"][0, 0] = 0
    assert a["A"][0, 0] == .5
    a["s/7/B"] = a["s/8/B"].copy()
    with pytest.raises(ProposalError, match="identity"):
        replay_proposal(proposed.record, {"m": (t, a)}, inputs=proposed.inputs)


@pytest.mark.parametrize("family", ["additive_logit", "noisy_max"])
def test_middle_parent_and_ordinal_or_logit_child(family):
    t, a, _ = compact(family)
    parent = edited((t, a), SplitState("b", 0))
    key = "y_factor/" + ("causes" if family == "noisy_max" else "weights")
    np.testing.assert_array_equal(parent[1][key], a[key][:, [0, 1, 2, 3, 2, 4, 5]])
    child = edited((t, a), SplitState("y", 1, .3))
    original = evidence((t, a))
    assert evidence(child, reserve=True) == pytest.approx(original, abs=1e-8)
    index = 2 if family == "noisy_max" else 3
    _, restored = edited(child, MergeStates("y", 1, index))
    for name in a:
        np.testing.assert_allclose(restored[name], a[name], atol=1e-14)
    if family == "noisy_max":
        failure = propose_operator("p", {"p": (t, a)}, MergeStates("y", 0, 2))
        assert failure.code == "invalid_state"


def test_gaussian_plate_prunes_its_own_matrix_blocks_and_private_sources():
    t, a = gaussian_tree()
    private = ("z/matrix", "prior_q/mean", "prior_q/cov")
    host = Template("forest", plates={"p": PlateSpec(t, (3,), per_copy_blobs=private)})
    arrays = {k: v for k, v in a.items() if k not in private}
    for i in range(3):
        for k in private:
            arrays[f"p/{i}/{k}"] = (i+1)*a[k]
    new, out = edited((host, arrays), PruneGaussianInput("p/1/z", "x1"))
    assert new.plates["p"].per_copy_blobs == ("z/matrix",)
    assert new.plates["p"].fragment.factors["z"].type == "gaussian_linear"
    assert "q" in t.variables
    for i in range(3):
        key = f"p/{i}/z/matrix"
        np.testing.assert_array_equal(out[key], arrays[key][:, :2])
    data = {f"p/{i}/data": np.array([1., -1.]) for i in range(3)}
    assert evidence((new, out), data, True) == pytest.approx(evidence((new, out), data))
    smaller, params = edited((t, a), PruneGaussianInput("y", 0))
    assert set(smaller.variables) == {"r", "y"}
    np.testing.assert_array_equal(params["y/matrix"], a["y/matrix"][:, 2:])


def test_gaussian_merge_preserves_the_between_component_covariance():
    model = mixture(np.array([.5, .25, .25]), np.array([-2., 5., 2.]), gaussian=True)
    new, a = candidate(model, MergeStates("z", 2, 0))
    assert new.variables["z"].cardinality == 2
    np.testing.assert_allclose(a["mu"][:, 0], [5., -2/3])
    np.testing.assert_allclose(a["V"][:, 0, 0], [1., 1 + 32/9])


def test_regime_birth_moves_named_gaussian_heads_categorical_sensor_and_dynamics():
    t, a = _windows(3)(past=1, steps=1)
    for i in (1, 2):
        name = f"sensor{i}"
        latent = t.factors[name].edges["in"]
        t.variables[f"y{i}"] = VariableSpec(f"y{i}", dim=i)
        t.factors[name] = FactorSpec(name, "gaussian_mixture", {"selector": latent, "out": f"y{i}"},
                                     param_blobs={"mean": f"m{i}", "cov": f"C{i}"})
        a[f"m{i}"] = np.stack([np.zeros(i), np.ones(i)])
        a[f"C{i}"] = np.stack([np.eye(i)]*2)
        for k in (f"m{i}", f"C{i}"):
            t.blobs[k] = BlobRef(k, k)
    means = {"sensor1": np.array([10.]), "sensor2": np.array([2., 5.])}
    covs = {"sensor1": np.eye(1), "sensor2": np.eye(2)*.25}
    birth = AddRegime("z", means, covs, .25, -5., prototype=1)
    new, out = edited((t, a), birth)
    for i in (1, 2):
        np.testing.assert_array_equal(out[f"m{i}"][-1], means[f"sensor{i}"])
        np.testing.assert_array_equal(out[f"C{i}"][-1], covs[f"sensor{i}"])
    np.testing.assert_array_equal(out["A"][:, -1], a["A"][:, 1])
    np.testing.assert_allclose(out["B"][:, -1, :], .2)
    np.testing.assert_allclose(out["B"][:, :2, -1], .8*a["B"][:, :, 1])
    _, restored = edited((new, out), PruneState("z", 2))
    for k in a:
        np.testing.assert_allclose(restored[k], a[k])
    bad = replace(birth, observation={"sensor1": means["sensor1"]})
    assert propose_operator("m", {"m": (t, a)}, bad).code == "invalid_parameter"


def test_replay_preserves_distinct_vmap_members_after_splitting_shared_emissions():
    t, a = _windows(2)(past=1, steps=1)
    events = {"actual0": 1, "actual1": 1, "applied": 0}
    colony = Colony(schedule="flood", reserve=True)
    expected = {}
    for params in (a, dict(a, A=a["A"][::-1].copy())):
        new, out = edited((t, params), SplitState("z", 0))
        iid = colony.spawn(new, out, observations=events)
        expected[iid] = evidence((t, params), events)
    results = colony.run(100, tol=1e-6)
    assert len(colony.engines) == 1 and len(set(expected.values())) == 2
    for iid, row in results.items():
        row.require_converged()
        assert row.free_energies[-1] == pytest.approx(expected[iid])


def test_support_and_per_reader_conflicts_are_rejected_before_publication():
    t, a = _windows(2, dtype=np.float32)(past=1, steps=1)
    a["B"][:] = np.eye(2)
    models = {"p": (t, a)}
    too_small = SplitState("z", 0, float(np.finfo(np.float32).smallest_subnormal)/8)
    assert propose_operator("p", models, too_small).code == "numeric_range"
    for alias in ("z0", "z", "a0", "b0"):
        failed = propose_operator("p", models, SplitState(alias, 0, emissions={"bad": np.eye(2)}))
        assert failed.code == "invalid_emission"
    parent = mixture(np.array([.4, .6]), np.eye(2))
    assert propose_operator("p", {"p": parent}, SplitState("y", 1)).code == "observed_state"
    assert a["d"].shape == (2,)


def test_pruning_an_absorbing_state_drops_dead_inputs_before_normalization():
    t, a = _windows(1)(past=1, steps=1)
    a["B"][:] = np.eye(2)
    _, out = edited((t, a), PruneState("z", 0))
    np.testing.assert_array_equal(out["B"], np.ones((2, 1, 1)))
    a["B"][0, :, 1] = [1., 0.]
    error = propose_operator("p", {"p": (t, a)}, PruneState("z", 0))
    assert error.code == "empty_support"


def test_gaussian_filter_regime_prior_and_next_mode_share_coordinates():
    from test_regime_control import regime_window

    t, a = regime_window(False)
    new, params = edited((t, a), SplitState("following", 1))
    assert new.variables["s"].cardinality == new.variables["following"].cardinality == 3
    assert params["switch/matrix"].shape == (3, 3)
    np.testing.assert_array_equal(params["sensor/offset"], a["sensor/offset"][[0, 1, 1]])
    before = evidence((t, a), {"applied": [.3], "reading": [.2]})
    after = evidence((new, params), {"applied": [.3], "reading": [.2]}, True)
    assert after == pytest.approx(before, abs=1e-8)


def test_pruning_one_reader_keeps_a_shared_input_and_its_measurement():
    t, a = gaussian_tree()
    for name in ("tap", "other"):
        t.variables[name] = VariableSpec(name, dim=1)
    t.factors["copy"] = FactorSpec("copy", "equality", {"a": "q", "b": "tap", "c": "other"})
    t.factors["z"] = replace(t.factors["z"], edges={"out": "z", "x0": "p", "x1": "tap"})
    t.variables["measurement"] = VariableSpec("measurement", dim=1)
    factor(t, a, "read", "gaussian_linear", {"in": "other", "out": "measurement"},
           matrix=[[1.]], offset=[.1], cov=[[.25]])
    t.ports["reading"] = replace(t.ports["data"], name="reading", variable="measurement")
    new, params = edited((t, a), PruneGaussianInput("z", "x1"))
    assert new.ports == t.ports and "prior_q" in new.factors and "copy" not in new.factors
    assert new.factors["prior_q"].edges["out"] == "other"
    base = edited(gaussian_tree(), PruneGaussianInput("z", "x1"))
    data = {"data": [.5, -1.]}
    expected = evidence(base, data) + .5 * (np.log(2*np.pi*1.15) + (.6-.3-.1)**2/1.15)
    assert evidence((new, params), dict(data, reading=[.6]), True) == pytest.approx(expected)
