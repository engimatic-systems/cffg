"""Named planning inputs renew independently of a Gaussian control primitive."""

from dataclasses import replace
import json

import numpy as np
import pytest

from cffg import RollingAgent, RunStatus, save_bundle
from cffg.agents._gaussian_agent_checkpoint import _digest
from cffg.core import (
    BlobRef, ClockSpec, Component, EventSource, Execution, ModelError, PlanOptions,
    TerminationGate, validate,
)
from cffg.core.compose import scoped
from cffg.core.serialize import from_json, structure_hash, to_json
from cffg.vm.runtime_types import InferenceError, RunResult
from test_gaussian_agent import window
from test_clock import packet


def model(values=((-1.,), (1.,))):
    plan, a = window(True)
    plan.agent = replace(plan.agent, preview_ports=(), options=PlanOptions("target", ("a", "b"), "levels"))
    plan.blobs["levels"] = BlobRef("levels", "levels.npy")
    return plan, {**a, "levels": np.asarray(values)}


def pair(root, *, values=((-1.,), (1.,)), names=("a", "b")):
    paths = root / "plan.cffgz", root / "read.cffgz"
    save_bundle(paths[0], *model(values))
    filt, a = window(False)
    if names:
        gate = TerminationGate(tuple((name, 2) for name in names))
        filt.clock = ClockSpec(
            (EventSource("o", "reading"), EventSource("stop", kind="stop")),
            components=(Component("read", ("o",)), Component("choice", gate=gate, infer="ending")),
        )
    save_bundle(paths[1], filt, a)
    return paths


def test_binding_and_table_validation(tmp_path):
    plan, _ = model()
    assert from_json(to_json(plan)).agent == plan.agent
    local = scoped(plan, "one")
    validate(local)
    assert local.agent.options == PlanOptions("one/target", ("a", "b"), "one/levels")
    assert structure_hash(plan) != structure_hash(replace(plan, agent=replace(
        plan.agent, options=None, preview_ports=("target",))))
    with pytest.raises(ValueError, match="distinct"):
        PlanOptions("target", ("a", "a"), "levels")
    for bad in (replace(plan.agent, preview_ports=("target",)),
                replace(plan.agent, options=replace(plan.agent.options, values="H"))):
        with pytest.raises(ModelError, match="separate DATA port"):
            validate(replace(plan, agent=bad))
    for params, reason in (({"names": ()}, "gate"), ({"names": ("b", "a")}, "names"),
                           ({"values": [[1., 2.]]}, "row")):
        with pytest.raises(ValueError, match=reason):
            RollingAgent.from_bundles(*pair(tmp_path, **params))


def test_applied_option_owns_the_hold_and_not_the_primitive(tmp_path):
    paths = pair(tmp_path)
    agent = RollingAgent.from_bundles(*paths)
    with pytest.raises(ValueError, match="preview"):
        agent.propose({"target": [1.]})
    q = agent.propose()
    assert q.option == "a" and not q.option_held and not q.held
    assert len(q.option_scores) == 2
    assert agent.boundary().action_ties == (("option", (0, 1)),)
    assert agent.act() == q.action
    assert q.command[0] < 0
    agent.observe(Execution("b", [.25]), events=[packet("o", 1, [.6])])
    assert agent.cursor.execution.requested == ("a", tuple(q.command))
    assert agent.cursor.execution.primitive == (.25,)
    q = agent.propose()
    assert q.option_held and not q.held and q.option == "b"
    assert q.option_scores == (("b", q.free_energy),)
    assert q.command[0] != .25
    snapshot = tmp_path / "option.npz"
    agent.checkpoint(snapshot)
    other = RollingAgent.from_bundles(*paths)
    other.restore(snapshot)
    assert other.propose().action == q.action
    assert other.boundary().command == ("b", tuple(q.command))
    assert other.boundary().action_ties == (("option", (1,)),)
    for a in (agent, other):
        with pytest.raises(ValueError, match="changed option"):
            a.observe(Execution("a", q.command), events=[])
        seen = []
        def apply(execution):
            seen.append(execution)
            return []
        assert a.step(apply)[0] == q.action == seen[0]
        assert a.decision_due and not a.propose().option_held

    with np.load(snapshot) as z:
        meta = json.loads(str(z["metadata"]))
        arrays = {k: z[k] for k in z.files if k != "metadata"}
    assert meta["version"] == 8
    before = agent.boundary()
    for altered in (dict(selected="a", scores=[["a", q.free_energy]]),
                    dict(selected="b", scores=[["b", q.free_energy + .2]]),
                    dict(selected="b", scores=[])):
        meta.pop("digest")
        meta["option"] = altered
        meta["digest"] = _digest(meta, arrays)
        np.savez(snapshot, metadata=np.asarray(json.dumps(meta)), **arrays)
        with pytest.raises(ValueError, match="option"):
            agent.restore(snapshot)
        assert agent.boundary() == before


def test_option_failure_holds_both_fields_and_survives_restore(tmp_path, monkeypatch):
    paths = pair(tmp_path)
    defaults = dict(on_failure="hold", initial_command=Execution("b", [.15]))
    with pytest.raises(ValueError, match="Execution"):
        RollingAgent.from_bundles(*paths, on_failure="hold", initial_command=[.2])
    agent = RollingAgent.from_bundles(*paths, **defaults)
    def fail(state, *args, **kwargs):
        raise InferenceError(RunResult(state, RunStatus.BUDGET_EXHAUSTED, 1, (), (), 1.))
    monkeypatch.setattr(agent.plan, "run", fail)
    for i in range(2):
        d = agent.propose()
        assert d.held and d.option_held == (i == 1)
        assert d.free_energy is None and not d.option_scores
        assert d.action == defaults["initial_command"]
        agent.checkpoint(tmp_path / "held.npz")
        other = RollingAgent.from_bundles(*paths, **defaults)
        other.restore(tmp_path / "held.npz")
        assert other.propose().action == d.action
        agent.observe(d.action, events=[])


def test_second_score_must_be_finite_and_stop_reopens_all_options(tmp_path, monkeypatch):
    paths = pair(tmp_path)
    agent = RollingAgent.from_bundles(*paths)
    run = agent.plan.run
    calls = []

    def invalid_score(*args, **kwargs):
        result = run(*args, **kwargs)
        calls.append(result.status)
        return result if len(calls) == 1 else replace(result, free_energies=(np.nan,))

    with monkeypatch.context() as patch:
        patch.setattr(agent.plan, "run", invalid_score)
        with pytest.raises(InferenceError) as err:
            agent.propose()
    assert len(calls) == 2 and err.value.result.status is RunStatus.DIVERGED
    assert agent.last_plan_result is None and agent.tick == 0
    assert agent.boundary().command is None
    agent.observe(agent.propose().action, events=[packet("stop", 1, True)])
    assert agent.cursor.phase.interval.disposition == "interrupted"
    assert agent.decision_due and len(agent.propose().option_scores) == 2

    snapshot = tmp_path / "saved.npz"
    agent.checkpoint(snapshot)
    other = RollingAgent.from_bundles(*pair(tmp_path, values=((-1.,), (2.,))))
    before = other.boundary()
    with pytest.raises(ValueError, match="incompatible"):
        other.restore(snapshot)
    assert other.boundary() == before
