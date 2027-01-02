"""One decision after editing an independent sensor plate on a held-action filter."""

from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import jax
import numpy as np
import pytest
from scipy.special import digamma, softmax

from cffg import Engine, Learnables, RollingAgent, compile_template, save_bundle
from cffg.agents.structure_migration import LearnedEdit, propose_learned
from cffg.agents.structure_operators import MergeStates, RejectedEdit, SplitState
from cffg.agents.structure_scoring import Candidate, compare_predictions
from cffg.core import Component, EventSource, Execution, LearnableSpec, PlateSpec, Rate
from cffg.core.edits import SetPlateDims, apply_edits
from cffg.core.serialize import structure_hash
from cffg.kernels.neural_artifacts import array_digest
from cffg.vm.resource_analysis import state_storage
from oracles import edit_restore
from test_clock import packet
from test_component_topology import channel, sensor
from test_connected_decisions import HABIT, forecast, unrolled, windows
from test_prequential import BIT


def resize(template, count):
    base = apply_edits(replace(template, clock=None), [SetPlateDims("local", (count,))])
    clock = template.clock
    sources = tuple(EventSource(f"l{i}", f"local/{i}/read") for i in range(count))
    local = Component("local", tuple(s.name for s in sources), parameters=("pool/mass",), learn=Rate())
    others = tuple(c for c in clock.components if c.name != "local")
    existing = tuple(s for s in clock.sources if not s.port or not s.port.startswith("local/"))
    return replace(base, clock=replace(clock, sources=existing + sources, components=others + (local,)))


def initial(count, link):
    plan, (t, a) = windows(2, link)
    leaf = sensor(2)
    leaf.learnables["mass"] = LearnableSpec("mass", "dirichlet", ("D",))
    t.plates["local"] = PlateSpec(leaf, (count,), per_copy_blobs=("A",), shared_scope="pool")
    t = resize(t, count)
    a.update({f"local/{i}/A": channel(2, .9) for i in range(count)})
    a["pool/D"] = np.array([.95, .05])
    priors = {"habit": HABIT, "pool/mass": 40*a["pool/D"]}
    engine = Engine(compile_template(t, arrays=a, reserve=True))
    learner = Learnables(engine, priors)
    observed = engine.bind_data(engine.init_state(), {"local/0/read": 0, "applied": 0})
    missing = {f"local/{i}/prior" for i in range(1, count)}
    learner.accumulate(engine, engine.run(observed, 50, tol=1e-5), only=("pool/mass",),
                       exclude_sources=missing)
    assert learner.params["pool/mass"]["alpha"].sum() == pytest.approx(41.)
    return plan, (t, a), learner


def expand(model, count, learner):
    t, a = model
    grown = resize(t, count+1)
    last = f"local/{count}/A"
    arrays = {**a, last: np.array([[1., 1.], [0., 0.]])}
    fresh = Engine(compile_template(grown, arrays=arrays, reserve=True))
    copy = Learnables.from_persistent_state(fresh, learner.initial_params, learner.params)
    assert array_digest(copy.state_dict()) != array_digest(learner.state_dict())
    for owner in learner.params:
        np.testing.assert_array_equal(copy.params[owner]["alpha"], learner.params[owner]["alpha"])
    assert structure_hash(t) == structure_hash(resize(grown, count))
    return (grown, arrays), copy


def choose(model, learner):
    t, a = model
    sources = {"original": model}
    measures = {s.port: BIT for s in t.clock.sources if s.port}
    priors = {k: dict(v) for k, v in learner.initial_params.items()}
    original = Candidate("original", t, a, priors, measures, posterior=learner.state_dict())
    prior = {"pool/mass": np.array([19., 2., 19.])}

    def split(p, priors):
        op = SplitState("local/0/x", 0, emissions={"local/0/A": ([.9, .1], [1-p, p])})
        return propose_learned("original", sources, op, learner, priors=priors, reserve=True)

    assert isinstance(split(.9, {}), RejectedEdit)
    good = split(.9, prior)
    bad = split(.55, {**prior, "habit": np.array([500., 1.])})
    assert isinstance(good, LearnedEdit), good
    assert isinstance(bad, LearnedEdit), bad
    candidates = [original, *(e.replay(sources, learner, measurements=measures) for e in (good, bad))]
    return candidates, good, bad


def compare(candidates, good, bad, schedule):
    clock = candidates[0].template.clock
    step = dict(events=[packet("l0", 1, 1)], execution=Execution("actual", 0))
    results = compare_predictions(candidates, [step], clock=clock, adapt=False, tol=1e-5, schedule=schedule)
    gap = dict(events=[packet("l0", 2, None)], execution=Execution("actual", 0))
    resumed = compare_predictions(candidates, [gap], clock=clock, adapt=False, tol=1e-5,
                                  resume={k: r.checkpoint for k, r in results.items()})
    assert all(r.status == "converged" and r.terms[0].nll is None for r in resumed.values())
    for c in candidates:
        row = results[c.candidate_id]
        assert row.status == "converged", row.error
        single = compare_predictions([c], [step], clock=clock, grouped=False, adapt=False, tol=1e-5)
        assert row.total_nll == pytest.approx(single[c.candidate_id].total_nll, abs=1e-5)
    nll = [results[c.candidate_id].total_nll for c in candidates]
    assert nll[1] < nll[2] < nll[0]
    energies, control = [], []
    for c, edit in zip(candidates[1:], (good, bad), strict=True):
        q = softmax(digamma(edit.learner.params["pool/mass"]["alpha"]))
        assert results[c.candidate_id].total_nll == pytest.approx(-np.log(c.arrays["local/0/A"][1] @ q), abs=1e-5)
        engine = Engine(compile_template(c.template, arrays=c.arrays, reserve=True))
        st = engine.init_state()
        st = replace(st, params=edit.learner.write(engine, st.params))
        observation = engine.bind_data(st, {"applied": 0, "local/0/read": 1})
        plan = engine.plan(observation, action_edges="root/x", tol=1e-5)
        assert plan.solver_dispatch.effective_mode == "bp" and "forest" in plan.solver_dispatch.reason
        ledger = engine.fe_breakdown(plan.result.require_converged())
        entries = {(e.owner_kind, e.owner_name): e.total for e in ledger.entries}
        assert ("factor", "local/0/sensor") in entries
        energies.append(ledger.total)
        control.append(entries["factor", "habit"])
    # Applied control is conditioned on in the forecast but charged in joint FE.
    assert energies[1] < energies[0]
    assert np.diff(np.subtract(energies, control))[0] == pytest.approx(nll[2]-nll[1], abs=2e-5)


def packaged(tmp_path, plan, chosen, learner):
    first, second = tmp_path/"plan.cffgz", tmp_path/"filter.cffgz"
    e = Engine(compile_template(plan[0], arrays=plan[1]))
    save_bundle(first, *plan, learnables=Learnables(e, {"habit": HABIT}))
    save_bundle(second, chosen.template, chosen.arrays, learnables=learner)
    return first, second


def prefix(agent, cue, local):
    event = packet("s1", 2, cue)
    for tick, events in enumerate(([packet("l0", 1, local)], [event],
                                   [packet("copy", 3, cue, capture=2, origin=event.id)]), 1):
        decision = agent.propose(expected=agent.boundary())
        assert decision.command == 0
        agent.observe(0, events=events, expected=agent.boundary())
        assert agent.tick == tick
    assert agent.decision_due
    assert agent.learnables.params["pool/mass"]["alpha"].sum() == pytest.approx(42.)


def check_undo(old, model, learner, chosen, good, count):
    t, a = model
    stale = {**a, "local/0/A": channel(2, .01)}
    with pytest.raises(ValueError, match="identity"):
        good.replay({"original": (t, stale)}, learner)
    assert chosen.arrays["pool/D"].size == a["pool/D"].size + 1
    assert chosen.arrays["local/0/A"][1, -1] > a["local/0/A"][1, 0]
    fitted = (chosen.template, chosen.arrays)
    undo = propose_learned("child", {"child": fitted}, MergeStates("local/0/x", 0, 2),
                           good.learner, priors={"pool/mass": np.array([38., 2.])}, reserve=True)
    assert isinstance(undo, LearnedEdit), undo
    back = undo.replay({"child": fitted}, good.learner)
    for i in range(1, count+1):
        key = f"local/{i}/A"
        np.testing.assert_allclose(back.arrays[key], a[key], atol=1e-6)
    assert structure_hash(resize(back.template, count)) == structure_hash(old[0])
    for k, params in undo.learner.params.items():
        np.testing.assert_allclose(params["alpha"], learner.params[k]["alpha"], atol=1e-6)


def run(tmp_path, count, link, x64, schedule):
    plan, old, learner = initial(count, link)
    model, learner = expand(old, count, learner)
    before = (array_digest(learner.state_dict()), array_digest(model[1]), structure_hash(model[0]))
    candidates, good, bad = choose(model, learner)
    compare(candidates, good, bad, schedule)
    chosen = candidates[1]
    check_undo(old, model, learner, chosen, good, count)
    assert (array_digest(learner.state_dict()), array_digest(model[1]), structure_hash(model[0])) == before
    paths = packaged(tmp_path, plan, chosen, good.learner)

    def branch(cue, local):
        agent = RollingAgent.from_bundles(*paths, select="map", seed=19)
        prefix(agent, cue, local)
        exact, _ = unrolled([0]*3, link, cue)
        np.testing.assert_allclose(agent.belief, exact, atol=2e-5)
        return agent

    agent = branch(1, 1)
    agent.checkpoint(tmp_path/"boundary.npz")
    other = branch(1, 1)
    for cue, local in ((0, 1), (1, 0)):
        control = branch(cue, local)
        assert control.act() == int(link is not None and cue == 1)
    expected, _ = forecast(agent.belief, HABIT + [2., 0.])
    row = dict(versions=edit_restore.versions([plan[0], chosen.template]), x64=x64, select=agent.select,
               event=asdict(packet("l0", 4, 1)), impossible=asdict(packet(f"l{count}", 4, 1)), applied=0)
    (tmp_path/"inputs.json").write_text(json.dumps(row))
    result = edit_restore.next_step(agent, chosen.template, row)
    problem = edit_restore.failure(other, chosen.template, row)
    np.testing.assert_allclose(result["probabilities"], expected, atol=2e-5)
    assert result["request"] == int(link is not None) and result["applied"] == 0
    assert result["status"] == "converged" and result["tick"] == 4
    assert sum(v for _, _, v, _ in result["entries"]) == pytest.approx(result["total"], abs=2e-5)
    assert np.isfinite(result["logp"]) and result["logp"] < 0
    assert problem["status"] == "infeasible" and problem["proof"]["kind"] == "local"
    assert problem["proof"]["observations"] == ((f"local/{count}/read", 1),)
    assert problem["declarations"] == [{"copies": [["local", [count]]], "local": "sensor"}]
    start = perf_counter()
    script = Path(edit_restore.__file__).resolve()
    replay = subprocess.run([sys.executable, "-I", str(script)], cwd=tmp_path, stdout=subprocess.PIPE,
                            text=True, check=True, timeout=120)
    cold = perf_counter()-start
    state = agent.last_filter_result.state
    assert state.messages.dtype == (np.float64 if x64 else np.float32)
    size = state_storage(state)["state_bytes"]
    print(f"{count=} {link=} {x64=} {size=} cold process + two restores and decisions {cold:.3f}s")
    assert json.loads(replay.stdout) == json.loads(json.dumps([result, problem]))


@pytest.mark.parametrize("count", [1, pytest.param(10, marks=pytest.mark.slow)])
@pytest.mark.parametrize("link,x64", [(None, False), (.9, True),
                                      pytest.param(None, True, marks=pytest.mark.slow),
                                      pytest.param(.9, False, marks=pytest.mark.slow)])
def test_edit_prediction_and_renewal_from_bundles(tmp_path, count, link, x64):
    with jax.enable_x64(x64):
        run(tmp_path, count, link, x64, "auto" if x64 else "flood")
