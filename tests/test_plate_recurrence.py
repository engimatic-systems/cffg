"""Nested plates retain gate paths, coefficient sharing and learner state."""

from dataclasses import replace

import numpy as np
import pytest

from cffg import Engine, compile_template, load_bundle, save_bundle
from cffg.kernels import conj
from cffg.core import PlateSpec, Template, expand_plates
from cffg.core.recurrence_tree import RecurrenceOwners, RecurrenceTree
from cffg.core.serialize import from_dict, to_dict
from cffg.vm.learn import Learnables
from cffg.compiler.plate_lowering import lower_plates
from test_plate_lowering import assert_plan_equal
from test_recurrence_gate_owners import model


def nested_model(sharing):
    owners = (RecurrenceOwners.source_tied(3) if sharing == "tied"
              else RecurrenceOwners(((0, 1), (0, 2), (1, 2))))
    fragment, arrays, (_, second) = model(3, 1, np.float64, RecurrenceTree.balanced(3), owners)
    if sharing != "tied":
        alternate = RecurrenceOwners(((1, 0), (0, 2), (1, 2)))
        fragment.factors[second] = replace(fragment.factors[second], recurrence_owners=alternate)
    if sharing == "fixed":
        fragment.learnables.clear()
    else:
        name = "neutral_recurrence"
        fragment.learnables[name] = replace(fragment.learnables[name], sources=None)
    rack = Template("rack", blobs=dict(fragment.blobs), plates={"cell": PlateSpec(fragment, (2,))})
    source = replace(fragment, name="array", plates={"rack": PlateSpec(rack, (2,))})
    return source, arrays, owners


@pytest.mark.parametrize("sharing", ["fixed", "tied", "partial"])
def test_nested_recurrence_learning_and_bundle(tmp_path, sharing):
    source, arrays, owners = nested_model(sharing)
    flat = expand_plates(source)
    compact = Engine(compile_template(source, arrays=arrays))
    expanded = Engine(compile_template(flat, arrays=arrays))
    assert_plan_equal(compact.arena, expanded.arena)
    runs = [e.run(e.init_state(), 100, tol=1e-8) for e in (compact, expanded)]
    states = [run.require_converged() for run in runs]
    np.testing.assert_equal(compact.bfe(states[0]), expanded.bfe(states[1]))

    pairs = [e.recurrence_pair_beliefs(s) for e, s in zip((compact, expanded), states)]
    readers = {n: f for n, f in flat.factors.items() if f.type == "recurrence_link"}
    assert set(pairs[0]) == set(pairs[1]) == readers.keys()
    assert len(readers) == 10  # Two at the root and two in each of four cells.
    for name in readers:
        np.testing.assert_array_equal(pairs[0][name]["pair_probability"], pairs[1][name]["pair_probability"])
    learners = []
    if sharing != "fixed":
        prior = conj.vague_pg_weights(3, 1, owners=owners)
        name = "neutral_recurrence"
        stats = expanded.recurrence_weight_stats(states[1])
        for e, run in zip((compact, expanded), runs):
            learner = Learnables(e, priors={name: prior})
            plan, = learner.plans.values()
            assert set(plan.sources) == readers.keys()
            assert {r: (t, o) for r, t, o in plan.recurrence_layout} == {
                r: (f.recurrence_tree, f.recurrence_owners) for r, f in readers.items()
            }
            learner.accumulate(e, run)
            for key, stat in (("eta", "linear"), ("precision", "quadratic")):
                expected = getattr(prior, key) + sum(row[stat] for row in stats.values())
                np.testing.assert_allclose(learner.params[name][key], expected, rtol=1e-13, atol=1e-13)
            learners.append(learner)
        assert learners[0].persistent_descriptors() == learners[1].persistent_descriptors()

    archive = tmp_path / "nested.cffgz"
    save_bundle(archive, source, arrays, learnables=learners[0] if learners else None)
    restored = load_bundle(archive)
    assert "cell" in restored.template.plates["rack"].fragment.plates
    rebuilt = Engine(compile_template(restored.template, arrays=restored.arrays))
    assert_plan_equal(compact.arena, rebuilt.arena)
    if learners:
        assert restored.learnables.persistent_descriptors() == learners[0].persistent_descriptors()
        for e, learner in ((rebuilt, restored.learnables), (compact, learners[0])):
            initial = e.init_state()
            points = learner.write(e, dict(initial.params))
            run = e.run(replace(initial, params=points), 100, tol=1e-8)
            run.require_converged()
            learner.accumulate(e, run)
        assert restored.learnables.persistent_descriptors() == learners[0].persistent_descriptors()


def test_callback_source_retains_root_and_nested_gate_ownership(monkeypatch):
    source, _, _ = nested_model("partial")
    monkeypatch.setattr("cffg.kernels.registry.needs_source_template", lambda types: True)
    materialized, _ = lower_plates(source)
    assert isinstance(materialized, Template)
    assert to_dict(materialized) == to_dict(expand_plates(source))


@pytest.mark.parametrize("version", ["1.2", "1.3"])
def test_interval_domains_roundtrip_through_tree_schema(version):
    from test_interval_forest import fixture

    source, _, _ = model(3, 1, np.float64, RecurrenceTree.balanced(3),
                         RecurrenceOwners.source_specific(3))
    sensor, _, _ = fixture(d=2, cap=5)
    source.variables.update(sensor.variables)
    source.factors.update(sensor.factors)
    source.ports.update(sensor.ports)
    source.blobs.update(sensor.blobs)
    document = to_dict(source)
    assert document["schema_version"] == "1.3"
    if version == "1.2":
        document["schema_version"] = version
        for f in document["factors"].values():
            f.pop("recurrence_owners", None)
    restored = from_dict(document)
    for name, variable in sensor.variables.items():
        assert restored.variables[name] == variable
