"""Shared plate priors, explicit source selection and private device identity."""

from dataclasses import replace
import json

import numpy as np
import pytest

from cffg import Engine, compile_template, load_bundle, save_bundle
from cffg.kernels import conj
from cffg.core import PlateSpec, ScopedAddress, Template
from cffg.core.plates import expanded_blob_refs
from cffg.vm.learn import Learnables
from test_gaussian_learnables import _tied_emissions
from test_learning_schema import _categorical


def tied(n):
    fragment, arrays = _tied_emissions(1, 1)
    t = Template("grid", plates={"device": PlateSpec(fragment, (n,))})
    e = Engine(compile_template(t, arrays=arrays))
    l = Learnables(e, priors={"emission": conj.vague_mniw(1, 1)},
                   exclude_sources=("device/1/emission0",))
    return t, arrays, e, l


def test_compact_tied_sources_and_masks(tmp_path):
    sizes = []
    for n in (3, 30):
        t, arrays, engine, learning = tied(n)
        path = tmp_path / f"{n}.cffgz"
        save_bundle(path, t, arrays, learnables=learning)
        bundle = load_bundle(path)
        sizes.append(len(json.dumps(bundle.manifest["learning"])))
        restored = bundle.learnables
        assert restored.exclude_sources == learning.exclude_sources
        before = restored.params["emission"]["nu"]
        data = {f"device/{i}/observation0": ([float(i)] if i < 2 else None) for i in range(n)}
        result = engine.run(engine.bind_data(engine.init_state(), data), 10, tol=1e-6)
        restored.accumulate(engine, result)
        assert restored.params["emission"]["nu"] == before + 1
        save_bundle(path, t, arrays, learnables=restored)
        again = load_bundle(path).learnables
        data["device/2/observation0"] = [2.]
        again.accumulate(engine, engine.run(engine.bind_data(engine.init_state(), data), 10, tol=1e-6))
        assert again.params["emission"]["nu"] == before + 3
    assert sizes[0] == sizes[1]


def private(n):
    cell, _ = _categorical()
    row = Template("row", plates={"inner": PlateSpec(cell, (n,), per_copy_blobs=("p",))})
    t = Template("grid", plates={"outer": PlateSpec(row, (2,))})
    arrays = {k: np.array([.2, .8]) for k in expanded_blob_refs(t)}
    return t, arrays


def path(i, j):
    return (("outer", (i,)), ("inner", (j,)))


def test_nested_reorder_delete_insert_and_collisions(tmp_path):
    old, arrays = private(3)
    engine = Engine(compile_template(old, arrays=arrays))
    learning = Learnables(engine, priors={p.name: np.ones(2) for p in engine.arena.learn_plans})
    for index, name in enumerate(sorted(learning.params)):
        learning.params[name]["alpha"][0] = index + 7
    save_bundle(tmp_path / "grid", old, arrays, learnables=learning)
    bundle = load_bundle(tmp_path / "grid")
    new, points = private(4)
    mapping = {path(i, j): path(1-i, 2-j) for i in range(2) for j in (0, 2)}
    resized = bundle.remap_learning(new, points, old_to_new=mapping)
    for before, after in mapping.items():
        np.testing.assert_array_equal(resized.expected(ScopedAddress(after, "q").name),
                                      learning.expected(ScopedAddress(before, "q").name))
    for i in range(2):
        np.testing.assert_array_equal(resized.params[f"outer/{i}/inner/3/q"]["alpha"], np.ones(2))
    save_bundle(tmp_path / "resized", new, points, learnables=resized)
    with pytest.raises(ValueError, match="conflicting"):
        bundle.remap_learning(new, points, old_to_new={**mapping, path(0, 1): path(1, 2)})
    with pytest.raises(ValueError, match="outside"):
        bundle.remap_learning(new, points, old_to_new={path(0, 0): path(0, 4)})


def test_partial_mniw_is_not_a_common_prior():
    t, a, _, _ = tied(2)
    t.plates["device"] = replace(t.plates["device"], per_copy_blobs=("R",))
    with pytest.raises(ValueError, match="mix tied and per-copy"):
        compile_template(t, arrays=a)


def test_tied_owner_survives_resize_and_invalid_masks_are_atomic(tmp_path):
    from cffg.vm.plate_learning import install_selectors, selectors

    model, arrays, _, learning = tied(3)
    save_bundle(tmp_path / "before", model, arrays, learnables=learning)
    before = load_bundle(tmp_path / "before")
    grown, points, _, _ = tied(5)
    moved = before.remap_learning(grown, points, old_to_new={
        (("device", (1,)),): (("device", (4,)),),
    })
    save_bundle(tmp_path / "after", grown, points, learnables=moved)
    restored = load_bundle(tmp_path / "after").learnables
    assert restored.exclude_sources == {"device/4/emission0"}
    for key in learning.params["emission"]:
        np.testing.assert_array_equal(restored.params["emission"][key], learning.params["emission"][key])
    for column, invalid in (("exclude_sources", "device/5/emission0"),
                            ("exclude_sources", "device/2/not_a_factor"),
                            ("owners", "device/2/emission")):
        doc = selectors(grown, ("device",), restored)
        _, index, local = invalid.split("/")
        doc[column] = [ScopedAddress((("device", (int(index),)),), local).record()]
        with pytest.raises(ValueError):
            install_selectors(grown, ("device",), restored, doc)
        assert restored.exclude_sources == {"device/4/emission0"}
