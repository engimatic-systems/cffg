"""Plate edits preserve the joint model across compact and expanded names."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from cffg import Engine, compile_template
from cffg.core import FACTOR_TYPES, Chain, Expose, FactorAxisMap, LearnableSpec, PlateSpec, Template
from cffg.vm.learn import Learnables
from cffg.studio.editing import apply_commands
from cffg.studio.models import Document
from test_plates import pixel_fragment
from test_studio import _cycle, _infer


def _plate_cycle(doc, variable, order, *extra):
    command = dict(action="resize_variable", name=variable, size=len(order),
                   policy="map", mapping=list(order))
    apply_commands(doc, [dict(action="edit_plate", plate="pix", commands=[command, *extra])],
                   "tester", "")


def test_plate_permutation_moves_host_data_and_labels_before_reload():
    host = Template("camera", plates={"pix": PlateSpec(pixel_fragment(), (2,), (Expose(),))})
    arrays = {"d": np.array([.1, .6, .3]), "A": np.array([[.8, .3, .1], [.2, .7, .9]])}
    readings = {"pix/0/x": 0, "pix/1/x": 0}
    labels = {key: ["dark", "bright"] for key in readings}
    doc = Document(host, dict(arrays), meta={"observations": readings, "labels": labels,
                   "scopes": {"pix": {"labels": {"x": ["dark", "bright"]}}}})
    before, initial = _infer(doc)
    _plate_cycle(doc, "x", [1, 0])
    loaded = Document.load(doc.certify(), doc.meta)
    assert "pix" in loaded.template.plates
    after, changed = _infer(loaded)
    np.testing.assert_allclose(after.bfe(changed), before.bfe(initial))
    assert loaded.meta["observations"] == dict.fromkeys(readings, 1)
    assert loaded.meta["labels"] == dict.fromkeys(readings, ["bright", "dark"])
    assert loaded.fragment("pix").meta["labels"]["x"] == ["bright", "dark"]
    np.testing.assert_array_equal(loaded.arrays["A"], arrays["A"][[1, 0]])
    _plate_cycle(loaded, "x", [1, 0])
    assert loaded.meta["observations"] == readings and loaded.meta["labels"] == labels
    np.testing.assert_array_equal(loaded.arrays["A"], arrays["A"])


def test_host_permutation_follows_shared_plate_matrix_to_private_priors():
    host = pixel_fragment()
    host.plates["pix"] = PlateSpec(pixel_fragment(), (2,), per_copy_blobs=("d",))
    arrays = {"A": np.array([[.8, .3, .1], [.2, .7, .9]]), "d": np.array([.1, .6, .3]),
              "pix/0/d": np.array([.5, .1, .4]), "pix/1/d": np.array([.3, .5, .2])}
    readings = {"x": 1, "pix/0/x": 0, "pix/1/x": 1}
    meta = {"observations": readings}
    before, initial = _infer(Document(host, arrays, meta=meta))
    order = [1, 2, 0]
    edit = FactorAxisMap(host).permute("z", order, arrays)
    doc = Document(edit.template, edit.arrays, meta=meta)
    after, changed = _infer(doc)
    np.testing.assert_allclose(after.bfe(changed), before.bfe(initial))
    for prefix in ("", "pix/0/", "pix/1/"):
        key = prefix + "z"
        np.testing.assert_allclose(after.marginals(changed)[key], before.marginals(initial)[key][order])
        np.testing.assert_array_equal(doc.arrays[prefix + "d"], arrays[prefix + "d"][order])
    _plate_cycle(doc, "z", [2, 0, 1])
    for key, value in arrays.items():
        np.testing.assert_array_equal(doc.arrays[key], value)


def test_unrelated_plate_ports_survive_host_permutation():
    host = pixel_fragment()
    fragment = pixel_fragment()
    fragment.ports["read"] = replace(fragment.ports.pop("x"), name="read")
    host.plates["pix"] = PlateSpec(fragment, (1, 2), per_copy_blobs=("A", "d"))
    arrays = {"A": np.array([[.8, .3, .1], [.2, .7, .9]]), "d": np.array([.1, .6, .3])}
    for i in range(2):
        arrays[f"pix/0/{i}/A"] = arrays["A"].copy()
        arrays[f"pix/0/{i}/d"] = arrays["d"].copy()
    readings = {"x": 1, "pix/0/0/read": 0, "pix/0/1/read": 1}
    labels = {"pix/0/0/read": ["a", "b"], "pix/0/1/x": ["c", "d"]}
    doc = Document(host, dict(arrays), meta={"observations": readings, "labels": labels})
    _cycle(doc, "x", (1, 0))
    assert doc.meta["observations"] == {**readings, "x": 0}
    assert doc.meta["labels"] == labels
    _plate_cycle(doc, "x", [1, 0])
    assert doc.meta["observations"] == {"x": 0, "pix/0/0/read": 1, "pix/0/1/read": 0}
    assert doc.meta["labels"] == {"pix/0/0/read": ["b", "a"], "pix/0/1/x": ["d", "c"]}
    for i in range(2):
        np.testing.assert_array_equal(doc.arrays[f"pix/0/{i}/A"], arrays["A"][[1, 0]])


def test_plate_proposal_moves_shared_and_private_learning_atomically():
    fragment = pixel_fragment()
    fragment.learnables = {b: LearnableSpec(b, "dirichlet", (b,)) for b in ("A", "d")}
    plate = PlateSpec(fragment, (2,), per_copy_blobs=("d",), shared_scope="camera")
    host = Template("cameras", plates={"pix": plate})
    arrays = {"camera/A": np.array([[.8, .3, .1], [.2, .7, .9]], dtype=np.float32),
              "pix/0/d": np.array([0, .1, .9], dtype=np.float32),
              "pix/1/d": np.array([.3, .5, .2], dtype=np.float32)}
    engine = Engine(compile_template(host, arrays=arrays))
    priors = {key: {"alpha": 1 + value} for key, value in arrays.items()}
    posts = {key: {"alpha": 1 + 3 * value} for key, value in arrays.items()}
    learning = Learnables.from_persistent_state(engine, priors, posts)
    doc = Document(host, dict(arrays), learning, {"observations": {"pix/0/x": 0, "pix/1/x": 1}})
    doc.certify()
    saved = deepcopy(doc.meta)
    with pytest.raises(ValueError, match="unique"):
        _plate_cycle(doc, "x", [1, 0], dict(action="resize_variable", name="z", size=3,
                                          policy="map", mapping=[1, 1, 2]))
    assert doc.meta == saved and doc.learning is learning
    for key, original in arrays.items():
        np.testing.assert_array_equal(doc.arrays[key], original)

    def edit(command):
        apply_commands(doc, [dict(action="edit_plate", plate="pix", commands=[command])],
                       "tester", "")

    order = [1, 2, 0]
    edit(dict(action="propose", text="Relabel the camera", commands=[
        dict(action="resize_variable", name="z", size=3, policy="map", mapping=order),
        dict(action="resize_variable", name="x", size=2, policy="map", mapping=[1, 0]),
    ]))
    review = doc.fragment("pix").meta["reviews"][0]
    edit(dict(action="accept", id=review["id"]))
    loaded = Document.load(doc.certify(), doc.meta)
    assert loaded.fragment("pix").meta["reviews"][0]["status"] == "accepted"
    assert loaded.meta["observations"] == {"pix/0/x": 1, "pix/1/x": 0}
    for key, original in arrays.items():
        index = np.ix_([1, 0], order) if original.ndim == 2 else order
        np.testing.assert_array_equal(loaded.arrays[key], original[index])
        for actual, source in ((loaded.learning.initial_params, priors), (loaded.learning.params, posts)):
            np.testing.assert_array_equal(actual[key]["alpha"], source[key]["alpha"][index])


def test_chain_alias_links_private_transitions_and_equality_legs(hmm_slice):
    plate = PlateSpec(hmm_slice, (3,), (Chain("tail", "head"),), per_copy_blobs=("B",))
    host = Template("sequence", plates={"steps": plate})
    arrays = {"A": np.array([[.8, .3, .1], [.2, .7, .9]])}
    for i in range(3):
        arrays[f"steps/{i}/B"] = np.roll(np.eye(3), i, axis=0)
    order = [1, 2, 0]
    # The head of copy 1 has been bonded onto the tail of copy 0.
    edit = FactorAxisMap(host).permute("steps/1/z_in", order, arrays,
                                      labels={"steps/1/z_in": list("abc")})
    assert edit.labels["steps/1/z_in"] == list("bca")
    np.testing.assert_array_equal(edit.arrays["A"], arrays["A"][:, order])
    for i in range(3):
        key = f"steps/{i}/B"
        np.testing.assert_array_equal(edit.arrays[key], arrays[key][np.ix_(order, order)])


def test_unmapped_plate_reader_blocks_shared_array_edit(monkeypatch):
    host, fragment = pixel_fragment(), pixel_fragment()
    monkeypatch.setitem(FACTOR_TYPES, "custom", replace(FACTOR_TYPES["matrix_cat"], name="custom"))
    fragment.factors["obs"] = replace(fragment.factors["obs"], type="custom")
    host.plates["pix"] = PlateSpec(fragment, (2,), per_copy_blobs=("d",))
    arrays = {"A": np.array([[.8, .3, .1], [.2, .7, .9]]), "d": np.array([.1, .6, .3]),
              "pix/0/d": np.array([.5, .1, .4]), "pix/1/d": np.array([.3, .5, .2])}
    before = deepcopy(arrays)
    with pytest.raises(ValueError, match="unmapped factor .*shares"):
        FactorAxisMap(host).permute("x", [1, 0], arrays)
    for key, value in before.items():
        np.testing.assert_array_equal(arrays[key], value)
