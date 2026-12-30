"""The graph accepted by Studio must survive persistence, concurrency and replay."""

from dataclasses import replace
from io import BytesIO
from uuid import uuid4
from zipfile import ZipFile

import numpy as np
import pytest

from cffg.studio.editing import apply_commands
from cffg.studio.library import Conflict, Library
from cffg.studio.models import Document, starter
from cffg.viz.scene import Label, Path, Terminal


def test_studio_snapshot_preserves_scene_label_placement_and_full_blob_name():
    doc = starter("kalman", "Caption positions", steps=2)
    blob = "prior.long_descriptive_mean.parameter"
    doc.template.blobs[blob] = replace(doc.template.blobs.pop("m0"), name=blob)
    prior = doc.template.factors["prior"]
    doc.template.factors["prior"] = replace(
        prior, param_blobs={**prior.param_blobs, "mean": blob}
    )
    doc.arrays[blob] = doc.arrays.pop("m0")

    scene, _ = doc.layout_scene()
    records = doc.describe()["scene"]["items"]
    assert [(r["primitive"], r["ref"]) for r in records] == [
        (type(item).__name__, item.ref) for item in scene.items
    ]
    named = [record for record in records if record.get("label") == blob]
    assert len(named) == 1
    assert named[0]["primitive"] == "Terminal"
    assert named[0]["ref"] == f"blob:{blob}"

    roles = set()
    for item, record in zip(scene.items, records, strict=True):
        label = Label.for_item(item) if isinstance(item, (Path, Terminal)) else None
        if label is None:
            assert "label_bounds" not in record
            continue
        assert record["label_at"] == (label.x, label.y)
        assert record["label_bounds"] == label.bounds
        assert record["label_size"] == label.size
        assert record["label_anchor"] == label.anchor
        assert record["label_font_role"] == label.font_role
        roles.add((label.font_role, label.anchor))
    assert roles == {("wire", "start"), ("terminal", "middle")}
    path = next(item for item in scene.by_ref("var:y0") if isinstance(item, Path))
    terminal = next(item for item in scene.by_ref("port:y0") if isinstance(item, Terminal))
    native_path = next(record for record in records if record["ref"] == path.ref and record["primitive"] == "Path")
    native_terminal = next(record for record in records if record["ref"] == terminal.ref)
    assert native_path["domain_label"]["text"] == "ℝ¹"
    assert native_path["domain_label_bounds"] == path.domain_label.bounds
    assert native_terminal["dimension"] == 1
    assert native_terminal["ring_radius"] == terminal.ring_radius


def test_portable_rslds_recovers_ties_and_resizes_learning_state():
    original = starter("rslds", "Switching observations")
    model = Document.exchange(original.certify())
    apply_commands(
        model,
        [
            {"action": "rename_variable", "name": "y0", "to": "position"},
            {
                "action": "resize_variable",
                "name": "position",
                "size": 2,
                "policy": "reinitialize",
            },
        ],
        "test",
        "",
    )
    copy = Document.load(model.certify())
    assert copy.template.ports["y0"].variable == "position"
    assert all(
        copy.template.variables[p.variable].dim == 2
        for p in copy.template.ports.values()
    )
    assert copy.arrays["emission_matrix"].shape == (2, 1)
    assert len(copy.learning.params) == 4
    for owner in ("recurrence", "initial_regime", "dynamics"):
        for key, value in original.learning.params[owner].items():
            np.testing.assert_array_equal(copy.learning.params[owner][key], value)


def test_map_latent_coordinates_and_keep_rectangular_noise_proper():
    d = starter("kalman", "Resize", latent=2, observed=3)
    d.arrays["m0"] = np.array([3.0, 7.0], dtype=np.float32)
    apply_commands(
        d,
        [
            {
                "action": "resize_variable",
                "name": "x0",
                "size": 3,
                "policy": "map",
                "mapping": [1, None, 0],
            }
        ],
        "tester",
        "",
    )
    np.testing.assert_equal(d.arrays["m0"], [7.0, 0.0, 3.0])
    assert np.linalg.eigvalsh(d.arrays["P0"]).min() > 0
    Document.load(d.certify())


@pytest.mark.slow
def test_studio_head_is_atomic_and_request_retry_returns_original_revision(tmp_path):
    library = Library(tmp_path / "models")
    saved = library.create(starter("blank", "Blank"), "Alice")
    model, base = saved["id"], saved["revision"]
    doc = library.get(model)
    apply_commands(
        doc, [{"action": "add_channel", "name": "y", "size": 2}], "Bob", base
    )
    valid = doc.certify()
    token = uuid4().hex
    rev = library.publish(
        model, base, doc, valid, "Bob", "Add channel", token, "fingerprint"
    )
    assert (
        library.publish(
            model, base, doc, valid, "Bob", "Add channel", token, "fingerprint"
        )
        == rev
    )
    with pytest.raises(Conflict):
        library.publish(
            model, base, doc, valid, "Alice", "Stale edit", uuid4().hex, "other"
        )
    apply_commands(
        doc,
        [{"action": "set_array", "name": "y_factor.cov", "values": [[0, 0], [0, 0]]}],
        "Bob",
        rev,
    )
    with pytest.raises(ValueError):
        doc.certify()
    assert library.revision(model) == rev
    assert library.get(model, base).template.variables == {}


def test_project_exchange_preserves_review_anchor_after_rename():
    doc = starter("kalman", "Review")
    doc.certify()
    apply_commands(
        doc,
        [
            {"action": "annotate", "ref": "var:x0", "text": "Check the initial state"},
            {"action": "rename_variable", "name": "x0", "to": "initial"},
        ],
        "Alice",
        "rev",
    )
    b = doc.certify()
    assert doc.meta["notes"][0]["anchor"] == doc.meta["anchors"]["var:initial"]
    private = doc.project(b)
    loaded = Document.exchange(private)
    assert loaded.meta["notes"] == doc.meta["notes"]
    assert loaded.meta["anchors"] == doc.meta["anchors"]
    assert "source" not in loaded.meta
    with ZipFile(BytesIO(b)) as z:
        assert "studio.json" not in z.namelist()


@pytest.mark.slow
def test_studio_api_rejects_stale_agent_and_replays_model_history(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from cffg.studio.server import create_app

    app = create_app(tmp_path / "state", tmp_path / "repo", roots=[tmp_path / "empty"])
    client = TestClient(app)
    assert client.get("/v1/models").status_code == 401
    token = app.state.access.manage("issue", "Sketch agent", "edit")["token"]
    client.headers["authorization"] = "Bearer " + token
    created = client.post("/v1/models", json={"name": "Blank"})
    assert created.status_code == 200
    model, base = created.json()["id"], created.json()["revision"]
    path = "/v1/models/" + model
    tx = {
        "base": base,
        "request_id": uuid4().hex,
        "commands": [{"action": "add_channel", "name": "sensor", "size": 1}],
    }
    assert client.post(path + "/transactions/preview", json=tx).status_code == 200
    first = client.post(path + "/transactions", json=tx).json()
    assert first["revision"] != base
    assert (
        client.post(path + "/transactions", json=tx).json()["revision"]
        == first["revision"]
    )
    tx["request_id"] = uuid4().hex
    assert client.post(path + "/transactions", json=tx).status_code == 409
    assert client.get(path + "/revisions/" + base).json()["template"]["variables"] == {}
    assert client.get(path + "/history").json()[0]["revision"] == first["revision"]
    assert client.post("/v1/search/scan", json={"roots": ["/"]}).status_code == 403


def test_plate_edit_preserves_per_copy_values_and_scoped_annotations():
    from cffg.core import Expose, PlateSpec, Template
    from test_plates import pixel_fragment

    host = Template(
        "Camera",
        plates={
            "pixels": PlateSpec(
                pixel_fragment(), (2,), (Expose(),), per_copy_blobs=("d",)
            )
        },
    )
    graph = Document(
        host,
        {
            "pixels/0/d": np.array([0.1, 0.2, 0.7]),
            "pixels/1/d": np.array([0.5, 0.3, 0.2]),
        },
    )
    graph.certify()
    before = {name: value.copy() for name, value in graph.arrays.items()}
    anchor = graph.fragment("pixels").meta["anchors"]["var:z"]
    apply_commands(
        graph,
        [
            {
                "action": "edit_plate",
                "plate": "pixels",
                "commands": [
                    {"action": "rename_variable", "name": "z", "to": "brightness"},
                    {
                        "action": "annotate",
                        "ref": "var:brightness",
                        "text": "Shared latent domain",
                    },
                ],
            }
        ],
        "Cooper",
        "rev",
    )
    copy = Document.exchange(graph.project(graph.certify()))
    fragment = copy.fragment("pixels")
    assert fragment.meta["notes"][0]["anchor"] == anchor
    assert fragment.template.factors["obs"].edges["in"] == "brightness"
    assert fragment.meta["anchors"]["var:brightness"] == anchor
    for name, value in before.items():
        np.testing.assert_array_equal(copy.arrays[name], value)


def test_discovery_reconciles_root_change_and_same_mtime_rewrite(tmp_path, monkeypatch):
    import json
    import os
    from threading import Event
    from cffg.studio.discovery import Discovery

    state, first, second = (tmp_path / key for key in ("state", "first", "second"))
    for directory in (state, first, second):
        directory.mkdir()

    def save(path, name):
        path.write_text(
            json.dumps(
                {"name": name, "schema_version": 1, "variables": {}, "factors": {}}
            )
        )

    for i in range(125):
        save(first / f"{i}.cffg", "A match")
    sample = second / "example.cffg"
    save(sample, "Z match")
    bundled = starter("kalman", "Spring tracker")
    embedded = first / "unrelated-filename.cffgstudio"
    embedded.write_bytes(bundled.project(bundled.certify()))
    service = Discovery(state, [first, second])

    def idle():
        assert service.lock.acquire(timeout=5)
        service.lock.release()
        assert service.error is None

    idle()
    assert service.find("Spring")[0]["name"] == "Spring tracker"
    old = sample.stat()
    save(sample, "X match")
    os.utime(sample, ns=(old.st_atime_ns, old.st_mtime_ns))
    started, resume = Event(), Event()
    scan = service._scan

    def delayed():
        started.set()
        assert resume.wait(5)
        scan()

    monkeypatch.setattr(service, "_scan", delayed)
    service.scan()
    assert started.wait(5)
    service.configure([second])
    assert [row["path"] for row in service.find("match")] == [str(sample)]
    assert [row["name"] for row in service.find("")] == ["Z match"]
    resume.set()
    idle()
    assert [row["name"] for row in service.find("match")] == ["X match"]
    sample.unlink()
    service.scan()
    idle()
    assert service.find("match") == []


def test_agent_tour_targets_survive_rename_project_exchange_and_revision_edits():
    pytest.importorskip("pydantic")
    doc = starter("kalman", "A guided model")
    doc.certify()
    command = {
        "action": "set_tour",
        "id": "dynamics",
        "title": "State dynamics",
        "steps": [
            {
                "title": "The initial state",
                "text": "Follow the state wire.",
                "ref": "var:x0",
            },
            {
                "title": "The transition",
                "text": "Inspect the transition matrix.",
                "refs": ["factor:trans1", "var:x0"],
            },
        ],
    }
    apply_commands(doc, [command], "agent", "base")
    stored = doc.meta["tours"]["dynamics"]
    assert stored["steps"][0]["anchor"] == doc.meta["anchors"]["var:x0"]
    group = stored["steps"][1]
    assert group["anchors"] == [doc.meta["anchors"][ref] for ref in group["refs"]]
    apply_commands(
        doc,
        [{"action": "rename_variable", "name": "x0", "to": "initial"}],
        "human",
        "revision",
    )
    copied = Document.exchange(doc.project(doc.certify()))
    assert copied.meta["tours"]["dynamics"] == stored
    assert copied.meta["anchors"]["var:initial"] == stored["steps"][0]["anchor"]
    assert copied.meta["anchors"]["var:initial"] == group["anchors"][1]
    with pytest.raises(ValueError, match="Tour stop 1"):
        apply_commands(copied, [command], "agent", "revision")
    assert copied.meta["tours"]["dynamics"] == stored
    for targets in (
        {"refs": ["var:initial", "var:gone"]},
        {"refs": ["var:initial", "var:initial"]},
        {"ref": "var:initial", "refs": ["factor:trans1"]},
    ):
        step = {"title": "Invalid group", "text": "This edit must fail.", **targets}
        with pytest.raises(ValueError):
            apply_commands(copied, [{**command, "steps": [step]}], "agent", "revision")
        assert copied.meta["tours"]["dynamics"] == stored
    apply_commands(
        copied, [{"action": "remove_tour", "id": "dynamics"}], "agent", "revision"
    )
    assert copied.meta["tours"] == {}


def test_discovery_excludes_incompatible_files_before_limiting(tmp_path):
    from cffg.studio.discovery import Discovery

    root = tmp_path / "sources"
    root.mkdir()
    index = Discovery(tmp_path, [root])
    assert index.lock.acquire(timeout=10)
    index.lock.release()
    with index.connect() as db:
        for number in range(125):
            path = str(root / f"sample{number:03}.cffgz")
            name = f"sample {number:03}"
            db.execute("INSERT INTO files VALUES (?,1,1,?,'',1)", (path, name))
            db.execute(
                "INSERT INTO formats VALUES (?, 'Bundle', ?)",
                (path, "Requires schema 2" if number < 124 else ""),
            )
        db.execute("INSERT INTO search SELECT path,name,terms FROM files")
    for query in ("", "sample"):
        assert [row["name"] for row in index.find(query, compatible_only=True)] == [
            "sample 124"
        ]
        assert len(index.find(query)) == 120


def test_existing_positions_follow_the_new_time_grid_unless_they_collide():
    doc = starter("rslds", "Hand-positioned model")
    doc.meta["layout"] = {"switch2": [0, 0], "z0_prior": [1, -2]}
    scene, version = doc.layout_scene()
    assert version == 2
    boxes = scene.boxes()
    assert (
        boxes["factor:x0_prior"].x
        < boxes["factor:dynamics1"].x
        < boxes["factor:dynamics2"].x
    )
    # On the new grid this puts z0_prior on x0_prior. The old grid has room.
    doc.meta["layout"] = {"z0_prior": [0, 1]}
    scene, version = doc.layout_scene()
    assert version == 1
    assert len(scene.boxes()) == len(doc.template.factors)


def test_interval_storage_counts_message_cells_host_endpoints_and_parameters():
    import jax
    from test_interval_forest import fixture

    from cffg import Engine, compile_template
    from cffg.vm.estimate import estimate
    from cffg.vm.resource_analysis import state_storage

    template, arrays, _ = fixture(dtype=np.float32)
    engine = Engine(compile_template(template, arrays=arrays))
    state = engine.init_state()
    report = state_storage(state)
    assert report["arenas"] == {
        "interval_messages": sum(field.nbytes for message in state.messages for field in message),
        "interval_source_endpoints": sum(field.nbytes for field in state.sources.values()),
    }
    assert report["parameter_bytes"] == sum(field.nbytes for field in state.params.values())
    assert report["state_bytes"] == sum(field.nbytes for field in jax.tree.leaves(state))
    batch = jax.tree.map(lambda field: np.stack([field, field]), state)
    assert state_storage(batch) == state_storage(state, 2)
    with pytest.raises(ValueError, match="Executable cost reports do not support interval"):
        estimate(engine, calibrate=False)


def test_studio_interval_import_edit_export_and_job_admission(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from test_interval_forest import fixture

    from cffg.studio.server import create_app

    template, arrays, _ = fixture(dtype=np.float32)
    doc = Document(template, arrays)
    app = create_app(tmp_path / "home", tmp_path / "repo", roots=[])
    client = TestClient(app)
    token = app.state.access.manage("issue", "Interval editor")["token"]
    client.headers["authorization"] = "Bearer " + token
    created = client.post("/v1/import/bundle", content=doc.bundle())
    assert created.status_code == 200, created.text
    model, rev = created.json()["id"], created.json()["revision"]
    path = "/v1/models/" + model
    resources = client.get(path).json()["resources"]
    assert resources["state_bytes"] > 0 and resources["schedule"] == "two_pass"
    edit = {"base": rev, "commands": [{"action": "rename_variable", "name": "x", "to": "latent"}]}
    preview = client.post(path + "/transactions/preview", json=edit)
    assert preview.status_code == 200 and preview.json()["resources"] == resources
    saved = client.post(path + "/transactions", json=edit)
    assert saved.status_code == 200 and saved.json()["revision"] != rev
    exported = Document.load(client.get(path + "/export").content)
    assert exported.template.variables["latent"].interval_dim == 1
    for name, value in arrays.items():
        np.testing.assert_array_equal(exported.arrays[name], value)

    for kind in ("run", "trace", "profile", "simulate", "generate"):
        request = {"model": model, "revision": rev, "kind": kind, "prompt": "test", "source": "pass"}
        refused = client.post("/v1/runs", json=request)
        assert refused.status_code == 422
        assert f"{kind} jobs do not support interval forests" in refused.json()["detail"]
    assert client.get("/v1/runs", params={"model": model}).json() == []


def _cycle(doc, variable, order=(1, 2, 0)):
    apply_commands(doc, [dict(action="resize_variable", name=variable, size=len(order),
                              policy="map", mapping=list(order))], "tester", "")


def _infer(doc):
    from cffg import Engine, compile_template

    engine = Engine(compile_template(doc.template, arrays=doc.arrays))
    state = engine.bind_data(engine.init_state(), doc.meta.get("observations", {}))
    state = engine.run(state, 30, tol=1e-7).require_converged()
    return engine, state


@pytest.mark.parametrize("family", ["gaussian_affine", "noisy_max", "additive_logit"])
def test_permute_one_middle_parent_slice_and_reload(family):
    from cffg.core.ir import BlobRef, FactorSpec, PortRole, PortSpec, Template, VariableSpec

    t = Template("parent permutation")
    arrays = {}
    rng = np.random.default_rng(75)
    continuous = family == "gaussian_affine"

    def prob(*shape):
        sample = rng.uniform(.1, 2., shape)
        return sample / sample.sum(axis=0)

    def node(name, kind, edges, **values):
        params = {k: name + k for k in values}
        for k, blob in params.items():
            t.blobs[blob] = BlobRef(blob, blob + ".npy")
            arrays[blob] = values[k]
        t.factors[name] = FactorSpec(name, kind, edges=edges, param_blobs=params)

    for name, size in zip("abcy", (2, 3, 4, 2), strict=True):
        t.variables[name] = VariableSpec(name, dim=size) if continuous else VariableSpec(name, size)
        if name == "y":
            continue
        if continuous:
            raw = rng.normal(size=(size, size))
            node(name, "gaussian", {"out": name}, mean=rng.normal(size=size),
                 cov=raw @ raw.T + np.eye(size))
        else:
            node(name, "categorical", {"out": name}, statistic=prob(size))
    edges = {"out": "y", "x2": "c", "x0": "a", "x1": "b"}
    if continuous:
        node("child", family, edges, matrix=rng.normal(size=(2, 9)), cov=np.eye(2), offset=np.zeros(2))
        t.ports["read"] = PortSpec("read", "y", PortRole.DATA)
    else:
        params = (dict(leak=prob(2), causes=prob(2, 9)) if family == "noisy_max"
                  else dict(bias=rng.normal(size=2), weights=rng.normal(size=(2, 9))))
        node("child", family, edges, **params)
        node("evidence", "categorical", {"out": "y"}, statistic=prob(2))
    doc = Document(t, dict(arrays), meta={"observations": {"read": [.1, -.5]} if continuous else {}})
    before, original = _infer(doc)
    _cycle(doc, "b")
    reloaded = Document.load(doc.bundle(), doc.meta)
    after, changed = _infer(reloaded)
    np.testing.assert_allclose(after.bfe(changed), before.bfe(original), atol=1e-7)
    order = [1, 2, 0]
    if continuous:
        m, v = before.gaussian_marginal(original, "b")
        mm, vv = after.gaussian_marginal(changed, "b")
        np.testing.assert_allclose(mm, m[order])
        np.testing.assert_allclose(vv, v[np.ix_(order, order)])
    else:
        np.testing.assert_allclose(after.marginals(changed)["b"], before.marginals(original)["b"][order])
    _cycle(reloaded, "b", (2, 0, 1))
    for blob in arrays:
        np.testing.assert_array_equal(reloaded.arrays[blob], arrays[blob])


def test_permutation_moves_data_and_learning_with_both_gaussian_axes():
    from cffg import Engine, compile_template
    from cffg.kernels import conj
    from cffg.vm.learn import Learnables
    from test_gaussian_learnables import _learning_template

    template, arrays = _learning_template(3)
    engine = Engine(compile_template(template, arrays=arrays))
    learning = Learnables(engine, priors={"a_state": conj.vague_niw(3),
                                         "z_dynamics": conj.vague_mniw(3, 3)})
    data = {"observation": [2., -1., 4.]}
    result = engine.run(engine.bind_data(engine.init_state(), data), 12, tol=1e-6)
    learning.replace(engine, result)
    doc = Document(template, arrays, learning, {"observations": data, "axes": dict.fromkeys(("x0", "x1"), "x")})
    _cycle(doc, "x0")
    _cycle(doc, "y")
    assert doc.meta["observations"]["observation"] == [-1., 4., 2.]
    copy = Document.load(doc.bundle(), doc.meta)
    old = learning.params["z_dynamics"]
    new = copy.learning.params["z_dynamics"]
    aug = [1, 2, 0, 3]
    np.testing.assert_array_equal(new["lam"], old["lam"][np.ix_(aug, aug)])
    np.testing.assert_array_equal(new["m"], old["m"][np.ix_([1, 2, 0], aug)])
    after, state = _infer(copy)
    np.testing.assert_allclose(after.bfe(state), engine.bfe(result.state))


def test_discrete_agent_axis_mapping_and_unknown_factor_are_atomic():
    from cffg import Engine, compile_template
    from cffg.vm.learn import Learnables
    from cffg.models.gridworld import build_gridworld

    t, arrays = build_gridworld(k=3, past=1, steps=1, learn=("A", "B"))
    engine = Engine(compile_template(t, arrays=arrays))
    priors = {k: np.arange(arrays[b].size).reshape(arrays[b].shape) + 1.
              for k, b in (("A", "A"), ("B", "Bs"))}
    learning = Learnables(engine, priors=priors)
    readings = {"obs1": 0, "act1": 1}
    doc = Document(t, arrays, learning, {"observations": readings, "labels": {"x1": list("ABC")}})
    before, initial = _infer(doc)
    _cycle(doc, "z0")
    _cycle(doc, "x1")
    order = [1, 2, 0]
    assert doc.meta["observations"]["obs1"] == 2 and doc.meta["labels"]["x1"] == list("BCA")
    np.testing.assert_array_equal(doc.arrays["A"], arrays["A"][np.ix_(order, order)])
    np.testing.assert_array_equal(doc.arrays["Bs"], arrays["Bs"][:, order][:, :, order])
    copy = Document.load(doc.bundle(), doc.meta)
    np.testing.assert_array_equal(copy.learning.params["A"]["alpha"], priors["A"][np.ix_(order, order)])
    np.testing.assert_array_equal(copy.learning.params["B"]["alpha"], priors["B"][:, order][:, :, order])
    after, changed = _infer(copy)
    edge = copy.template.agent.beliefs[0].posterior
    np.testing.assert_allclose(after.marginals(changed)[edge], before.marginals(initial)[edge][order])
    np.testing.assert_allclose(after.bfe(changed), before.bfe(initial))
    copy.template.factors["obs1"] = replace(copy.template.factors["obs1"], type="unknown")
    with pytest.raises(ValueError, match="unmapped factor"):
        _cycle(copy, "z0")
    np.testing.assert_array_equal(copy.arrays["A"], doc.arrays["A"])


def run_worker(folder, doc, kind, **options):
    import json
    from cffg.studio.jobs import write
    from cffg.studio.worker import work

    folder.mkdir()
    (folder / "model.cffgz").write_bytes(doc.bundle())
    write(folder / "request.json", dict(kind=kind, seed=1, iterations=20, repetitions=1,
                                        tolerance=1e-5, **options))
    write(folder / "control.json", dict(mode="run", steps=0))
    work(folder)
    return json.loads((folder / "result.json").read_text())


def test_worker_reports_the_bound_schedule(tmp_path):
    from test_observed_hubs import shared_sensor

    doc = Document(*shared_sensor([[.9, .3], [.1, .7]], [[.8, .4], [.2, .6]])[:2])
    for value, kind in [(0, "two_pass"), (None, "colored")]:
        result = run_worker(tmp_path / kind, doc, "run", observations={"a/X": value})
        assert result["schedule"] == kind


def test_worker_delta_policy_and_soft_trace(tmp_path):
    from test_agent_spec import _two_block_builder
    from cffg import Engine, compile_template
    from cffg.core import ConstraintKind, ConstraintSpec

    t, a = _two_block_builder(past=0, steps=1, cards=(2, 2))
    a["habit"] = np.array([.6, .4])
    t.constraints.append(ConstraintSpec(ConstraintKind.DELTA, "choice"))
    doc = Document(t, a)
    engine = Engine(compile_template(t, arrays=a))
    for kind in ("run", "profile", "trace"):
        result = run_worker(tmp_path / kind, doc, kind)
        hard = 0 if kind == "trace" else 10
        reference = engine.run(engine.init_state(), 20, tol=1e-5, harden_last=hard)
        assert result["harden_last"] == hard and result["delta_edges"] == 1
        assert result["status"] == reference.status.value
        assert result["iterations"] == reference.iterations
        np.testing.assert_allclose(result["free_energies"], reference.free_energies)
        np.testing.assert_allclose(result["beliefs"]["choice"], engine.marginals(reference.state)["choice"])


@pytest.mark.parametrize("hybrid,x64", [(False, False), (True, True)])
def test_rolling_wire_renames_replay_exported_windows(tmp_path, hybrid, x64):
    import jax
    from cffg import RollingAgent
    from test_gaussian_agent import bundles
    from test_hybrid_rolling_agent import pair

    with jax.enable_x64(x64):
        paths = pair(tmp_path)[0] if hybrid else bundles(tmp_path)
        original = RollingAgent.from_bundles(*paths)
        for plan, path in zip((True, False), paths):
            doc = Document.load(path.read_bytes())
            doc.sync_anchors()
            anchor = doc.meta["anchors"]["var:y"]
            spec = doc.template.agent
            edge = spec.action if plan else spec.posterior
            commands = [dict(action="rename_variable", name="y", to="signal"),
                        dict(action="rename_variable", name=edge, to="decision")]
            apply_commands(doc, commands, "editor", "")
            path.write_bytes(doc.certify())
            assert doc.meta["anchors"]["var:signal"] == anchor
            saved = Document.load(path.read_bytes())
            fields = {"action" if plan else "posterior": "decision"}
            assert saved.template.agent == replace(spec, **fields)
            assert "signal" in {p.variable for p in saved.template.ports.values()}
            with pytest.raises(ValueError, match="Command 1.*already exists"):
                apply_commands(doc, [dict(action="rename_variable", name="signal", to="decision")], "editor", "")
        renamed = RollingAgent.from_bundles(*paths)
        target = {"goal" if hybrid else "target": [1.]}
        a, b = original.propose(target), renamed.propose(target)
        assert a.status is b.status and a.free_energy == pytest.approx(b.free_energy)
        np.testing.assert_allclose(a.command, b.command)
        applied = 1 if hybrid else [-.5]
        for x, y in zip(original.observe(applied, [.5], tick=0), renamed.observe(applied, [.5], tick=0)):
            np.testing.assert_allclose(x, y)


def test_categorical_rename_retains_boundary_port_ids():
    from test_agent_spec import _two_block_builder

    doc = Document(*_two_block_builder(past=1, steps=1, cards=(2, 2)))
    wires = ["choice", "position_next", "mode_next"]
    apply_commands(doc, [dict(action="rename_variable", name=w, to=w + "_new") for w in wires], "editor", "")
    agent = Document.load(doc.bundle()).template.agent
    assert agent.action_port == "execute" and agent.action == "choice_new"
    assert {b.posterior for b in agent.beliefs} == {"position_next_new", "mode_next_new"}
    with pytest.raises(ValueError, match="Command 1.*requires boundary port"):
        apply_commands(doc, [dict(action="connect_ports", source="execute", target="measure")], "editor", "")


@pytest.mark.parametrize("dtype,size", [(np.float32, 3), (np.float64, 20)])
def test_resize_rejects_partial_learners_and_preserves_untouched_owners(dtype, size):
    from copy import deepcopy

    original = starter("rslds", "Learned", latent=2)
    original.learning.params["dynamics"]["nu"][:] = 15
    original.learning.params["recurrence"]["eta"][0, 0, 0] = .1
    doc = Document.exchange(original.certify())
    new = starter("rslds", "Learned", latent=size).learning
    owners = {"emission", "dynamics", "recurrence"}
    replacement = {
        name: {role: {k: v.astype(dtype) for k, v in values[name].items()}
               for role, values in [("prior", new.initial_params), ("posterior", new.params)]}
        for name in owners
    }
    replacement["dynamics"]["posterior"]["nu"][:] += 10
    replacement["recurrence"]["posterior"]["eta"][0, 0, 0] = .25
    command = dict(action="resize_variable", name="x0", size=size, policy="preserve")
    before = doc.describe()
    bad = deepcopy(replacement)
    bad["dynamics"]["posterior"]["psi"][0, 0, 0] = -1
    for subset, problem in [
        ({}, "dynamics.*emission.*recurrence"),
        ({"emission": replacement["emission"]}, "Missing owners.*dynamics.*recurrence"),
        (dict(replacement, dynamics={}), "dynamics"),
        (dict(replacement, extra={}), "extra"),
        (bad, "dynamics"),
    ]:
        with pytest.raises(ValueError, match=problem):
            apply_commands(doc, [dict(command, learning=subset)], "editor", "")
        assert doc.describe() == before
    apply_commands(doc, [dict(command, learning=replacement)], "editor", "")
    saved = Document.load(doc.certify())
    for owner, values in replacement.items():
        for key, value in values["posterior"].items():
            np.testing.assert_array_equal(saved.learning.params[owner][key], value)
    assert saved.describe()["learning"]["initial_regime"] == before["learning"]["initial_regime"]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_studio_hybrid_goal_replay_and_budget(tmp_path, dtype):
    import jax
    from cffg import Engine, compile_template
    from hybrid_planning_fixture import planning_fixture

    with jax.enable_x64(dtype is np.float64):
        t, arrays, goals = planning_fixture(horizon=2, dtype=dtype)
        doc = Document(t, arrays)
        engine = Engine(compile_template(t, arrays=arrays))
        for name, target, choice in [("left", goals, 0), ("right", dict(goals, g2=np.array([2.])), 2)]:
            direct = engine.plan_hybrid(engine.bind_data(engine.init_state(), target))
            result = run_worker(tmp_path / name, doc, "plan_hybrid", revision=name,
                                observations={k: v.tolist() for k, v in target.items()})
            assert result["revision"] == name and result["action"] == choice
            assert result["path_count"] == 9 and result["mode"] == "exact"
            assert result["score"] == pytest.approx(-direct.log_evidence)
            assert "9 supported action paths" in result["solver_dispatch"]["reason"]
            for edge, marginal in direct.action_probabilities.items():
                np.testing.assert_allclose(result["action_probabilities"][edge], marginal)
        data = {k: v.tolist() for k, v in goals.items()}
        for mode, limits in [("exact", {"max_paths": 1}), ("paired", {"max_sweeps": 0})]:
            result = run_worker(tmp_path / mode, doc, "plan_hybrid", mode=mode, observations=data, **limits)
            assert result["status"] == "budget_exhausted" and result["action"] is None
            assert "log_evidence" not in result


def test_studio_hybrid_snapshot_after_applied_override(tmp_path):
    from cffg import RollingAgent
    from test_hybrid_rolling_agent import pair

    paths, _ = pair(tmp_path, habit=(.5, .5), horizon=2)
    agent = RollingAgent.from_bundles(*paths)
    preview = {"goal": [2.]}
    proposed = agent.propose(preview)
    agent.observe(1 - proposed.command, [.5], tick=0)
    snapshot = Document.load(paths[0].read_bytes())
    snapshot.arrays["m"], snapshot.arrays["P"] = agent.belief
    snapshot.learning.params["motion"] = agent.learnables.params["motion"]
    for index, value in enumerate((2., -2.)):
        data = {"goal": [value]}
        direct = agent.plan.plan_hybrid(agent._prepared(agent.plan, agent._p, data, {}))
        result = run_worker(tmp_path / str(index), snapshot, "plan_hybrid", observations=data)
        np.testing.assert_allclose(result["action_probabilities"]["a0"], direct.action_probabilities["a0"])
        assert result["score"] == pytest.approx(direct.free_energy)
        if index == 0:
            decision = agent.propose(data)
            assert result["action"] == decision.command
            assert result["score"] == pytest.approx(decision.free_energy)
