"""Bounded decisions and range evidence across rolling and isolated consumers."""

from pathlib import Path
import runpy
import time

import jax
import numpy as np
import pytest

from cffg import Engine, RollingAgent, RunStatus, compile_template, save_bundle
from cffg.vm.runtime_types import InferenceError


@pytest.fixture
def example(monkeypatch):
    folder = Path(__file__).parents[1] / "examples"
    monkeypatch.syspath_prepend(str(folder))
    return runpy.run_path(str(folder / "rolling_interval.py"))


def controller(paths, example, **options):
    return RollingAgent.from_gaussian_bundles(*paths, bindings=example["BINDINGS"],
                                              tol=1e-5, **options)


def test_fallback_refuses_to_discard_a_bound_even_with_hold_policy(tmp_path, example):
    agent = controller(example["windows"](tmp_path), example, outer_solver="compiled_trust_region",
                       fallback_solvers=("picard",), on_failure="hold", initial_command=[0.])
    with pytest.raises(ValueError, match="preserves.*bounds"):
        agent.propose({"forecast": [.4, 1.]})
    assert agent.tick == 0 and agent._pending is None


def test_validate_range_before_locking_feedback(tmp_path, example):
    from cffg.studio.worker import contract, random_observations, validate_tape

    with jax.enable_x64(False):
        paths = example["windows"](tmp_path)
        agent = controller(paths, example)
        for pair in ([1., 0.], [.2], [1., 1. + 1e-10], [np.nan, 0.]):
            with pytest.raises(ValueError):
                agent.propose({"forecast": pair})
        assert agent.tick == 0
        ports = contract(example["window"](True)[0])
        for i in range(30):
            validate_tape(ports, random_observations(ports, i))
        with pytest.raises(ValueError, match="ordered"):
            validate_tape(ports, {"forecast": [1., 0.]})


@pytest.mark.slow
@pytest.mark.parametrize("x64", [False, True])
def test_bound_shift_sensor_dropout_and_continuation(tmp_path, example, x64):
    with jax.enable_x64(x64):
        paths = example["windows"](tmp_path)
        agent = controller(paths, example)
        data = {"forecast": [.4, 1.]}
        with pytest.raises(InferenceError) as failed:
            agent.propose({"forecast": [-2., -1.]})
        assert failed.value.result.status == RunStatus.INFEASIBLE
        assert agent.tick == 0 and agent.learnables.params["sensor"]["nu"] == 4
        first = agent.propose(data)
        assert -.8 < first.command[0] < .8
        checkpoint = tmp_path / "pending.npz"
        agent.checkpoint(checkpoint)
        restored = controller(paths, example)
        restored.restore(checkpoint)
        np.testing.assert_array_equal(first.command, restored.propose(data).command)
        for item in (agent, restored):
            with pytest.raises(ValueError):
                item.observe([-.2], {"range": [.5, .1]}, tick=0)
            assert item.tick == 0 and item.learnables.params["sensor"]["nu"] == 4
            m, _ = item.observe([-.2], {"sensor": [.5], "range": [.1, .7]}, tick=0)
            np.testing.assert_allclose(m[1], -.14, atol=2e-5)
            assert item.learnables.params["sensor"]["nu"] == 5
        agent.checkpoint(checkpoint)
        restored.restore(checkpoint)
        second = {"forecast": None}
        np.testing.assert_allclose(agent.propose(second).command, restored.propose(second).command)
        restored.observe([.1], {"range": [.3, .6]}, tick=1)
        assert restored.learnables.params["sensor"]["nu"] == 5
        changed = controller(example["windows"](tmp_path, later=(-1., -.5)), example)
        assert changed.propose(data).command[0] < first.command[0] - .1
        with pytest.raises(ValueError):
            changed.restore(checkpoint)
        assert changed.tick == 0


@pytest.mark.slow
def test_fifteen_coupled_commands(tmp_path, example):
    paths = example["windows"](tmp_path, horizon=15)
    agent = controller(paths, example)
    d = agent.propose({"forecast": [.2, .9]})
    assert np.isfinite(d.free_energy) and -.8 < d.command[0] < .8


@pytest.mark.slow
def test_bounded_selector(tmp_path, example):
    from test_hybrid_rolling_agent import window

    plan, arrays = window(True, learning=False, habit=(.5, .5))
    example["_fork"](plan, "x1", "observed", "restricted")
    plan.factors["readout"].edges["in"] = "observed"
    example["_site"](plan, "region", "gaussian_interval", "restricted", 0, "limits")
    from cffg.core import BlobRef
    plan.blobs["limits"] = BlobRef("limits", "limits.npy")
    arrays["limits"] = np.array([-.8, .4])
    files = tmp_path / "p.cffgz", tmp_path / "f.cffgz"
    save_bundle(files[0], plan, arrays)
    save_bundle(files[1], *window(False, learning=False))
    agent = RollingAgent.from_gaussian_bundles(*files, tol=1e-5)
    d = agent.propose({"goal": [.5]})
    assert d.command == np.argmax(d.probabilities)
    agent.observe(1 - d.command, [.5], tick=0)
    assert agent.tick == 1


@pytest.mark.slow
def test_studio_bounded_revision_and_isolated_jobs(tmp_path, example, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from cffg.studio.models import Document
    from cffg.studio.server import create_app
    from cffg.vm.resource_analysis import state_storage

    monkeypatch.setenv("JAX_ENABLE_X64", "true")
    plan, _ = example["windows"](tmp_path)
    app = create_app(tmp_path / "home", tmp_path / "workspace", roots=[])
    with TestClient(app) as client:
        token = app.state.access.manage("issue", "Bounds")["token"]
        client.headers["authorization"] = "Bearer " + token
        imported = client.post("/v1/import/bundle", content=plan.read_bytes())
        assert imported.status_code == 200, imported.text
        model = imported.json()["id"]
        path = "/v1/models/" + model
        view = client.get(path).json()
        assert view["scene"] and view["resources"]["state_bytes"] > 0
        command = {"action": "set_array", "name": "box", "values": [-.8, .2]}
        saved = client.post(path + "/transactions", json={
            "base": imported.json()["revision"], "commands": [command]})
        assert saved.status_code == 200, saved.text
        doc = Document.load(client.get(path + "/export").content)
        np.testing.assert_equal(doc.arrays["box"], command["values"])
        request = dict(model=model, revision=saved.json()["revision"], iterations=40,
                       tolerance=1e-5, repetitions=1)
        invalid = dict(request, observations={"forecast": [2., 1.]})
        assert client.post("/v1/runs", json=invalid).status_code == 422
        data = {"forecast": [.3, 1.]}
        engine = Engine(compile_template(doc.template, arrays=doc.arrays))
        state = engine.bind_data(engine.init_state(), data)
        result = engine.run(state, 40, tol=1e-5)
        result.require_converged()
        expected = engine.interval_command(result, "state", (1,))
        mean, _ = engine.gaussian_marginal(result.state, "state")
        tape = None
        for kind in ("run", "trace", "profile"):
            payload = {"observations": data} if tape is None else {"tape": tape}
            if kind == "run":
                payload.update(outer_solver="compiled_trust_region", fallback_solvers=["trust_region"])
            response = client.post("/v1/runs", json=dict(request, kind=kind, **payload))
            assert response.status_code == 200, response.text
            job = response.json()
            tape = job["id"]
            deadline = time.monotonic() + 500
            while job["status"] in {"queued", "running"} and time.monotonic() < deadline:
                time.sleep(.25)
                job = client.get("/v1/runs/" + tape).json()
            assert job["status"] == "finished", job["events"][-1:]
            got = job["result"]
            assert got["status"] == "converged" and got["approximation"] == "Gaussian interval EP"
            if kind == "run":
                dispatch = got["solver_dispatch"]
                assert dispatch["requested_mode"] == "compiled_trust_region"
                assert dispatch["effective_mode"] == "trust_region"
                assert dispatch["approximation"] == got["approximation"] and dispatch["reason"]
            np.testing.assert_allclose(got["action"], expected)
            np.testing.assert_allclose(got["beliefs"]["state"]["mean"], mean)
            np.testing.assert_allclose(got["free_energies"][-1], result.free_energies[-1])
            if kind == "trace":
                assert "replays" in got["trace_mode"]
                events = [e for e in job["events"] if e["type"] == "sweep"]
                assert all(e["action"] is None for e in events if e["status"] != "converged")
            if kind == "profile":
                assert got["storage"]["state_bytes"] == state_storage(state)["state_bytes"]


@pytest.mark.slow
@pytest.mark.parametrize("x64", [True, False])
def test_long_range_stream_with_tail_and_missing_readings(tmp_path, example, x64):
    with jax.enable_x64(x64):
        agent = controller(example["windows"](tmp_path), example)
        for tick in range(20):
            pair = None if tick % 3 == 0 else [.3, 1.2]
            item = agent.propose({"forecast": pair})
            assert item.tick == tick and -.8 <= item.command[0] <= .8
            reading = None if tick % 2 else [.1, .6]
            if tick == 19:
                reading = [4., 4.05]
            m, cov = agent.observe([0.], {"range": reading}, tick=tick)
            if reading is not None:
                assert reading[0] <= m[0] <= reading[1]
            np.linalg.cholesky(cov)
        assert agent.learnables.params["sensor"]["nu"] == 4


def _map_coordinates(doc, name, mapping, plate=None):
    from cffg.studio.editing import apply_commands

    command = dict(action="resize_variable", name=name, size=len(mapping),
                   policy="map", mapping=mapping)
    if plate is not None:
        command = dict(action="edit_plate", plate=plate, commands=[command])
    apply_commands(doc, [command], "tester", "")


def test_interval_permutation_moves_all_projected_inputs_and_preserves_endpoints(example):
    from cffg.core import FactorAxisMap
    from cffg.studio.models import Document

    t, arrays = example["window"](True)
    readings = {"forecast": [.25, 1.]}
    edit = FactorAxisMap(t).permute("controls", [1, 0], arrays, observations=readings)
    assert edit.observations == readings
    assert t.factors["bound"].interval_coordinate == 1
    doc = Document(t, dict(arrays), meta={"observations": readings})
    _map_coordinates(doc, "controls", [1, 0])
    loaded = Document.load(doc.certify(), doc.meta)
    for name, coordinate in (("bound", 0), ("forecast", 1), ("goal_box", 1)):
        assert edit.template.factors[name].interval_coordinate == coordinate
        assert loaded.template.factors[name].interval_coordinate == coordinate
    assert loaded.meta["observations"] == readings
    for name in ("target", "box"):
        np.testing.assert_equal(loaded.arrays[name], arrays[name])
    _map_coordinates(loaded, "controls", [1, 0])
    for name in arrays:
        np.testing.assert_equal(loaded.arrays[name], arrays[name])
    _map_coordinates(loaded, "state", [1, 0])
    plan = Document.load(loaded.certify()).template
    assert plan.factors["limit0"].interval_coordinate == plan.agent.indices[0] == 0
    with pytest.raises(ValueError, match="endpoint"):
        _map_coordinates(loaded, "forecast", [1, 0])


def test_interval_growth_keeps_the_bound_on_the_same_physical_coordinate():
    from scipy.special import ndtr
    from cffg.studio.models import Document
    from test_gaussian_interval import interval_model

    t, arrays = interval_model(bounds=(0., 1.))
    arrays["b"] = np.array([2.5, .2])
    doc = Document(t, dict(arrays))
    _map_coordinates(doc, "controls", [1, 0, None])
    loaded = Document.load(doc.certify())
    assert loaded.template.factors["bound"].interval_coordinate == 0
    np.testing.assert_equal(loaded.arrays["box"], [0., 1.])
    np.testing.assert_equal(loaded.arrays["b"], [.2, 2.5, 0.])
    e = Engine(compile_template(loaded.template, arrays=loaded.arrays))
    state = e.run(e.init_state(), 30, tol=1e-7).require_converged()
    expected = -np.log(ndtr(.8 / np.sqrt(1.25)) - ndtr(-.2 / np.sqrt(1.25)))
    np.testing.assert_allclose(e.bfe(state), expected, atol=1e-7)
    with pytest.raises(ValueError, match="bound"):
        _map_coordinates(loaded, "controls", [1, 2])
    assert loaded.template.variables["controls"].dim == 3
    np.testing.assert_equal(loaded.arrays["b"], [.2, 2.5, 0.])


def test_plate_permutation_moves_host_and_sibling_interval_coordinates():
    from cffg.core import PlateSpec
    from cffg.studio.models import Document
    from test_gaussian_interval import interval_model

    host, arrays = interval_model(bounds=(0., 1.))
    for name in ("left", "right"):
        fragment, _ = interval_model(bounds=(0., 1.))
        host.plates[name] = PlateSpec(fragment, (2,))
    doc = Document(host, dict(arrays))
    _map_coordinates(doc, "controls", [1, 0], plate="left")
    loaded = Document.load(doc.certify())
    for t in (loaded.template, *(p.fragment for p in loaded.template.plates.values())):
        assert t.factors["bound"].interval_coordinate == 0
    np.testing.assert_equal(loaded.arrays["A"], arrays["A"][[1, 0]])
    np.testing.assert_equal(loaded.arrays["box"], [0., 1.])


def test_range_tape_checks_precision_and_open_endpoints(example):
    from cffg.studio.models import json_bytes
    from cffg.studio.observations import contract, portable_observations, validate_tape

    ports = contract(example["window"](True)[0])
    for pair in ([0, 1], [0., None], [None, 2], None):
        tape = {"forecast": pair}
        native = validate_tape(ports, tape)
        assert json_bytes(portable_observations(ports, native)) == json_bytes(tape)
    narrow = [1., 1. + 1e-10]
    sentinel = [1., 3.4028235e38]
    with jax.enable_x64(False):
        for pair in (narrow, sentinel, [True, False], [np.nan, 1.], [np.inf, np.inf]):
            with pytest.raises(ValueError, match="forecast"):
                validate_tape(ports, {"forecast": pair})
        for pair in ([0., np.inf], [-np.inf, 0.], [1., 1.], None):
            validate_tape(ports, {"forecast": pair})
    with jax.enable_x64(True):
        for pair in (narrow, sentinel):
            validate_tape(ports, {"forecast": pair})


def test_range_jobs_reject_bad_endpoints_before_enqueue(tmp_path, example, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from cffg.studio.models import Document
    from cffg.studio.server import create_app

    monkeypatch.setenv("JAX_ENABLE_X64", "false")
    doc = Document(*example["window"](True))
    app = create_app(tmp_path / "home", tmp_path / "workspace", roots=[])
    submitted = []
    monkeypatch.setattr(app.state.jobs.pool, "submit", lambda *args: submitted.append(args))
    with TestClient(app) as client:
        token = app.state.access.manage("issue", "Ranges")["token"]
        client.headers["authorization"] = "Bearer " + token
        model = client.post("/v1/import/bundle", content=doc.bundle()).json()
        request = dict(model=model["id"], revision=model["revision"])

        def submit(pair):
            return client.post("/v1/runs", json=dict(request, observations={"forecast": pair}))

        for pair in ([1., 1. + 1e-10], [1., 3.4028235e38], [2., 1.]):
            response = submit(pair)
            assert response.status_code == 422 and "forecast" in response.json()["detail"]
        assert not submitted
        assert client.get("/v1/runs", params={"model": model["id"]}).json() == []
        assert submit([0., None]).status_code == 200
        monkeypatch.setenv("JAX_ENABLE_X64", "true")
        narrow = submit([1., 1. + 1e-10])
        assert narrow.status_code == 200
        from cffg.studio.jobs import write

        job = narrow.json()
        write(app.state.jobs.folder(job["id"]) / "tape.json", {"observations": job["observations"]})
        monkeypatch.setenv("JAX_ENABLE_X64", "false")
        replay = client.post("/v1/runs", json=dict(request, tape=job["id"]))
        assert replay.status_code == 422 and "collapse" in replay.json()["detail"]
        assert len(submitted) == 2


@pytest.mark.slow
def test_studio_open_range_worker_and_replay(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from cffg.studio.models import Document
    from cffg.studio.server import create_app
    from test_gaussian_interval import interval_model

    monkeypatch.setenv("JAX_ENABLE_X64", "false")
    doc = Document(*interval_model("gaussian_range"))
    app = create_app(tmp_path / "home", tmp_path / "workspace", roots=[])
    with TestClient(app) as client:
        token = app.state.access.manage("issue", "Ranges")["token"]
        client.headers["authorization"] = "Bearer " + token
        model = client.post("/v1/import/bundle", content=doc.bundle()).json()
        request = dict(model=model["id"], revision=model["revision"], iterations=30)
        data = {"reading": [0., None]}
        payload = {"observations": data}
        digests = []
        for _ in range(2):
            response = client.post("/v1/runs", json={**request, **payload})
            assert response.status_code == 200, response.text
            job = response.json()
            path = "/v1/runs/" + job["id"]
            deadline = time.monotonic() + 180
            while job["status"] in ("queued", "running") and time.monotonic() < deadline:
                time.sleep(.25)
                job = client.get(path).json()
            assert job["status"] == "finished", job["events"][-1:]
            assert client.get(path + "/tape").json()["observations"] == data
            result = job["result"]
            assert result["dtype"] == "float32" and result["status"] == "converged"
            np.testing.assert_allclose(result["free_energies"][-1], np.log(2.), atol=1e-5)
            digests.append(result["tape_sha256"])
            payload = {"tape": job["id"]}
        assert digests[0] == digests[1]
