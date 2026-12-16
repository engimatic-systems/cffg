"""Bounded decisions and range evidence across rolling and isolated consumers."""

from pathlib import Path
import runpy
import time

import jax
import numpy as np
import pytest

from cffg import Engine, RollingAgent, RunStatus, compile_template, save_bundle
from cffg.runtime_types import InferenceError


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
    from cffg.resource_analysis import state_storage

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
