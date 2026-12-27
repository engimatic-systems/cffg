"""Rolling decisions and atomic checkpoint publication across window types."""

import json
from pathlib import Path

import numpy as np
import pytest
from test_agent import fresh
from test_gaussian_agent import bundles

from cffg import RollingAgent
from cffg.kernels import neural_artifacts


@pytest.mark.parametrize("gaussian", [False, True])
@pytest.mark.parametrize("failure", ["partial", "disk", "before", "after"])
def test_atomic_checkpoint_is_always_complete(tmp_path, monkeypatch, gaussian, failure):
    paths = bundles(tmp_path) if gaussian else None

    def make():
        return RollingAgent.from_gaussian_bundles(*paths) if gaussian else fresh()[1]

    a = make()
    path = tmp_path / "latest.npz"
    a.checkpoint(path)
    original = path.read_bytes()
    if gaussian:
        a.propose({"target": [.5]})
        a.observe([.4], [.3], tick=0)
    else:
        a.observe(1, 1)
    publish, save = neural_artifacts.os.replace, np.savez_compressed

    def replace_file(staged, destination):
        assert Path(staged).parent == path.parent
        if failure == "after":
            publish(staged, destination)
        raise InterruptedError(failure)

    def incomplete(stream, **payload):
        if failure == "disk":
            stream.write(b"partial")
            raise OSError("disk full")
        payload.pop(next(iter(payload)))
        save(stream, **payload)

    inventory = set(tmp_path.iterdir())
    with monkeypatch.context() as patch:
        if failure in {"partial", "disk"}:
            patch.setattr(neural_artifacts.np, "savez_compressed", incomplete)
        else:
            patch.setattr(neural_artifacts.os, "replace", replace_file)
        with pytest.raises((ValueError, OSError), match="disk full|inventory|before|after"):
            a.checkpoint(path)
    assert set(tmp_path.iterdir()) == inventory
    assert (path.read_bytes() == original) == (failure != "after")
    b = make()
    b.restore(path)
    assert b.tick == int(failure == "after")
    assert a.tick == 1
    if failure == "after":
        if gaussian:
            for left, right in zip(a.belief, b.belief, strict=True):
                np.testing.assert_array_equal(left, right)
        else:
            np.testing.assert_array_equal(b.belief, a.belief)


def mutate_gaussian(path, edit):
    from cffg.agents._gaussian_agent_checkpoint import _digest

    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    meta = json.loads(str(arrays.pop("metadata")))
    meta.pop("digest")
    edit(meta)
    meta["digest"] = _digest(meta, arrays)
    np.savez(path, **arrays, metadata=json.dumps(meta))


@pytest.mark.parametrize("version", (4, 7))
def test_implicit_hybrid_limits_and_historical_dispatch(tmp_path, monkeypatch, version):
    from test_hybrid_rolling_agent import pair
    from cffg.vm import hybrid_goal_planning as hybrid

    paths, _ = pair(tmp_path, habit=(.5, .5), learning=False)
    a, b = (RollingAgent.from_gaussian_bundles(*paths, select="sample", seed=22) for _ in range(2))
    preview = {"goal": [1.]}
    requested = a.propose(preview)
    path = tmp_path / "old.npz"
    a.checkpoint(path)

    def historical(meta):
        meta.pop("limits")
        if version == 4:
            meta["version"] = 4
            meta.pop("planning_dispatch")

    mutate_gaussian(path, historical)
    with monkeypatch.context() as patch:
        patch.setattr(hybrid, "_DEFAULT_MAX_PATHS", 99)
        with pytest.raises(ValueError, match="implicit defaults"):
            b.restore(path)
    assert b.tick == 0 and b._pending is None
    b.restore(path)
    recovered = b.propose(preview)
    assert recovered.planner == requested.planner and recovered.command == requested.command
    assert recovered.solver_dispatch.effective_mode == requested.planner
    for agent in (a, b):
        agent.observe(1, None, tick=0)
    assert a.propose(preview).command == b.propose(preview).command
    assert a._rng.bit_generator.state == b._rng.bit_generator.state


def test_missing_and_null_are_distinct_in_named_checkpoint(tmp_path):
    from test_gaussian_rolling_goals import _windows

    paths, bindings, _ = _windows(tmp_path)
    a = RollingAgent.from_gaussian_bundles(*paths, bindings=bindings)
    path = tmp_path / "named.npz"
    a.checkpoint(path)
    a.restore(path)
    mutate_gaussian(path, lambda meta: meta.pop("last_progress"))
    with pytest.raises(ValueError, match="inventory"):
        a.restore(path)
    assert a.tick == 0 and a._pending is None


def test_binding_identities_match_pre_unification_snapshots(tmp_path):
    from test_clock_agents import controller
    from test_gaussian_rolling_goals import _preferences, _windows

    assert controller()._feedback.identity == (
        "bda48ea5f9d9476856104e776eff3787fe7fcd19ccb8b9037345e212b7fdff60"
    )
    paths, bindings, _ = _windows(tmp_path)
    agent = RollingAgent.from_gaussian_bundles(*paths, bindings=bindings, goals=_preferences())
    assert agent._bindings.identity == {
        n: dict(data=port, domain=("gaussian", 1), edges=(edge,), generators=((sensor, "out"),),
                labels=None, role="predicted_observation", units=None)
        for n, port, edge, sensor in (("a", "reading", "y", "sensor"),
                                      ("b", "second", "second_y", "second_sensor"))
    }
