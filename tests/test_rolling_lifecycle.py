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
