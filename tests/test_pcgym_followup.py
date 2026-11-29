"""Run the retained CSTR H2 consumer checks without the external simulator."""

import json
from pathlib import Path
import subprocess
import sys


def test_pcgym_followup_fixed_archived_window(tmp_path):
    # Paired archive seed 1, decision 20, e0 through e6 only.
    data = [
        [-.014365442361631842, .10720496011223313, .8956877747895727],
        [-.02527825876264045, .1024316923965034, .21965946646035459],
        [-.002842672633486809, .038165328074783345, -1.],
        [.0868745131561115, -.1323474772633244, -1.],
        [.22092011016353386, -.21737651795674306],
        [.3333333333333335, 0.],
        [.3333333333333335, 0.],
    ]
    window, output = tmp_path / "window.json", tmp_path / "result.json"
    window.write_text(json.dumps(dict(seed=1, tick=20, status="checked",
                                     data={f"e{i}": row for i, row in enumerate(data)})))
    root = Path(__file__).resolve().parents[1]
    run = subprocess.run((sys.executable, "tools/pcgym_followup.py", "--window", str(window),
                          "--dtype", "float64", "--output", str(output)), cwd=root, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    evidence = json.loads(output.read_text())
    assert evidence["planning"]["bounds"]["status"] == "SUCCESS"
    assert evidence["facade"]["status"] == "converged"
    assert set(evidence["static_ua"]["arms"]) == {"fixed_grid", "particles"}
