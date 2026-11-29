"""Compare paired and independent action inference on the retained Gaussian fixture.

Run with the branch's uv environment and pass --output FILE. If the pinned #218
archive is absent, the driver recomputes both H=15 references before timing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path.home() / "agent-share/cffg-partial-goal-review/retained.json"
ARCHIVE_SHA256 = "4e6622e0a641cfa2784a1a9916a71a5a24016906343c58bc92dd87d49137d932"
THREAD_LIMITS = ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS",
                 "OMP_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
SWEEP_REPEATS = 7
SOLVE_REPEATS = 3
MAX_SWEEPS = 128


def source_hashes():
    paths = ("tools/paired_goal_benchmark.py", "tools/paired_goal_score.py",
             "tools/compact_goal_score.py", "tools/partial_goal_comparison.py",
             "src/cffg/hybrid_goal_chain.py", "src/cffg/hybrid_goal_planning.py",
             "src/cffg/hybrid_goal_paired.py", "src/cffg/hybrid_goal_innovations.py",
             "src/cffg/hybrid_goal_likelihood.py", "tests/hybrid_planning_fixture.py", "uv.lock")
    return {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in paths}


def horizon15_reference(archive, data):
    import numpy as np
    from partial_goal_comparison import exact_terminal_pair

    if not archive.exists():
        refs = exact_terminal_pair(data, np.zeros(15), 2.0)
        return dict(zip((0.0, 2.0), refs, strict=True)), {"method": "exact_terminal_pair"}
    content = archive.read_bytes()
    if hashlib.sha256(content).hexdigest() != ARCHIVE_SHA256:
        raise ValueError(f"{archive} does not match the #218 retained reference")
    refs = {row["final"]: row["exact"] for row in json.loads(content)
            if row["horizon"] == 15 and row["paths"] == 3**15}
    if set(refs) != {0.0, 2.0}:
        raise ValueError("incomplete H=15 exact references")
    return refs, {"method": "archived #218 enumeration", "archive": str(archive),
                  "sha256": ARCHIVE_SHA256}


def time_call(func, *args, **kwargs):
    start = perf_counter_ns()
    value = func(*args, **kwargs)
    return value, (perf_counter_ns() - start) / 1e9


def measure(data, goals):
    import numpy as np
    import compact_goal_score as independent
    import paired_goal_score as paired

    models = {"independent": independent.CompactGoalScore(data, goals),
              "paired": paired.PairedGoalScore(data, goals)}
    initial = {"paired": models["paired"].initial,
               "independent": lambda: np.tile(models["independent"].prior, (len(goals), 1))}
    solves = {"independent": independent.solve, "paired": paired.solve}
    rows = {name: {"warm_sweep_with_energy_s": [], "setup_and_solve_s": []}
            for name in models}

    def sweep(model, start):
        return model.energy(model.sweep(start))

    for name, model in models.items():
        rows[name]["first_sweep_energy"] = float(sweep(model, initial[name]()))

    for i in range(SWEEP_REPEATS):
        for name in (models if i % 2 == 0 else reversed(models)):
            energy, elapsed = time_call(sweep, models[name], initial[name]())
            if float(energy) != rows[name]["first_sweep_energy"]:
                raise ValueError(f"{name} produced inconsistent sweeps from the prior")
            rows[name]["warm_sweep_with_energy_s"].append(elapsed)

    # Each timed solve constructs its own model. Exercise the complete path once
    # first so first-use dispatch/import work is outside both sets of samples.
    for name, solve in solves.items():
        rows[name]["result"] = solve(data, goals, max_sweeps=MAX_SWEEPS)
    for i in range(SOLVE_REPEATS):
        for name in (solves if i % 2 == 0 else reversed(solves)):
            result, elapsed = time_call(solves[name], data, goals, max_sweeps=MAX_SWEEPS)
            if result != rows[name]["result"]:
                raise ValueError(f"{name} produced inconsistent repeated solves")
            rows[name]["setup_and_solve_s"].append(elapsed)

    for row in rows.values():
        row["median_sweep_with_energy_s"] = median(row["warm_sweep_with_energy_s"])
        row["median_setup_and_solve_s"] = median(row["setup_and_solve_s"])
    return rows


def run(archive):
    import numpy as np
    import scipy
    from partial_goal_comparison import dense_reference

    sys.path.insert(0, str(ROOT / "tests"))
    from hybrid_planning_fixture import planning_fixture

    sources = source_hashes()
    data_by_horizon = {h: planning_fixture(h, dtype=np.float64)[1] for h in (2, 15, 150)}
    refs15, reference_source = horizon15_reference(archive, data_by_horizon[15])
    cases = []
    for horizon, data in data_by_horizon.items():
        for final in (0.0, 2.0):
            goals = np.zeros(horizon)
            goals[-1] = final
            ref = None
            if horizon == 2:
                ref = dense_reference(data, goals)
            elif horizon == 15:
                ref = refs15[final]

            rows = measure(data, goals)
            if ref is not None:
                for row in rows.values():
                    result = row["result"]
                    row["first_max_abs_error"] = float(np.max(
                        np.abs(np.asarray(result["first"]) - ref["first"])))
                    row["free_energy_gap_nats"] = result["free_energy"] + ref["log_evidence"]
            paired, independent = rows["paired"], rows["independent"]
            cases.append({
                "horizon": horizon, "final": final, "exact": ref, "methods": rows,
                "sweep_time_ratio_paired_over_independent":
                    paired["median_sweep_with_energy_s"] / independent["median_sweep_with_energy_s"],
                "full_solve_time_ratio_paired_over_independent":
                    paired["median_setup_and_solve_s"] / independent["median_setup_and_solve_s"],
            })

    if source_hashes() != sources:
        raise RuntimeError("benchmark source changed during measurement")
    return {
        "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "sources_sha256": sources, "platform": platform.platform(), "machine": platform.machine(),
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "blas_backends": {lib.__name__: lib.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"]
                          for lib in (np, scipy)},
        "thread_settings": {key: os.environ[key] for key in THREAD_LIMITS}, "source_dtype": "float64",
        "max_sweeps": MAX_SWEEPS, "sweep_repeats": SWEEP_REPEATS, "solve_repeats": SOLVE_REPEATS,
        "sweep_clock": "One sweep from the prior, followed by evaluation of its variational energy.",
        "full_clock": "Fresh model construction, inference, convergence checks and result assembly.",
        "references": {"2": "Independent dense nine-path joint Gaussian observations.",
                       "15": reference_source, "150": None},
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exact-archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    # Set BLAS controls before either numerical library can initialize its pools.
    for name in THREAD_LIMITS:
        os.environ[name] = "1"
    result = run(args.exact_archive)
    payload = json.dumps(result, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload + "\n")


if __name__ == "__main__":
    main()
