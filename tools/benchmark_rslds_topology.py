"""Run the preregistered paired rSLDS topology benchmark in fresh CPU processes.

Use --output with an empty directory and --nascar-source with the pinned nascar.py.
The parent records a receipt for every attempted cell, including timeouts and exceptions.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import resource
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = Path(__file__).with_name("rslds_topology_protocol.json")
CONFIG = json.loads(PROTOCOL.read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def dataset(family, k, seed, source):
    import numpy as np

    steps = CONFIG["train_steps"] + CONFIG["test_steps"]
    if family == "nascar":
        if k != 4 or sha(source) != CONFIG["nascar_file_sha256"]:
            raise ValueError("NASCAR scoring requires the registered K=4 generator")
        spec = importlib.util.spec_from_file_location("benchmark_nascar_source", source)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        _, data = module.canonical_problem(steps, seed, CONFIG["observation_dimension"])
        return data.observations, data.states, data.regimes

    if family != "matched":
        raise ValueError("unknown generating family")
    rng = np.random.default_rng(seed)
    angles = 2 * np.pi * np.arange(k) / k
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    z = np.empty(steps, dtype=np.int64)
    x = np.empty((steps, 2))
    z[0] = rng.integers(k)
    x[0] = rng.normal(size=2)
    for t in range(1, steps):
        probability = 1 + 0.65 * np.tanh(directions @ x[t - 1])
        z[t] = rng.choice(k, p=probability / probability.sum())
        x[t] = 0.65 * x[t - 1] + 0.55 * directions[z[t]] + rng.normal(0, 0.2, 2)
    emission = np.array([[1.0, 0.2], [-0.1, 1.0], [0.5, 0.7]])
    y = x @ emission.T + rng.normal(0, 0.15, (steps, 3))
    return y, x, z


def leaf_layout(tree):
    """Return point intercepts for uniform leaves and the labeled path depths."""
    import numpy as np

    sizes = {i: 1 for i in range(tree.cardinality)}
    offsets = np.empty(len(tree.gates))
    for i, gate in reversed(list(enumerate(tree.gates))):
        left, right = sizes[gate.accept], sizes[gate.reject]
        offsets[i] = np.log(left / right)
        sizes[gate.name] = left + right

    depths = {tree.gates[0].name: 0}
    for gate in tree.gates:
        depths[gate.accept] = depths[gate.reject] = depths[gate.name] + 1
    return offsets, [depths[i] for i in range(tree.cardinality)]


def named_digest(arrays):
    import numpy as np

    digest = hashlib.sha256()
    for name, value in sorted(arrays.items()):
        x = np.ascontiguousarray(value)
        digest.update(json.dumps([name, x.shape, x.dtype.str]).encode())
        digest.update(x.tobytes())
    return digest.hexdigest()


def run_cell(family, k, seed, arm, source):
    import jax
    import jaxlib
    import numpy as np
    import scipy

    from cffg.core.recurrence_tree import RecurrenceOwners, RecurrenceTree
    from cffg.models.rslds_fit import fit_rslds, vague_rslds_fit_priors
    from cffg.models.rslds_init import PCAARHMMInitializer
    from rslds_topology_scores import (
        calibration_metrics,
        score_suffix,
        transition_log_probabilities,
    )

    if not jax.config.x64_enabled or jax.default_backend() != "cpu":
        raise ValueError("registered computation requires CPU float64")
    y, x, z = dataset(family, k, seed, source)
    train = CONFIG["train_steps"]
    d = CONFIG["latent_dimension"]
    tree = (
        RecurrenceTree.balanced if arm == "balanced" else RecurrenceTree.decision_list
    )(k)
    owners = RecurrenceOwners.source_tied(k)
    layout = dict(recurrence_tree=tree, recurrence_owners=owners)
    offsets, depths = leaf_layout(tree)
    priors = vague_rslds_fit_priors(
        k, d, y.shape[1], recurrence_strength=CONFIG["recurrence_strength"], **layout
    )
    eta = np.zeros_like(priors.recurrence.eta)
    eta[:, -1] = offsets * CONFIG["recurrence_strength"]
    priors = replace(priors, recurrence=replace(priors.recurrence, eta=eta))
    initializer = PCAARHMMInitializer()

    def initialize(observations, **kwargs):
        values = initializer(observations, **kwargs)
        return replace(
            values,
            recurrence_offsets=offsets.copy(),
            initial_regime_probability=np.full(k, 1.0 / k),
        )

    compile_events = []

    def record(event, duration, **metadata):
        if event == "/jax/core/compile/backend_compile_duration":
            compile_events.append(duration)

    jax.monitoring.register_event_duration_secs_listener(record)
    begin = time.perf_counter()
    fit = fit_rslds(
        y[:train],
        regimes=k,
        latent_dimension=d,
        initializer=initialize,
        priors=priors,
        max_outer_iterations=CONFIG["outer_budget"],
        max_inner_iterations=CONFIG["inner_budget"],
        outer_tolerance=CONFIG["outer_tol"],
        inner_tolerance=CONFIG["inner_tol"],
        damp=CONFIG["damping"],
        max_inner_retries=CONFIG["inner_retries"],
        key=jax.random.key(seed + CONFIG["initializer_seed_offset"]),
        **layout,
    )
    jax.block_until_ready(fit.state)
    fit_s = time.perf_counter() - begin
    backend_s = sum(compile_events)
    init = fit.initialization.arrays()
    probs = transition_log_probabilities(
        np.zeros((k, d)),
        np.arange(k),
        init["recurrence_weights"],
        init["recurrence_offsets"],
        tree,
        owners,
    )
    if np.any(init["recurrence_weights"] != 0) or not np.allclose(
        np.exp(probs), 1.0 / k, rtol=1e-12, atol=0
    ):
        raise ValueError(
            "starting transition distribution differs from registered uniform leaves"
        )
    shared_initial = {
        name: value for name, value in init.items() if name != "recurrence_offsets"
    }
    attempts = [a for phase in fit.phases for a in phase.attempts]
    posterior = fit.learnables.params
    prior = fit.learnables.initial_params

    def numeric_bytes(blocks):
        return sum(
            np.asarray(x).nbytes for values in blocks.values() for x in values.values()
        )

    free_scalars = (
        k
        - 1
        + k * (d * (d + 1) + d * (d + 1) // 2)
        + owners.count * (d + 1)
        + y.shape[1] * (d + 1)
        + y.shape[1] * (y.shape[1] + 1) // 2
    )
    row = dict(
        family=family,
        k=k,
        seed=seed,
        arm=arm,
        runtime=dict(
            jax=jax.__version__,
            jaxlib=jaxlib.__version__,
            numpy=np.__version__,
            scipy=scipy.__version__,
            backend=jax.default_backend(),
        ),
        data_sha256=named_digest(dict(obs=y, states=x, regimes=z)),
        initial_shared_sha256=named_digest(shared_initial),
        gates=len(tree.gates),
        owner_count=owners.count,
        initialization_uniform_max_error=float(np.max(np.abs(np.exp(probs) - 1 / k))),
        recurrence_free_scalars=owners.count * (d + 1),
        total_free_scalars=free_scalars,
        max_path_depth=max(depths),
        mean_path_depth=float(np.mean(depths)),
        fit_s=fit_s,
        native_phase_s=fit.timings,
        backend_compile_s=backend_s,
        compile_events=len(compile_events),
        peak_fit_rss_bytes=peak_bytes(),
        parameter_bytes=sum(a.nbytes for a in fit.parameters.values()),
        prior_bytes=numeric_bytes(prior),
        posterior_bytes=numeric_bytes(posterior),
        outer_status=fit.status.value,
        inner_status=fit.inner_status.value,
        outer_iterations=fit.iterations,
        updates=sum(p.coordinate_replaced for p in fit.phases),
        terminal_status=fit.last_inference.status.value if fit.last_inference else None,
        error=fit.error,
        inner_iterations=sum(a.iterations for a in attempts),
        attempts=[
            dict(
                status=a.status.value,
                recurrence_status=a.recurrence_status.value,
                iterations=a.iterations,
            )
            for a in attempts
        ],
        train_occupancy=np.bincount(z[:train], minlength=k).tolist(),
        terminal_bfe=fit.free_energies[-1]
        if fit.free_energies and np.isfinite(fit.free_energies[-1])
        else None,
    )
    row["score"] = None
    if (
        row["outer_status"] in {"budget_exhausted", "converged"}
        and row["terminal_status"] == "converged"
        and row["inner_status"] == "converged"
        and row["updates"]
        and row["terminal_bfe"] is not None
    ):
        try:
            gaussian = fit.engine.gaussian_marginals(fit.state)
            discrete = fit.engine.marginals(fit.state)
            means = np.stack([gaussian[f"x{t}"][0] for t in range(train)])
            modes = np.stack([discrete[f"z{t}"] for t in range(train)])
            parameters = dict(
                fit.parameters,
                initial_state_mean=init["initial_state_mean"],
                initial_state_covariance=init["initial_state_covariance"],
            )
            prediction = score_suffix(
                parameters,
                tree,
                owners,
                y,
                train_steps=train,
                particles=CONFIG["particles"],
                seeds=CONFIG["particle_seeds"],
            )
            filtered_means = np.asarray(prediction.pop("filtered_state_mean"))
            filtered_modes = np.asarray(prediction.pop("filtered_regime_probability"))
            recovery = calibration_metrics(
                means,
                modes,
                x[:train],
                z[:train],
                filtered_means,
                filtered_modes,
                x[train:],
                z[train:],
            )
            row["score"] = dict(prediction=prediction, recovery=recovery)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
            row["scoring_error"] = str(error)
    row["peak_process_rss_bytes"] = peak_bytes()
    return row


def peak_bytes():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


def grid():
    seeds = CONFIG["data_seeds"]
    # Balance order while testing the smallest and largest sizes before committing resources.
    cells = []
    for j, k in enumerate((4, 32)):
        for arm in CONFIG["arms"][:: 1 if j == 0 else -1]:
            cells.append(("matched", k, seeds[0], arm))
    for family, sizes in (
        ("matched", CONFIG["fitted_and_generating_k"]),
        ("nascar", (4,)),
    ):
        for i, k in enumerate(sizes):
            for j, seed in enumerate(seeds):
                for arm in CONFIG["arms"][:: 1 if (i + j) % 2 == 0 else -1]:
                    candidate = (family, k, seed, arm)
                    if candidate not in cells:
                        cells.append(candidate)
    return cells


def paired_summary(rows, cells):
    """Equal-seed differences require both scores on every registered seed in a stratum."""
    indexed = {(r["family"], r["k"], r["seed"], r["arm"]): r for r in rows}
    summaries = []
    for family, k in dict.fromkeys((f, k) for f, k, _, _ in cells):
        timings = []
        effects = []
        for seed in CONFIG["data_seeds"]:
            pair = [indexed.get((family, k, seed, arm)) for arm in CONFIG["arms"]]
            if any(r is None or r.get("process_result") != "returned" for r in pair):
                continue
            baseline, balanced = pair
            timings.append([baseline["fit_s"], balanced["fit_s"]])
            if any(r["score"] is None for r in pair):
                continue
            left, right = (r["score"] for r in pair)
            effects.append(
                dict(
                    seed=seed,
                    both_outer_converged=all(
                        r["outer_status"] == "converged" for r in pair
                    ),
                    nats_per_observation=right["prediction"]["mean_log_likelihood"]
                    - left["prediction"]["mean_log_likelihood"],
                    latent_rmse=right["recovery"]["latent_rmse"]
                    - left["recovery"]["latent_rmse"],
                    regime_accuracy=right["recovery"]["regime_accuracy"]
                    - left["recovery"]["regime_accuracy"],
                )
            )
        complete = len(effects) == len(CONFIG["data_seeds"])
        delta = (
            {
                key: sum(r[key] for r in effects) / len(effects)
                for key in ("nats_per_observation", "latent_rmse", "regime_accuracy")
            }
            if complete
            else None
        )
        summaries.append(
            dict(
                family=family,
                k=k,
                registered_pairs=len(CONFIG["data_seeds"]),
                timed_pairs=len(timings),
                scored_pairs=len(effects),
                balanced_minus_list=delta,
                per_seed=effects,
                balanced_over_list_fit_s=(
                    sum(x[1] for x in timings) / sum(x[0] for x in timings)
                    if len(timings) == len(CONFIG["data_seeds"])
                    else None
                ),
            )
        )
    return summaries


def campaign(output, source):
    if output.exists() and any(output.iterdir()):
        raise ValueError("output directory must be empty")
    if sha(source) != CONFIG["nascar_file_sha256"]:
        raise ValueError("incorrect NASCAR source")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("commit measurement sources before starting")
    output.mkdir(parents=True, exist_ok=True)
    protocol = CONFIG
    cells = grid()
    paths = [
        Path(__file__),
        PROTOCOL,
        Path(__file__).with_name("rslds_topology_scores.py"),
        ROOT / "uv.lock",
    ]
    manifest = dict(
        head=git("rev-parse", "HEAD"),
        platform=platform.platform(),
        cpu=platform.processor(),
        machine=platform.machine(),
        hardware_model=(
            subprocess.check_output(["sysctl", "-n", "hw.model"], text=True).strip()
            if sys.platform == "darwin"
            else platform.machine()
        ),
        python=sys.version,
        source_sha256={p.name: sha(p) for p in paths},
        nascar_sha256=sha(source),
        protocol=protocol,
        grid=cells,
        command=sys.argv,
    )
    write(output / "manifest.json", manifest)
    env = dict(
        os.environ,
        JAX_ENABLE_X64="1",
        JAX_PLATFORMS="cpu",
        JAX_ENABLE_COMPILATION_CACHE="false",
    )
    rows = []
    elapsed = 0.0
    stop = None
    for cell in cells:
        family, k, seed, arm = cell
        stem = f"{family}-{k}-{seed}-{arm}"
        path = output / f"{stem}.json"
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--cell",
            *map(str, cell),
            "--output",
            str(path),
            "--nascar-source",
            str(source),
        ]
        started = time.monotonic()
        cap = min(90.0, 720.0 - elapsed)
        if cap <= 0:
            stop = "total worker allowance reached"
            break
        with (output / f"{stem}.log").open("w") as log:
            try:
                run = subprocess.run(
                    cmd, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=cap
                )
                result = (
                    "returned"
                    if run.returncode == 0
                    else f"process_exit_{run.returncode}"
                )
            except subprocess.TimeoutExpired:
                result = "timeout"
        wall = time.monotonic() - started
        elapsed += wall
        row = (
            json.loads(path.read_text())
            if result == "returned"
            else dict(family=family, k=k, seed=seed, arm=arm)
        )
        row.update(process_result=result, worker_s=wall)
        write(path, row)
        rows.append(row)
        print(f"{stem} {result} {wall:.2f}s", flush=True)
        if result == "timeout":
            stop = f"{stem} exceeded its worker time allowance"
            break
        if result != "returned":
            stop = f"{stem} could not produce a valid receipt"
            break
        siblings = [
            r
            for r in rows[:-1]
            if (r["family"], r["k"], r["seed"]) == (family, k, seed)
        ]
        if siblings:
            for key in (
                "data_sha256",
                "initial_shared_sha256",
                "owner_count",
                "total_free_scalars",
            ):
                if siblings[0][key] != row[key]:
                    stop = f"unpaired {key} for {stem}"
                    break
        if stop:
            break
        if len(rows) == 4 and len(cells) * elapsed / 4 > 720:
            stop = f"four-cell projected total {len(cells) * elapsed / 4:.1f}s exceeds 720s"
            break
    write(
        output / "campaign.json",
        dict(
            status="stopped" if stop else "complete",
            reason=stop,
            attempted=len(rows),
            registered=len(cells),
            paired=paired_summary(rows, cells),
            worker_seconds=elapsed,
            receipts={
                f"{r['family']}-{r['k']}-{r['seed']}-{r['arm']}": sha(
                    output / f"{r['family']}-{r['k']}-{r['seed']}-{r['arm']}.json"
                )
                for r in rows
            },
        ),
    )
    print(
        json.dumps(
            json.loads((output / "campaign.json").read_text()) | {"receipts": len(rows)}
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--nascar-source", type=Path, required=True)
    parser.add_argument(
        "--cell",
        nargs=4,
        metavar=("FAMILY", "K", "SEED", "ARM"),
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()
    if args.cell:
        family, k, seed, arm = args.cell
        write(args.output, run_cell(family, int(k), int(seed), arm, args.nascar_source))
    else:
        campaign(args.output.resolve(), args.nascar_source.resolve())
