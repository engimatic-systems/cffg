"""Archived bounded CSTR windows and connected scalar-chain EP qualification."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import cstr_runtime_fixture as reactor
import jax
import numpy as np

from cffg import Engine, compile_template
from cffg.core import BlobRef, FactorSpec, MomentProjection, VariableSpec, moment_matching
from cffg.resource_analysis import state_storage
from cffg.runtime_types import RunStatus, _replace


def bounds(t, arrays, horizon):
    for i in range(reactor.PAST, reactor.PAST + horizon):
        incoming, outlet, leaf = f"s{i}c", f"input{i}", f"bounded{i}"
        for name in (outlet, leaf):
            t.variables[name] = VariableSpec(name, dim=4)
        t.factors[f"tr{i+1}"].edges["in"] = outlet
        fork = f"fork{i}"
        t.factors[fork] = FactorSpec(fork, "equality", {"a": incoming, "b": outlet, "c": leaf})
        name = f"bound{i}"
        t.factors[name] = FactorSpec(name, "gaussian_interval", {"in": leaf},
                                     param_blobs={"bounds": "box"}, interval_coordinate=3)
        t.constraints.append(moment_matching(name, "in", MomentProjection.GAUSSIAN))
    arrays["box"] = np.array([-1., 1.])
    t.blobs["box"] = BlobRef("box", "box.npy")


def freeze(template, arrays, candidate):
    """Use each archived filtered chart, before applying downstream limits."""
    from benchmark_cstr_chain import linearize

    theta = arrays.pop("theta")
    del template.blobs["theta"]
    template.constraints.clear()
    for i, site in enumerate(candidate["messages"][:-1]):
        eta, precision = (np.add(site["pred"][j], site["obs"][j]) for j in (0, 1))
        point = np.linalg.solve(precision, eta)
        matrix, value = linearize(point, theta)
        for key, v in [(f"A{i}", matrix), (f"b{i}", value - matrix @ point)]:
            arrays[key] = np.asarray(v)
            template.blobs[key] = BlobRef(key, key + ".npy")
        name = f"tr{i+1}"
        node = template.factors[name]
        template.factors[name] = replace(
            node, function=None, type="gaussian_linear",
            param_blobs={"matrix": f"A{i}", "offset": f"b{i}", "cov": node.param_blobs["cov"]},
        )


def execute(t, arrays, data, tol, *, schedule="auto", continuation=False, budget=reactor.BUDGET):
    start = perf_counter()
    engine = Engine(compile_template(t, arrays=arrays), schedule=schedule)
    state = engine.bind_data(engine.init_state(), data)
    stages = []
    total_budget = budget
    if continuation:
        # Keep the terminal parameters intact. Only messages cross the stage boundary.
        for width in (4., 2., 1.5, 1.25, 1.125):
            values = dict(arrays, box=arrays["box"] * width)
            params = Engine(compile_template(t, arrays=values)).init_state().params
            step = engine.run(_replace(state, params=params), budget, tol=tol)
            state = _replace(step.require_converged(), params=state.params)
            budget -= step.iterations
            stages.append(dict(width=width, iterations=step.iterations, energy=step.free_energies[-1]))
    result = engine.run(state, budget, tol=tol)
    jax.block_until_ready(result.state)
    elapsed = perf_counter() - start
    info = dict(status=result.status.value, iterations=total_budget - budget + result.iterations,
                stages=stages, seconds=elapsed,
                reason=result.termination_reason.value, dtype=str(state.g_eta.dtype),
                state_bytes=state_storage(state)["state_bytes"],
                schedule=engine.schedule.kind, residual=float(result.residual),
                outer_residual=float(result.outer_residual),
                energy=float(result.free_energies[-1]) if result.free_energies else None)
    if result.failure:
        info["failure"] = str(result.failure)
    return engine, result, info


def window(record, horizon, mode, dtype, tol, schedule="auto", *, continuation=False,
           budget=reactor.BUDGET):
    if mode == "frozen" and horizon != reactor.HORIZON:
        raise ValueError("Archived per-transition charts cover the full H15 horizon")
    if continuation and mode != "frozen":
        raise ValueError("Continuation is a frozen-model comparison")
    t, arrays = reactor.model(horizon=horizon)
    if mode == "frozen":
        with jax.enable_x64(True):
            freeze(t, arrays, record["candidate"])
    if mode != "raw":
        bounds(t, arrays, horizon)
    data = {key: None if record["data"][key] is None else np.asarray(record["data"][key], dtype=dtype)
            for key in t.ports}
    arrays = {k: np.asarray(v, dtype=dtype) for k, v in arrays.items()}
    engine, result, info = execute(t, arrays, data, tol, schedule=schedule,
                                   continuation=continuation, budget=budget)
    info.update(mode=mode, horizon=horizon, tolerance=tol)
    if result.status is RunStatus.CONVERGED:
        names = [f"s{i}" for i in range(reactor.PAST + horizon + 1)]
        marginals = engine.gaussian_marginals(result.state, names)
        mean = np.stack([marginals[n][0] for n in names])
        command = mean[reactor.PAST, 3]
        if mode == "raw":
            info.update(command=float(command), clipped=float(np.clip(command, -1., 1.)))
        else:
            applied, = engine.interval_command(result, "s4c", (3,))
            if not np.isfinite(applied) or not -1 <= applied <= 1:
                raise ArithmeticError("unresolved interval command")
            info.update(command=float(applied), commands=mean[4:-1, 3].tolist(),
                        kelvin=298.5 + 3.5 * float(applied))
            if mode == "frozen":
                stats = engine.kernel_readouts(result.state)
                info["sites"] = [float(stats[f"bound{i}"]["site_precision"][3, 3])
                                 for i in range(4, 4 + horizon)]
        info["mean"] = mean.tolist()
        info["cov"] = [marginals[n][1].tolist() for n in names]
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--horizon", type=int, default=15)
    parser.add_argument("--continuation", action="store_true")
    parser.add_argument("--budget", type=int, default=reactor.BUDGET)
    parser.add_argument("--mode", choices=["raw", "frozen", "adaptive"], default="adaptive")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--schedule", choices=["auto", "flood"], default="auto")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dtype = np.dtype(args.dtype)
    with jax.enable_x64(dtype == np.float64):
        info = window(json.loads(args.archive.read_bytes()), args.horizon, args.mode,
                      dtype, args.tol, args.schedule, continuation=args.continuation, budget=args.budget)
    print({k: v for k, v in info.items() if k not in ("mean", "cov", "commands")}, flush=True)
    for key in ("energy", "residual", "outer_residual"):
        if info[key] is not None and not np.isfinite(info[key]):
            info[key] = None
    args.output.write_text(json.dumps(info, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
