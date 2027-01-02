"""One experiment per fresh process. Results are pinned to its input bundle and tape."""

from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import resource
import sys
import time

import jax
import numpy as np

from cffg import Engine, compile_template
from cffg.vm.iteration_tolerance import resolve_hardening
from cffg.core.gaussian_agent import GaussianPlanSpec, HybridPlanSpec
from .observations import contract, portable_observations, random_observations, validate_tape
from .jobs import write
from .models import Document, json_bytes


def finite(value):
    return float(value) if np.isfinite(value) else None


def interval_summary(engine, spec, result):
    """Use the same converged readout as a rolling proposal at this revision."""
    if not engine.has_interval_sites:
        return {}
    summary = {"approximation": "Gaussian interval EP"}
    if isinstance(spec, GaussianPlanSpec):
        action = engine.interval_command(result, spec.action, spec.indices)
        summary["action"] = action.tolist() if np.isfinite(action).all() else None
    elif isinstance(spec, HybridPlanSpec):
        summary["action"] = None
        if result.status.value == "converged" and result.free_energies and np.isfinite(result.free_energies[-1]):
            q = np.asarray(engine.marginals(result.state, [spec.action])[spec.action])
            if np.isfinite(q).all() and (q >= 0).all() and q.sum() > 0:
                summary["action"] = int(q.argmax())
    return summary


def hybrid_plan(engine, state, spec):
    """Run the explicit chain solver. Failed solves have no recommendation."""
    from cffg.vm.hybrid_goal_planning import PathLimitExceeded, chain_dispatch

    mode = spec.get("mode", "auto")
    try:
        plan = engine.plan_hybrid(
            state, mode=mode, max_paths=spec.get("max_paths"),
            max_sweeps=spec.get("max_sweeps"), clique_width=spec.get("clique_width", 2),
        )
    except (ValueError, ArithmeticError) as exc:
        status = ("budget_exhausted" if isinstance(exc, PathLimitExceeded) else
                  "diverged" if isinstance(exc, ArithmeticError) else "unsupported")
        return {"status": status, "mode": mode, "reason": str(exc), "action": None}
    exact = plan.mode == "exact"
    trace = [finite(x) for x in getattr(plan, "trace", ())]
    status = "converged" if exact else plan.status.value
    laws = plan.action_probabilities
    if (not np.isfinite(plan.free_energy) or None in trace or not laws or any(
            not np.isfinite(q).all() or np.any(q < 0) or not np.isclose(q.sum(), 1.)
            for q in laws.values())):
        return {"status": "diverged", "mode": plan.mode, "action": None,
                "reason": "Invalid planner objective or action law"}
    first = next(iter(laws))
    detail = {
        "status": status, "mode": plan.mode, "first_edge": first, "path_count": plan.path_count,
        "solver_dispatch": asdict(chain_dispatch(mode, plan)),
        "objective": "negative_log_evidence" if exact else "variational_free_energy",
        "score": float(plan.free_energy), "evidence_bound": "exact" if exact else "upper",
        "action_probabilities": {k: v.tolist() for k, v in laws.items()},
        "support": {k: np.isfinite(v).tolist() for k, v in plan.action_log_probabilities.items()},
        "action": int(laws[first].argmax()) if status == "converged" else None,
    }
    if exact:
        detail.update(log_evidence=float(plan.log_evidence))
    else:
        detail.update(iterations=plan.sweeps, clique_width=plan.clique_width, free_energies=trace)
    return detail


def work(folder):
    spec = json.loads((folder / "request.json").read_text())

    def emit(kind, **fields):
        event = {"type": kind, "time": time.time(), **fields}
        with (folder / "events.jsonl").open("ab") as stream:
            stream.write(json.dumps(event, allow_nan=False).encode() + b"\n")

    def finish(result):
        write(folder / "result.json", result)
        emit(
            "finish",
            **{
                k: v
                for k, v in result.items()
                if k not in ("source", "ground_truth", "observations", "beliefs")
            },
        )

    emit("phase", message="Loading model revision")
    durations = defaultdict(float)

    def timing(name, duration, **kw):
        if name.startswith("/jax/core/compile/"):
            durations[name.rsplit("/", 1)[-1]] += duration * 1000

    jax.monitoring.register_event_duration_secs_listener(timing)
    startup = (
        time.time() - float(os.getenv("CFFG_WORKER_STARTED", time.time()))
    ) * 1000
    start = time.perf_counter()
    doc = Document.load((folder / "model.cffgz").read_bytes())
    ports = contract(doc.template)
    kind = spec["kind"]
    if kind == "generate":
        from .simulator import generate

        emit("phase", message="Requesting simulator source")
        context = {"DATA_ports": ports}
        if spec.get("include_structure"):
            context["factors"] = {
                name: {
                    "type": f.type,
                    "edges": f.edges,
                    "parameter_roles": f.param_blobs,
                }
                for name, f in doc.template.factors.items()
            }
            context["parameters"] = {
                name: list(a.shape) for name, a in doc.arrays.items()
            }
        result = generate(spec["prompt"], context)
        result.update(
            source_sha256=sha256(result["source"].encode()).hexdigest(), contract=ports
        )
        finish(result)
        return
    engine = Engine(compile_template(doc.template, arrays=doc.arrays))
    state = engine.init_state()
    if (engine.has_interval_sites or kind == "plan_hybrid") and doc.learning is not None:
        from dataclasses import replace

        state = replace(state, params=doc.learning.write(engine, state.params))
    if engine.arena.mu3_groups:
        state, _ = engine.prepare_mu3(state, jax.random.key(spec["seed"]))
    setup = (time.perf_counter() - start) * 1000
    tape_file = folder / "tape.json"
    if kind == "simulate":
        from .simulator import simulate

        emit("phase", message="Generating observation tape in isolated NumPy worker")
        generated, image = simulate(
            spec["source"], spec["seed"], spec["steps"], spec["parameters"], spec["id"]
        )
        obs = generated["observations"]
    elif tape_file.exists():
        obs = json.loads(tape_file.read_text())["observations"]
    elif spec.get("observations") is not None:
        obs = spec["observations"]
    elif kind == "plan_hybrid":
        obs = dict.fromkeys(ports)
    else:
        obs = random_observations(ports, spec["seed"])
    readings = validate_tape(ports, obs, dtype=state.g_obs.dtype)
    state = engine.bind_data(state, readings)
    obs = portable_observations(ports, readings)
    tape = {"observations": obs}
    if kind == "simulate":
        tape["ground_truth"] = generated.get("ground_truth")
    write(tape_file, tape)
    provenance = {
        "tape_sha256": sha256(json_bytes({"observations": obs})).hexdigest(),
        "process_startup_ms": startup,
        "setup_ms": setup,
        "device": str(jax.devices()[0]),
        "jax": jax.__version__,
        "engine_revision": os.getenv(
            "CFFG_STUDIO_ENGINE_REVISION", "development checkout"
        ),
        "dtype": str(state.messages.dtype),
        "schedule": engine.schedule_for(state).kind,
        "seed": spec["seed"],
        "cache": "fresh process, persistent compilation cache disabled",
    }
    if kind == "simulate":
        finish(
            {
                **provenance,
                "observations": obs,
                "ground_truth": tape["ground_truth"],
                "image": image,
                "source_sha256": sha256(spec["source"].encode()).hexdigest(),
            }
        )
        return
    if kind == "plan_hybrid":
        emit("phase", message="Planning with the current Gaussian goals")
        finish({
            **provenance, **hybrid_plan(engine, state, spec),
            "revision": spec.get("revision"), "observations": obs,
            "bundle_sha256": sha256((folder / "model.cffgz").read_bytes()).hexdigest(),
        })
        return
    n = spec["iterations"]
    delta_edges = len(engine.arena.delta_pairs)
    hard = resolve_hardening(n, 0 if kind == "trace" else None, delta_edges > 0)
    provenance.update(harden_last=hard, delta_edges=delta_edges)
    emit("phase", message="Observations bound", **provenance)

    def evaluate(budget):
        tic = time.perf_counter()
        options = {}
        if spec.get("outer_solver", "auto") != "auto" or spec.get("fallback_solvers"):
            options.update(outer_solver=spec["outer_solver"],
                           fallback_solvers=tuple(spec.get("fallback_solvers", ())))
        res = engine.run(state, budget, tol=spec["tolerance"], harden_last=hard, **options)
        jax.block_until_ready(res.state)
        return res, (time.perf_counter() - tic) * 1000

    if kind == "trace":
        emit(
            "phase",
            message="Replaying increasing iteration budgets from the same initial state",
        )
        next_step = 0
        for i in range(1, n + 1):
            while True:
                ctrl = json.loads((folder / "control.json").read_text())
                if ctrl["mode"] == "run" or ctrl["steps"] > next_step:
                    next_step = (
                        next_step + 1 if ctrl["mode"] == "pause" else ctrl["steps"]
                    )
                    break
                time.sleep(0.12)
            result, elapsed = evaluate(i)
            # A run can skip undefined free energy on early sweeps. Query the final state directly.
            try:
                energy = finite(engine.bfe(result.state))
            except (ValueError, FloatingPointError):
                energy = None
            emit(
                "sweep",
                iteration=i,
                completed=result.iterations,
                free_energy=energy,
                delta=finite(result.message_deltas[-1])
                if result.message_deltas
                else None,
                residual=finite(result.residual),
                elapsed_ms=elapsed,
                status=result.status.value,
                **interval_summary(engine, doc.template.agent, result),
            )
            if result.status.value == "converged":
                if i < n:
                    result, _ = evaluate(n)
                break
        cold = None
        warm = []
    else:
        emit("phase", message="Measuring first execution")
        result, cold = evaluate(n)
        warm = []
        if kind == "profile":
            emit("measurement", message="First execution complete", cold_ms=cold)
            for _ in range(spec["repetitions"]):
                result, duration = evaluate(n)
                warm.append(duration)
                emit("measurement", message="Warm execution", elapsed_ms=duration)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )
    detail = {
        **provenance,
        "status": result.status.value,
        "iterations": result.iterations,
        "residual": finite(result.residual),
        "inner_status": result.inner_status.value,
        "message_deltas": [finite(x) for x in result.message_deltas],
        "free_energies": [finite(x) for x in result.free_energies],
        "cold_ms": cold,
        "warm_ms": warm,
        "peak_rss_bytes": rss,
        "platform": platform.platform(),
        "compilation_ms": dict(durations),
        "device_memory": jax.devices()[0].memory_stats(),
        "failure": asdict(result.failure) if getattr(result, "failure", None) else None,
    }
    detail.update(interval_summary(engine, doc.template.agent, result))
    if getattr(result, "support_witness", None) is not None:
        detail["support_witness"] = asdict(result.support_witness)
    if getattr(result, "solver_dispatch", None) is not None:
        detail["solver_dispatch"] = asdict(result.solver_dispatch)
    if kind == "trace":
        detail["trace_mode"] = "Independent budget replays from the same starting state"
    beliefs = {}
    for name, row in engine.marginals(result.state).items():
        beliefs[name] = [finite(x) for x in np.asarray(row).flat]
    for name, (mean, cov) in engine.gaussian_marginals(result.state).items():
        beliefs[name] = {
            "mean": [finite(x) for x in mean],
            "variance": [finite(x) for x in np.diag(cov)],
        }
    if kind == "profile":
        from cffg.vm.resource_analysis import executable_reports, state_storage

        detail["executables"] = executable_reports(engine, state)
        detail["storage"] = state_storage(state)
    for name, row in engine.ef_marginals(result.state).items():
        beliefs[name] = {
            "family": row.family,
            "parameters": [finite(x) for x in row.params],
            "mean": finite(row.mean),
            "proper": bool(row.proper),
        }
    for name, row in engine.dirichlet_marginals(result.state).items():

        def numeric(a):
            return np.vectorize(finite, otypes=[object])(np.asarray(a)).tolist()

        beliefs[name] = {
            "family": "dirichlet",
            "alpha": numeric(row.alpha),
            "mean": numeric(row.mean),
            "proper": bool(row.proper),
        }
    detail["beliefs"] = beliefs
    finish(detail)


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    try:
        work(directory)
    except Exception as e:
        with (directory / "events.jsonl").open("a") as stream:
            stream.write(
                json.dumps(
                    {
                        "type": "error",
                        "time": time.time(),
                        "message": str(e) or type(e).__name__,
                    }
                )
                + "\n"
            )
        raise
