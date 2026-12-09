"""Measure one compiler workload per fresh process on CPU.

Example: uv run python tools/benchmark_wide_compiler.py planning --output plan.json
Use --edits for the 20 revisions in the same process. The cold interval
starts before compile_template and ends after synchronizing run and bfe.
"""

import argparse
import gc
import json
import logging
from math import prod
import os
from pathlib import Path
from unittest.mock import patch
from contextlib import nullcontext
from functools import partial
import resource
from statistics import median
import subprocess
import sys
from time import perf_counter

import jax
from jax.extend.core import Literal
import numpy as np

from benchmark_ordinary_iteration import compile_log
from wide_stage_loop import bucketed_loop, staged_loop
from wide_sparse_stages import sparse_loop
from wide_bucket_ledger import bucket_ledger
from wide_graph_fixture import blocks, edit_sequence, wide_window

from cffg import Engine, compile_template
from cffg.core.ir import BlobRef, FactorSpec, Template
from cffg.fixed_point import RootProgram
from cffg.models.rollout import build_rollout
from cffg.models.tmaze import build_tmaze


def fixture(case, profile):
    if case in ("perception", "planning"):
        return wide_window(profile, planning=case == "planning")
    if case == "tmaze":
        full, arrays = build_tmaze(steps=1)
        # Integrate the known start-state prior into the controlled transition.
        arrays["start"] = np.column_stack([transition @ arrays["d"] for transition in arrays["Bs"]])
        factors = {name: full.factors[name] for name in ("e1", "obs1", "goal1")}
        factors["start"] = FactorSpec("start", "matrix_cat", {"out": "zo1", "in": "u1"},
                                      param_blobs={"matrix": "start"})
    else:
        uniform = np.full(2, 0.5)
        full, arrays = build_rollout(
            "d1", steps=1, d=uniform, A=0.8 * np.eye(2) + 0.1, e=uniform,
            Bs=np.full((2, 2, 2), 0.5), c=uniform, gfe=False, epistemic_b=True,
        )
        arrays["Bc"] = np.broadcast_to(np.array([15., 1.])[:, None, None], (2, 2, 2))
        # Integrating the ordinary terminal sensor leaves the uniform goal on z.
        arrays["terminal"] = arrays["A"].T @ arrays["c"]
        factors = {name: full.factors[name] for name in ("prior", "e1", "tm1")}
        factors["terminal"] = FactorSpec("terminal", "categorical", {"out": "zm1"},
                                         param_blobs={"statistic": "terminal"})
    variables = {v: full.variables[v] for factor in factors.values() for v in factor.edges.values()}
    paths = {path for factor in factors.values() for path in factor.param_blobs.values()}
    tiny = Template(case, variables=variables, factors=factors, constraints=list(full.constraints),
                    blobs={p: BlobRef(p, p + ".npy") for p in sorted(paths)})
    return tiny, {p: arrays[p] for p in sorted(paths)}


def resident_bytes():
    rows = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True)
    return int(rows.strip()) * 1024


def saved_linearization_bytes(program, coordinates, scales, context):
    """Logical AD residuals, excluding original arguments and compile-time constants."""
    def tape(point, scale, current_context):
        _, linear = jax.linearize(lambda y: program.residual(y, current_context) / scale, point)
        return jax.tree.leaves(linear)

    traced = jax.make_jaxpr(tape)(coordinates, scales, context).jaxpr
    seen = {id(v) for v in (*traced.invars, *traced.constvars)}
    total = 0
    for v in traced.outvars:
        if id(v) not in seen and not isinstance(v, Literal):
            seen.add(id(v))
            total += prod(v.aval.shape) * v.aval.dtype.itemsize
    return total


def measure_trust_workspace(engine, state):
    """Inspect the executable invoked for a real Steihaug step at this shape."""
    original = engine._outer_kernel_plan
    report = dict(mutable_message_bytes=state.messages.nbytes,
                  forward_state_bytes=sum(a.nbytes for a in jax.tree.leaves(state)),
                  trust_calls=0)

    def plan(chart, active_state, hard_blocks):
        value = original(chart, active_state, hard_blocks)
        program = RootProgram(chart, engine._iter_step, engine._reconstruct,
                              tuple((i, j) for i, j, _ in hard_blocks))

        def trust(*operands):
            if "logical_ad_residual_bytes" not in report:
                report["logical_ad_residual_bytes"] = saved_linearization_bytes(
                    program, operands[0], operands[1], operands[-1])
            compiled = value.trust.lower(*operands).compile()
            stats = compiled.memory_analysis()
            report.update(argument_bytes=stats.argument_size_in_bytes,
                          output_bytes=stats.output_size_in_bytes,
                          alias_bytes=stats.alias_size_in_bytes,
                          temporary_bytes=stats.temp_size_in_bytes)
            report["trust_calls"] += 1
            return compiled(*operands)

        return value._replace(trust=trust)

    engine._outer_kernel_plan = plan
    return report


def measure(args, profile):
    template, arrays = fixture(args.case, profile)
    bindings = {p.name: 0 for p in template.ports.values() if p.role.value == "data"}
    with compile_log(jax) as events:
        start = perf_counter()
        experiments = {"sparse": sparse_loop, "bucketed": bucketed_loop,
                       "loop": partial(staged_loop, checkpoint=False),
                       "checkpointed": partial(staged_loop, checkpoint=True)}
        schedule = nullcontext()
        if args.stages in experiments:
            schedule = patch("cffg.schedule_program.make_propagate", experiments[args.stages])
        ledger = patch("cffg.engine._make_bfe", bucket_ledger) if args.packed_ledger else nullcontext()
        with schedule, ledger:
            engine = Engine(compile_template(template, arrays=arrays), cut_observed_data=args.cut_observed_data,
                            bucket_policy="auto" if args.stages == "auto" else "none")
        state = engine.bind_data(engine.init_state(), bindings)
        memory = measure_trust_workspace(engine, state) if args.trust_memory else None
        built = perf_counter()
        solve_options = dict(outer_solver=args.solver)
        if args.gradient:
            solve_options["compute_root_gradient"] = True

        def run():
            started_solve = perf_counter()
            result = engine.run(state, args.budget, tol=args.tol, **solve_options)
            jax.block_until_ready(result.state.messages)
            solve_seconds = perf_counter() - started_solve
            energy = float(jax.block_until_ready(engine.bfe(result.state)))
            return result, energy, solve_seconds

        start_run_events = len(events)
        result, energy, first_solve_seconds = run()
        end = perf_counter()
        solve_compilations = [e for e in events[start_run_events:] if e["phase"] == "XLA compilation"]
        run_compiles = len(solve_compilations)
    samples = []
    if result.status.value == "converged":
        for _ in range(args.warm):
            then = perf_counter()
            warm, value, _ = run()
            samples.append(perf_counter() - then)
            if warm.status != result.status or value != energy:
                raise RuntimeError("warm run changed the status or free energy")
    record = dict(
        stages=len(engine.schedule.stages), prime_stages=len(engine.schedule.prime_stages),
        schedule=engine.schedule_for(state).kind, selected_stages=len(engine.schedule_for(state).stages),
        gfe_nodes=sum(len(g.members) for g in engine.arena.gfe_groups),
        status=result.status.value, termination=result.termination_reason.value,
        iterations=result.iterations, accepted=result.accepted_steps, rejected=result.rejected_steps,
        linear_iterations=result.linear_iterations, solver_compilations=result.solver_compilations,
        first_solve_seconds=first_solve_seconds,
        build_seconds=built - start, cold_seconds=end - start, warm_seconds=samples,
        warm_median_seconds=median(samples) if samples else None,
        energy=energy if np.isfinite(energy) else str(energy),
        run_bfe_xla_compilations=run_compiles,
        xla_compilations=sum(e["phase"] == "XLA compilation" for e in events),
    )
    for name in ("outer_residual", "outer_merit", "outer_gradient_norm"):
        value = getattr(result, name)
        record[name] = value if value is None or np.isfinite(value) else str(value)
    if args.edits:
        record["build_compile_targets"] = [e["target"] for e in events[:start_run_events]
                                           if e["phase"] == "XLA compilation"]
        record["run_bfe_compile_targets"] = [e["target"] for e in solve_compilations]
    if memory is not None:
        if not memory["trust_calls"]:
            raise RuntimeError("the run never entered a trust-region step; reduce --budget")
        record["trust_memory"] = memory
    if args.case == "planning":
        edges = [template.factors[name + "/habit"].edges["out"] for name in ("move", "probe")]
        record["actions"] = {k: np.asarray(v).tolist() for k, v in
                             engine.marginals(result.state, edges=edges).items()}
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("perception", "planning", "tmaze", "d1"))
    parser.add_argument("--blocks", type=int, default=51)
    parser.add_argument("--warm", type=int, default=3)
    parser.add_argument("--solver", choices=("auto", "picard", "trust_region"), default="auto")
    parser.add_argument("--cut-observed-data", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--budget", type=int, default=200)
    parser.add_argument("--tol", type=float, default=1e-9)
    parser.add_argument("--packed-ledger", action="store_true", help="use the bucketed fixture ledger")
    parser.add_argument("--edits", action="store_true")
    parser.add_argument("--warm-revisions", type=int, nargs="+", default=[],
                        help="warm representative bucket signatures before measuring edits (0 is the base)")
    parser.add_argument("--stages", choices=("auto", "unrolled", "loop", "checkpointed", "bucketed", "sparse"), default="auto")
    parser.add_argument("--trust-memory", action="store_true", help="measure XLA buffers during an actual fallback")
    parser.add_argument("--gradient", action="store_true", help="request exact root diagnostics on supporting versions")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.edits and args.case not in ("perception", "planning"):
        parser.error("--edits requires a wide model")
    if args.warm_revisions and (not args.edits or any(i < 0 or i > 20 for i in args.warm_revisions)):
        parser.error("--warm-revisions requires --edits and revision numbers from 0 through 20")
    if not np.isfinite(args.tol) or args.tol < 0:
        parser.error("--tol must be finite and nonnegative")
    if args.warm < 0 or args.budget < 1:
        parser.error("--warm must be nonnegative and --budget positive")
    jax.config.update("jax_platforms", "cpu")
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_enable_compilation_cache", False)
    logging.getLogger("jax").propagate = False
    profile = blocks(args.blocks)
    records = []
    report = dict(case=args.case, packed_ledger=args.packed_ledger, stage_execution=args.stages, blocks=args.blocks, solver=args.solver, budget=args.budget,
                  jax=jax.__version__, tol=args.tol, revisions=records)
    revisions = (profile, *(edit_sequence(profile) if args.edits else ()))
    if args.warm_revisions:
        report["warmup"] = []
        for index in dict.fromkeys(args.warm_revisions):
            example = measure(args, revisions[index])
            report["warmup"].append(dict(revision=index, compiles=example["run_bfe_xla_compilations"],
                                         targets=example["run_bfe_compile_targets"]))
            gc.collect()
    for revision in revisions:
        record = measure(args, revision)
        gc.collect()
        record["resident_bytes"] = resident_bytes()
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        record["process_peak_bytes"] = peak * (1 if sys.platform == "darwin" else 1024)
        records.append(record)
        report["rss_drift_bytes"] = record["resident_bytes"] - records[0]["resident_bytes"]
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
