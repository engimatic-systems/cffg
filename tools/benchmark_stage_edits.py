"""Measure reuse of the native scheduled factor kernels through 20 edits."""

import argparse
import gc
import json
from pathlib import Path

import jax
import numpy as np

from benchmark_ordinary_iteration import compile_log
from benchmark_wide_compiler import fixture, resident_bytes
from cffg import compile_template
from cffg.lifecycle import StateLifecycle
from cffg.schedule import build_schedule
from wide_graph_fixture import blocks, edit_sequence
from cffg.schedule_program import make_propagate


def stage(case, revision):
    template, arrays = fixture(case, revision)
    arena = compile_template(template, arrays=arrays)
    stages = build_schedule(arena).stages
    program = make_propagate(arena, stages, bucketed=True)
    lifecycle = StateLifecycle(arena)
    state = lifecycle.init_state(lifecycle.initial_parameters())
    with compile_log(jax) as events:
        *buffers, failure = jax.block_until_ready(program(
            state.messages, state.g_eta, state.g_lam, state.ef_eta, state.g_obs, state.g_mask,
            state.ef_obs, state.ef_mask, state.params,
        ))
    if not all(np.isfinite(buffer).all() for buffer in buffers) or int(failure.reason):
        raise RuntimeError("the schedule produced a nonfinite or failed factor update")
    return sum(e["phase"] == "XLA compilation" for e in events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("perception", "planning"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warm-revisions", type=int, nargs="+",
                        help="representative revision indices (0 is the initial graph)")
    args = parser.parse_args()
    jax.config.update("jax_platforms", "cpu")
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_enable_compilation_cache", False)
    profile = blocks()
    edits = list(edit_sequence(profile))
    warm_compiles = 0
    revisions = (profile, *edits)
    warm_indices = args.warm_revisions or ([0, 9] if args.case == "perception" else [0, 2])
    if any(index < 0 or index >= len(revisions) for index in warm_indices):
        parser.error("warm revision indices must be between 0 and 20")
    for index in dict.fromkeys(warm_indices):
        warm_compiles += stage(args.case, revisions[index])
        gc.collect()
    baseline = resident_bytes()
    records = []
    for i, revision in enumerate(edits, 1):
        count = stage(args.case, revision)
        gc.collect()
        records.append(
            dict(
                revision=i,
                compiles=count,
                resident_bytes=resident_bytes(),
            )
        )
    report = dict(
        case=args.case,
        warm_revisions=warm_indices,
        warm_compilations=warm_compiles,
        edits=records,
        net_rss_bytes=records[-1]["resident_bytes"] - baseline,
    )
    args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
