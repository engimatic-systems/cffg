"""Measure reuse of the standalone packed BP stage executable through 20 edits."""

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
from cffg.execution.categorical_program import capacity, execute, factor_tables, sparse_stage_arrays


def stage(case, revision):
    template, arrays = fixture(case, revision)
    arena = compile_template(template, arrays=arrays)
    layout = factor_tables(arena, arena.log_params)
    physical, nstates, offsets = layout.physical, layout.message_capacity, layout.parameter_indices
    schedule = build_schedule(arena)
    tables, slots, ranks, widths = sparse_stage_arrays(arena, schedule.stages, layout)
    initial = np.asarray(StateLifecycle(arena).uniform_messages())
    messages = jax.device_put(np.pad(initial, (0, nstates - physical)))
    values = np.concatenate(
        [np.zeros(1, dtype=initial.dtype)]
        + [np.asarray(arena.log_params[key]).reshape(-1)[idx] for key, idx in offsets]
    )
    values = jax.device_put(np.pad(values, (0, capacity(len(values)) - len(values))))
    signature = tuple(x.shape for x in tables), tuple(x.shape for x in jax.tree.leaves(slots)), ranks.shape, widths, values.shape
    with compile_log(jax) as events:
        output, failure = jax.block_until_ready(
            execute(messages, tables, values, slots, ranks, widths)
        )
    if not np.isfinite(np.asarray(output)).all() or int(failure.reason):
        raise RuntimeError("the stage produced a nonfinite or failed factor update")
    return signature, sum(e["phase"] == "XLA compilation" for e in events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("perception", "planning"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    jax.config.update("jax_platforms", "cpu")
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_enable_compilation_cache", False)
    profile = blocks()
    edits = list(edit_sequence(profile))
    signatures = set()
    warm_compiles = 0
    for revision in (profile, *edits):
        signature, count = stage(args.case, revision)
        signatures.add(signature)
        warm_compiles += count
        gc.collect()
    baseline = resident_bytes()
    records = []
    for i, revision in enumerate(edits, 1):
        signature, count = stage(args.case, revision)
        gc.collect()
        records.append(
            dict(
                revision=i,
                known_signature=signature in signatures,
                compiles=count,
                resident_bytes=resident_bytes(),
            )
        )
    report = dict(
        case=args.case,
        warm_signatures=len(signatures),
        warm_compilations=warm_compiles,
        edits=records,
        net_rss_bytes=records[-1]["resident_bytes"] - baseline,
    )
    args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
