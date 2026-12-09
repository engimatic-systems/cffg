"""Compare a single compiled schedule closure with the public bucketed execution."""

import jax.numpy as jnp

from cffg.execution.categorical_program import (
    _logsum, capacity, execute as _execute, factor_tables as _factor_tables, sparse_stage_arrays,
)
from cffg.schedule import BatchStage
from cffg.schedule_program import make_propagate


def factor_tables(arena):
    return _factor_tables(arena, arena.log_params)


def packed_values(params, offsets, dtype):
    values = jnp.concatenate(
        [jnp.zeros(1, dtype)] + [params[path].reshape(-1)[idx] for path, idx in offsets]
    )
    return jnp.pad(values, (0, capacity(len(values)) - len(values)))


def sparse_loop(arena, stages, executors, *, unroll_limit=4, flood=False, **kwargs):
    if (
        len(stages) <= unroll_limit
        or arena.semiring != "sum"
        or any(not isinstance(s, BatchStage) or s.kind != "disc" for s in stages)
        or any(
            g.type not in ("categorical", "matrix_cat", "transition_mixture", "equality")
            for g in arena.groups
        )
    ):
        return make_propagate(arena, stages, executors, **kwargs)

    layout = factor_tables(arena)
    physical, nstates, _, _, _, _, offsets = layout
    tables, slot_ids, ranks, widths = sparse_stage_arrays(arena, stages, layout, flood=flood)

    def propagate(messages, eta, lam, ef, go, gm, eo, em, params):
        values = packed_values(params, offsets, messages.dtype)
        padded = jnp.pad(messages, (0, nstates - physical))
        result, failure = _execute(padded, tables, values, slot_ids, ranks, widths)
        return result[:physical], eta, lam, ef, failure

    propagate.scan_registerized = ()
    propagate.hmm_fused = ()
    return propagate
