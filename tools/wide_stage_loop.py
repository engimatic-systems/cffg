"""Stage-control experiment for the wide compiler benchmark.

Keep the baseline groups, addresses, and local kernels. Only stage dispatch
changes. This isolates reverse-mode storage from capacity padding and lets us
measure rematerialization on the same trust-region fallback.
"""

from functools import partial

import jax
from jax.scipy.special import logsumexp

from cffg.failure_facts import empty_failure, first_failure
from cffg.schedule import BatchStage
from cffg.schedule_program import _batch_stage_fn, make_propagate


def staged_loop(arena, stages, executors, *, checkpoint, unroll_limit=4, **kwargs):
    if len(stages) <= unroll_limit or any(not isinstance(s, BatchStage) for s in stages):
        return make_propagate(arena, stages, executors, **kwargs)
    updates = tuple(_batch_stage_fn(arena, s, logsumexp, executors) for s in stages)

    def propagate(messages, eta, precision, ef, *observations_and_params):
        def update(fn, carry):
            m, e, l, f, earlier = carry
            m, e, l, f, local = fn(m, e, l, f, *observations_and_params)
            return m, e, l, f, first_failure(earlier, local)

        branches = tuple(partial(update, fn) for fn in updates)

        def step(index, carry):
            return jax.lax.switch(index, branches, carry)

        return jax.lax.fori_loop(
            0, len(branches), jax.checkpoint(step) if checkpoint else step,
            (messages, eta, precision, ef, empty_failure()),
        )

    propagate.scan_registerized = ()
    propagate.hmm_fused = ()
    return propagate
