"""Module-level numerical entry points shared by shape-compatible engines."""

from functools import partial

import jax

from cffg.vm.execution.failures import FailureRanks
from cffg.vm.execution.synchronous import make_sweep
from cffg.vm.ledger import make_belief_energy


@jax.jit
def belief_energy(tables, *args):
    return make_belief_energy(tables.unpack())(*args)


@partial(jax.jit, static_argnames=("skip_scheduled", "harden"))
def sweep(tables, skip_scheduled, messages, eta, precision, observation, mask,
          ef, ef_observation, ef_mask, params, damp=0., harden=True):
    return make_sweep(tables.unpack(), skip_scheduled, failures=FailureRanks())(
        messages, eta, precision, observation, mask, ef, ef_observation, ef_mask, params, damp, harden,
    )
