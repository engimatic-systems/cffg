"""Classify backward likelihoods at the final cavities, after selector masking."""

from enum import IntEnum

import jax
import jax.numpy as jnp
import numpy as np

from cffg import gauss, mixg
from cffg.execution.transport import _gauss_rows
from cffg.gaussian_components import backward_evidence
from cffg.mixture_subspace import common_subspace


class BackwardStatus(IntEnum):
    VACUOUS = 0
    CONSTANT = 1
    PRESERVED = 2
    DROPPED_INFORMATION = 3
    UNRESOLVED_RANK = 4
    INVALID_RANK = 5
    EMPTY_SUPPORT = 6


def classify(precision, selector, matrices, observed, present):
    """An informative output can induce a constant likelihood on the input."""
    support, (matrices,) = mixg._active_components(selector, matrices)
    identity = jnp.eye(precision.shape[-1], dtype=precision.dtype)
    source = jnp.where(observed, identity, precision)
    proper = gauss._pd_ok(source)
    evidence = jax.vmap(backward_evidence, (None, 0, None))(source, matrices, proper)
    space = common_subspace(evidence)
    preserved = space.common | (observed & (support.sum() == 1))
    status = jnp.where(preserved, BackwardStatus.PRESERVED, BackwardStatus.DROPPED_INFORMATION)
    status = jnp.where((evidence.rank == 0).all(), BackwardStatus.CONSTANT, status)
    status = jnp.where(space.resolved, status, BackwardStatus.UNRESOLVED_RANK)
    status = jnp.where(evidence.valid.all(), status, BackwardStatus.INVALID_RANK)
    status = jnp.where(jnp.where(observed, present, (source != 0).any()), status, BackwardStatus.VACUOUS)
    return jnp.where(support.any(), status, BackwardStatus.EMPTY_SUPPORT)


_classify_rows = jax.jit(jax.vmap(classify, (0, 0, 0, None, 0)))


def backward_statuses(arena, state):
    """Use the same opposing Gaussian and selector slots as the local rule."""
    for group in arena.mix_groups:
        if group.type != "gaussian_mixture_linear":
            continue
        _, precision = _gauss_rows(arena, state.g_eta, state.g_lam, group.g_gather, group.dims)
        width = group.dims[0]
        observed = group.obs_rows is not None
        active = (state.g_mask[jnp.asarray(group.obs_rows)] != 0 if observed
                  else jnp.ones(len(group.members), dtype=bool))
        selector = state.messages[arena.message_indices(group.s_gather, group.k_sel)]
        codes = _classify_rows(precision[:, 0, :width, :width], selector,
                               state.params[group.name + ":A"], observed, active)
        for name, code in zip(group.members, np.asarray(codes), strict=True):
            yield name, BackwardStatus(int(code))
