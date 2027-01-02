"""Classify backward likelihoods at the final cavities, after selector masking."""

from enum import IntEnum

import jax
import jax.numpy as jnp
import numpy as np

from cffg.kernels import gauss, mixg, switched_affine
from cffg.vm.execution.parameters import mixture_parameters
from cffg.vm.execution.transport import _gauss_rows, _obs_rows
from cffg.kernels.gaussian_components import backward_projection
from cffg.kernels.gaussian_projection import rank_evidence
from cffg.kernels.mixture_subspace import common_subspace


class BackwardStatus(IntEnum):
    VACUOUS = 0
    CONSTANT = 1
    PRESERVED = 2
    DROPPED_INFORMATION = 3
    UNRESOLVED_RANK = 4
    DROPPED_LINEAR_TERM = 5
    INVALID_RANK = 6
    EMPTY_SUPPORT = 7


def _with_linear_term(eta, matrix, evidence):
    """Test the noise-adjusted term before normalizing its magnitude.

    On ker(F A) the adjusted term equals the original tilt. A large
    supported component would conceal it if normalized before integration.
    """
    scale = jnp.max(jnp.abs(eta))
    eta = eta / jnp.where(scale > 0, scale, 1.)
    term = eta @ matrix
    # Suppress only cancellation in the dot product with each input column.
    error = 16 * len(eta) * jnp.finfo(eta.dtype).eps * (jnp.abs(eta) @ jnp.abs(matrix))
    finite = jnp.isfinite(term).all() & jnp.isfinite(error).all()
    row = jnp.where(jnp.abs(term) > error, term, 0.)
    return rank_evidence(jnp.vstack((evidence.generator, row)), finite)


def classify(precision, selector, matrices, observed, present, noise_precision=None, eta=None):
    """An informative output can induce a constant likelihood on the input."""
    identity = jnp.eye(precision.shape[-1], dtype=precision.dtype)
    if noise_precision is None:
        noise_precision = jnp.broadcast_to(identity, (len(selector), *identity.shape))
    support, (matrices, noise_precision) = mixg._active_components(selector, matrices, noise_precision)
    source = jnp.where(observed, identity, precision)
    if eta is None:
        eta = jnp.zeros(len(precision), dtype=precision.dtype)
    eta = jnp.where(observed, 0., eta)
    proper = gauss._resolved_precision(source)
    _, linear, evidence = jax.vmap(backward_projection, (None, None, 0, 0, None))(
        eta, source, matrices, noise_precision, proper,
    )
    space = common_subspace(evidence, support)
    preserved = space.common | (observed & (support.sum() == 1))
    status = jnp.where(preserved, BackwardStatus.PRESERVED, BackwardStatus.DROPPED_INFORMATION)
    status = jnp.where((evidence.rank == 0).all(), BackwardStatus.CONSTANT, status)
    status = jnp.where(space.resolved, status, BackwardStatus.UNRESOLVED_RANK)
    augmented = jax.vmap(_with_linear_term)(linear, matrices, evidence)
    extra = (augmented.rank > evidence.rank).any()
    status = jnp.where(~proper & extra, BackwardStatus.DROPPED_LINEAR_TERM, status)
    valid = evidence.valid.all() & augmented.valid.all()
    status = jnp.where(valid, status, BackwardStatus.INVALID_RANK)
    informative = (source != 0).any() | (eta != 0).any()
    status = jnp.where(jnp.where(observed, present, informative), status, BackwardStatus.VACUOUS)
    return jnp.where(support.any(), status, BackwardStatus.EMPTY_SUPPORT)


_classify_rows = jax.jit(jax.vmap(classify, (0, 0, 0, None, 0, 0, 0)))


def backward_statuses(arena, state):
    """Use the same opposing Gaussian and selector slots as the local rule."""
    for group in arena.mix_groups:
        if group.type not in ("gaussian_mixture_linear", "gaussian_switched_affine"):
            continue
        eta, precision = _gauss_rows(arena, state.g_eta, state.g_lam, group.g_gather, group.dims)
        width = group.dims[0]
        observed = group.observed_role == 0
        active = (state.g_mask[jnp.asarray(group.obs_rows)] != 0 if observed
                  else jnp.ones(len(group.members), dtype=bool))
        selector = state.messages[arena.message_indices(group.s_gather, group.k_sel)]
        params = mixture_parameters(group, state.params)
        py, y = precision[:, 0, :width, :width], eta[:, 0, :width]
        if group.type == "gaussian_mixture_linear":
            codes = _classify_rows(py, selector, params.matrix, observed, active, params.precision, y)
        else:
            point = mask = None
            if group.obs_rows is not None:
                point = _obs_rows(arena, state.g_obs, group.obs_rows, group.observed_dim)
                mask = state.g_mask[jnp.asarray(group.obs_rows)]
            _, _, status, required = switched_affine.project(
                group.dims, group.observed_role, selector, eta, precision, params, point, mask
            )
            codes = jnp.where(status.common, BackwardStatus.PRESERVED, BackwardStatus.DROPPED_INFORMATION)
            codes = jnp.where(status.constant, BackwardStatus.CONSTANT, codes)
            codes = jnp.where(status.resolved, codes, BackwardStatus.UNRESOLVED_RANK)
            codes = jnp.where(status.extra, BackwardStatus.DROPPED_LINEAR_TERM, codes)
            codes = jnp.where(status.valid, codes, BackwardStatus.INVALID_RANK)
            # Report the worst backward likelihood, not the outgoing prediction.
            codes = jnp.where(required[:, 1:], codes[:, 1:], BackwardStatus.VACUOUS).max(axis=1)
            codes = jnp.where(mixg._selector_support(selector).any(-1), codes, BackwardStatus.EMPTY_SUPPORT)
        for name, code in zip(group.members, np.asarray(codes), strict=True):
            yield name, BackwardStatus(int(code))
