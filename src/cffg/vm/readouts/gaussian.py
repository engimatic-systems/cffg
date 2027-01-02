"""gaussian readouts over explicit structure and current numerical inputs."""

from __future__ import annotations

from operator import attrgetter

import jax
import jax.numpy as jnp
import numpy as np

from cffg.core.numeric import _cholesky, _resolved_correlation
from cffg.kernels import binary_mixture, mixg, observed_mixture, switched_affine
from cffg.vm.execution.parameters import mixture_parameters
from cffg.vm.execution.transport import gaussian_inputs
from cffg.vm.execution.transport import _gauss_rows, _obs_rows
from cffg.kernels.runtime import gaussian_readout as _gauss_readout
from cffg.vm.readouts.selection import EdgeSelection, grouped_edges, selected_edges
from cffg.vm.readouts.types import (
    PairBeliefs,
)
from cffg.vm.readouts.views import (
    GaussianStatisticsView,
    GaussianView,
    MixtureView,
)
from cffg.vm.runtime_types import State


def mix_moments(weights, means, covs, dtype):
    """Accumulate in host precision, centering before multiplying by a soft count."""
    mean = weights @ means
    offsets = means - mean
    covariance = np.einsum("i,ijk->jk", weights, covs) + (offsets.T * weights) @ offsets
    return mean.astype(dtype), ((covariance + covariance.T) / 2).astype(dtype)


def _moments(h, precision):
    correlation, scale, admitted = _resolved_correlation(precision)
    admitted &= np.isfinite(h).all(axis=-1)
    dim = h.shape[-1]
    if not admitted.any():
        return np.full_like(h, np.nan), np.full_like(precision, np.nan)
    if not admitted.all():
        # Keep one batched solve; rejected rows have no influence on their neighbors.
        correlation[~admitted] = np.eye(dim)
        scale[~admitted] = 1
    chol = _cholesky(correlation)
    rhs = np.empty((*h.shape, dim + 1), dtype=chol.dtype)
    rhs[..., 0] = h / scale
    rhs[..., 1:] = np.eye(dim)
    solved = np.linalg.solve(chol.swapaxes(-2, -1), np.linalg.solve(chol, rhs)) / scale[..., None]
    mean = solved[..., 0].astype(h.dtype)
    covariance = (solved[..., 1:] / scale[..., None, :]).astype(precision.dtype)
    _, _, valid = _resolved_correlation(covariance)
    valid &= admitted & np.isfinite(mean).all(axis=-1)
    if not valid.all():
        mean[~valid] = np.nan
        covariance[~valid] = np.nan
    return mean, covariance


def _group_moments(view, slots, dim, eta, precision):
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        h = eta[view.g_eta_indices(slots, dim)].sum(axis=-2)
        p = precision[view.g_lam_indices(slots, dim)].sum(axis=-3)
        return _moments(h, p)


def _point_moments(view, state, edge, row):
    value = np.asarray(state.g_obs)[view.g_obs_indices(row, edge.dim)]
    return value, np.zeros((edge.dim, edge.dim), dtype=state.g_lam.dtype)


def gaussian_marginal(view: GaussianView, state: State, edge: str):
    """Host readout for a controller requesting one proper Gaussian edge."""
    info = view.edges[edge]
    if not info.dim:
        raise ValueError(f"edge {edge!r} is not Gaussian")
    if view.gaussian_taps:
        row = view.gaussian_taps.get(edge)
        if row is not None and np.asarray(state.g_mask)[row]:
            return _point_moments(view, state, info, row)
    return _group_moments(view, (info.slot0, info.slot1), info.dim,
                          np.asarray(state.g_eta), np.asarray(state.g_lam))


def gaussian_marginals(
    view: GaussianView, state: State, edges: EdgeSelection = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return moments by Gaussian edge name. Improper or unresolved beliefs have NaN moments."""
    dimension = attrgetter("dim")
    selected = selected_edges(view, edges, "Gaussian", dimension)
    if not selected:
        return {}
    if len(selected) == 1:
        name = selected[0].name
        return {name: gaussian_marginal(view, state, name)}
    eta, precision = np.asarray(state.g_eta), np.asarray(state.g_lam)
    out = {}
    if view.gaussian_taps:
        mask = np.asarray(state.g_mask)
        fixed = [e for e in selected if e.name in view.gaussian_taps and mask[view.gaussian_taps[e.name]]]
        for dim, group in grouped_edges(fixed, dimension):
            rows = [view.gaussian_taps[e.name] for e in group]
            values = np.asarray(state.g_obs)[view.g_obs_indices(rows, dim)]
            zeros = np.zeros((len(group), dim, dim), dtype=precision.dtype)
            out.update((e.name, (v, c)) for e, v, c in zip(group, values, zeros, strict=True))
    remaining = [edge for edge in selected if edge.name not in out] if out else selected
    for dim, group in grouped_edges(remaining, dimension):
        slots = [(edge.slot0, edge.slot1) for edge in group]
        means, covariances = _group_moments(view, slots, dim, eta, precision)
        out.update((edge.name, (mean, cov))
                   for edge, mean, cov in zip(group, means, covariances, strict=True))
    return {edge.name: out[edge.name] for edge in selected}


def gaussian_node_stats(
    view: GaussianStatisticsView, state: State, *, pair_beliefs: PairBeliefs,
    centered_mixtures: bool = False, centered: bool = False,
) -> dict[str, dict[str, np.ndarray]]:
    """Factor name -> expected sufficient statistics of the node belief
    (cff-7c5o, D4): the continuous analog of node_beliefs, feeding the
    NIW/MNIW conjugate updates in cffg.kernels.conj.

    gaussian:            {"mean" E[x], "second" E[xxᵀ]}
    gaussian_linear:     {"Syy" E[yyᵀ], "Syx" E[yx̃ᵀ], "Sxx" E[x̃x̃ᵀ]}
                         with x̃ = [x; 1] (offset column absorbed)
    gaussian_linear_obs: same keys with y fixed at the bound observation,
                         plus "mask" (0.0 = missing: skip the occurrence).
    gaussian_mixture_linear: soft ``responsibility`` plus responsibility-
                         weighted ``Syy``, ``Syx``, and ``Sxx``.
    gaussian_mixture: soft ``responsibility``, ``weighted_mean``, and
                         ``weighted_second``, or the conditional mean and
                         covariance with ``centered_mixtures=True``.
    recurrence_link: normalized source/destination pair, its marginals and
                         literal support, plus shared D9 masses and direct
                         continuous drive moments.
    Every record includes ``proper``. Improper beliefs or mutated non-PD
    node precisions return ``proper=False`` with NaN sufficient statistics;
    equality nodes are skipped."""
    out: dict[str, dict[str, np.ndarray]] = {}
    for g in view.gauss_groups:
        if g.kernel is None or g.kernel.binding.statistics is None:
            continue
        inc_e, inc_l = _gauss_rows(view, state.g_eta, state.g_lam, g.gather, g.dims)
        y = mk = None
        if g.obs_rows is not None:
            y = _obs_rows(view, state.g_obs, g.obs_rows, g.observed_dim)
            mk = state.g_mask[jnp.asarray(g.obs_rows)]
        values = _gauss_readout(
            g,
            inc_e,
            inc_l,
            gaussian_inputs(view, g, state.params, state.messages, state.g_obs, state.g_mask),
            y,
            mk,
            statistics=True, centered=centered,
        )
        for i, name in enumerate(g.members):
            out[name] = {key: np.asarray(value)[i] for key, value in values.items()}

    for g in view.mix_groups:
        mu_e = state.messages[view.message_indices(g.s_gather, g.k_sel)]
        inc_e, inc_l = _gauss_rows(
            view,
            state.g_eta,
            state.g_lam,
            g.g_gather,
            g.dims,
        )
        w = state.params[g.name + ":W"]
        if g.type == "gaussian_switched_affine":
            point, mask = _point(view, state, g)
            stats = switched_affine.statistics(g.dims, g.observed_role, mu_e, inc_e, inc_l,
                                               mixture_parameters(g, state.params), point, mask,
                                               centered=centered)
            for i, name in enumerate(g.members):
                out[name] = {key: np.asarray(value[i]) for key, value in stats.items()}
        elif g.obs_rows is not None:
            stats = observed_mixture.statistics(
                mu_e, inc_e, inc_l, mixture_parameters(g, state.params),
                _obs_rows(view, state.g_obs, g.obs_rows, g.dims[0]),
                state.g_mask[jnp.asarray(g.obs_rows)],
                centered=centered or (centered_mixtures and len(g.dims) == 1),
            )
            for i, name in enumerate(g.members):
                out[name] = {key: np.asarray(value[i]) for key, value in stats.items()}
        elif g.type == "gaussian_mixture_linear":
            do, di = g.dims
            read_stats = mixg.mixlin_centered_stats if centered else mixg.mixlin_stats
            stats = read_stats(
                inc_e[:, 0, :do],
                inc_l[:, 0, :do, :do],
                inc_e[:, 1, :di],
                inc_l[:, 1, :di, :di],
                mu_e,
                state.params[g.name + ":A"],
                state.params[g.name + ":b"],
                w,
            )
            for i, name in enumerate(g.members):
                if centered:
                    out[name] = {key: np.asarray(value[i]) for key, value in stats._asdict().items()}
                    continue
                out[name] = {
                    "responsibility": np.asarray(stats.responsibility[i]),
                    "Syy": np.asarray(stats.syy[i]),
                    "Syx": np.asarray(stats.syx[i]),
                    "Sxx": np.asarray(stats.sxx[i]),
                    "proper": np.asarray(stats.proper[i]),
                }
        else:
            (do,) = g.dims
            read_stats = mixg.mix_centered_stats if centered_mixtures or centered else mixg.mix_stats
            stats = read_stats(
                inc_e[:, 0, :do],
                inc_l[:, 0, :do, :do],
                mu_e,
                state.params[g.name + ":m"],
                w,
            )
            for i, name in enumerate(g.members):
                out[name] = {key: np.asarray(value[i]) for key, value in stats._asdict().items()}

    for name, pair in pair_beliefs(state).items():
        out[name] = {
            **pair,
            "out_probability": pair["destination_probability"],
            "in_probability": pair["source_probability"],
            "out_support": pair["destination_support"],
            "in_support": pair["source_support"],
        }
    return out


def _point(view, state, group):
    if group.obs_rows is None:
        return None, None
    return (_obs_rows(view, state.g_obs, group.obs_rows, group.observed_dim),
            state.g_mask[jnp.asarray(group.obs_rows)])


def gaussian_mixture_predictives(
    view: MixtureView, state: State, *, entropy=False
) -> dict[str, dict[str, np.ndarray]]:
    """Factor-to-output cavity predictives for Gaussian-mixture nodes.

    Each record exposes selector weights, component moments, collapsed
    moments, and ``proper``. The readout deliberately excludes the
    output-facing message and therefore remains suitable for one-step
    prediction after an observation has updated that edge.
    """
    out: dict[str, dict[str, np.ndarray]] = {}
    for g in view.mix_groups:
        mu_e = state.messages[view.message_indices(g.s_gather, g.k_sel)]
        w = state.params[g.name + ":W"]
        if g.type == "gaussian_switched_affine":
            e, p = _gauss_rows(view, state.g_eta, state.g_lam, g.g_gather, g.dims)
            h, j, joint = switched_affine.inputs(
                g.dims, g.observed_role, e, p, mixture_parameters(g, state.params), *_point(view, state, g)
            )
            predictive = mixg.mixlin_predictive(h, j, mu_e, joint.matrix, joint.offset, joint.precision)
        elif g.type == "gaussian_mixture_linear":
            _, di = g.dims
            inc_e, inc_l = _gauss_rows(
                view,
                state.g_eta,
                state.g_lam,
                g.g_gather,
                g.dims,
            )
            predictive = mixg.mixlin_predictive(
                inc_e[:, 1, :di],
                inc_l[:, 1, :di, :di],
                mu_e,
                state.params[g.name + ":A"],
                state.params[g.name + ":b"],
                w,
            )
        else:
            predictive = mixg.mix_predictive(
                mu_e,
                state.params[g.name + ":m"],
                w,
            )
        if entropy:
            enclosed, lower, upper = jax.vmap(binary_mixture.predictive_entropy)(
                mu_e, predictive.component_mean, predictive.component_covariance, predictive.proper
            )
        for i, name in enumerate(g.members):
            out[name] = {
                "weight": np.asarray(predictive.weight[i]),
                "component_mean": np.asarray(predictive.component_mean[i]),
                "component_covariance": np.asarray(predictive.component_covariance[i]),
                "mean": np.asarray(predictive.mean[i]),
                "covariance": np.asarray(predictive.covariance[i]),
                "proper": np.asarray(predictive.proper[i]),
            }
            if entropy:
                out[name].update(entropy_enclosed=np.asarray(enclosed[i]),
                                 entropy_lower=np.asarray(lower[i]), entropy_upper=np.asarray(upper[i]))
    return out
