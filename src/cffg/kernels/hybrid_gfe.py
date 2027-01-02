"""P-substituted hybrid Gaussian-mixture GFE rules.

Two live modes with equal predictive covariance use the enclosed Gaussian
channel. The general rule retains the moment-collapse entropy upper bound.
Both report lower endpoints for the D05 node objective.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

from cffg.kernels import binary_mixture, gauss, gaussian_preference, mixg
from cffg.kernels.ef import NEG
from cffg.kernels.gaussian_softplus import gaussian_softplus
from cffg.kernels.rules import (
    GfeSolveResult,
    _gfe_guard_incoming,
    _simplex_solve_raw,
)


_LOG2PI = math.log(2 * math.pi)


class HybridGfeDiagnostics(NamedTuple):
    """Per-member D5 terms and local-solve diagnostics."""

    rho: jax.Array
    total: jax.Array
    mi_regime_surrogate: jax.Array
    mi_regime_lower: jax.Array
    mi_regime_upper: jax.Array
    mi_state: jax.Array
    h_regime: jax.Array
    h_state: jax.Array
    goal_risk: jax.Array
    mi_regime_estimate: jax.Array
    gfe_upper: jax.Array
    shared: jax.Array
    probability_error: jax.Array
    residual: jax.Array
    status: jax.Array
    parent_entropy: jax.Array


def _entropy_covariance(covariance: jax.Array) -> jax.Array:
    dimension = covariance.shape[-1]
    return 0.5 * (
        gauss._pd_logdet(covariance)
        + dimension * (_LOG2PI + 1.0)
    )


def _entropy_precision(precision: jax.Array) -> jax.Array:
    dimension = precision.shape[-1]
    return 0.5 * (
        dimension * (_LOG2PI + 1.0)
        - gauss._pd_logdet(precision)
    )


def _discrete_entropy(probabilities: jax.Array) -> jax.Array:
    active = probabilities > 0
    # Keep reverse derivatives finite on the fixed support without adding mass.
    log_probability = jnp.log(jnp.where(active, probabilities, 1.0))
    return -jnp.sum(
        jnp.where(
            active,
            probabilities * log_probability,
            0.0,
        )
    )


def _goal_costs(
    component_means: jax.Array,
    component_covariances: jax.Array,
    goal_mean: jax.Array,
    goal_precision: jax.Array,
) -> jax.Array:
    error = component_means - goal_mean
    return 0.5 * (
        jnp.einsum("ki,ij,kj->k", error, goal_precision, error)
        + jnp.einsum("ij,kji->k", goal_precision, component_covariances)
    )


def _log_potential(
    rho: jax.Array,
    component_means: jax.Array,
    component_covariances: jax.Array,
    emission_entropies: jax.Array,
    state_entropies: jax.Array,
    goal_costs: jax.Array,
) -> jax.Array:
    mean, covariance = mixg._collapsed_moments(
        rho, component_means, component_covariances
    )
    inverse = gauss._pd_inverse(covariance)
    centered = component_means - mean
    # The omitted common outer product is a logit gauge.
    derivative = component_covariances + jnp.einsum("ki,kj->kij", centered, centered)
    entropy_gradient = 0.5 * jnp.einsum("ij,kji->k", inverse, derivative)
    return (
        entropy_gradient
        - emission_entropies
        + state_entropies
        - goal_costs
    )


@jax.custom_jvp
def _implicit_solution(
    component_means,
    component_covariances,
    emission_entropies,
    state_entropies,
    goal_costs,
    log_incoming,
    solution,
):
    return solution


@_implicit_solution.defjvp
def _implicit_solution_jvp(primals, tangents):
    (
        component_means,
        component_covariances,
        emission_entropies,
        state_entropies,
        goal_costs,
        log_incoming,
        solution,
    ) = primals
    (
        d_means,
        d_covariances,
        d_emission_entropies,
        d_state_entropies,
        d_goal_costs,
        d_log_incoming,
        _,
    ) = tangents
    dtype = jnp.result_type(
        component_means,
        component_covariances,
        emission_entropies,
        state_entropies,
        goal_costs,
        log_incoming,
    )
    if log_incoming.shape[0] == 1:
        return solution, jnp.zeros_like(solution)

    def center(value):
        return value - value.mean()

    def unpack(reduced):
        return center(
            jnp.concatenate([reduced, jnp.zeros((1,), dtype=dtype)])
        )

    def stationary(
        reduced,
        means,
        covariances,
        emission_h,
        state_h,
        costs,
        incoming,
    ):
        rho = jax.nn.softmax(unpack(reduced))
        potential = _log_potential(
            rho, means, covariances, emission_h, state_h, costs
        )
        return (
            center(unpack(reduced))
            - center(potential + _gfe_guard_incoming(incoming))
        )[:-1]

    stopped = jax.lax.stop_gradient(solution)
    logits = center(
        _log_potential(
            stopped,
            component_means,
            component_covariances,
            emission_entropies,
            state_entropies,
            goal_costs,
        )
        + _gfe_guard_incoming(log_incoming)
    )
    reduced = logits[:-1] - logits[-1]
    jacobian = jax.jacfwd(stationary, argnums=0)(
        reduced,
        component_means,
        component_covariances,
        emission_entropies,
        state_entropies,
        goal_costs,
        log_incoming,
    )
    _, parameter_tangent = jax.jvp(
        lambda means, covariances, emission_h, state_h, costs, incoming: stationary(
            reduced,
            means,
            covariances,
            emission_h,
            state_h,
            costs,
            incoming,
        ),
        (
            component_means,
            component_covariances,
            emission_entropies,
            state_entropies,
            goal_costs,
            log_incoming,
        ),
        (
            d_means,
            d_covariances,
            d_emission_entropies,
            d_state_entropies,
            d_goal_costs,
            d_log_incoming,
        ),
    )
    d_reduced = jnp.linalg.solve(jacobian, -parameter_tangent)
    _, d_solution = jax.jvp(
        lambda value: jax.nn.softmax(unpack(value)),
        (reduced,),
        (d_reduced,),
    )
    return solution, d_solution


def _solve(
    component_means,
    component_covariances,
    emission_entropies,
    state_entropies,
    goal_costs,
    log_incoming,
) -> GfeSolveResult:
    dtype = jnp.result_type(
        component_means,
        component_covariances,
        emission_entropies,
        state_entropies,
        goal_costs,
        log_incoming,
    )
    values = tuple(
        jnp.asarray(value, dtype=dtype)
        for value in (
            component_means,
            component_covariances,
            emission_entropies,
            state_entropies,
            goal_costs,
            log_incoming,
        )
    )
    means, covariances, emission_h, state_h, costs, incoming = values

    def potential(rho):
        return _log_potential(
            rho, means, covariances, emission_h, state_h, costs
        )

    solved = _simplex_solve_raw(potential, incoming)
    solution = _implicit_solution(
        means,
        covariances,
        emission_h,
        state_h,
        costs,
        incoming,
        jax.lax.stop_gradient(solved.solution),
    )
    support = incoming != jnp.asarray(NEG, dtype=incoming.dtype)
    supported = jnp.where(support, solution, 0.0)
    total = supported.sum()
    solution = supported / jnp.where(total > 0, total, 1.0)
    return GfeSolveResult(
        solution, solved.status, solved.iterations, solved.residual
    )


def _pairwise_entropy_lower(
    rho: jax.Array,
    component_means: jax.Array,
    component_covariances: jax.Array,
) -> jax.Array:
    dimension = component_means.shape[-1]
    pair_covariance = (
        component_covariances[:, None]
        + component_covariances[None, :]
    )
    difference = component_means[:, None] - component_means[None, :]
    inverse = gauss._pd_inverse(pair_covariance)
    log_density = -0.5 * (
        dimension * _LOG2PI
        + gauss._pd_logdet(pair_covariance)
        + jnp.einsum("kti,ktij,ktj->kt", difference, inverse, difference)
    )
    active = rho > 0
    # A finite log operand keeps the excluded weights' reverse derivatives zero.
    log_rho = jnp.log(jnp.where(active, rho, 1.0))
    log_weights = jnp.where(active, log_rho, -jnp.inf)
    mixtures = logsumexp(log_weights[None, :] + log_density, axis=1)
    return -jnp.sum(jnp.where(active, rho * mixtures, 0.0))


class _Choice(NamedTuple):
    rho: jax.Array
    potential: jax.Array
    information: binary_mixture.Information
    probability_error: jax.Array
    residual: jax.Array
    status: jax.Array


def _selector(incoming, means, covariances, emission_h, state_h, costs, goal_mean, goal_precision, tilt):
    ch = binary_mixture.channel(incoming, means, covariances)

    def shared_face(_):
        i, j = ch.first, ch.second
        # Predictive entropy is common. Keep conditional noise entropy
        # separate: equal predictive covariances need not mean equal noise.
        midpoint = means[i]/2 + means[j]/2
        risk_gap = (means[i]-means[j]) @ (goal_precision @ (midpoint-goal_mean) - tilt)
        gap = risk_gap + (emission_h[i]-emission_h[j]) - (state_h[i]-state_h[j])
        root = binary_mixture.solve(gap - (incoming[i]-incoming[j]), ch.squared_distance)
        t = root.log_odds
        first = jax.nn.one_hot(i, incoming.size, dtype=incoming.dtype)
        second = jax.nn.one_hot(j, incoming.size, dtype=incoming.dtype)
        rho = first*jax.nn.sigmoid(t) + second*jax.nn.sigmoid(-t)
        # Algebraically t minus cavity odds. Do not subtract very large logits.
        potential = first * (root.information.contrast-gap)
        return _Choice(rho, potential, root.information,
                       jnp.where(ch.single, 0., root.probability_error),
                       jnp.where(ch.single, 0., root.residual), root.status)

    def collapsed(_):
        args = means, covariances, emission_h, state_h, costs
        result = _solve(*args, incoming)
        potential = _log_potential(result.solution, *args)
        zero = jnp.zeros((), incoming.dtype)
        return _Choice(result.solution, potential, binary_mixture.Information(*([zero]*4)),
                       zero, result.residual, result.status)

    return ch.shared, jax.lax.cond(ch.shared, shared_face, collapsed, operand=None)


def _excluded(incoming, live, shared, solved, components, mean, inverse, offset, curvature, tilt):
    """Recompute the held predictive score for a zero-over-zero selector site."""
    means, covs, noise, state = components
    ref = jnp.argmax(live)
    diff = means - means[ref]
    mid = means / 2 + means[ref] / 2
    # Difference of Gaussian cross entropies under each predictive component.
    def gap(center, matrix):
        return (jnp.einsum("ki,ij,kj->k", diff, matrix, mid - center)
                + jnp.einsum("ij,kji->k", matrix, covs - covs[ref]) / 2)

    entropy = gap(mean, inverse)
    if len(incoming) > 2:
        # Against two live components the predictive log density is one
        # Gaussian plus a softplus of an affine log ratio, also off support.
        other = len(incoming) - 1 - jnp.argmax(live[::-1])
        direction = gauss._pd_solve(covs[ref], means[other] - means[ref])
        mu = (means - mid[other]) @ direction
        mu += (incoming[other] - incoming[ref]) + (solved.potential[other] - solved.potential[ref])
        variance = jnp.einsum("i,kij,j->k", direction, covs, direction)
        soft = gaussian_softplus(mu, variance).value
        binary = gap(means[ref], gauss._pd_inverse(covs[ref])) - (soft - soft[ref])
        entropy = jnp.where(shared & (ref != other), binary, entropy)
    cost = gap(offset, curvature) - diff @ tilt
    delta = entropy - cost - (noise - noise[ref]) + (state - state[ref])
    return jnp.where(live, solved.potential, solved.potential[ref] + delta)


def _terms(
    rho,
    component_means,
    component_covariances,
    emission_entropies,
    state_entropies,
    goal_risk,
    parent_entropy,
    *,
    include_bounds, shared, choice,
):
    _, collapse_covariance = mixg._collapsed_moments(
        rho, component_means, component_covariances
    )
    collapse_entropy = _entropy_covariance(collapse_covariance)
    component_entropies = jax.vmap(_entropy_covariance)(
        component_covariances
    )
    conditional_entropy = rho @ component_entropies
    regime_entropy = _discrete_entropy(rho)
    state_entropy = rho @ state_entropies
    emission_entropy = rho @ emission_entropies
    mi_regime = jnp.maximum(collapse_entropy - conditional_entropy, 0.0)
    mi_state = rho @ (component_entropies - emission_entropies)
    if include_bounds:
        pairwise = _pairwise_entropy_lower(
            rho, component_means, component_covariances
        )
        mi_lower = jnp.maximum(pairwise - conditional_entropy, 0.0)
    else:
        mi_lower = jnp.asarray(0.0, dtype=rho.dtype)
    info = choice.information
    mi_lower = jnp.where(shared, info.lower, mi_lower)
    mi_upper = jnp.where(shared, info.upper, jnp.minimum(mi_regime, regime_entropy))
    base = goal_risk - parent_entropy - regime_entropy - state_entropy - mi_state
    total = base - jnp.where(shared, info.upper, mi_regime)
    return (
        total,
        mi_regime,
        mi_lower,
        mi_upper,
        mi_state,
        regime_entropy,
        state_entropy,
        goal_risk,
        jnp.where(shared, info.value, mi_regime),
        base - mi_lower,
        shared,
        choice.probability_error,
    )


def _linear_components(eta, precision, matrix, offset, noise_precision):
    proper = gauss._pd_ok(precision) & jnp.all(gauss._pd_ok(noise_precision))
    dimension = precision.shape[-1]
    safe_precision = jnp.where(
        proper,
        precision,
        jnp.eye(dimension, dtype=precision.dtype),
    )
    covariance = gauss._pd_inverse(safe_precision)
    mean = covariance @ eta
    noise_covariance = gauss._pd_inverse(noise_precision)
    component_means = jnp.einsum("kij,j->ki", matrix, mean) + offset
    component_covariances = (
        jnp.einsum("kij,jl,kml->kim", matrix, covariance, matrix)
        + noise_covariance
    )
    emission_entropies = jax.vmap(_entropy_precision)(noise_precision)
    state_entropy = _entropy_precision(safe_precision)
    state_entropies = jnp.full(
        (matrix.shape[0],), state_entropy, dtype=eta.dtype
    )
    return (
        component_means,
        component_covariances,
        emission_entropies,
        state_entropies,
        proper,
    )


def _prior_components(mean, noise_precision):
    covariance = gauss._pd_inverse(noise_precision)
    emission_entropies = jax.vmap(_entropy_precision)(noise_precision)
    state_entropies = jnp.zeros_like(emission_entropies)
    proper = jnp.all(gauss._pd_ok(noise_precision))
    return mean, covariance, emission_entropies, state_entropies, proper


class _Evaluation(NamedTuple):
    selector: jax.Array
    eta: jax.Array
    precision: jax.Array
    parent: tuple
    diagnostics: HybridGfeDiagnostics
    waiting: jax.Array | bool


def _evaluate(
    log_incoming,
    component_means,
    component_covariances,
    emission_entropies,
    state_entropies,
    goal_mean,
    goal_precision,
    proper,
    parent,
    *,
    include_bounds=False,
):
    original = component_means, component_covariances, emission_entropies, state_entropies
    live, components = mixg._active_components(log_incoming, *original)
    log_incoming = jnp.where(live, log_incoming, NEG)
    component_means, component_covariances, emission_entropies, state_entropies = components
    curvature, tilt = goal_precision, jnp.zeros_like(goal_mean)
    if parent is not None:
        site = gaussian_preference.conditional(parent, goal_mean, goal_precision)
        proper &= site.proper
        curvature, tilt = site.curvature, site.tilt
    costs = _goal_costs(component_means, component_covariances, goal_mean, curvature)
    if parent is not None:
        costs -= (component_means - goal_mean) @ tilt
    shared, solved = _selector(log_incoming, *components, costs, goal_mean, curvature, tilt)
    rho = solved.rho
    out_mean, out_covariance = mixg._collapsed_moments(
        rho, component_means, component_covariances
    )
    out_precision = gauss._pd_inverse(out_covariance)
    out_eta = out_precision @ out_mean
    potential = jax.lax.cond(
        jnp.all(live), lambda: solved.potential,
        lambda: _excluded(log_incoming, live, shared, solved, original, out_mean,
                          out_precision, goal_mean, curvature, tilt),
    )
    selector = jax.nn.log_softmax(potential)
    feedback = ()
    waiting = False
    parent_entropy = jnp.zeros((), dtype=rho.dtype)
    if parent is None:
        risk = rho @ costs
    else:
        feedback, risk, valid = gaussian_preference.feedback(
            parent, site, goal_mean, goal_precision, out_mean, out_covariance
        )
        proper &= valid
        parent_entropy = _entropy_covariance(site.covariance)
        waiting = site.waiting
    risk += (len(goal_mean) * _LOG2PI - gauss._pd_logdet(goal_precision)) / 2
    terms = _terms(
        rho, *components, risk, parent_entropy,
        include_bounds=include_bounds, shared=shared, choice=solved,
    )
    finite = (
        proper & jnp.any(live)
        & jnp.all(jnp.isfinite(log_incoming))
        & jnp.all(jnp.isfinite(selector))
        & gauss._pd_ok(goal_precision)
        & jnp.all(gauss._pd_ok(component_covariances))
        & gauss._pd_ok(out_covariance)
        & jnp.all(jnp.isfinite(out_eta))
        & jnp.all(jnp.isfinite(out_precision))
        & jnp.all(jnp.isfinite(jnp.asarray(terms)))
    )
    status = jnp.where(finite, solved.status, 2)
    residual = jnp.where(finite, solved.residual, jnp.inf)
    terms = (
        jnp.where(finite, terms[0], jnp.inf),
        *terms[1:],
    )
    diagnostics = HybridGfeDiagnostics(rho, *terms, residual, status, parent_entropy)
    return _Evaluation(selector, out_eta, out_precision, feedback, diagnostics, waiting)


def _messages(result, *state):
    selector, out_e, out_l, parent, diagnostics, waiting = result
    if state:
        waiting |= (state[0] == 0).all() & (state[1] == 0).all()
    # The substituted prediction sends no likelihood back into the state.
    # A transient vacuous cavity may become proper after the next sweep.
    # Its ledger remains infinite, so it cannot certify convergence.
    messages = (out_e, out_l, *map(jnp.zeros_like, state), *parent)
    return (
        jnp.where(waiting, jax.nn.log_softmax(jnp.zeros_like(selector)), selector),
        *(jnp.where(waiting, 0., value) for value in messages),
        jnp.where(waiting, 0., diagnostics.residual),
        jnp.where(waiting, 0, diagnostics.status),
    )


def _linear(incoming, eta, precision, matrix, offset, noise, goal, weight, parent=None,
            *, update=False, bounds=False):
    def one(le, e, lam, a, b, w, g, gw, p):
        components = _linear_components(e, lam, a, b, w)
        result = _evaluate(le, *components[:-1], g, gw, components[-1], p, include_bounds=bounds)
        return _messages(result, e, lam) if update else result.diagnostics

    return jax.vmap(one)(incoming, eta, precision, matrix, offset, noise, goal, weight, parent)


def _prior(incoming, mean, noise, goal, weight, parent=None, *, update=False, bounds=False):
    def one(le, m, w, g, gw, p):
        components = _prior_components(m, w)
        result = _evaluate(le, *components[:-1], g, gw, components[-1], p, include_bounds=bounds)
        return _messages(result) if update else result.diagnostics

    return jax.vmap(one)(incoming, mean, noise, goal, weight, parent)


def linear_update(log_incoming, eta, precision, matrix, offset, noise_precision, goal_mean,
                  goal_precision, parent=None):
    """Batched D05 messages with a vacuous return to the continuous state."""
    return _linear(log_incoming, eta, precision, matrix, offset, noise_precision, goal_mean,
                   goal_precision, parent, update=True)


def prior_update(log_incoming, mean, noise_precision, goal_mean, goal_precision, parent=None):
    """Batched D05 selector, prediction and optional parent messages."""
    return _prior(log_incoming, mean, noise_precision, goal_mean, goal_precision, parent, update=True)


def linear_diagnostics(*args) -> HybridGfeDiagnostics:
    return _linear(*args, bounds=True)


def prior_diagnostics(*args) -> HybridGfeDiagnostics:
    return _prior(*args, bounds=True)


def linear_energy(*args) -> jax.Array:
    return _linear(*args).total


def prior_energy(*args) -> jax.Array:
    return _prior(*args).total
