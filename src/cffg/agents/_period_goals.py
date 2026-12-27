"""Conditional categorical plans and optional episode goal updates."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from hashlib import sha256

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp
import numpy as np

from cffg.compiler import compile_template
from cffg.core.serialize import structure_hash
from cffg.kernels.ef import NEG, log_support
from cffg.kernels.interior_gfe import batch_stats
from cffg.vm.engine import Engine
from cffg.vm.runtime_types import RunStatus


class _Window:
    def __init__(self, template, arrays):
        self.template = copy.deepcopy(template)
        self.arrays = {k: np.array(v, copy=True) for k, v in arrays.items()}
        if self.template.learnables or set(self.arrays) != set(self.template.blobs):
            raise ValueError("child goal window requires explicit fixed arrays and in-graph goal hyperpriors")
        self.engine = Engine(compile_template(self.template, arrays=self.arrays))
        digest = sha256(structure_hash(self.template).encode())
        for k, v in sorted(self.arrays.items()):
            digest.update(repr((k, v.shape, v.dtype.str)).encode())
            digest.update(v.tobytes())
        self.identity = digest.hexdigest()


class GoalWindow(_Window):
    def __init__(self, template, arrays):
        super().__init__(template, arrays)
        names = sorted({name for group in self.engine.arena.gfe_groups for name in group.goal_prior_blobs})
        if not names or self.engine.arena.mu3_groups:
            raise ValueError("child goal window requires deterministic learned-goal inference")
        self.priors = {k: self.arrays[k].copy() for k in names}
        self.pending = None
        self.episodes = 0

    def plan(self, n_iters, data, tol):
        state = self.engine.with_goal_priors(self.engine.init_state(), self.priors)
        if data:
            state = self.engine.bind_data(state, data)
        if tol is None:
            tol = np.sqrt(np.finfo(state.messages.dtype).eps)
        result = self.engine.run(state, n_iters, tol=tol, harden_last=0)
        if result.status is RunStatus.CONVERGED:
            self.pending = self.engine.goal_prior_updates(result.state)
        return result

    def finish(self):
        if self.pending is None:
            return False
        self.priors, self.pending = self.pending, None
        self.episodes += 1
        return True


@dataclass(frozen=True)
class Forecast:
    """One-step categorical planning ledger. First axes are regime and candidate."""

    status: RunStatus
    probabilities: np.ndarray
    free_energy: float
    scores: np.ndarray
    regime: np.ndarray
    log_message: np.ndarray
    state: np.ndarray
    parent: np.ndarray
    prediction: np.ndarray
    terms: np.ndarray
    regime_kl: np.ndarray
    action_kl: float
    residual: float

    def require_converged(self):
        if self.status is not RunStatus.CONVERGED:
            raise RuntimeError(f"conditional planning ended with {self.status.value}")
        return self


def _kl(p, log_prior):
    return jnp.sum(p * (jnp.log(jnp.where(p > 0, p, 1.)) - log_prior), axis=-1)


@jax.jit
def _forecast(log_p, frontier, b, a, c, e):
    r, x = frontier.shape
    u = len(b) // r
    # Conditional prediction integrates the realized source. The regime mass
    # stays outside the conditional solve and enters the soft minimum once.
    d = logsumexp(frontier[:, None, None, :] + b.reshape(r, u, x, x), axis=-1)
    d = jnp.where(jnp.isneginf(d), NEG, d).reshape(r*u, x)
    incoming = jnp.repeat(e.T, u, axis=0)
    a = jnp.where(jnp.isneginf(a), NEG, a)
    result = batch_stats(jnp.broadcast_to(a, (r*u, *a.shape)), jnp.broadcast_to(c, (r*u, *c.shape)),
                         d, incoming)
    z, w = result.solve.solution, result.parent
    # The ordinary prior nodes, composite and two ordinary edge corrections.
    parts = jnp.column_stack((_kl(z, d), _kl(w, incoming), result.terms, -result.terms[:, 2:]))
    active = jnp.isfinite(log_p[:, None]) & result.feasible.reshape(r, u)
    parts = jnp.where(active[..., None], parts.reshape(r, u, -1), 0.)
    likelihood = jnp.where(active, -parts.sum(-1), -jnp.inf)
    joint = log_p[:, None] + likelihood
    normalizers = logsumexp(joint, axis=0)
    allowed = active.any(axis=0)
    regime = jnp.exp(joint - jnp.where(allowed, normalizers, 0.))
    regime_kl = _kl(regime.T, jnp.where(jnp.isfinite(log_p), log_p, 0.))
    norm = logsumexp(normalizers)
    command = jnp.exp(normalizers - jnp.where(allowed.any(), norm, 0.))
    log_u = jnp.log(jnp.asarray(u, dtype=a.dtype))
    action_kl = _kl(command, -log_u)

    def live(values):
        return jnp.where(active[..., None], values.reshape(r, u, -1), 0.)

    status = jnp.max(jnp.where(active, result.solve.status.reshape(r, u), 0))
    residual = jnp.max(jnp.where(active, result.solve.residual.reshape(r, u), 0.))
    finite = jnp.isfinite(parts).all() & jnp.isfinite(residual) & (jnp.isfinite(norm) | ~allowed.any())
    # Preserve the distinction between a dead joint and a failed factorization.
    outcomes = log_support(d).astype(jnp.int32) @ log_support(a.T).astype(jnp.int32)
    preferred = log_support(incoming).astype(jnp.int32) @ log_support(c.T).astype(jnp.int32)
    common = jnp.any((outcomes > 0) & (preferred > 0), axis=-1).reshape(r, u)
    support = jnp.any(common & jnp.isfinite(log_p[:, None]))
    code = jnp.where(~finite, 2, jnp.where(allowed.any(), status, jnp.where(support, 3, 4)))
    return (code, command, log_u - norm, -normalizers, regime, likelihood,
            live(z), live(w), live(jnp.exp(result.prediction)), parts, regime_kl, action_kl, residual)


class ConditionalPreference(_Window):
    """Compile a conditional planning window against the physical sensor."""

    def __init__(self, template, arrays, *, regimes, emission):
        super().__init__(template, arrays)
        arena = self.engine.arena
        if (len(arena.gfe_groups) != 1 or not arena.gfe_groups[0].parent_card
                or len(template.factors) != 4 or len(template.ports) != 1 or template.plates
                or template.clock or template.agent or len(template.constraints) != 2):
            raise ValueError("expected a single conditional categorical preference")
        group = arena.gfe_groups[0]
        sensor, goal = (template.factors[n] for n in (group.members[0], group.goal_members[0]))
        port, = template.ports.values()
        remaining = [f for f in template.factors.values() if f.name not in (sensor.name, goal.name)]
        if (port.name not in arena.data_slots or template.variables[port.variable].cardinality != regimes
                or not any(f.type == "categorical" and f.edges["out"] == sensor.edges["in"] for f in remaining)):
            raise ValueError("conditional goal needs matching state and regime boundaries")
        context = next((f for f in remaining if f.type == "matrix_cat"), None)
        if context is None or context.edges != {"in": port.variable, "out": goal.edges["in"]}:
            raise ValueError("conditional goal parent must be driven by the regime")
        channel = np.asarray(arena.log_params[group.name + ":A"][0])
        if channel.shape != emission.shape or not np.allclose(np.exp(channel), np.exp(np.asarray(emission)),
                                                               atol=0., rtol=8*np.finfo(emission.dtype).eps):
            raise ValueError("forecast and realized sensors must agree")

        def log_table(table):
            # Identify the sentinel before promotion changes its bit pattern.
            return jnp.where(log_support(table), table.astype(emission.dtype), jnp.asarray(NEG, emission.dtype))

        self._c = log_table(arena.log_params[group.name + ":c"][0])
        address, = arena.member_of[context.name].parameters
        self._e = log_table(arena.log_params[address.key][address.index])

    def evaluate(self, prior, cavity, frontier, b, a):
        offset = jnp.max(jnp.where(jnp.isfinite(prior), cavity, -jnp.inf))
        mass = prior + (cavity - offset)
        log_p = mass - logsumexp(mass)
        code, *values = _forecast(log_p, frontier, b, a, self._c, self._e)
        status = (RunStatus.CONVERGED, RunStatus.BUDGET_EXHAUSTED, RunStatus.DIVERGED,
                  RunStatus.VARIATIONAL_COLLAPSE, RunStatus.INFEASIBLE)[int(code)]
        return Forecast(status, *(np.array(v) if v.ndim else float(v) for v in values))
