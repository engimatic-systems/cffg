"""Compiled control flow for deterministic scheduled iteration."""

from dataclasses import replace
from functools import partial
from collections.abc import Callable
from typing import NamedTuple

import equinox as eqx

import jax
import jax.numpy as jnp
import numpy as np

from cffg.kernels.failure_facts import FailureAt, FailurePhase, empty_failure, empty_failure_at, record_failure
from cffg.vm.execution.clamps import sweep_parameters
from cffg.vm.execution.indexed_transition import IndexedTransitions, has_indexable_transition
from cffg.vm.execution.failures import FailureRanks
from cffg.vm.execution.owners import SCHEDULED_EXECUTORS
from cffg.vm.execution.synchronous import make_sweep
from cffg.vm.iteration import allows_initial_undefined_energy
from cffg.vm.iteration_checks import fixed_point_error, make_iteration_support
from cffg.vm.schedule_program import iteration_support
from cffg.vm.iteration_tolerance import energy_within, tolerance
from cffg.vm.iteration_types import IterationOutcome, IterationReason as Reason
from cffg.vm.ledger import make_belief_energy
from cffg.vm.runtime_types import State, _replace
from cffg.vm.reserved_parameters import ReservedParameters


class _Progress(NamedTuple):
    state: State
    reason: jax.Array
    phase: jax.Array
    count: jax.Array
    energy_count: jax.Array
    deltas: jax.Array
    energies: jax.Array
    previous_fe: jax.Array
    residual: jax.Array
    # Index of the last FE residual's second operand. The two stored
    # energies can differ by more than float32 max when x64 is disabled.
    comparison: jax.Array
    inner_code: jax.Array
    inner_residual: jax.Array
    finite: jax.Array
    zero_support: jax.Array
    failure: FailureAt


_BLOCKS = ("messages", "g_eta", "g_lam", "ef_eta")
_MIN_INDEXED_BATCH = 8


def _state_finite(state):
    finite = jnp.asarray(True)
    for leaf in jax.tree.leaves(state):
        if jnp.issubdtype(leaf.dtype, jnp.inexact) and leaf.size:
            finite &= jnp.all(jnp.isfinite(leaf))
    return finite


def _max_delta(before, after):
    delta = jnp.zeros((), dtype=jnp.result_type(*(getattr(before, key) for key in _BLOCKS)))
    for key in _BLOCKS:
        old = getattr(before, key)
        if old.size:
            delta = jnp.maximum(delta, jnp.max(jnp.abs(getattr(after, key) - old)))
    return delta


def _flag(value):
    return None if value < 0 else bool(value)


def _host_outcome(state, p):
    residual = float(p.residual)
    if p.comparison >= 1:
        residual = abs(float(p.energies[p.comparison]) - float(p.energies[p.comparison - 1]))
    return IterationOutcome(
        state, Reason(int(p.reason)), p.deltas[:int(p.count)],
        p.energies[:int(p.energy_count)], residual, int(p.inner_code),
        float(p.inner_residual), _flag(p.finite), _flag(p.zero_support),
        p.failure, FailurePhase(int(p.phase)),
    )


def _evaluate_state(energy, state):
    return energy(state.messages, state.g_eta, state.g_lam, state.g_obs, state.g_mask,
                  state.ef_eta, state.ef_obs, state.ef_mask, state.params)


@eqx.filter_jit
def _indexed_step(tables, rules, *args):
    return make_sweep(tables.unpack(), failures=FailureRanks(), discrete_executor=rules.message)(*args)


@jax.jit
def _indexed_energy(tables, rules, *args):
    return make_belief_energy(tables.unpack(), discrete_energy=rules.energy)(*args)


@jax.jit
def _indexed_support(tables, rules, state):
    executors = replace(SCHEDULED_EXECUTORS, discrete_zero_support=rules.zero_support)
    return make_iteration_support(tables.unpack(), executors)(state)


class _IterationProgram(eqx.Module):
    step: Callable
    prime: Callable | None
    energy: Callable
    bad_support: Callable
    is_max: bool
    allow_undefined: bool
    tables: object

    def _initial(self, state, n_iters):
        finite = _state_finite(state)
        bad = self.bad_support(state)
        reason = jnp.select(
            [~finite, bad], [Reason.INITIAL_NONFINITE, Reason.INITIAL_EMPTY_SUPPORT],
            default=Reason.RUNNING,
        ).astype(jnp.int32)
        # The initial support sentinel needs one slot even with a zero budget.
        dtype = jnp.result_type(*(getattr(state, name) for name in _BLOCKS))
        dtype = jnp.promote_types(dtype, jnp.float64 if jax.config.x64_enabled else jnp.float32)
        nan, inf = jnp.asarray(jnp.nan, dtype), jnp.asarray(jnp.inf, dtype)
        return _Progress(
            state=state, reason=reason, phase=jnp.int32(FailurePhase.INITIALIZATION),
            count=jnp.int32(0), energy_count=(finite & bad).astype(jnp.int32),
            deltas=jnp.zeros(n_iters, dtype), energies=jnp.full(max(1, n_iters), inf, dtype),
            previous_fe=nan, residual=inf, comparison=jnp.int32(-1),
            inner_code=jnp.where(finite, 0, 2).astype(jnp.int32),
            inner_residual=jnp.where(finite, 0., inf),
            finite=finite.astype(jnp.int32), zero_support=jnp.where(finite, bad.astype(jnp.int32), -1),
            failure=empty_failure_at(),
        )

    def _primed(self, p):
        s = p.state
        m, e, l, f, *facts = self.prime(
            s.messages, s.g_eta, s.g_lam, s.ef_eta, s.g_obs, s.g_mask,
            s.ef_obs, s.ef_mask, s.params,
        )
        return p._replace(
            state=_replace(s, messages=m, g_eta=e, g_lam=l, ef_eta=f),
            finite=jnp.int32(-1), zero_support=jnp.int32(-1),
            failure=record_failure(p.failure, facts[0] if facts else empty_failure(),
                                   FailurePhase.PRIMING, 0),
        )

    def _advance(self, carry, *, damp, harden, tol):
        p, checking = carry
        # Reuse the same compiled sweep to verify a candidate. A probe
        # never advances the state, iteration count or public traces.
        damp = jnp.where(checking, 0., damp)
        s = p.state
        m, e, l, f, inner, code, *facts = self.step(
            s.messages, s.g_eta, s.g_lam, s.g_obs, s.g_mask,
            s.ef_eta, s.ef_obs, s.ef_mask, s.params, damp, harden,
        )
        new = _replace(s, messages=m, g_eta=e, g_lam=l, ef_eta=f)
        delta = _max_delta(s, new)
        finite_delta = jnp.isfinite(delta)
        finite = _state_finite(new)
        valid = finite_delta & finite & jnp.isfinite(inner)
        code = jnp.asarray(code, jnp.int32)
        supported_code = (code == 0) | (code == 1)
        check_support = valid & supported_code
        bad = self.bad_support(new)
        reason = jnp.select(
            [~valid, ~supported_code, bad, code == 1],
            [Reason.UPDATE_NONFINITE, Reason.INNER_DIVERGED, Reason.EMPTY_SUPPORT, Reason.INNER_BUDGET],
            default=Reason.RUNNING,
        ).astype(jnp.int32)
        normal = reason == Reason.RUNNING
        empty = reason == Reason.EMPTY_SUPPORT
        inf = jnp.full_like(p.residual, jnp.inf)
        nan = jnp.full_like(p.residual, jnp.nan)
        residual = jnp.where(reason == Reason.INNER_BUDGET, inner, inf)
        record_energy = empty
        energy = inf
        previous = p.previous_fe
        comparison = jnp.int32(-1)
        if self.is_max:
            objective_ok = normal
            stationary = objective_ok & (delta <= tol.delta)
            reason = jnp.where(stationary, Reason.MAX_STATIONARY, reason)
            residual = jnp.where(normal, delta, residual)
        else:
            def evaluate(st):
                return jnp.asarray(self.energy(st), dtype=p.energies.dtype)
            fe = jax.lax.cond(normal, evaluate, lambda _: nan, new)
            defined = normal & jnp.isfinite(fe)
            compared = defined & jnp.isfinite(previous)
            invalid = normal & ~defined & (jnp.isfinite(previous) | (not self.allow_undefined))
            difference = jnp.abs(fe - previous)
            objective_ok = compared & energy_within(fe, previous, tol)
            stationary = objective_ok & (delta <= tol.delta)
            reason = jnp.where(invalid, Reason.OBJECTIVE_NONFINITE,
                               jnp.where(stationary, Reason.FE_STATIONARY, reason))
            retain = normal & ~invalid & ~compared
            residual = jnp.where(compared, difference, jnp.where(retain, p.residual, residual))
            comparison = jnp.where(compared, p.energy_count, jnp.where(retain, p.comparison, -1))
            previous = jnp.where(defined, fe, previous)
            energy = jnp.where(defined, fe, inf)
            record_energy |= defined

        advanced = p._replace(
            state=new, reason=reason.astype(jnp.int32), count=p.count + 1,
            energy_count=p.energy_count + record_energy.astype(jnp.int32),
            deltas=p.deltas.at[p.count].set(delta),
            energies=p.energies.at[p.energy_count].set(energy),
            previous_fe=previous, residual=residual, comparison=comparison,
            inner_code=code,
            inner_residual=jnp.asarray(inner, p.inner_residual.dtype),
            finite=jnp.where(finite_delta, finite.astype(jnp.int32), -1),
            zero_support=jnp.where(check_support, bad.astype(jnp.int32), -1),
            failure=record_failure(p.failure, facts[0] if facts else empty_failure(),
                                   p.phase, p.count + 1),
        )

        def certify():
            error, same_support = fixed_point_error(self.tables, s, new)
            failed = ~normal | ~jnp.isfinite(error)
            if not self.is_max:
                failed |= invalid
            # The raw step size triggers a probe. Only the gauge-invariant
            # residual, support and objective certify the undamped update.
            certified = objective_ok & same_support & (error <= tol.delta)
            cause = jnp.where(~jnp.isfinite(error), Reason.UPDATE_NONFINITE, reason)
            retry = jnp.where(certified, p.reason, Reason.RUNNING)
            mismatch = jnp.where(same_support, error, inf)
            if not self.is_max:
                mismatch = jnp.where(same_support & (error <= tol.delta) & ~objective_ok,
                                     difference, mismatch)
            return p._replace(
                reason=jnp.where(failed, cause, retry).astype(jnp.int32),
                residual=jnp.where(failed, inf, jnp.where(certified, p.residual, mismatch)),
                comparison=jnp.where(certified & ~failed, p.comparison, -1),
                inner_code=code, inner_residual=advanced.inner_residual,
                failure=record_failure(p.failure, facts[0] if facts else empty_failure(),
                                       FailurePhase.CERTIFICATION, p.count),
            )

        return jax.lax.cond(checking, certify, lambda: advanced), stationary & ~checking

    def _phase(self, p, tol, damp, harden, budget):
        stop = p.count + budget

        def active(carry):
            current, checking = carry
            return checking | ((current.reason == Reason.RUNNING) & (current.count < stop))

        result, _ = jax.lax.while_loop(
            active, partial(self._advance, damp=damp, harden=harden, tol=tol),
            (p, jnp.asarray(False)),
        )
        return result

    def _hard(self, p, tol, damp, budget):
        enter = ((p.reason == Reason.RUNNING) | (p.reason == Reason.FE_STATIONARY)
                 | (p.reason == Reason.MAX_STATIONARY))
        p = p._replace(
            phase=jnp.where(enter, FailurePhase.HARD, p.phase),
            reason=jnp.where(enter, Reason.RUNNING, p.reason),
            previous_fe=jnp.full_like(p.previous_fe, jnp.nan),
        )
        return self._phase(p, tol, damp, True, budget)

    def _finish(self, p):
        budget_end = (p.reason == Reason.RUNNING) | (p.reason == Reason.INNER_BUDGET)
        undefined = (self.allow_undefined and not self.is_max) & budget_end & (p.count > 0) & (p.energy_count == 0)
        return p._replace(
            reason=jnp.where(undefined, Reason.UNDEFINED_LEDGER,
                             jnp.where(p.reason == Reason.RUNNING, Reason.BUDGET, p.reason)),
            residual=jnp.where(undefined, jnp.inf, p.residual),
            comparison=jnp.where(undefined, -1, p.comparison),
        )

    def _phases(self, p, tol, damp, n_iters, harden_last, defer_hard):
        active = p.reason == Reason.RUNNING
        if self.prime is not None and n_iters:
            p = jax.lax.cond(active, lambda current: self._primed(current), lambda current: current, p)
        p = p._replace(phase=jnp.where(active, FailurePhase.SOFT, p.phase))
        if n_iters > harden_last:
            p = self._phase(p, tol, damp, False, n_iters - harden_last)
        if defer_hard:
            return p
        if harden_last:
            p = self._hard(p, tol, damp, harden_last)
        return self._finish(p)

    @eqx.filter_jit
    def _resume(self, p, reason, residual, tol, damp, *, budget, batched):
        p = p._replace(reason=reason, residual=residual)
        def finish(current):
            return self._finish(self._hard(current, tol, damp, budget))
        return jax.vmap(finish)(p) if batched else finish(p)

    @eqx.filter_jit
    def _single(self, state, tol, damp, *, n_iters, harden_last, defer_hard=False):
        return self._phases(self._initial(state, n_iters), tol, damp, n_iters, harden_last, defer_hard)

    @eqx.filter_jit
    def _batch(self, states, tol, damp, *, n_iters, harden_last, defer_hard=False):
        p = jax.vmap(partial(self._initial, n_iters=n_iters))(states)
        phases = jax.vmap(partial(self._phases, tol=tol, damp=damp,
                                  n_iters=n_iters, harden_last=harden_last, defer_hard=defer_hard))
        # A vmapped cond selects elementwise. Keep an outer scalar guard so
        # an entirely rejected batch never executes even the forest prime.
        return jax.lax.cond(jnp.any(p.reason == Reason.RUNNING), phases, lambda x: x, p)


class CompiledIteration:
    """Host result handling for the shared scalar and batched loops."""

    def __init__(self, engine, hooks, *, support=None, allow_indexed=True):
        self.hooks = hooks
        step, prime, energy, override_energy, _ = hooks
        self.is_max = engine.arena.semiring == "max"
        self.objective = engine._checked_objective if self.is_max else None
        self.allow_undefined = allows_initial_undefined_energy(engine.arena)
        self._index_engine = engine if allow_indexed else None
        self._indexed = None
        if support is None:
            support = jax.tree_util.Partial(iteration_support, engine.tables)
        self.program = _IterationProgram(
            step, prime, override_energy or jax.tree_util.Partial(_evaluate_state, energy),
            support, self.is_max, self.allow_undefined, engine.tables,
        )

    def _certified(self, p, *, batched, params=None):
        # NumPy and XLA softmax can break nearly tied rounded probabilities
        # differently. Decode with the public objective once at stationarity,
        # also before a soft-to-hard transition whose eligibility it controls.
        reason, residual = (np.array(x) for x in (p.reason, p.residual))
        state = _replace(p.state, params=params) if isinstance(params, ReservedParameters) else p.state
        indices = np.flatnonzero(reason == Reason.MAX_STATIONARY)
        for i in indices:
            s = jax.tree.map(lambda x: x[i], state) if batched else state
            if not np.isfinite(self.objective(s)):
                reason.flat[i] = Reason.OBJECTIVE_NONFINITE
                residual.flat[i] = np.inf
        return reason, residual

    def _execute(self, state, tol, damp, n_iters, harden_last, *, batched):
        params = state.params
        operands = sweep_parameters(state)
        if operands is not params:
            state = _replace(state, params=operands)
        run = self.program._batch if batched else self.program._single
        defer = self.is_max and 0 < harden_last < n_iters and bool(tol.delta != -np.inf)
        p = run(state, tol, damp, n_iters=n_iters, harden_last=harden_last, defer_hard=defer)
        if defer:
            reason, residual = self._certified(p, batched=batched, params=params)
            p = self.program._resume(p, reason, residual, tol, damp, budget=harden_last, batched=batched)
        facts = jax.device_get(p._replace(state=None))
        if self.is_max and tol.delta != -np.inf:
            reason, residual = self._certified(p._replace(reason=facts.reason, residual=facts.residual),
                                               batched=batched, params=params)
            facts = facts._replace(reason=reason, residual=residual)
        return (_replace(p.state, params=params) if operands is not params else p.state), facts

    def run_single(self, state, *, n_iters, damp, harden_last, tol):
        state, facts = self._execute(state, tolerance(state.messages.dtype, tol), damp,
                                     n_iters, harden_last, batched=False)
        return _host_outcome(state, facts)

    def _indexed_batch(self, states):
        dtype = states[0].messages.dtype
        if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            return None
        if self._index_engine is not None:
            engine, self._index_engine = self._index_engine, None
            arena = engine.arena
            native_hooks = all(a is b for a, b in zip(self.hooks[:3], engine._ordinary_hooks, strict=True))
            if (native_hooks and self.hooks[3:] == (None, None) and not self.is_max
                    and not self.allow_undefined and not arena.constraint_groups
                    and engine.schedule.kind in ("flood", "two_pass")
                    and all(group.mode == "bp" for group in arena.groups)
                    and not arena.dirichlet_groups and not arena.gfe_groups and not arena.gfe_tm_groups
                    and arena.reservation is None and has_indexable_transition(arena)):
                indexed = IndexedTransitions(arena, dtype)
                if indexed:
                    rules = indexed.operands()
                    bind = jax.tree_util.Partial
                    hooks = (bind(_indexed_step, engine.tables, rules), None,
                             bind(_indexed_energy, engine.tables, rules), None, None)
                    self._indexed = indexed, CompiledIteration(
                        engine, hooks, support=bind(_indexed_support, engine.tables, rules), allow_indexed=False,
                    )
        if self._indexed is not None:
            indexed, runner = self._indexed
            if indexed.matches(states):
                return runner
        return None

    def run_batch(self, states, *, n_iters, damp, harden_last, tol):
        stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *states)
        controls = (tolerance(states[0].messages.dtype, tol), damp, n_iters, harden_last)
        runner = None
        if (tol is None and len(states) >= _MIN_INDEXED_BATCH and n_iters > 0
                and harden_last == 0 and 0 <= damp <= 1):
            runner = self._indexed_batch(states)
        if runner is not None:
            state, facts = runner._execute(stacked, *controls, batched=True)
            # A failed numerical guard uses the same terminal machinery as
            # an ordinary failed step. Replay from the original state before
            # returning any status or partial trace to the caller.
            if not (np.all(facts.reason == Reason.BUDGET) and np.all(facts.count == n_iters)
                    and np.all(facts.energy_count == n_iters)):
                runner = None
        if runner is None:
            state, facts = self._execute(stacked, *controls, batched=True)
        # Observations and parameters are immutable for the entire run.
        updated = {name: tuple(getattr(state, name)) for name in _BLOCKS
                   if getattr(states[0], name).size}
        return [
            _host_outcome(_replace(s, **{name: block[i] for name, block in updated.items()}),
                          jax.tree.map(lambda x: x[i], facts))
            for i, s in enumerate(states)
        ]


def controller_for(engine):
    hooks = (engine._iter_step, engine._prime, engine._bfe,
             vars(engine).get("bfe"), vars(engine).get("objective"))
    current = getattr(engine, "_compiled_iteration", None)
    if current is None or any(a is not b for a, b in zip(current.hooks, hooks, strict=True)):
        current = engine._compiled_iteration = CompiledIteration(engine, hooks)
    return current
