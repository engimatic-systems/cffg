"""Static schedule construction over typed local execution owners.

This module owns stage order, register transport and certification composition.
The caller supplies synchronous sweeps and the free-energy ledger; neither
factor mathematics nor public termination policy is defined here.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from jax.tree_util import Partial

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

from cffg.vm.execution.transport import gaussian_tap_parameters as _tap_parameters
from cffg.compiler.compiled import NEG, Arena
from cffg.vm.execution import shared
from cffg.vm.execution.failures import FailureIndex, FailureRanks
from cffg.vm.execution.owners import SCHEDULED_EXECUTORS, ScheduledExecutors
from cffg.vm.execution.parameters import constraint_parameters
from cffg.vm.execution.startup import StartupProgram, make_startup_program
from cffg.vm.execution.scans import _flat_scan_fn as _flat_scan_fn
from cffg.vm.execution.scans import _registerized_scan_fn, _scan_stage_fn
from cffg.vm.execution.hmm_scan import hmm_update
from cffg.vm.execution.stage_tables import StageTables
from cffg.vm.execution.clamps import ClampedParameters, project_messages
from cffg.vm.execution.support import constraint_zero_support, damp_messages, gfe_zero_support, selector_zero_support
from cffg.vm.execution.support import log_support as _jax_log_support
from cffg.vm.execution.transport import (
    _disc_rows,
    _gauss_rows,
    _obs_rows,
    _set_disc_rows,
    _set_gauss_block,
)
from cffg.vm.schedule import BatchStage, Schedule, _fingerprint, build_schedule
from cffg.kernels.failure_facts import FailurePhase, empty_failure, first_failure, in_phase
from cffg.vm.schedule_contracts import ExactUnit, FreeEnergy, Propagation, Sweep


@dataclass(frozen=True)
class ScheduleProgram:
    """Static executable stages; numeric instance data is supplied on each call."""

    schedule: Schedule
    step: Sweep
    iter_step: Sweep
    propagate: Propagation | None = None
    prime: Propagation | None = None
    reconstruct: Propagation | None = None
    exact_unit: ExactUnit | None = None
    scan_registerized: tuple[bool, ...] = ()
    startup: StartupProgram | None = None


def build_schedule_program(
    arena: Arena,
    selection: str | Schedule,
    executors: ScheduledExecutors,
    *,
    make_sweep: Callable[[Arena, bool], Sweep],
    free_energy: FreeEnergy,
    tables=None,
    stage_unroll_limit=4,
) -> ScheduleProgram:
    """Compose existing sweeps and local executors without owning their math."""
    def sweep(skip):
        if tables is None or arena.hybrid_regions:
            return eqx.filter_jit(make_sweep(arena, skip))
        return Partial(_restricted_sweep if skip else _full_sweep, tables)

    def propagation(stages):
        if tables is not None:
            stage_tables = StageTables.build(arena, stages, stage_unroll_limit)
            return Partial(_propagate_rows, tables, stage_tables), stage_tables.registerized
        raw = make_propagate(arena, stages, executors)
        return eqx.filter_jit(raw), raw.scan_registerized

    step = sweep(False)
    if isinstance(selection, Schedule):
        if selection.kind != "flood":
            expected = build_schedule(arena, "auto")
            if _fingerprint(arena, selection) != expected.fingerprint:
                raise ValueError(
                    "prebuilt schedule does not match this arena "
                    "(stale, doctored, or built for another model); "
                    "rebuild it with cffg.vm.schedule.build_schedule"
                )
        schedule = selection
    else:
        schedule = build_schedule(arena, selection)
    if schedule.kind == "two_pass":
        raw, registerized = propagation(schedule.stages)
        return ScheduleProgram(
            schedule,
            step,
            step,
            propagate=raw,
            exact_unit=(_exact_operation(arena, tables, raw, step, free_energy) if tables is not None
                        else eqx.filter_jit(make_exact_unit(arena, raw, step, free_energy, executors))),
            scan_registerized=registerized,
        )
    if schedule.kind not in ("colored", "mixed"):
        return ScheduleProgram(schedule, step, step,
                               startup=make_startup_program(arena, make_sweep, tables=tables))

    island, registerized = propagation(schedule.stages)
    prime = reconstruct = None
    if schedule.prime_stages:
        prime = (
            island
            if schedule.prime_stages is schedule.stages
            else propagation(schedule.prime_stages)[0]
        )
    if schedule.kind == "mixed":
        phase_step = sweep(True)
        if schedule.forest_stages:
            # Forest-only priming and reconstruction use the same stage tuple.
            reconstruct = (
                prime if schedule.forest_stages is schedule.prime_stages
                else propagation(schedule.forest_stages)[0]
            )

        if tables is None or arena.hybrid_regions:
            mixed = _reference_mixed_step
        elif arena.reservation is None:
            mixed = _native_mixed_step
        else:
            # The reserved island also runs as a standalone priming program.
            # Reuse that executable in the host-controlled trust iterations.
            mixed = _mixed_step
        iter_step = Partial(mixed, phase_step, island)
    else:
        iter_step = Partial(_native_colored_step if tables is not None else _colored_step, island)

    return ScheduleProgram(
        schedule,
        step,
        iter_step,
        prime=prime,
        reconstruct=reconstruct,
        scan_registerized=registerized,
        startup=make_startup_program(arena, make_sweep,
                                     skip_scheduled=schedule.kind == "mixed",
                                     propagate=island, tables=tables),
    )


def _full_sweep(tables, *args):
    return shared.sweep(tables, False, *args)


def _restricted_sweep(tables, *args):
    return shared.sweep(tables, True, *args)


def _mixed_step(
    phase_step, island,
    messages,
    g_eta,
    g_lam,
    g_obs,
    g_mask,
    ef_eta,
    ef_obs,
    ef_mask,
    params,
    damp=0.0,
    harden=True,
):
    messages, g_eta, g_lam, ef_eta, ir, ic, failure = phase_step(
        messages,
        g_eta,
        g_lam,
        g_obs,
        g_mask,
        ef_eta,
        ef_obs,
        ef_mask,
        params,
        damp,
        harden,
    )
    messages, g_eta, g_lam, ef_eta, island_failure = island(
        messages,
        g_eta,
        g_lam,
        ef_eta,
        g_obs,
        g_mask,
        ef_obs,
        ef_mask,
        params,
    )
    return messages, g_eta, g_lam, ef_eta, ir, ic, first_failure(failure, island_failure)


def _colored_step(
    island,
    messages,
    g_eta,
    g_lam,
    g_obs,
    g_mask,
    ef_eta,
    ef_obs,
    ef_mask,
    params,
    damp=0.0,
    harden=True,
):
    """One colored sweep, with damping after all stage writes."""
    m2, e2, l2, f2, failure = island(
        messages,
        g_eta,
        g_lam,
        ef_eta,
        g_obs,
        g_mask,
        ef_obs,
        ef_mask,
        params,
    )
    m2 = damp_messages(messages, m2, damp)
    e2 = damp * g_eta + (1.0 - damp) * e2
    l2 = damp * g_lam + (1.0 - damp) * l2
    f2 = damp * ef_eta + (1.0 - damp) * f2
    zero = jnp.asarray(0.0, dtype=m2.dtype)
    return m2, e2, l2, f2, zero, jnp.asarray(0), failure



_native_mixed_step = jax.jit(_mixed_step, static_argnames=("harden",))
_native_colored_step = jax.jit(_colored_step, static_argnames=("harden",))
_reference_mixed_step = eqx.filter_jit(_mixed_step)
_colored_step = eqx.filter_jit(_colored_step)


def exact_for_stages(arena, tables, stages, step, energy, stage_unroll_limit=4):
    if (arena.reservation is None and len(stages) > stage_unroll_limit
            and all(isinstance(stage, BatchStage) for stage in stages)):
        rows = StageTables.batch_stream(stages)
    else:
        rows = StageTables.build(arena, stages, stage_unroll_limit)
    propagation = Partial(_propagate_rows, tables, rows)
    return _exact_operation(arena, tables, propagation, step, energy)


def _exact_operation(arena, tables, propagate, step, energy):
    if arena.reservation is None:
        return Partial(_exact, tables, propagate, step, energy)
    # Keep large reserved executables reusable by the public energy, flooding
    # and support entry points, including after the exact pass.
    return make_exact_unit(arena, propagate, step, energy,
                           support_bad=Partial(_support, tables))


@jax.jit
def _exact(tables, propagate, step, energy, *args):
    return make_exact_unit(tables.unpack(), propagate, step, energy)(*args)


@jax.jit
def _propagate_rows(tables, stages, messages, g_eta, g_lam, ef_eta, *observations):
    arena = tables.unpack()
    op = jnp.max if arena.semiring == "max" else logsumexp
    failure = empty_failure()
    ranks = FailureRanks()
    if stages.layout.branches:
        count = stages.layout.instruction_count
        if count:
            instructions = stages.indices[:2*count].reshape(count, 2)
            row_bank = stages.indices[2*count:]
        else:
            instructions = stages.indices

        def branch(kind, index, size):
            def fire(operands):
                buffers, operand = operands
                if count:
                    rows = jax.lax.dynamic_slice_in_dim(row_bank, operand[0], size)
                    active = None
                else:
                    row_ids = operand[:size]
                    rows = jnp.maximum(row_ids, 0)
                    active = row_ids >= 0
                update = _batch_stage_fn(arena, BatchStage(kind, index, rows), op, failures=ranks,
                                         active=active)
                *arrays, fact = update(*buffers[:4], *observations)
                return (*arrays, first_failure(buffers[-1], fact))
            return fire

        branches = (lambda operands: operands[0], *(branch(*key) for key in stages.layout.branches))

        @jax.checkpoint
        def instruction(buffers, item):
            return jax.lax.switch(item[0], branches, (buffers, item[1:])), None

        return jax.lax.scan(instruction, (messages, g_eta, g_lam, ef_eta, failure), instructions)[0]

    for stage, plan, slots in stages.stages():
        if isinstance(stage, BatchStage):
            update = _batch_stage_fn(arena, stage, op, failures=ranks)
        elif plan.registers is None or isinstance(observations[-1], ClampedParameters):
            # The flat scan applies evidence after each write, before a
            # subsequent stage can read it through a carried register.
            update = _flat_scan_fn(arena, stage, op, failures=ranks)
        else:
            selectors = tuple(tuple(s.read(stages.indices) for s in row) for row in plan.registers)
            register = _registerized_scan_fn(arena, stage, None, op, failures=ranks,
                                             initial_slots=slots, selectors=selectors)
            mode, column = plan.mode.read(stages.indices)
            branches = [_flat_scan_fn(arena, stage, op, failures=ranks), register]
            if plan.hmm_matrix is not None:
                m = plan.hmm_matrix
                branches.append(hmm_update(arena, stage, (m, 1-m, column, 1-column), ranks, jnp))
            *buffers, fact = jax.lax.switch(mode, branches, messages, g_eta, g_lam, ef_eta, *observations)
            messages, g_eta, g_lam, ef_eta = buffers
            failure = first_failure(failure, fact)
            continue
        messages, g_eta, g_lam, ef_eta, fact = update(messages, g_eta, g_lam, ef_eta, *observations)
        failure = first_failure(failure, fact)
    return messages, g_eta, g_lam, ef_eta, failure


@partial(jax.jit, static_argnames=("model_only",))
def _support(tables, messages, params, *, model_only=False):
    return make_support_check(tables.unpack(), model_only=model_only)(messages, params)


def iteration_support(tables, state, *, model_only=False):
    return _support(tables, state.messages, state.params, model_only=model_only)


def _batch_stage_fn(arena: Arena, stage, op, executors=SCHEDULED_EXECUTORS, *, failures=None, active=None):
    """Executor for one BatchStage: fire a member subset of one group,
    reading the *current* arrays (sequential semantics — the whole point of
    a directed schedule) and scattering all of its outgoing roles."""
    if failures is None:
        failures = FailureIndex(arena)
    def destinations(scatter, end):
        return scatter if active is None else jnp.where(active[:, None], scatter, end)

    def ids(group, rows):
        return None if active is None else jnp.where(active, group.members[rows], -1)

    if stage.kind == "disc":
        g = arena.groups[stage.group]
        rows = stage.rows
        gather, scatter = g.gather[rows], g.scatter[rows]

        def fn(messages, g_eta, g_lam, ef_eta, g_obs, g_mask, ef_obs, ef_mask, params):
            inc = _disc_rows(arena, messages, gather, g.cards)
            delta = executors.discrete(
                g, inc, executors.parameters(g, params, rows), op
            )
            failure = failures.delta(g, delta, "disc", rows=rows, ids=ids(g, rows), discrete_dtype=messages.dtype)
            out = jnp.maximum(delta.outgoing, NEG)
            messages = _set_disc_rows(arena, messages, destinations(scatter, messages.size), g.cards, out)
            return project_messages(params, messages), g_eta, g_lam, ef_eta, failure

        return fn

    if stage.kind == "ef":
        g = arena.ef_groups[stage.group]
        rows = stage.rows
        gather, scatter = g.gather[rows], g.scatter[rows]
        obs_rows = g.obs_rows[rows] if g.obs_rows is not None else None

        def fn(messages, g_eta, g_lam, ef_eta, g_obs, g_mask, ef_obs, ef_mask, params):
            obs = ef_obs[jnp.asarray(obs_rows)] if obs_rows is not None else None
            mask = ef_mask[jnp.asarray(obs_rows)] if obs_rows is not None else None
            delta = executors.exponential_family(
                g, ef_eta[jnp.asarray(gather)], executors.ef_parameters(g, params, rows), obs, mask
            )
            failure = failures.delta(g, delta, "ef", rows=rows, ids=ids(g, rows), ef_dtype=ef_eta.dtype)
            out = delta.outgoing.astype(ef_eta.dtype)
            ef_eta = ef_eta.at[jnp.asarray(destinations(scatter, ef_eta.shape[0])).reshape(-1)].set(out.reshape(-1, out.shape[-1]))
            return messages, g_eta, g_lam, ef_eta, failure

        return fn

    g = arena.gauss_groups[stage.group]
    rows = stage.rows
    gather, scatter = g.gather[rows], g.scatter[rows]
    obs_rows = g.obs_rows[rows] if g.obs_rows is not None else None

    def fn(messages, g_eta, g_lam, ef_eta, g_obs, g_mask, ef_obs, ef_mask, params):
        inc_e, inc_l = _gauss_rows(arena, g_eta, g_lam, gather, g.dims)
        y = mk = None
        if g.obs_rows is not None:
            y, mk = _obs_rows(arena, g_obs, obs_rows, g.observed_dim), g_mask[jnp.asarray(obs_rows)]
        delta = executors.gaussian(
            g, inc_e, inc_l, _tap_parameters(g, executors.parameters(g, params, rows), g_obs, g_mask, rows), y, mk
        )
        failure = failures.delta(g, delta, "gauss", rows=rows, ids=ids(g, rows), gaussian_dtypes=(g_eta.dtype, g_lam.dtype))
        for r, (oe, ol) in enumerate(delta.outgoing):
            g_eta, g_lam = _set_gauss_block(
                arena, g_eta, g_lam, (scatter[:, r] if active is None else
                                     jnp.where(active, scatter[:, r], arena.g_eta_starts.size - 1)), g.dims[r], oe, ol
            )
        return messages, g_eta, g_lam, ef_eta, failure

    return fn


def make_support_check(
    arena: Arena, executors: ScheduledExecutors = SCHEDULED_EXECUTORS, *, model_only=False
):
    """Build a device predicate for empty exact edge or factor support.

    NEG is the reserved log-zero value. No magnitude threshold is applied.
    Constraint parameters are current instance inputs, like factor potentials.
    """
    edge_buckets = arena.support_slot_groups

    def check(messages, params):
        bad = selector_zero_support(arena, messages, params)
        for bucket in edge_buckets:
            card, pairs = bucket
            support = _jax_log_support(
                messages[arena.message_indices(pairs[:, 0], card)]
            ) & _jax_log_support(messages[arena.message_indices(pairs[:, 1], card)])
            empty = ~jnp.any(support, axis=-1)
            if getattr(bucket, "active", None) is not None:
                empty &= bucket.active.astype(bool)
            bad |= jnp.any(empty)
        for group in arena.groups:
            supports = [
                _jax_log_support(
                    messages[arena.message_indices(group.gather[:, r], card)]
                )
                for r, card in enumerate(group.cards)
            ]
            bad |= executors.discrete_zero_support(
                group, tuple(supports), executors.parameters(group, params, None)
            )
        for plan in arena.gfe_groups:
            bad |= gfe_zero_support(arena, plan, messages, params, model_only=model_only)
        for plan in arena.constraint_groups:
            supports = tuple(
                _jax_log_support(messages[arena.message_indices(plan.gather[r], card)])
                for r, card in enumerate(plan.cards)
            )
            bad |= constraint_zero_support(plan, supports, constraint_parameters(plan, params))
        return bad

    return check


@jax.jit
def _exact_deltas(verified, messages):
    delta = jnp.asarray(0.0, dtype=messages[0].dtype)
    rel = jnp.asarray(0.0, dtype=messages[0].dtype)
    for a, b in zip(verified, messages, strict=True):
        if a.size:
            diff = jnp.abs(a - b)
            delta = jnp.maximum(delta, jnp.max(diff))
            # Per-entry scaling prevents a huge Gaussian precision from
            # widening the certificate for an unrelated discrete chain.
            rel = jnp.maximum(rel, jnp.max(diff / (1.0 + jnp.abs(b))))
    return delta, rel


def make_exact_unit(
    arena: Arena,
    propagate: Propagation,
    raw_step: Sweep,
    raw_bfe: FreeEnergy,
    executors: ScheduledExecutors = SCHEDULED_EXECUTORS,
    *, support_bad=None,
) -> ExactUnit:
    """Fuse propagation, certification, support and the supplied ledger.

    The unjitted stage pipeline and callbacks form one XLA computation.
    """
    if support_bad is None:
        support_bad = make_support_check(arena, executors)
    is_max = arena.semiring == "max"

    def exact_unit(
        messages, g_eta, g_lam, g_obs, g_mask, ef_eta, ef_obs, ef_mask, params
    ):
        pre_bad = support_bad(messages, params)
        m, e, l, f, failure = propagate(
            messages, g_eta, g_lam, ef_eta, g_obs, g_mask, ef_obs, ef_mask, params
        )
        vm, ve, vl, vf, _, _, certificate_failure = raw_step(
            m, e, l, g_obs, g_mask, f, ef_obs, ef_mask, params, 0.0, False
        )
        failure = first_failure(
            in_phase(failure, FailurePhase.PROPAGATION),
            in_phase(certificate_failure, FailurePhase.CERTIFICATION),
        )
        delta, rel = _exact_deltas((vm, ve, vl, vf), (m, e, l, f))
        fe = (
            jnp.asarray(jnp.nan, dtype=m.dtype)
            if is_max
            else raw_bfe(m, e, l, g_obs, g_mask, f, ef_obs, ef_mask, params)
        )
        return m, e, l, f, delta, rel, fe, pre_bad, support_bad(m, params), failure

    return exact_unit


def make_propagate(
    arena: Arena, stages: tuple, executors: ScheduledExecutors = SCHEDULED_EXECUTORS, *,
    fuse_hmm: bool = True,
):
    """Compile a stage list into one jittable propagation function.

    Stages execute in order against the running arrays (asynchronous /
    directed semantics), unlike the synchronous sweep, which gathers from
    the pre-sweep arrays (synchronous flooding). Iterative structures (vmp,
    GFE, constraints, hybrid, prec) never appear as stages — they run in the
    restricted synchronous step of the mixed loop."""
    op = jnp.max if arena.semiring == "max" else logsumexp
    stage_fns = [
        _batch_stage_fn(arena, s, op, executors)
        if isinstance(s, BatchStage)
        else _scan_stage_fn(arena, s, op, executors, fuse_hmm=fuse_hmm)
        for s in stages
    ]

    def propagate(
        messages, g_eta, g_lam, ef_eta, g_obs, g_mask, ef_obs, ef_mask, params
    ):
        failure = empty_failure()
        for fn in stage_fns:
            messages, g_eta, g_lam, ef_eta, stage_failure = fn(
                messages, g_eta, g_lam, ef_eta, g_obs, g_mask, ef_obs, ef_mask, params
            )
            failure = first_failure(failure, stage_failure)
        return messages, g_eta, g_lam, ef_eta, failure

    propagate.scan_registerized = tuple(
        fn.registerized for fn in stage_fns if hasattr(fn, "registerized")
    )
    propagate.hmm_fused = tuple(fn.hmm_fused for fn in stage_fns if hasattr(fn, "hmm_fused"))
    return propagate
