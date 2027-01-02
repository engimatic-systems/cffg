"""One invocation policy for compatible Engine states in a colony or conditional law."""

from dataclasses import replace
from math import isfinite

from cffg.vm import run_results
from cffg.vm.compiled_iteration import controller_for
from cffg.vm.iteration_tolerance import resolve_hardening
from cffg.vm.runtime_types import FailureDiagnostic, RunStatus


def scored(result):
    """A purportedly successful member must have a finite ledger to compare."""
    if result.status == RunStatus.CONVERGED and (
            not result.free_energies or not isfinite(result.free_energies[-1])):
        detail = FailureDiagnostic("nonfinite_objective", None, "ledger", result.iterations)
        return replace(result, status=RunStatus.DIVERGED, failure=detail)
    return result


def run_members(engine, states, n_iters, *, tol, damp=0., harden_last=None,
                outer_solver="auto", compute_root_gradient=False, mask=None, fallback_solvers=()):
    from cffg.vm.engine import Engine

    hard = resolve_hardening(n_iters, harden_last, len(engine.arena.delta_pairs) > 0)
    outer = engine.requires_outer
    if mask is None and engine._observed_hubs is not None and n_iters and not damp:
        mask = engine._observed_hubs.mask(states[0])
    exact = engine._can_run_exact(n_iters, damp, hard) or (
        mask and not hard and engine._observed_hubs.for_mask(mask) is not None)
    if outer and not fallback_solvers:
        engine._use_trust_region(outer_solver, damp)
    # A custom run method can enforce additional checks on each result.
    custom = (fallback_solvers or getattr(engine.run, "__func__", None) is not Engine.run
              or engine._mu3_lifecycle is not None or "_update_mu3" in vars(engine))
    if not custom and outer and outer_solver == "compiled_trust_region" and not exact:
        return engine._run_outer_batch(states, n_iters, tol=tol, compute_root_gradient=compute_root_gradient,
                                       harden_last=hard)
    if custom or outer or len(states) == 1 or exact:
        options = {"fallback_solvers": fallback_solvers} if fallback_solvers else {}
        return [engine.run(state, n_iters, tol=tol, damp=damp, harden_last=hard,
                           outer_solver=outer_solver if outer or fallback_solvers else "auto",
                           compute_root_gradient=compute_root_gradient, **options) for state in states]
    states = [engine._prepare_message_support(engine._prepared_state(state), n_iters) for state in states]
    outcomes = controller_for(engine).run_batch(states, n_iters=n_iters, damp=damp, tol=tol, harden_last=hard)
    return [engine._finalize_messages(run_results.finalize_iteration(outcome, factor_names=engine._failure_names),
                                      zero_budget=n_iters == 0) for outcome in outcomes]
