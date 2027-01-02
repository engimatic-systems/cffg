"""One invocation policy for compatible Engine states in a colony or conditional law."""

from cffg.vm import run_results
from cffg.vm.compiled_iteration import controller_for
from cffg.vm.iteration_tolerance import resolve_hardening


def run_members(engine, states, n_iters, *, tol, damp=0., harden_last=None,
                outer_solver="auto", compute_root_gradient=False, mask=()):
    from cffg.vm.engine import Engine

    hard = resolve_hardening(n_iters, harden_last, len(engine.arena.delta_pairs) > 0)
    outer = engine.requires_outer
    exact = engine._can_run_exact(n_iters, damp, hard) or (
        mask and not hard and engine._observed_hubs.for_mask(mask) is not None)
    if outer:
        engine._use_trust_region(outer_solver, damp)
    # A custom run method can enforce additional checks on each result.
    custom = getattr(engine.run, "__func__", None) is not Engine.run
    if not custom and outer and outer_solver == "compiled_trust_region" and not exact:
        return engine._run_outer_batch(states, n_iters, tol=tol, compute_root_gradient=compute_root_gradient,
                                       harden_last=hard)
    if custom or outer or len(states) == 1 or exact:
        return [engine.run(state, n_iters, tol=tol, damp=damp, harden_last=hard,
                           outer_solver=outer_solver if outer else "auto",
                           compute_root_gradient=compute_root_gradient) for state in states]
    states = [engine._prepare_message_support(state, n_iters) for state in states]
    outcomes = controller_for(engine).run_batch(states, n_iters=n_iters, damp=damp, tol=tol, harden_last=hard)
    return [engine._finalize_messages(run_results.finalize_iteration(outcome, factor_names=engine._failure_names),
                                      zero_budget=n_iters == 0) for outcome in outcomes]
