"""Planning dispatch over live graph inputs, independent of Engine.run."""

from dataclasses import dataclass

import numpy as np

from cffg.vm.hybrid_goal_chain import ChainTopologyError
from cffg.vm.hybrid_goal_planning import HybridGoalPlan, PairedHybridGoalPlan, PathLimitExceeded, chain_dispatch
from cffg.compiler.interval_plan import IntervalForest
from cffg.vm.runtime_types import RunResult, RunStatus, SolverDispatch, validate_budget_fallback


@dataclass(frozen=True)
class PlanResult:
    """A named decision law and its score, with the original solver result."""

    action_marginals: dict[str, np.ndarray | tuple[np.ndarray, np.ndarray]]
    free_energy: float
    status: RunStatus
    solver_dispatch: SolverDispatch
    evidence_bound: str | None
    result: RunResult | HybridGoalPlan | PairedHybridGoalPlan
    path_count: int | None
    objective: str
    command: np.ndarray | None = None
    scores: tuple[float, ...] = ()

    @property
    def mode(self):
        return self.solver_dispatch.effective_mode


def plan(engine, state, action_edges, mode, max_paths, max_sweeps, clique_width,
         n_iters, tol, allow_budget_fallback, run_options, candidates=None):
    validate_budget_fallback(mode, allow_budget_fallback)
    paths = None
    if isinstance(engine.arena, IntervalForest):
        raise ValueError("planning requires categorical or Gaussian actions, not interval cells")
    if engine.arena.semiring != "sum":
        raise ValueError("planning requires sum-product probabilities")
    names = (action_edges,) if isinstance(action_edges, str) else tuple(dict.fromkeys(action_edges))
    if not names:
        raise ValueError("supply at least one action edge")
    for name in names:
        edge = engine.arena.edges[name]
        if not (edge.card or edge.dim):
            raise ValueError(f"{name!r} is not a categorical or Gaussian action")
    if candidates is not None:
        if (mode not in ("auto", "shared") or max_paths is not None or max_sweeps is not None
                or clique_width != 2 or allow_budget_fallback):
            raise ValueError("shared commands require a full comparison without chain solver options")
        return shared_plan(engine._scheduled(run_options.pop("schedule", None)), state, names,
                           candidates, mode, n_iters, tol, **run_options)
    reason = "explicit message passing"
    if mode != "bp":
        try:
            result = engine.plan_hybrid(state, mode=mode, max_paths=max_paths,
                                        max_sweeps=max_sweeps, clique_width=clique_width)
        except ChainTopologyError as exc:
            if mode != "auto":
                raise
            reason = f"outside switching-chain topology: {exc}"
        except PathLimitExceeded as exc:
            if not allow_budget_fallback:
                raise
            paths = exc.path_count
            reason = f"explicit fallback after path budget: {exc}"
        else:
            if run_options:
                raise ValueError("run options apply only to bp")
            exact = result.mode == "exact"
            dispatch = chain_dispatch(mode, result)
            unknown = set(names) - result.action_probabilities.keys()
            if unknown:
                raise ValueError(f"expected switching-chain selector edges, got {sorted(unknown)}")
            marginals = {name: result.action_probabilities[name] for name in names}
            status = RunStatus.CONVERGED if exact else result.status
            if not np.isfinite(result.free_energy):
                status = RunStatus.DIVERGED
            return PlanResult(marginals, result.free_energy, status, dispatch,
                              "exact" if exact else "upper", result, result.path_count,
                              "negative_log_evidence" if exact else "variational_free_energy")
    elif max_paths is not None or max_sweeps is not None or clique_width != 2:
        raise ValueError("chain solver settings do not apply to bp")
    engine = engine._scheduled(run_options.pop("schedule", None))
    result = engine.run(state, n_iters, tol=tol, **run_options)
    schedule = engine.schedule_for(state) if n_iters and not run_options.get("damp") else engine.schedule
    reason = f"{reason}. Schedule {schedule.kind}: {schedule.reason or 'forest'}"
    contract = engine.objective_contract
    dispatch = SolverDispatch(mode, "bp", contract["stationarity"], reason)
    energy = result.free_energies[-1] if result.free_energies else np.nan
    actions = {}
    if result.status is RunStatus.CONVERGED:
        discrete = [name for name in names if engine.arena.edges[name].card]
        if discrete:
            actions.update(engine.marginals(result.state, discrete))
        for name in names:
            if engine.arena.edges[name].dim:
                actions[name] = engine.gaussian_marginal(result.state, name)
    return PlanResult(actions, float(energy), result.status, dispatch, contract["evidence_bound"],
                      result, paths, "gfe" if engine.has_gfe else "bfe")


def shared_plan(engine, state, names, candidates, mode, n_iters, tol, *, damp=0., outer_solver="auto",
                cursor=None, learner=None, options=()):
    """Condition all copies on the same action. Never rank an incomplete grid."""
    from cffg.core.clock import Execution
    from cffg.vm.ticks import prepare
    from cffg.vm.boundary import outcome
    from cffg.vm.members import run_members, scored

    engine._solver_options(outer_solver, damp, ())
    engine._use_trust_region(outer_solver, damp)
    arena = engine.arena
    inputs = {arena.ports[p].variable: p for p in arena.gauss_data if not engine._observation_sources[p]}
    raw = np.asarray(candidates)
    if (raw.ndim != 2 or not len(raw) or raw.dtype.kind not in "iuf"
            or any(n not in inputs or arena.edges[n].dim != raw.shape[1] for n in names)):
        raise ValueError("expected a nonempty table matching every Gaussian DATA input")
    with np.errstate(over="ignore"):
        rows = raw.astype(state.g_eta.dtype)
    if not np.isfinite(rows).all() or len(np.unique(rows, axis=0)) != len(rows):
        raise ValueError("commands must be finite and distinct at execution precision")
    if (type(n_iters) is not int or n_iters < 0 or not isinstance(tol, (float, int, np.floating))
            or not np.isfinite(tol) or tol <= 0):
        raise ValueError("expected a nonnegative iteration budget and finite positive tolerance")
    if cursor is None:
        if learner is not None or options:
            raise ValueError("clocked commands require a cursor")
        trials = [engine.bind_data(state, {inputs[n]: row for n in names}) for row in rows]
    else:
        clock = arena.clock
        if (not clock or (clock.action_port,) != tuple(inputs[n] for n in names)
                or bool(clock.parameters) != (learner is not None)):
            raise ValueError("match the declared physical action port and scheduled learner")
        trials = []
        for row in rows:
            execution = Execution(None if options else row, row, options=options)
            writes = cursor.stage(clock, execution=execution).writes
            trials.append(prepare(engine, state, cursor, learner, writes))
    runs = run_members(engine, trials, n_iters, tol=tol, damp=damp, outer_solver=outer_solver)
    contract = engine.objective_contract
    dispatch = SolverDispatch(mode, "shared", contract["stationarity"], "exhaustive shared DATA commands")
    scores = np.full(len(rows), np.inf)
    failures = []
    for i, result in enumerate(map(scored, runs)):
        if result.status == RunStatus.CONVERGED:
            scores[i] = result.free_energies[-1]
        elif outcome(result)[0] != "proven_impossible":
            failures.append(result)
    common = dispatch, contract["evidence_bound"]
    objective = "gfe" if engine.has_gfe else "bfe"
    if failures or not np.isfinite(scores).any():
        failure = min(failures or runs, key=lambda r: r.status != RunStatus.DIVERGED)
        return PlanResult({}, np.inf, failure.status, *common, failure, None, objective)
    # Treat rounding of symmetric energies as a tie, independent of row order.
    best = scores.min()
    bound = 64 * np.finfo(rows.dtype).eps * max(1., abs(best))
    winner = min(np.flatnonzero(scores - best <= bound), key=lambda i: tuple(rows[i]))
    return PlanResult({}, float(scores[winner]), RunStatus.CONVERGED, *common, runs[winner],
                      None, objective, rows[winner].copy(), tuple(map(float, scores)))
