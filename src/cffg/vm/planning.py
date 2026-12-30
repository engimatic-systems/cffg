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

    @property
    def mode(self):
        return self.solver_dispatch.effective_mode


def plan(engine, state, action_edges, mode, max_paths, max_sweeps, clique_width,
         n_iters, tol, allow_budget_fallback, run_options):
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
