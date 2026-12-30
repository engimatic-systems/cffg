"""Planning dispatch over live graph inputs, independent of Engine.run."""

from dataclasses import dataclass

import numpy as np

from cffg.vm.hybrid_goal_chain import ChainTopologyError
from cffg.vm.hybrid_goal_planning import HybridGoalPlan, PairedHybridGoalPlan, PathLimitExceeded
from cffg.compiler.interval_plan import IntervalForest
from cffg.vm.runtime_types import RunResult, RunStatus
from cffg.vm.runtime_types import SolverDispatch


@dataclass(frozen=True)
class PlanResult:
    """A named decision law and its score, with the original solver result."""

    action_marginals: dict[str, np.ndarray | tuple[np.ndarray, np.ndarray]]
    free_energy: float
    status: RunStatus
    solver_dispatch: SolverDispatch
    evidence_bound: str | None
    result: RunResult | HybridGoalPlan | PairedHybridGoalPlan

    @property
    def mode(self):
        return self.solver_dispatch.effective_mode

    @property
    def objective(self):
        return {"bp": "bfe", "exact": "negative_log_evidence",
                "paired": "variational_free_energy"}[self.mode]


def plan(engine, state, action_edges, mode, max_paths, max_sweeps, clique_width,
         n_iters, tol, allow_budget_fallback, run_options):
    if type(allow_budget_fallback) is not bool or (allow_budget_fallback and mode != "auto"):
        raise ValueError("allow_budget_fallback requires auto mode")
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
            reason = f"explicit fallback after path budget: {exc}"
        else:
            exact = result.mode == "exact"
            dispatch = SolverDispatch(mode, result.mode, "exact" if exact else "variational",
                                      "live switching-chain support and dynamics")
            unknown = set(names) - result.action_probabilities.keys()
            if unknown:
                raise ValueError(f"expected switching-chain selector edges, got {sorted(unknown)}")
            marginals = {name: result.action_probabilities[name] for name in names}
            status = RunStatus.CONVERGED if exact else result.status
            if not np.isfinite(result.free_energy):
                status = RunStatus.DIVERGED
            return PlanResult(marginals, result.free_energy, status, dispatch,
                              "exact" if exact else "upper", result)
    elif max_paths is not None or max_sweeps is not None or clique_width != 2:
        raise ValueError("chain solver settings do not apply to bp")
    result = engine.run(state, n_iters, tol=tol, **run_options)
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
    return PlanResult(actions, float(energy), result.status, dispatch, contract["evidence_bound"], result)
