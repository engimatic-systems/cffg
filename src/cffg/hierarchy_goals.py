"""Episode cadence for an optional native learned-goal planning window."""

from __future__ import annotations

import copy
from hashlib import sha256

import numpy as np

from cffg.compiler import compile_template
from cffg.core.serialize import structure_hash
from cffg.engine import Engine
from cffg.hierarchy_controls import controlled_tables
from cffg.params import set_params
from cffg.runtime_types import RunStatus, _replace


class GoalWindow:
    def __init__(self, template, arrays):
        self.template = copy.deepcopy(template)
        self.arrays = {k: np.array(v, copy=True) for k, v in arrays.items()}
        if self.template.learnables or set(self.arrays) != set(self.template.blobs):
            raise ValueError("child goal window requires explicit fixed arrays and in-graph goal hyperpriors")
        self.engine = Engine(compile_template(self.template, arrays=self.arrays))
        names = sorted({name for group in self.engine.arena.gfe_groups for name in group.goal_prior_blobs})
        if (not names and template.agent is None) or self.engine.arena.mu3_groups:
            raise ValueError("child goal window requires deterministic learned-goal inference")
        self.priors = {k: self.arrays[k].copy() for k in names}
        self.pending = None
        self.episodes = 0
        digest = sha256(structure_hash(self.template).encode())
        for k, v in sorted(self.arrays.items()):
            digest.update(repr((k, v.shape, v.dtype.str)).encode())
            digest.update(v.tobytes())
        self.identity = digest.hexdigest()

    def _coupled_parameters(self, params, joint, transition, emission):
        agent = self.template.agent
        if len(agent.beliefs) != 1:
            raise ValueError("the child window requires one joint boundary belief")
        prior = agent.beliefs[0].prior
        prior_factor = self.template.factors[prior]
        boundary = prior_factor.edges["out"]
        if self.template.variables[boundary].cardinality != joint.size:
            raise ValueError("child plan prior must span the joint regime and fast state")
        # This replaces the entire prior once, including exact exclusion of
        # unreachable contexts. Multiplication would reuse the slow prior.
        values = joint.astype(float).ravel()
        updates = {prior: {"statistic": values / values.sum()}}
        b, _ = controlled_tables(transition, emission, joint.shape[0])
        if self.template.variables[agent.action].cardinality != len(b):
            raise ValueError("planner action domain differs from the filter")
        for factor in self.template.factors.values():
            if (factor.type == "transition_mixture" and factor.edges["in"] == boundary
                    and factor.edges["selector"] == agent.action):
                updates[factor.name] = {"matrices": b}
        return set_params(self.engine, params, updates)

    def plan(self, n_iters, data, tol, *, joint, transition, emission):
        state = self.engine.init_state()
        if self.priors:
            state = self.engine.with_goal_priors(state, self.priors)
        if self.template.agent is not None:
            params = self._coupled_parameters(state.params, joint, transition, emission)
            state = _replace(state, params=params)
        if data:
            state = self.engine.bind_data(state, data)
        if tol is None:
            tol = np.sqrt(np.finfo(state.messages.dtype).eps)
        result = self.engine.run(state, n_iters, tol=tol, harden_last=0)
        if self.priors and result.status is RunStatus.CONVERGED:
            self.pending = self.engine.goal_prior_updates(result.state)
        return result

    def finish(self):
        if self.pending is None:
            return False
        self.priors, self.pending = self.pending, None
        self.episodes += 1
        return True
