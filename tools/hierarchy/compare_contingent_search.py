"""Enumerate physical losses for contingent, open-loop, and every-tick H5 plans."""

import argparse
import json
import sys
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
from oracles import behavioral_epistemics as cue

from cffg.agents.agent import RollingAgent
from cffg.agents.contingent_search import ContingentSearch


def compare(cue_cost):
    horizon = 4
    task = cue.CueTask(cue_quality=.9, cue_cost=cue_cost, reward_utility=4.)
    d, Bs = cue.initial_state(), cue.transition_stack()
    A, c = cue.observation_matrix(task), cue.goal_statistic(task)
    search = ContingentSearch(d=d, Bs=Bs, A=A, c=c, depth=horizon - 1).solve()
    agent = RollingAgent.from_templates(
        plan=cue.build_costly_cue(task, steps=horizon),
        filter=cue.build_costly_cue(task, past=1, steps=1),
        horizon=horizon, select="map", seed=0, n_sweeps=400,
    )
    first = agent.act()
    marginals = agent.plan.marginals(agent.last_plan_result.require_converged())
    open_loop = tuple(int(np.argmax(marginals[f"u{t}"])) for t in range(1, horizon + 1))

    def score(history, belief, policy, directory):
        tick = len(history)
        if policy == "rolling":
            action = first if tick == 0 else agent.act()
        elif policy == "contingent":
            action = search.action(history)
        else:
            action = open_loop[tick]
        joint = A * (Bs[action] @ belief)
        mass = joint.sum(axis=1)
        loss = float(mass @ -np.log(c))
        if tick + 1 == horizon:
            return loss
        if policy == "rolling":
            checkpoint = directory / f"tick-{tick}.npz"
            agent.checkpoint(checkpoint)
        terms = [loss]
        for o in np.flatnonzero(mass):
            if policy == "rolling":
                agent.restore(checkpoint)
                agent.observe(action, int(o))
            terms.append(mass[o] * score((*history, o), joint[o] / mass[o], policy, directory))
        return fsum(terms)

    with TemporaryDirectory() as path:
        losses = {name: score((), d, name, Path(path))
                  for name in ("open_loop", "contingent", "rolling")}
    if not np.isclose(search.expected_loss, losses["contingent"], rtol=64 * np.finfo(float).eps):
        raise AssertionError("selected commitment disagrees with independent physical evaluation")
    return dict(cue_cost=cue_cost, horizon=horizon, histories=sum(len(c) ** t for t in range(horizon)),
                rolling_first=first, open_loop=open_loop, contingent_first=search.action(),
                expanded_actions=search.expanded_actions, dominated_actions=search.dominated_actions,
                expected_losses=losses)


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cue-cost", type=float, default=2.8)
    print(json.dumps(compare(parser.parse_args().cue_cost), indent=2))
