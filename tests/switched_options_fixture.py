"""Serialized switched control with a shared regime, an interval and slow DATA choices."""

from dataclasses import replace

import numpy as np
import pytest

from cffg import Engine, Learnables, RollingAgent, RunStatus, save_bundle
from cffg.core import (
    BlobRef, ClockSpec, Component, EventSource, LearnableSpec, PlanOptions, Rate, TerminationGate,
)
from shared_context_fixture import shared_window
from switched_options_reference import plan


K = np.array([[.99, .01], [.01, .99]])
PRIOR = np.array([.75, .25])
GAINS = np.array([1., -1.])
GOALS = np.array([1.5, -1.5])
OPTIONS = {"up": .75, "down": -.75}


def write_pair(folder, *, hold=24, kernel=K, gains=GAINS, masses=PRIOR, learn=True, bounded=True,
               commit=24, goals=GOALS):
    paths = folder / "plan.cffgz", folder / "filter.cffgz"
    for path, plan in zip(paths, (True, False), strict=True):
        t, a, priors = shared_window(plan, horizon=1, factorized=True, bounded=bounded, dim=1,
                                      goals=goals, transition=kernel, masses=masses,
                                      gains=gains, learn=learn)
        bank = {"dynamics": priors} if learn else {}
        if plan:
            t.agent = replace(t.agent, preview_ports=(),
                              options=PlanOptions("reading", tuple(OPTIONS), "targets"))
            t.blobs["targets"] = BlobRef("targets", "targets.npy")
            a["targets"] = np.array(list(OPTIONS.values()))[:, None]
        else:
            timing = ()
            if learn:
                t.learnables["transition"] = LearnableSpec(
                    "transition", "dirichlet", ("jump/matrix",),
                    change_hazard=0. if (kernel == 0).any() else None,
                )
                bank["transition"] = 20. * kernel
                timing = (Component("credit", parameters=("transition", "dynamics"), learn=Rate(commit)),)
            gate = TerminationGate(tuple((name, hold) for name in OPTIONS))
            t.clock = ClockSpec(
                (EventSource("measurement", "reading"), EventSource("stop", kind="stop")), "applied",
                (Component("observation", ("measurement",)), *timing,
                 Component("commitment", gate=gate, infer="ending")),
            )
        learner = Learnables(Engine.from_template(t, arrays=a), priors=bank) if bank else None
        save_bundle(path, t, a, learnables=learner)
    return paths


def load_pair(paths, *, x64=True, seed=10, **kwargs):
    return RollingAgent.from_bundles(*paths, n_sweeps=100, seed=seed,
                                      tol=1.e-7 if x64 else 3.e-5, **kwargs)


def _model(bank):
    params = bank.params["dynamics"]
    return list(zip(params["m"][:, 0].astype(float),
                    params["psi"][:, 0, 0] / params["nu"], strict=True))


def _belief(agent):
    q = agent.regime_belief
    return [(float(p), j, float(m[0]), float(C[0, 0]))
            for j, (p, m, C) in enumerate(zip(q.probabilities, q.means, q.covariances, strict=True))
            if p > 0]


def _plan_check(agent, model, belief, active, tol):
    allowed = (active,) if active is not None else tuple(OPTIONS)
    answers = {name: plan(model, GOALS, OPTIONS[name], belief) for name in allowed}
    request = agent.propose()
    assert request.status is RunStatus.CONVERGED and not request.held
    assert request.objective == "gfe" and request.evidence_bound is None
    assert request.option_held == (active is not None)
    assert request.option == min(answers, key=lambda k: answers[k][0])
    assert tuple(dict(request.option_scores)) == allowed
    for name, score in request.option_scores:
        assert score == pytest.approx(answers[name][0], abs=tol)
    fe, command, weights, rows = answers[request.option]
    assert request.free_energy == pytest.approx(fe, abs=tol)
    assert request.command[0] == pytest.approx(command, abs=tol)
    assert -1. < request.command[0] < 1.
    branches = agent.last_conditional_plans
    assert sum(b.contribution for b in branches) == pytest.approx(fe, abs=tol)
    for branch, mass, (m, C, cost, terms) in zip(branches, weights, rows, strict=True):
        assert np.exp(branch.log_weight) == pytest.approx(mass, abs=tol)
        state = branch.result.require_converged()
        ledger = agent.plan.fe_breakdown(state)
        assert ledger.total == pytest.approx(cost, abs=tol)
        for i, edge in enumerate(("u", "next", "w")):
            mean, cov = agent.plan.gaussian_marginal(state, edge)
            np.testing.assert_allclose([mean.item(), cov.item()], [m[i], C[i, i]], atol=tol)
        limit, = (r for r in ledger.entries if r.owner_name == "limit")
        assert limit.total == pytest.approx(terms["limit"], abs=tol)
        sensor, = (r for r in ledger.entries if r.owner_name == "sensor")
        for key in ("goal_risk", "parent_negative_entropy"):
            assert sensor.components[key] == pytest.approx(terms[key], abs=tol)
    return request
