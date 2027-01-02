"""Serialized switched control with a shared regime, an interval and slow DATA choices."""

from dataclasses import replace

import numpy as np

from cffg import Engine, Learnables, RollingAgent, save_bundle
from cffg.core import (
    BlobRef, ClockSpec, Component, EventSource, LearnableSpec, PlanOptions, Rate, TerminationGate,
)
from shared_context_fixture import shared_window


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
