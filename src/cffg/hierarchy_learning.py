"""Posterior predictive transition tables for exact two-clock filtering."""

import jax.numpy as jnp
import numpy as np

from cffg.compiler import compile_template
from cffg.engine import Engine
from cffg.learn import Learnables, FAMILIES


class TransitionLearning:
    """Reconstruct a transition posterior from one clock's accumulated joint."""

    def __init__(self, template, arrays, priors, kind, digest):
        self.engine = Engine(compile_template(template, arrays=arrays))
        self.learner = Learnables(self.engine, priors)
        if len(self.learner.plans) != 1:
            raise ValueError("declare one transition learner per clock")
        name, plan = next(iter(self.learner.plans.items()))
        transition, = (f.name for f in template.factors.values() if f.type == kind)
        if (plan.ftype != kind or plan.family != "dirichlet" or plan.sources != (transition,)
                or plan.change_hazard is not None):
            raise ValueError("hierarchy learning requires a stationary transition Dirichlet")
        self.name = name
        self.family = FAMILIES[plan.family]
        digest.update(name.encode())
        digest.update(self.learner.initial_params[name]["alpha"].tobytes())

    def candidate(self, statistics):
        # The kernel already returns [selector, destination, source] or
        # [destination, source]. Never factor this into independent marginals.
        name = self.name
        prior = self.learner.initial_params
        posterior = self.family.fold(prior[name], {"n": np.asarray(statistics, dtype=float)})
        updated = Learnables.from_persistent_state(self.engine, prior, {name: posterior})
        # The next categorical draw integrates the table against its posterior.
        # This normalized predictive keeps missing observations neutral.
        probabilities = updated.expected(name)
        logs = jnp.asarray(np.log(probabilities), statistics.dtype)
        if not np.isfinite(logs).all():
            raise ValueError("nonfinite hierarchy posterior predictive")
        return updated, logs


def transition_learning(template, arrays, priors, kind, digest):
    if template.learnables or priors:
        return TransitionLearning(template, arrays, priors, kind, digest)
    return None
