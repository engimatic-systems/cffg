"""Switched Gaussian windows with one common latent driver and a partial goal."""

import numpy as np

from cffg import Engine, save_bundle
from cffg.core import ConstraintKind, ConstraintSpec, VariableSpec
from cffg.core.equality_tree import plan_equality_tree
from cffg.vm.learn import Learnables
from switched_affine_fixture import windows
from test_multiparent_gaussian import factor


def shared_window(plan, *, horizon=2, goals=(.25, -2.25), signs=(1., -1.), factorized=False,
                  masses=(.8, .2), gains=(1., 1.), dim=2, strength=1., learn=False, **options):
    t, a, priors = windows(plan, dim=dim, masses=masses, gains=gains, learn=learn, **options)
    if not plan:
        return t, a, priors
    k = len(masses)
    del t.factors["fan"]
    flags = [f"choice{i}" for i in range(2, horizon + 1)]
    branches = ["gate", "prior_gate", "target", "predictor", *flags]
    t.variables.update({key: VariableSpec(key, k) for key in branches})
    plan_equality_tree("s", branches, "fan").install(t.variables, t.factors, t.variables["s"])

    for name in ("read", "carry"):
        t.variables[name] = VariableSpec(name, dim=dim)
    factor(t, a, "fork", "equality", {"a": "next", "b": "read", "c": "carry"})
    t.factors["sense"].edges["in"] = "read"
    state = "carry"
    for i, selector in enumerate(flags, 2):
        out = f"x{i}"
        t.variables[out] = VariableSpec(out, dim=dim)
        A = np.tile(np.eye(dim), (k, 1, 1))
        if i == horizon:
            A[:, 0, 0] = signs
        factor(t, a, f"step{i}", "gaussian_mixture_linear",
               {"out": out, "in": state, "selector": selector},
               matrix=A, offset=np.zeros((k, dim)), cov=[.25 * np.eye(dim)] * k)
        state = out
    t.variables.update(w=VariableSpec("w", dim=1), predicted=VariableSpec("predicted", dim=1))
    factor(t, a, "distance", "gaussian_mixture_linear",
           {"out": "w", "in": state, "selector": "target"},
           matrix=[strength * np.eye(1, dim)] * k, offset=-np.asarray(goals)[:, None],
           cov=np.full((k, 1, 1), .25))
    factor(t, a, "sensor", "gaussian_mixture",
           {"out": "predicted", "selector": "predictor"},
           mean=np.zeros((k, 1)), cov=np.full((k, 1, 1), .125))
    factor(t, a, "goal", "gaussian_linear", {"out": "predicted", "in": "w"},
           matrix=[[1.]], offset=[0.], cov=[[4.]])
    t.constraints.append(ConstraintSpec(ConstraintKind.P_SUBSTITUTION, "sensor",
                                        (("substituted_role", "out"),)))
    if factorized:
        t.constraints.append(ConstraintSpec(ConstraintKind.MEAN_FIELD, "goal"))
    return t, a, priors


def shared_bundles(folder, *, clock=None, **options):
    paths = folder / "shared.cffgz", folder / "listen.cffgz"
    for path, plan in zip(paths, (True, False), strict=True):
        t, a, priors = shared_window(plan, **options)
        if not plan:
            t.clock = clock
        learning = (Learnables(Engine.from_template(t, arrays=a), priors={"dynamics": priors})
                    if t.learnables else None)
        save_bundle(path, t, a, learnables=learning)
    return paths, priors
