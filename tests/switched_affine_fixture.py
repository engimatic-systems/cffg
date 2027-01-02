"""Small public rolling windows with different conditional gains."""

import numpy as np

from cffg import Engine, save_bundle
from cffg.core import (
    BlobRef, BoundaryFactorization, FactorSpec, GaussianFilterSpec, GaussianPlanSpec,
    LearnableSpec, MomentProjection, PortRole, PortSpec, RegimeSpec, Template, VariableSpec,
    moment_matching,
)
from cffg.kernels import conj
from cffg.vm.learn import Learnables
from test_multiparent_gaussian import factor


def windows(plan, *, masses=(.8, .1, .1), gains=(1., -1., 0.), transition=None,
            bounded=False, learn=True, dim=1):
    t = Template("look" if plan else "read")
    a = {}
    k = len(gains)
    for name, width in (("x", dim), ("u", 1), ("next", dim), ("y", 1)):
        t.variables[name] = VariableSpec(name, dim=width)
    t.variables["s"] = VariableSpec("s", k)
    factor(t, a, "modes", "categorical", {"out": "s"}, statistic=masses)
    regime = RegimeSpec("modes", BoundaryFactorization.JOINT, None if plan else "jump")
    axes = tuple(f"axis{i}" for i in range(dim))
    t.ports["reading"] = PortSpec("reading", "y", PortRole.DATA)
    t.variables["gate"] = VariableSpec("gate", k)
    action = "u"
    if plan:
        t.variables["prior_gate"] = VariableSpec("prior_gate", k)
        factor(t, a, "fan", "equality", {"a": "s", "b": "gate", "c": "prior_gate"})
        factor(t, a, "prior", "gaussian_mixture", {"out": "x", "selector": "prior_gate"},
               mean=np.zeros((k, dim)), cov=[np.eye(dim)]*k)
        factor(t, a, "control", "gaussian", {"out": "u"}, mean=[0.], cov=[[1.]])
        if bounded:
            action = "act"
            t.variables.update(act=VariableSpec("act", dim=1), check=VariableSpec("check", dim=1))
            factor(t, a, "split", "equality", {"a": "u", "b": "act", "c": "check"})
            a["bounds"] = np.array([-1., 1.])
            t.blobs["bounds"] = BlobRef("bounds", "bounds.npy")
            t.factors["limit"] = FactorSpec("limit", "gaussian_interval", {"in": "check"},
                                           param_blobs={"bounds": "bounds"}, interval_coordinate=0)
            t.constraints.append(moment_matching("limit", "in", MomentProjection.GAUSSIAN))
        t.agent = GaussianPlanSpec(axes, "prior", ("d",), "u", (0,), ("reading",), regime=regime)
    else:
        factor(t, a, "prior", "gaussian", {"out": "x"}, mean=np.zeros(dim), cov=np.eye(dim))
        factor(t, a, "jump", "matrix_cat", {"in": "s", "out": "gate"},
               matrix=np.eye(k) if transition is None else transition)
        t.ports["applied"] = PortSpec("applied", "u", PortRole.DATA)
        t.agent = GaussianFilterSpec(axes, "prior", ("d",), "next", "step", None, "reading",
                                     control_port="applied", regime=regime)
    matrix = [np.c_[.5 * np.eye(dim), b * np.eye(dim, 1)] for b in gains]
    factor(t, a, "step", "gaussian_switched_affine",
           {"out": "next", "x0": "x", "x1": action, "selector": "gate"},
           matrix=matrix, offset=np.zeros((k, dim)), cov=[.25 * np.eye(dim)]*k)
    factor(t, a, "sense", "gaussian_linear", {"out": "y", "in": "next"},
           matrix=np.eye(1, dim), offset=[0.], cov=[[.5]])
    priors = tuple(conj.MNIW(np.c_[m, np.zeros(dim)], np.eye(dim+2), .25*(dim+3)*np.eye(dim),
                             dim+3.) for m in matrix)
    if learn:
        t.learnables["dynamics"] = LearnableSpec("dynamics", "component_mniw",
            ("step/matrix", "step/offset", "step/cov"), () if plan else ("step",))
    return t, a, priors


def bundles(folder, **options):
    paths = folder / "look.cffgz", folder / "read.cffgz"
    for path, plan in zip(paths, (True, False), strict=True):
        t, arrays, priors = windows(plan, **options)
        learning = (Learnables(Engine.from_template(t, arrays=arrays), priors={"dynamics": priors})
                    if t.learnables else None)
        save_bundle(path, t, arrays, learnables=learning)
    return paths, priors
