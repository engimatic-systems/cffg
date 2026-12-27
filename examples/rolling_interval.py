"""Save a two-window controller and feed back a different applied command."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from cffg import Engine, RollingAgent, compile_template, save_bundle
from cffg.kernels import conj
from cffg.core import (
    BlobRef, FactorSpec, GaussianFilterSpec, GaussianPlanSpec, LearnableSpec,
    MomentProjection, PortRole, PortSpec, VariableSpec, moment_matching,
)
from cffg.core.equality_tree import plan_equality_tree
from cffg.vm.learn import Learnables
from gaussian_interval import interval_model


BINDINGS = {"sensor": {"role": "monitor", "data": "reading"},
            "range": {"role": "monitor", "data": "band"}}


def _fork(t, root, *branches):
    for edge in branches:
        t.variables[edge] = VariableSpec(edge, dim=2)
    plan_equality_tree(root, branches, root + "_fork").install(
        t.variables, t.factors, t.variables[root]
    )


def _site(t, name, kind, edge, axis, blob=None):
    edges = {"in": edge}
    if kind == "gaussian_range":
        t.variables[name] = VariableSpec(name, dim=2)
        t.ports[name] = PortSpec(name, name, PortRole.DATA)
        edges["out"] = name
    t.factors[name] = FactorSpec(name, kind, edges, interval_coordinate=axis,
                                 param_blobs={"bounds": blob} if blob else {})
    t.constraints.append(moment_matching(name, "in", MomentProjection.GAUSSIAN))


def window(plan, *, later=(-.3, .8), horizon=2):
    """The second coordinate is a planned action and the first is a position."""
    if horizon < 2:
        raise ValueError("The two control positions require a horizon of at least two")
    t, arrays = interval_model(bounds=later)
    common = (("position", "input"), "prior", ("drive",))
    if plan:
        current = "state"
        arrays["A"] = np.array([[1., .4], [0., .7]])
        arrays["limits"] = np.array([-.8, .8])
        for i in range(horizon - 1):
            source, bounded = f"drive{i}", f"bounded{i}"
            _fork(t, current, source, bounded)
            _site(t, f"limit{i}", "gaussian_interval", bounded, 1, "limits")
            if i + 2 == horizon:
                t.factors["plant"].edges["in"] = source
            else:
                current = f"step{i + 1}"
                t.variables[current] = VariableSpec(current, dim=2)
                name = f"motion{i}"
                t.factors[name] = replace(t.factors["plant"], name=name,
                                          edges={"in": source, "out": current})
        _fork(t, "controls", "final", "goal", "preview")
        t.factors["bound"].edges["in"] = "final"
        arrays["target"] = np.array([.1, 1.5])
        _site(t, "goal_box", "gaussian_box", "goal", 0, "target")
        _site(t, "forecast", "gaussian_range", "preview", 0)
        t.agent = GaussianPlanSpec(*common, "state", (1,), ("forecast",))
    else:
        del t.factors["bound"], arrays["box"]
        t.constraints.clear()
        arrays.update(B=np.array([[.4], [.7]]), A=np.diag([1., 0.]),
                      H=np.array([[1., 0.]]), z=np.zeros(1), R=np.array([[.3]]))
        _fork(t, "controls", "measured", "ranged")
        _site(t, "band", "gaussian_range", "ranged", 0)
        t.variables["y"] = VariableSpec("y", dim=1)
        t.ports["reading"] = PortSpec("reading", "y", PortRole.DATA)
        t.factors["sensor"] = FactorSpec("sensor", "gaussian_linear",
                                         {"in": "measured", "out": "y"},
                                         param_blobs={"matrix": "H", "offset": "z", "cov": "R"})
        t.learnables["sensor"] = LearnableSpec("sensor", "mniw", ("H", "z", "R"), ("sensor",))
        t.agent = GaussianFilterSpec(*common, "controls", "plant", "B", "reading")
    t.blobs = {k: BlobRef(k, k + ".npy") for k in arrays}
    return t, arrays


def windows(folder, **options):
    plan = folder / "plan.cffgz"
    filt = folder / "filter.cffgz"
    save_bundle(plan, *window(True, **options))
    t, a = window(False)
    prior = conj.MNIW(np.column_stack((a["H"], a["z"])), np.eye(3), 4 * a["R"], 4.)
    learning = Learnables(Engine(compile_template(t, arrays=a)), priors={"sensor": prior})
    save_bundle(filt, t, a, learnables=learning)
    return plan, filt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    agent = RollingAgent.from_gaussian_bundles(*windows(args.folder), bindings=BINDINGS, tol=1e-5)
    proposal = agent.propose({"forecast": [.4, 1.]})
    print("Proposed input", proposal.command)
    agent.observe([.2], {"range": [.1, .7], "sensor": [.5]}, tick=proposal.tick)
    print("Next input", agent.propose({"forecast": None}).command)
