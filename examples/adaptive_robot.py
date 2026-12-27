"""A switching position sensor, an unknown plant and two bounded motor commands."""

from pathlib import Path

import numpy as np

from cffg import Engine, RollingAgent, compile_template, save_bundle
from cffg.kernels import conj
from cffg.core import (BlobRef, BoundaryFactorization, FactorSpec, GaussianFilterSpec,
                       GaussianPlanSpec, LearnableSpec, MomentProjection, PortRole,
                       PortSpec, RegimeSpec, Template, VariableSpec, moment_matching)
from cffg.vm.learn import Learnables


def window(planning):
    t = Template("robot_plan" if planning else "robot_filter")
    a = {
        "plant": np.array([[1., .8, .45], [0., .85, .9]]),
        "bias": np.zeros(2), "process": np.array([[.04, .01], [.01, .07]]),
        "modes": np.array([.5, .5]),
        "H": np.array([[[1., 0.]], [[1., 0.]]]),
    }

    def variable(name, dim=1, *, cardinality=0, data=False):
        t.variables[name] = (VariableSpec(name, cardinality=cardinality) if cardinality
                             else VariableSpec(name, dim=dim))
        if data:
            t.ports[name] = PortSpec(name, name, PortRole.DATA)
        return name

    def node(name, kind, edges, **roles):
        t.factors[name] = FactorSpec(name, kind, edges, param_blobs=roles)

    def limit(name, edge, port=None):
        edges = {"in": edge}
        if port:
            edges["out"] = variable(port, 2, data=True)
        t.factors[name] = FactorSpec(name, "gaussian_range" if port else "gaussian_interval",
                                     edges, param_blobs={} if port else {"bounds": "limits"},
                                     interval_coordinate=0)
        t.constraints.append(moment_matching(name, "in", MomentProjection.GAUSSIAN))

    node("mode", "categorical", {"out": variable("s", cardinality=2)}, statistic="modes")
    coordinates = ("position", "velocity")
    base = np.array([[.14, .04], [.04, .12]])
    variable("x0", 2)
    if planning:
        a.update(start=np.array([[-.12, .04], [.12, -.04]]), spread=np.stack([base, base]),
                 limits=np.array([-.65, .65]), rest=np.zeros(1), effort=np.array([[.5]]),
                 target_noise=np.array([[[.18]], [[.22]]]), calibration=np.array([.55, .45]),
                 correction=np.array([[-.08], [.08]]))
        node("prior", "gaussian_mixture", {"out": "x0", "selector": "s"}, mean="start", cov="spread")
        for step in range(2):
            u, bound = variable(f"u{step}"), variable(f"bound{step}")
            node(f"effort{step}", "gaussian", {"out": variable(f"rest{step}")}, mean="rest", cov="effort")
            node(f"fork{step}", "equality", {"a": f"rest{step}", "b": u, "c": bound})
            if step == 1:
                node("split", "equality", {"a": bound, "b": variable("fixed"), "c": variable("live")})
                limit("forecast", "live", "available")
                bound = "fixed"
            limit(f"limit{step}", bound)
            node(f"motion{step}", "gaussian_affine",
                 {"out": variable(f"x{step+1}", 2), "x0": f"x{step}", "x1": u},
                 matrix="plant", offset="bias", cov="process")
        node("calibration", "categorical", {"out": variable("sensor", cardinality=2)},
             statistic="calibration")
        node("position", "gaussian_mixture_linear",
             {"in": "x2", "out": variable("target", data=True), "selector": "sensor"},
             matrix="H", offset="correction", cov="target_noise")
        t.agent = GaussianPlanSpec(coordinates, "prior", ("drive",), "u0", (0,),
                                   ("target", "available"), RegimeSpec("mode", BoundaryFactorization.JOINT))
    else:
        a.update(start=np.zeros(2), spread=base, persistence=np.array([[.9, .15], [.1, .85]]),
                 bias_by_mode=np.array([[-.5], [.5]]), noise=np.array([[[.08]], [[.08]]]))
        node("prior", "gaussian", {"out": "x0"}, mean="start", cov="spread")
        node("motion", "gaussian_affine", {"out": variable("x1", 2), "x0": "x0",
             "x1": variable("applied", data=True)}, matrix="plant", offset="bias", cov="process")
        node("switch", "matrix_cat", {"in": "s", "out": variable("sensor", cardinality=2)},
             matrix="persistence")
        node("readout", "gaussian_mixture_linear",
             {"in": "x1", "out": variable("reading", data=True), "selector": "sensor"},
             matrix="H", offset="bias_by_mode", cov="noise")
        t.agent = GaussianFilterSpec(coordinates, "prior", ("drive",), "x1", "motion", None,
                                     "reading", "applied", RegimeSpec("mode", BoundaryFactorization.JOINT, "switch"))
    t.blobs = {k: BlobRef(k, k + ".npy") for k in a}
    t.learnables["motor"] = LearnableSpec("motor", "mniw", ("plant", "bias", "process"),
                                         () if planning else ("motion",))
    return t, a


def bundles(folder):
    paths = [Path(folder) / name for name in ("plan.cffgz", "filter.cffgz")]
    for path, planning in zip(paths, (True, False)):
        t, a = window(planning)
        prior = conj.MNIW(np.c_[a["plant"], a["bias"]], 8 * np.eye(4), 8 * a["process"], 8.)
        learning = Learnables(Engine(compile_template(t, arrays=a)), priors={"motor": prior})
        save_bundle(path, t, a, learnables=learning)
    return paths


def episode(folder):
    """Replan after an override and restart with a command outstanding."""
    paths = bundles(folder)
    agent = RollingAgent.from_gaussian_bundles(*paths, tol=1e-5)
    checkpoint = Path(folder) / "outstanding.npz"
    for tick, (goal, applied, reading) in enumerate(((2., -.2, [.9]), (-1.5, .3, None), (-1., .1, [-.4]))):
        preview = {"target": [goal], "available": [-.6, .35]}
        decision = agent.propose(preview)
        if tick == 1:
            agent.checkpoint(checkpoint)
            agent = RollingAgent.from_gaussian_bundles(*paths, tol=1e-5)
            agent.restore(checkpoint)
            decision = agent.propose(preview)
        mean, _ = agent.observe([applied], reading, tick=tick)
        print(f"tick {tick}  proposed {decision.command[0]:.4f}  applied {applied:.2f}  "
              f"BFE {decision.free_energy:.5f}  state {mean}  modes {agent.regime_belief.probabilities}")


if __name__ == "__main__":
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as root:
        episode(root)
