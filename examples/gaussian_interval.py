"""Write, reload and solve an affine model with a box on the second control."""

import argparse
from pathlib import Path

import numpy as np


def interval_model(kind="gaussian_interval", bounds=(0., np.inf), correlation=.6):
    from cffg.core import (BlobRef, FactorSpec, MomentProjection, PortRole, PortSpec,
                           Template, VariableSpec, moment_matching)

    t = Template("bounded_controls")
    t.variables = {edge: VariableSpec(edge, dim=2) for edge in ("state", "controls")}
    arrays = dict(m=np.zeros(2), P=np.array([[1., correlation], [correlation, 1.]]),
                  A=np.eye(2), b=np.zeros(2), Q=.25 * np.eye(2))
    t.factors["prior"] = FactorSpec("prior", "gaussian", {"out": "state"},
                                    param_blobs={"mean": "m", "cov": "P"})
    t.factors["plant"] = FactorSpec("plant", "gaussian_linear", {"in": "state", "out": "controls"},
                                    param_blobs={"matrix": "A", "offset": "b", "cov": "Q"})
    edges = {"in": "controls"}
    params = {}
    if kind == "gaussian_range":
        edges["out"] = "reading"
        t.variables["reading"] = VariableSpec("reading", dim=2)
        t.ports["reading"] = PortSpec("reading", "reading", PortRole.DATA)
    else:
        params["bounds"] = "box"
        arrays["box"] = np.array(bounds)
    t.factors["bound"] = FactorSpec("bound", kind, edges, param_blobs=params, interval_coordinate=1)
    t.constraints.append(moment_matching("bound", "in", MomentProjection.GAUSSIAN))
    t.blobs = {k: BlobRef(k, k + ".npy") for k in arrays}
    return t, arrays


def main():
    from cffg import Engine, compile_template
    from cffg.vm.bundle import load_bundle, save_bundle

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="output .cffgz file")
    args = parser.parse_args()
    template, arrays = interval_model("gaussian_box", (0., 1.))
    save_bundle(args.path, template, arrays)
    bundle = load_bundle(args.path)
    engine = Engine(compile_template(bundle.template, arrays=bundle.arrays))
    state = engine.run(engine.init_state(), 30, tol=1e-6).require_converged()
    moments = engine.gaussian_node_stats(state)["bound"]
    print("Conditional control means", moments["tilted_mean"])
    print("Control covariance", moments["tilted_covariance"])
    print("Free energy in nats", engine.bfe(state))


if __name__ == "__main__":
    main()
