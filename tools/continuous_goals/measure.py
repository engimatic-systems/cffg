"""Measure two continuous state goals and render the accompanying offline guide.

Run from the repository root on CPU:
JAX_PLATFORMS=cpu uv run --frozen python tools/continuous_goals/measure.py --output /tmp/continuous-goals
"""

import argparse
import hashlib
import json
import math
import subprocess
import tempfile
from pathlib import Path
from statistics import NormalDist

import cffg
import jax
import numpy as np
from cffg import Engine, RunStatus, compile_template, goals, load_bundle, save_bundle
from cffg.core.ir import BlobRef, FactorSpec, PortRole, PortSpec, Template, VariableSpec


def runtime_identity():
    root = Path(cffg.__file__).resolve().parent
    files = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(root.rglob("*.py"))}
    git = ["git", "-C", str(root)]
    changes = subprocess.check_output([*git, "status", "--porcelain", "--", "."], text=True)
    commit = subprocess.check_output([*git, "log", "-1", "--format=%H", "--", "."], text=True).strip()
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    tree = subprocess.check_output([*git, "rev-parse", "HEAD:src/cffg"], text=True).strip()
    return dict(checkout_commit=head, committed_source_tree=tree,
                source_sha256=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
                python_files=len(files), last_runtime_commit=None if changes else commit,
                working_tree_changes=bool(changes))


def prior(name, variable, family, roles, arrays):
    template = Template(name, variables={"x": variable},
                        factors={"prior": FactorSpec("prior", family, {"out": "x"}, param_blobs=roles)},
                        ports={"goal": PortSpec("goal", "x", PortRole.GOAL)},
                        blobs={key: BlobRef(key, key + ".npy") for key in arrays})
    return template, arrays


def run(model, rule):
    template, arrays = goals.lower(*model, bindings={"x": {"edge": "x", "role": "state"}},
                                    goals={"setting": rule}, dtype=np.float64)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "state.cffgz"
        save_bundle(path, template, arrays)
        bundle = load_bundle(path)
        engine = Engine(compile_template(bundle.template, arrays=bundle.arrays))
        return engine, engine.run(engine.init_state(), 40, tol=1e-11)


def band_mass(mean, sd, lo, hi):
    dist = NormalDist(mean, sd)
    return dist.cdf(hi) - dist.cdf(lo)


def alignment_cases():
    arrays = {"center": np.array([0., 2.]), "spread": np.diag([4., 9.])}
    model = prior("alignment", VariableSpec("x", dim=2), "gaussian",
                  {"mean": "center", "cov": "spread"}, arrays)
    rows = []
    for target, sd in [(4., 2.), (4., 1.), (-4., 1.)]:
        engine, result = run(model, goals.var("x")[0].near(target).prefer(sd=sd))
        state = result.require_converged()
        mean, cov = map(np.asarray, engine.gaussian_marginal(state, "x"))
        bfe = float(engine.bfe(state))
        interval = [target - 1, target + 1]
        within = band_mass(mean[0], math.sqrt(cov[0, 0]), *interval)

        # Product of a prior N(0,4) and a normalized target reading N(target,sd²).
        v = 1 / (1/4 + 1/sd**2)
        m = v * target/sd**2
        reference_bfe = -math.log(NormalDist(0., math.sqrt(4 + sd**2)).pdf(target))
        reference_mass = band_mass(m, math.sqrt(v), *interval)
        np.testing.assert_allclose(mean, [m, 2.], rtol=0, atol=1e-10)
        np.testing.assert_allclose(cov, np.diag([v, 9.]), rtol=0, atol=1e-10)
        np.testing.assert_allclose([bfe, within], [reference_bfe, reference_mass], rtol=0, atol=1e-10)
        rows.append(dict(target=target, goal_sd=sd, precision=1/sd**2, mean=mean.tolist(),
                         covariance=cov.tolist(), tolerance_band=interval, band_mass=within,
                         prior_band_mass=band_mass(0., 2., *interval), bfe=bfe, status=result.status.value,
                         reference=dict(mean_x=m, variance_x=v, band_mass=reference_mass, bfe=reference_bfe)))
    return rows


def overlap(lo, hi, band):
    return max(0., min(hi, band[1]) - max(lo, band[0]))


def gauge_cases():
    arrays = {key: np.zeros((1, 8)) for key in ("lower", "upper", "log_height")}
    arrays["upper"][0, 0] = 10.
    arrays["log_height"][0, 0] = -math.log(10.)
    arrays.update(count=np.ones(1, np.int32), tails=np.zeros((1, 2), bool))
    model = prior("gauge", VariableSpec("x", interval_dim=1, interval_capacity=8),
                  "interval_potential", {key: key for key in arrays}, arrays)
    rows = []
    for band, cost in [([4., 6.], math.log(4.)), ([4., 6.], None), ([12., 14.], None)]:
        region = goals.var("x").between(*band)
        rule = region.allow() if cost is None else region.prefer(miss_cost=cost)
        engine, result = run(model, rule)
        prior_mass = overlap(0., 10., band) / 10.
        weight = 0. if cost is None else math.exp(-cost)
        z = prior_mass + weight * (1 - prior_mass)
        row = dict(band=band, miss_cost=cost, outside_weight=weight, prior_band_mass=prior_mass,
                   status=result.status.value, cells=[], band_mass=None, bfe=None,
                   reference=dict(normalizer=z, band_mass=None, bfe=None))
        if z == 0:
            if result.status != RunStatus.INFEASIBLE or not np.isposinf(result.fe_trace[-1]):
                raise ValueError("Disjoint hard support must report infeasible with positive infinite energy")
            row["bfe_class"] = "positive_infinity"
        else:
            state = result.require_converged()
            marginal = engine.interval_marginals(state)["x"]
            cells = [(float(lo), float(hi), math.exp(float(log_height)))
                     for lo, hi, log_height in zip(marginal.lower[0, :marginal.count[0]],
                                                   marginal.upper[0, :marginal.count[0]],
                                                   marginal.log_height[0, :marginal.count[0]])]
            mass = sum(overlap(lo, hi, band) * density for lo, hi, density in cells)
            total = sum((hi - lo) * density for lo, hi, density in cells)
            bfe = float(engine.bfe(state))
            reference_bfe = -math.log(z)
            np.testing.assert_allclose([mass, total, bfe], [prior_mass / z, 1., reference_bfe],
                                       atol=1e-10, rtol=0)
            row.update(cells=cells, band_mass=mass, bfe=bfe, bfe_class="finite",
                       reference=dict(normalizer=z, band_mass=prior_mass / z, bfe=reference_bfe))
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with jax.enable_x64(True):
        runtime = runtime_identity()
        evidence = dict(schema_version=1, backend=jax.default_backend(), dtype="float64",
                        jax_version=jax.__version__, runtime_sha256=runtime["source_sha256"],
                        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                        alignment_prior=dict(mean=[0., 2.], covariance=[[4., 0.], [0., 9.]]),
                        gauge_prior=dict(support=[0., 10.], density=.1),
                        alignment=alignment_cases(), gauge=gauge_cases())
    raw = json.dumps(evidence, indent=2, sort_keys=True, allow_nan=False) + "\n"
    template = Path(__file__).with_name("guide.html").read_text()
    token = "__CONTINUOUS_GOAL_MEASUREMENTS__"
    if template.count(token) != 1:
        raise ValueError("Expected one evidence placeholder")
    page = template.replace(token, raw.replace("<", "\\u003c"))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "evidence.json").write_text(raw)
    (args.output / "index.html").write_text(page)
    driver_path = Path(__file__)
    provenance = dict(runtime=runtime, driver_sha256=evidence["driver_sha256"],
                      guide_template_sha256=hashlib.sha256(template.encode()).hexdigest(),
                      evidence_sha256=hashlib.sha256(raw.encode()).hexdigest(),
                      guide_sha256=hashlib.sha256(page.encode()).hexdigest(),
                      reproduction=__doc__.strip(),
                      editorial=json.loads(driver_path.with_name("editorial.json").read_text()))
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
