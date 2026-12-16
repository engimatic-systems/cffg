"""Studio DATA schemas shared by job admission and isolated execution."""

import numpy as np

from cffg.core.gaussian_agent import range_ports
from cffg.core.ir import PortRole
from cffg.core.plates import expand_plates


def contract(template):
    t = expand_plates(template)
    ranges = range_ports(t)
    return {
        name: {
            "family": v.family,
            "dimension": v.dim,
            "cardinality": v.cardinality,
            "ef": v.ef,
            **({"interval": True} if name in ranges else {}),
        }
        for name, p in t.ports.items()
        if p.role == PortRole.DATA
        for v in (t.variables[p.variable],)
    }


def random_observations(ports, seed):
    rng = np.random.default_rng(seed)
    out = {}
    for name, p in sorted(ports.items()):
        if p.get("interval"):
            out[name] = sorted(rng.normal(size=2).tolist())
        elif p["family"] == "gaussian":
            out[name] = rng.normal(size=p["dimension"]).tolist()
        elif p["family"] == "discrete":
            out[name] = int(rng.integers(p["cardinality"]))
        elif p["ef"] == "poisson":
            out[name] = int(rng.poisson(3))
        elif p["ef"] == "bernoulli":
            out[name] = int(rng.integers(2))
        else:
            raise ValueError(f"Supply observations for {name} ({p['ef']})")
    return out


def validate_tape(ports, obs):
    if not isinstance(obs, dict) or obs.keys() != ports.keys():
        raise ValueError(
            "Observation names must exactly match DATA ports: " + ", ".join(ports)
        )
    for name, value in obs.items():
        if value is None:
            continue
        a = np.asarray(value)
        if a.dtype.kind not in "fibu" or not np.isfinite(a).all():
            raise ValueError(f"{name}: expected finite numeric observations")
        p = ports[name]
        if p["family"] == "gaussian" and a.shape != (p["dimension"],):
            raise ValueError(f"{name}: expected a vector of length {p['dimension']}")
        if p.get("interval") and (a.dtype.kind == "b" or a[0] > a[1]):
            raise ValueError(f"{name}: expected ordered interval endpoints")
        if p["family"] == "discrete" and (
            a.ndim or a.dtype.kind not in "iu" or not 0 <= int(a) < p["cardinality"]
        ):
            raise ValueError(
                f"{name}: expected a categorical index in 0..{p['cardinality'] - 1}"
            )
