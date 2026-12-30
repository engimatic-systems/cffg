"""Studio DATA schemas shared by job admission and isolated execution."""

from numbers import Integral, Real

import numpy as np

from cffg.core.gaussian_agent import range_ports
from cffg.core.ir import PortRole
from cffg.core.plates import expand_plates
from cffg.kernels.gaussian_interval_kernels import validate_range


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


def _range_reading(value, dimension, dtype):
    pair = np.asarray(value, dtype=object)
    if pair.shape != (2,) or any(
        x is not None and (isinstance(x, bool) or not isinstance(x, Real)) for x in pair
    ):
        raise ValueError("expected two numeric endpoints or null for an open end")
    lower, upper = pair
    reading = [-np.inf if lower is None else lower, np.inf if upper is None else upper]
    # Keep the original width and infinities until Engine.bind_data encodes them.
    validate_range(reading, dimension, dtype=dtype)
    return reading


def portable_observations(ports, readings):
    """Represent open endpoints as JSON null while keeping missing readings distinct."""
    def endpoint(x):
        # Integer and floating JSON literals have distinct tape digests.
        if isinstance(x, Integral):
            return int(x)
        return None if np.isinf(x) else float(x)

    return {
        name: [endpoint(x) for x in value]
        if value is not None and ports[name].get("interval") else value
        for name, value in readings.items()
    }


def validate_tape(ports, obs, *, dtype=None):
    """Validate for the execution dtype and return readings ready for Engine.bind_data."""
    if not isinstance(obs, dict) or obs.keys() != ports.keys():
        raise ValueError(
            "Observation names must exactly match DATA ports: " + ", ".join(ports)
        )
    readings = dict(obs)
    for name, value in obs.items():
        if value is None:
            continue
        p = ports[name]
        if p.get("interval"):
            try:
                readings[name] = _range_reading(value, p["dimension"], dtype)
            except (ValueError, OverflowError) as error:
                raise ValueError(f"{name}: {error}") from None
            continue
        a = np.asarray(value)
        if a.dtype.kind not in "fibu" or not np.isfinite(a).all():
            raise ValueError(f"{name}: expected finite numeric observations")
        if p["family"] == "gaussian" and a.shape != (p["dimension"],):
            raise ValueError(f"{name}: expected a vector of length {p['dimension']}")
        if p["family"] == "discrete" and (
            a.ndim or a.dtype.kind not in "iu" or not 0 <= int(a) < p["cardinality"]
        ):
            raise ValueError(
                f"{name}: expected a categorical index in 0..{p['cardinality'] - 1}"
            )
    return readings
