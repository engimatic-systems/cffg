"""Lower conditionally independent Gaussian selector effects into local D3 nodes."""

from dataclasses import replace

from cffg.core.ir import ConstraintKind, FactorSpec, VariableSpec
from cffg.core.plate_grid import PlateGrid
from cffg.core.plates import plate_prefix, _scoped


def has_affine_mixtures(t):
    pending = [t]
    seen = set()
    while pending:
        fragment = pending.pop()
        if id(fragment) in seen:
            continue
        seen.add(id(fragment))
        if any(f.type == "gaussian_affine_mixture" for f in fragment.factors.values()):
            return True
        pending.extend(p.fragment for p in fragment.plates.values())
    return False


def _available(base, used):
    name = base
    index = 0
    while name in used:
        index += 1
        name = f"{base}_{index}"
    return name


def lower_affine_mixtures(t):
    """Return executable factors and the scoped names of the original mixtures."""
    factors, variables = dict(t.factors), dict(t.variables)
    centers = set()
    for f in t.factors.values():
        if f.type != "gaussian_affine_mixture":
            continue
        centers.add(f.name)
        if any(
            c.target == f.name
            and c.kind
            in (ConstraintKind.P_SUBSTITUTION, ConstraintKind.MEAN_FIELD, ConstraintKind.MOMENT_MATCHING)
            for c in t.constraints
        ):
            raise ValueError(
                f"factor {f.name!r}: additional node constraints are unsupported on a factored mixture"
            )
        count = sum(role.startswith("x") for role in f.edges)
        selectors = sum(role.startswith("s") for role in f.edges)
        edges = {r: v for r, v in f.edges.items() if not r.startswith("s")}
        for i in range(selectors):
            net = _available(f"{f.name}/effect{i}", variables)
            name = _available(f"{f.name}/component{i}", factors)
            variables[net] = VariableSpec(net, dim=variables[edges["out"]].dim)
            factors[name] = FactorSpec(
                name,
                "gaussian_mixture",
                {"out": net, "selector": f.edges[f"s{i}"]},
                param_blobs={
                    "mean": f.param_blobs[f"component_mean{i}"],
                    "cov": f.param_blobs[f"component_cov{i}"],
                },
            )
            edges[f"x{count + i}"] = net
        factors[f.name] = FactorSpec(
            f.name,
            "gaussian_affine",
            edges,
            param_blobs={r: f.param_blobs[r] for r in ("matrix", "offset", "cov")},
        )
    plates = dict(t.plates)
    for name, plate in t.plates.items():
        if not has_affine_mixtures(plate.fragment):
            continue
        fragment, local = lower_affine_mixtures(plate.fragment)
        plates[name] = replace(plate, fragment=fragment)
        for index in PlateGrid(plate.dims):
            prefix = plate_prefix(name, index)
            centers.update(_scoped(prefix, factor) for factor in local)
    return replace(t, variables=variables, factors=factors, plates=plates), frozenset(centers)
