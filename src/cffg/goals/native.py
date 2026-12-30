"""Incidence and source ownership for single-slice continuous BFE goals."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass

from cffg.core.edits import _attach_branches
from cffg.core.ir import BlobRef, ConstraintKind, ConstraintSpec, PortRole
from cffg.kernels.registry import BUILTIN_KERNELS, kernel_for

from .numeric import validate_numeric_units


def goal_branch(t, edge, prefix):
    ports = t.ports_of(edge)
    if ports and ports[0].role is PortRole.GOAL:
        del t.ports[ports[0].name]
        return edge
    alias = f"{prefix}_tap/goal"
    _attach_branches(t, edge, (alias,), PortRole.GLUE, f"{prefix}_tap")
    port = t.ports.pop(alias)
    return port.variable


def add_blobs(t, points, prefix, parameters):
    refs = {}
    for role, array in parameters.items():
        name = f"{prefix}_{role}"
        t.blobs[name] = BlobRef(name, f"{name}.npy")
        points[name] = array
        refs[role] = name
    return refs


@dataclass(frozen=True)
class _Target:
    role: str
    objective: str
    indices: tuple[int, ...] | None


def _binding(t, bindings, rule):
    if len(rule.names) != 1:
        raise ValueError("a native goal needs one source edge; bind a joint state for affine projections")
    logical, = rule.names
    binding = bindings.get(logical)
    if not isinstance(binding, Mapping) or set(binding) - {"edge", "role", "generator", "units", "indices"}:
        raise ValueError(f"expected a numeric slice binding with edge and role for {logical!r}")
    edge, role = binding.get("edge"), binding.get("role")
    var = t.variables.get(edge) if isinstance(edge, str) else None
    if var is None or var.family not in ("gaussian", "interval"):
        raise ValueError(f"{edge!r} must name a Gaussian or interval edge")
    if "units" in binding:
        validate_numeric_units(rule, {logical: {"units": binding["units"], "dim": var.dim or var.interval_dim}})
    if role not in ("state", "action", "predicted_observation"):
        raise ValueError(f"unsupported bound role {role!r}")
    objective = rule.objective or ("gfe" if role == "predicted_observation" else "bfe")
    if objective == "gfe" and (not var.dim or role != "predicted_observation"):
        raise ValueError(f"numeric GFE requires a generated Gaussian mixture output on {edge!r}")
    if role != "predicted_observation" and "generator" in binding:
        raise ValueError("only a predicted observation identifies its generator")
    indices = binding.get("indices")
    if "indices" in binding:
        if (role != "action" or not var.dim or not isinstance(indices, (tuple, list))
                or any(type(i) is not int for i in indices) or sorted(indices) != list(range(var.dim))):
            raise ValueError("action indices must permute the full Gaussian command edge")
        indices = None if tuple(indices) == tuple(range(var.dim)) else tuple(indices)
    return edge, _Target(role, objective, indices), binding.get("generator")


def _owners(t, edge, role, objective, entries):
    var = t.variables[edge]
    ends = [(f, r) for f in t.factors.values() for r, v in f.all_edges().items() if v == edge]
    if any(p.role is PortRole.DATA for p in t.ports_of(edge)):
        raise ValueError("a planning goal cannot consume a DATA port")
    if any(c.target == edge and c.kind is ConstraintKind.DELTA for c in t.constraints):
        raise ValueError("a numeric BFE goal needs a non-clamped target edge")
    supported = ({"gaussian", "gaussian_linear", "gaussian_affine", "equality"} if var.dim else
                 {"interval_potential", "interval_activation", "equality"})
    mixtures = {"gaussian_mixture", "gaussian_mixture_linear"}
    if var.dim:
        supported |= mixtures
    for f, r in ends:
        if f.type not in supported or r in f.param_edges:
            raise ValueError(f"unsupported numeric BFE endpoint {f.name!r} ({f.type})")
        if kernel_for(f.type) is not BUILTIN_KERNELS.get(f.type):
            raise ValueError(f"requires the built-in {f.type} kernel at {f.name!r}")
        if ((objective != "gfe" or f.type not in mixtures)
                and any(c.target == f.name and c.kind is not ConstraintKind.DELTA for c in t.constraints)):
            raise ValueError(f"existing constraint on {f.name!r} conflicts with numeric BFE")
    if role != "predicted_observation":
        return None

    possible = [(f.name, r) for f, r in ends if r == "out"]
    generators = set()
    for _, _, generator in entries:
        if generator is None:
            if len(ends) != 1 or len(possible) != 1:
                raise ValueError("interior observations require an explicit generator (factor, 'out')")
            generators.add(possible[0])
        elif (isinstance(generator, (list, tuple)) and len(generator) == 2
              and tuple(generator) in possible):
            generators.add(tuple(generator))
        else:
            raise ValueError("generator must name an incident numeric output (factor, 'out')")
    if len(generators) != 1:
        raise ValueError("goals on the same observation need the same generator")
    owner, _ = generators.pop()
    if objective == "gfe":
        factor = t.factors[owner]
        if factor.type not in mixtures:
            raise ValueError("Gaussian GFE requires a gaussian_mixture or gaussian_mixture_linear output")
        if any(p.role is not PortRole.GOAL for p in t.ports_of(edge)):
            raise ValueError("hybrid GFE requires a GOAL port or directly facing fixed Gaussian preference")
        if factor.type == "gaussian_mixture_linear" and t.degree(factor.edges["in"]) != 2:
            raise ValueError("hybrid GFE requires a proper facing state model on the interior input")
        bead = ConstraintSpec(ConstraintKind.P_SUBSTITUTION, owner, (("substituted_role", "out"),))
        existing = [c for c in t.constraints if c.target == owner and c.kind is not ConstraintKind.DELTA]
        if any(c != bead for c in existing):
            raise ValueError(f"incompatible existing hybrid GFE constraint on {owner!r}")
        if len(existing) != 1:
            t.constraints = [c for c in t.constraints if c != bead] + [bead]
    peers = [f for f, _ in ends if f.name != owner]
    if peers and peers[0].type != ("gaussian" if var.dim else "interval_potential"):
        raise ValueError("interior predicted output must face a single matching fixed preference")
    return peers[0] if peers else None


def install_numeric(t, points, bindings, goals, dtype):
    from .native_gaussian import install_gaussian
    from .native_interval import install_interval

    grouped = defaultdict(list)
    for name, rule in goals.items():
        if not isinstance(name, str) or not name:
            raise ValueError("each goal needs a nonempty string ID")
        try:
            edge, target, generator = _binding(t, bindings, rule)
        except ValueError as exc:
            raise ValueError(f"goal {name!r}: {exc}") from exc
        grouped[edge].append((name, target, generator))

    # A fresh namespace keeps unrelated, tied or file-backed arrays intact.
    occupied = set(t.variables) | set(t.factors) | set(t.blobs) | set(t.ports) | set(points)
    paths = {blob.path for blob in t.blobs.values()}
    index = 0
    for edge, entries in sorted(grouped.items()):
        while True:
            prefix = f"numeric_goal_{index}"
            index += 1
            if not any(n.startswith(prefix + "_") for n in occupied | paths):
                break
        try:
            targets = {target for _, target, _ in entries}
            if len(targets) != 1:
                raise ValueError("inconsistent bound roles, objectives or indices on the same edge")
            target = targets.pop()
            peer = _owners(t, edge, target.role, target.objective, entries)
            rules = [goals[name] for name, _, _ in entries]
            if t.variables[edge].dim:
                install_gaussian(t, points, edge, rules, peer, prefix, dtype,
                                 target.objective, indices=target.indices)
            else:
                install_interval(t, points, edge, rules, prefix, dtype)
        except (ValueError, ArithmeticError) as exc:
            names = ", ".join(name for name, _, _ in entries)
            raise ValueError(f"goals [{names}] on {edge!r}: {exc}") from exc
