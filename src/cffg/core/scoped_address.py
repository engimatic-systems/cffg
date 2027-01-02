"""Canonical names of objects in nested row-major plate copies."""

from dataclasses import dataclass, replace

from cffg.core.ir import Broadcast, Chain, PortRole
from cffg.core.learning_identity import check_scoped_name
from cffg.core.plate_grid import PlateGrid


def _check_levels(levels):
    if type(levels) is not tuple:
        raise ValueError("plate levels must be a tuple")
    for level in levels:
        if type(level) is not tuple or len(level) != 2:
            raise ValueError("invalid plate level")
        plate, coordinate = level
        check_scoped_name(plate)
        if (type(coordinate) is not tuple or not coordinate
                or any(type(i) is not int or i < 0 for i in coordinate)):
            raise ValueError("invalid plate coordinate")


@dataclass(frozen=True, order=True)
class ScopedAddress:
    levels: tuple[tuple[str, tuple[int, ...]], ...]
    local: str

    def __post_init__(self):
        check_scoped_name(self.local)
        _check_levels(self.levels)

    @property
    def name(self):
        return "/".join([*(part for plate, index in self.levels
                           for part in (plate, *map(str, index))), self.local])

    def record(self):
        return {"copies": [[p, list(i)] for p, i in self.levels], "local": self.local}

    @classmethod
    def resolve(cls, template, name, kind=None):
        """Resolve a surviving declaration without enumerating the copy grid.

        Pass a Template namespace such as "ports" or "learnables" when
        binding a particular kind. A hub belongs to its enclosing copy.
        """
        check_scoped_name(name)
        if kind is not None and kind not in _KINDS:
            raise ValueError(f"unknown declaration kind {kind!r}")
        if kind is not None:
            return _lookup(template, name, kind)
        matches = set()
        for namespace in _KINDS:
            try:
                matches.add(_lookup(template, name, namespace))
            except _Ambiguous:
                raise
            except ValueError:
                continue
        if not matches:
            raise ValueError(f"unknown scoped address {name!r}")
        if len(matches) > 1:
            raise ValueError(f"ambiguous plate address {name!r}")
        return matches.pop()

    @classmethod
    def from_record(cls, template, record, kind=None):
        try:
            address = cls(tuple((p, tuple(idx)) for p, idx in record["copies"]), record["local"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("invalid scoped address") from exc
        if address.record() != record or cls.resolve(template, address.name, kind) != address:
            raise ValueError("noncanonical scoped address")
        return address


_KINDS = ("ports", "variables", "factors", "learnables", "blobs")


def copy_fragment(template, levels):
    """Validate every index, including when no local object is requested."""
    _check_levels(levels)
    for plate, index in levels:
        spec = template.plates.get(plate)
        if spec is None:
            raise ValueError(f"unknown plate {plate!r}")
        PlateGrid(spec.dims).ordinal(index)
        template = spec.fragment
    return template


def _local(template, name, kind, parent):
    if kind in ("ports", "variables", "factors"):
        return name in getattr(template, kind)
    from cffg.core.plates import _with_shared_owners

    view = _with_shared_owners(template) if template.plates else template
    member = getattr(view, kind).get(name)
    if member is None or parent is None:
        return member is not None
    blobs = (name,) if kind == "blobs" else member.blobs
    return all(b in parent.per_copy_blobs or b not in template.blobs for b in blobs)


def _hubs(template, name):
    for plate, spec in template.plates.items():
        for bond in spec.bonds:
            if isinstance(bond, Broadcast) and name == f"{plate}/{bond.hub}":
                yield spec, bond


def _check_boundary(spec, grid, index, name, kind):
    for bond in spec.bonds:
        if isinstance(bond, Broadcast):
            if kind == "ports" and name == bond.port:
                raise ValueError("copy port is consumed by a Broadcast")
            if kind == "variables" and grid.count == 1:
                if name == port_origin(spec.fragment, bond.port)[1].name:
                    raise ValueError("copy variable was renamed to a Broadcast hub")
        if isinstance(bond, Chain) and not grid.chain_problems(bond.axis, bond.offset):
            pos = index[bond.axis]
            if kind == "ports" and (
                (bond.port_a == name and pos + bond.offset < grid.dims[bond.axis])
                or (bond.port_b == name and pos >= bond.offset)
            ):
                raise ValueError("copy port is consumed by a Chain")
            if kind == "variables" and pos >= bond.offset:
                if name == port_origin(spec.fragment, bond.port_b)[1].name:
                    raise ValueError("copy variable was joined to its Chain predecessor")


class _Ambiguous(ValueError):
    pass


def _lookup(template, name, kind, parent=None):
    local = _local(template, name, kind, parent)
    hubs = list(_hubs(template, name)) if kind in ("ports", "variables") else []
    if len(hubs) > 1 or (local and hubs):
        raise _Ambiguous(f"ambiguous plate address {name!r}")
    matches = [ScopedAddress((), name)] if local or hubs else []
    failure = None
    for plate, spec in template.plates.items():
        if not name.startswith(plate + "/"):
            continue
        fields = name[len(plate) + 1:].split("/", len(spec.dims))
        if len(fields) != len(spec.dims) + 1:
            continue
        try:
            index = tuple(map(int, fields[:-1]))
        except ValueError:
            continue
        try:
            if tuple(map(str, index)) != tuple(fields[:-1]):
                raise ValueError("copy coordinates must use their canonical integer names")
            grid = PlateGrid(spec.dims)
            grid.ordinal(index)
            child = _lookup(spec.fragment, fields[-1], kind, spec)
            _check_boundary(spec, grid, index, fields[-1], kind)
        except _Ambiguous:
            raise
        except ValueError as exc:
            failure = exc
            continue
        matches.append(ScopedAddress(((plate, index), *child.levels), child.local))
    if len(matches) > 1:
        raise _Ambiguous(f"ambiguous plate address {name!r}")
    if not matches:
        if failure is not None:
            raise failure
        raise ValueError(f"unknown {kind} address {name!r}")
    return matches[0]


def port_origin(template, name):
    """Return the role, scoped variable and address of an exposed endpoint."""
    address = ScopedAddress.resolve(template, name, "ports")
    fragment = copy_fragment(template, address.levels)
    port = fragment.ports.get(address.local)
    if port is None:
        spec, bond = next(_hubs(fragment, address.local))
        _, variable, _ = port_origin(spec.fragment, bond.port)
        return PortRole.GLUE, replace(variable, name=name), address
    variable = fragment.variables[port.variable]
    edge = ScopedAddress(address.levels, port.variable).name
    return port.role, replace(variable, name=edge), address
