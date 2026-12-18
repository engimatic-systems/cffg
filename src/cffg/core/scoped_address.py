"""Canonical names of objects in nested row-major plate copies."""

from dataclasses import dataclass

from cffg.core.learning_identity import check_scoped_name
from cffg.core.plate_grid import PlateGrid


@dataclass(frozen=True, order=True)
class ScopedAddress:
    levels: tuple[tuple[str, tuple[int, ...]], ...]
    local: str

    def __post_init__(self):
        check_scoped_name(self.local)
        if type(self.levels) is not tuple:
            raise ValueError("plate levels must be a tuple")
        for level in self.levels:
            if type(level) is not tuple or len(level) != 2:
                raise ValueError("invalid plate level")
            plate, coordinate = level
            check_scoped_name(plate)
            if (type(coordinate) is not tuple or not coordinate
                    or any(type(i) is not int or i < 0 for i in coordinate)):
                raise ValueError("invalid plate coordinate")

    @property
    def name(self):
        return "/".join([*(part for plate, index in self.levels
                           for part in (plate, *map(str, index))), self.local])

    def record(self):
        return {"copies": [[p, list(i)] for p, i in self.levels], "local": self.local}

    @classmethod
    def resolve(cls, template, name):
        """Consume declared plate names and ranks only, leaving a scoped local suffix."""
        levels = []
        while template.plates:
            matches = []
            for plate, spec in template.plates.items():
                if not name.startswith(plate + "/"):
                    continue
                parts = name[len(plate) + 1:].split("/", len(spec.dims))
                if len(parts) != len(spec.dims) + 1 or not all(p.isdecimal() for p in parts[:-1]):
                    continue
                coordinate = tuple(map(int, parts[:-1]))
                if tuple(map(str, coordinate)) != tuple(parts[:-1]):
                    raise ValueError("noncanonical plate coordinate")
                PlateGrid(spec.dims).ordinal(coordinate)
                matches.append((plate, coordinate, spec.fragment, parts[-1]))
            if not matches:
                break
            if len(matches) > 1 or name in template.learnables or name in template.factors:
                raise ValueError(f"ambiguous plate address {name!r}")
            plate, coordinate, template, name = matches[0]
            levels.append((plate, coordinate))
        return cls(tuple(levels), name)

    @classmethod
    def from_record(cls, template, record):
        address = cls(tuple((p, tuple(idx)) for p, idx in record["copies"]), record["local"])
        if address.record() != record or cls.resolve(template, address.name) != address:
            raise ValueError("noncanonical scoped address")
        return address
