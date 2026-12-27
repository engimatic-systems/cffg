"""Active parameter views over capacity-sized numerical banks."""

from collections.abc import Mapping
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from cffg.kernels._immutable import FrozenArray


def parameter_layout(arena):
    return () if arena.reserved_layout is None else arena.reserved_layout.parameters


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class ReservedParameters(Mapping):
    banks: dict
    rows: tuple = field(metadata={"static": True})

    def __iter__(self):
        targets = {row.bank for row in self.rows}
        yield from (name for name in self.banks if name not in targets)
        yield from (row.name for row in self.rows)

    def __len__(self):
        return sum(1 for _ in self)

    def _view(self, name, banks):
        for row in self.rows:
            if name == row.name:
                indices = (
                    slice(row.start, row.start + row.size),
                    *(slice(0, n) for n in row.shape),
                )
                return banks[row.bank][indices]
        return banks[name]

    def __getitem__(self, name):
        return self._view(name, self.banks)

    def host(self):
        banks = {key: np.asarray(value) for key, value in self.banks.items()}
        return {name: self._view(name, banks) for name in self}

    @classmethod
    def pack(cls, values, layout):
        if isinstance(values, cls):
            return values
        sources = {row.name for row in layout}
        banks = {k: jnp.asarray(v) for k, v in values.items() if k not in sources}
        by_key = {}
        for row in layout:
            by_key.setdefault(row.bank, []).append(row)
        for key, rows in by_key.items():
            head = rows[0]
            if all(
                isinstance(values[r.name], (FrozenArray, np.ndarray, np.generic))
                for r in rows
            ):
                bank = np.empty((head.capacity, *head.domain), values[head.name].dtype)
                for row in rows:
                    value = values[row.name]
                    if value.shape != (row.size, *row.shape):
                        raise ValueError(
                            f"invalid shape for parameter {row.name!r}: {value.shape}"
                        )
                    target = bank[row.start : row.start + row.size]
                    if row.shape != row.domain:
                        target.fill(row.fill)
                    target[(slice(None), *(slice(n) for n in row.shape))] = np.asarray(
                        value
                    )
                end = rows[-1].start + rows[-1].size
                bank[end:] = bank[end - 1]
                banks[key] = jnp.asarray(bank)
                continue
            parts = []
            for row in rows:
                value = jnp.asarray(values[row.name])
                if value.shape != (row.size, *row.shape):
                    raise ValueError(
                        f"invalid shape for parameter {row.name!r}: {value.shape}"
                    )
                if row.shape != row.domain:
                    pads = [
                        (0, 0),
                        *(
                            (0, end - used)
                            for used, end in zip(row.shape, row.domain, strict=True)
                        ),
                    ]
                    value = jnp.pad(value, pads, constant_values=row.fill)
                parts.append(value)
            bank = jnp.concatenate(parts) if len(parts) > 1 else parts[0]
            if len(bank) < rows[0].capacity:
                bank = jnp.pad(
                    bank,
                    [(0, rows[0].capacity - len(bank)), *((0, 0),) * (bank.ndim - 1)],
                    mode="edge",
                )
            banks[key] = jnp.asarray(bank)
        return cls(banks, layout)


def numeric_parameters(params):
    return params.banks if isinstance(params, ReservedParameters) else params
