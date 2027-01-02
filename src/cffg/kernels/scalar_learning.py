"""Conjugate hyperparameters carried by a scalar EF prior."""

import numpy as np

from cffg.kernels import ef
from cffg.core.learning_identity import LEARNING_IDENTITIES
from cffg.kernels.learning_schema import PersistentParameter


def incoming_statistics(engine, state):
    """The cavity excludes the prior, even through nested equality fan-outs.

    Poisson and Bernoulli DATA send zero for missing rows. A Gaussian
    precision edge supplies half the expected squared residual, including
    posterior variance, via the same natural-message interface.
    """
    eta = np.asarray(state.ef_eta)
    return {
        member: eta[row[0]]
        for group in engine.arena.ef_groups if group.type in ("gamma", "beta")
        for member, row in zip(group.members, group.gather)
    }


class ScalarPrior:
    readout = "ef_incoming"
    parameter_forms = ("expected",)

    def __init__(self, family, roles):
        self.family = family
        self.roles = roles
        self.semantic_identity = LEARNING_IDENTITIES[family]
        self.distribution = ef.FAMILIES[family]

    def check(self, name, ftype, shapes, roles):
        if (ftype != self.family or set(roles.values()) != set(self.roles)
                or any(np.prod(shape) != 1 for shape in shapes.values())):
            raise ValueError(f"learnable {name!r} requires both scalar {self.family} roles {self.roles}")

    def persistent_parameters(self, role_shapes):
        return tuple(PersistentParameter(key, ()) for key in self.roles)

    def as_params(self, prior):
        if not isinstance(prior, dict) or any(np.iscomplexobj(v) for v in prior.values()):
            raise ValueError(f"{self.family} prior needs real scalar hyperparameters")
        return {key: np.asarray(value, dtype=float).reshape(()) for key, value in prior.items()}

    def from_compiled(self, compiled_params, plan):
        rows = [np.asarray(compiled_params[t.key][t.index]) for t in plan.targets]
        if not all(np.array_equal(row, rows[0]) for row in rows):
            raise ValueError(f"learnable {plan.name!r} has inconsistent scalar priors")
        return dict(zip(self.roles, self.distribution.from_natural(rows[0])))

    def validate_prior(self, name, params, shapes):
        if set(params) != set(self.roles) or any(
            np.shape(x) or not np.isfinite(x) or x <= 0 for x in params.values()
        ):
            raise ValueError(f"learnable {name!r} requires positive finite {self.roles}")

    def stats(self, ftype, readout):
        first, second = np.asarray(readout, dtype=float)
        if self.family == "gamma":
            second = -second
        if first < 0 or second < 0:
            raise ValueError("invalid conjugate sufficient statistics")
        return dict(zip(self.roles, (first, second)))

    def pool(self, records):
        return {key: sum(row[key] for row in records) for key in self.roles}

    def fold(self, params, pooled):
        return {key: np.asarray(params[key] + pooled[key]) for key in self.roles}

    def natural(self, params):
        return self.distribution.to_natural(*(params[key] for key in self.roles))

    def rollover(self, params, ftype):
        # Both addresses point to the same packed natural-parameter row.
        return {"out": self.natural(params)}

    def mean(self, params, ftype):
        return {"out": self.distribution.mean(self.natural(params))}
