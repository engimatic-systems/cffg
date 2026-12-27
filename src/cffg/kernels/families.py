"""Conjugate statistics and posterior contracts shared by compilation and learning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from cffg.kernels import ef, efrules
from cffg.core.learning_identity import LEARNING_IDENTITIES
from cffg.kernels.scalar_learning import ScalarPrior
from cffg.kernels.learning_schema import PersistentParameter
from cffg.kernels.component_niw_learning import ComponentNIWFamily
from cffg.kernels.gaussian_learning import MNIWFamily, NIWFamily, SquareRootMNIWFamily
from cffg.kernels.hybrid_learning import ComponentMNIWFamily, ComponentSquareRootMNIWFamily, PGWeightsFamily


class Family(Protocol):
    """A conjugate family: where its statistics come from, what its
    hyperparameters look like, and how the posterior rolls over into the
    parameters the message rules consume.

    Hyperparameters and statistics are both keyed dicts, not bare arrays,
    because a conjugate posterior is not always one array. An MNIW over a
    `gaussian_linear` carries `m`, `lam`, `psi` and `nu`, accumulates `Syy`,
    `Syx` and `Sxx`, and rolls over into three separate blobs — matrix,
    offset and covariance. `rollover` therefore returns values keyed by the
    parameter ROLE the target blob fills, which is how a multi-blob write
    routes. Dirichlet uses a single role and is the degenerate case, not the
    shape of the contract.
    """

    name: str
    semantic_identity: str
    parameter_forms: tuple[str, ...]
    #: key into READOUTS: which engine readout supplies this family's stats
    readout: str

    def persistent_parameters(
        self, role_shapes: dict[str, tuple[int, ...]]
    ) -> tuple[PersistentParameter, ...]:
        """Name every persistent array and derive its shape from checked target roles."""

    def check(
        self, learnable: str, ftype: str, shapes: dict[str, tuple[int, ...]], roles: dict[str, str]
    ) -> None:
        """Reject a declaration this family cannot serve, at compile time.
        `roles` maps blob name -> the parameter role it fills."""

    def stats(self, ftype: str, readout: object) -> dict[str, np.ndarray]:
        """One node's readout entry -> a sufficient-statistic increment."""

    def fold(
        self, params: dict[str, np.ndarray], stats: dict[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        """Hyperparameters + statistics -> updated hyperparameters."""

    def pool(
        self, records: list[dict[str, np.ndarray]]
    ) -> dict[str, np.ndarray]:
        """Pool factor-local statistic records for one posterior update."""

    def rollover(self, params: dict[str, np.ndarray], ftype: str) -> dict[str, np.ndarray]:
        """Hyperparameters -> the values each parameter ROLE should hold,
        as the message rules consume them (expected natural parameters)."""

    def raw(self, params: dict[str, np.ndarray], ftype: str) -> dict[str, np.ndarray]:
        """Hyperparameters -> the values a `counts`-form target wants, keyed
        by role. GFE composites differentiate the hyperparameters directly
        rather than an expectation of them."""

    def mean(self, params: dict[str, np.ndarray], ftype: str) -> dict[str, np.ndarray]:
        """Hyperparameters -> the posterior MEAN parameter, keyed by role.
        For reporting and recovery tests, not for rollover."""

    def as_params(self, prior: object) -> dict[str, np.ndarray]:
        """Normalize a caller-supplied prior into keyed hyperparameters. A
        one-parameter family may accept a bare array here."""

    def validate_prior(
        self, learnable: str, params: dict[str, np.ndarray], shapes: dict[str, tuple[int, ...]]
    ) -> None:
        """Reject hyperparameters outside the family's admissible set, or
        inconsistent with the blob shapes they have to write."""


def _elog(counts: np.ndarray, axis: int) -> np.ndarray:
    """E[log θ] = ψ(α) − ψ(α₀) over Dirichlet columns laid out along `axis`."""
    return np.asarray(
        efrules.DIRICHLET.mean_stats_from_concentration(
            np.asarray(counts), axis=axis
        )
    )


@dataclass(frozen=True)
class Dirichlet:
    """Conjugate counts for the discrete factor vocabulary.

    The count axis is the factor's *output* role, because that is the axis a
    discrete conditional normalizes over:

        categorical         blob [K]           columns: the whole vector
        matrix_cat          blob [K_out, K_in] columns: one per input state
        transition_mixture  blob [U, K', K]    columns: one per (action, state)

    The sufficient statistic is the node belief itself, in blob layout. For a
    matrix_cat that is q(x, z) — with x clamped to an observation this is the
    familiar `counts[x] += q(z)`, but the general form also folds partial
    observations, where several outcomes retain mass. For a
    transition_mixture, node_beliefs reports q(z', z, u) as [K', K, U]; the
    blob is [U, K', K], so the statistic transposes. Summing over u rather
    than slicing at the executed action is the same number when the control is
    clamped, and the right number when it is not.

    Dirichlet is the degenerate case of the keyed contract: one
    hyperparameter array `alpha`, one statistic `n`, and one output role —
    whichever single parameter role the factor type takes.
    """

    name: str = "dirichlet"
    readout: str = "node_beliefs"

    _AXIS = {"categorical": 0, "matrix_cat": 0, "transition_mixture": 1}
    _ROLE = {
        "categorical": "statistic",
        "matrix_cat": "matrix",
        "transition_mixture": "matrices",
    }

    semantic_identity = LEARNING_IDENTITIES["dirichlet"]
    parameter_forms = ("expected", "counts")

    def persistent_parameters(self, role_shapes):
        return (PersistentParameter("alpha", next(iter(role_shapes.values()))),)

    def check(
        self,
        learnable: str,
        ftype: str,
        shapes: dict[str, tuple[int, ...]],
        roles: dict[str, str],
    ) -> None:
        if ftype not in self._AXIS:
            raise ValueError(
                f"learnable {learnable!r}: no Dirichlet sufficient statistic for "
                f"factor type {ftype!r} (have: {sorted(self._AXIS)})"
            )
        if len(set(shapes.values())) > 1:
            raise ValueError(
                f"learnable {learnable!r}: blobs disagree on shape {shapes}; a "
                "Dirichlet posterior has one hyperparameter array"
            )
        wrong = {b: r for b, r in roles.items() if r != self._ROLE[ftype]}
        if wrong:
            raise ValueError(
                f"learnable {learnable!r}: a Dirichlet over {ftype!r} governs its "
                f"{self._ROLE[ftype]!r} role only, but {wrong} fills another"
            )

    def axis(self, ftype: str) -> int:
        return self._AXIS[ftype]

    def stats(self, ftype: str, readout: np.ndarray) -> dict[str, np.ndarray]:
        belief = np.asarray(readout, dtype=float)
        if ftype == "transition_mixture":
            belief = belief.transpose(2, 0, 1)  # [K', K, U] -> [U, K', K]
        return {"n": belief}

    def fold(
        self, params: dict[str, np.ndarray], stats: dict[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        return {
            "alpha": ef.DIRICHLET.posterior(params["alpha"], stats["n"])
        }

    def pool(self, records: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
        return {"n": np.sum(np.stack([record["n"] for record in records]), axis=0)}

    def rollover(self, params: dict[str, np.ndarray], ftype: str) -> dict[str, np.ndarray]:
        return {self._ROLE[ftype]: _elog(params["alpha"], axis=self._AXIS[ftype])}

    def raw(self, params: dict[str, np.ndarray], ftype: str) -> dict[str, np.ndarray]:
        return {self._ROLE[ftype]: params["alpha"]}

    def mean(self, params: dict[str, np.ndarray], ftype: str) -> dict[str, np.ndarray]:
        return {
            self._ROLE[ftype]: ef.DIRICHLET.mean_from_concentration(
                params["alpha"], axis=self._AXIS[ftype]
            )
        }

    def validate_prior(
        self,
        learnable: str,
        params: dict[str, np.ndarray],
        shapes: dict[str, tuple[int, ...]],
    ) -> None:
        if set(params) != {"alpha"}:
            raise ValueError(
                f"learnable {learnable!r}: a Dirichlet posterior is {{'alpha'}}, "
                f"got {sorted(params)}"
            )
        alpha = params["alpha"]
        want = next(iter(shapes.values()), alpha.shape)
        if alpha.shape != want:
            raise ValueError(
                f"learnable {learnable!r}: prior shape {alpha.shape} != blob shape {want}"
            )
        if not bool(
            ef.DIRICHLET.is_proper_concentration(
                alpha, axis=tuple(range(alpha.ndim))
            )
        ):
            raise ValueError(f"learnable {learnable!r}: Dirichlet counts must be > 0")

    # A bare array is the natural spelling for a one-parameter family, so the
    # runtime accepts it and normalizes here rather than making every caller
    # write {"alpha": ...}.
    def as_params(self, prior: object) -> dict[str, np.ndarray]:
        if isinstance(prior, dict):
            return {k: np.asarray(v, dtype=float).copy() for k, v in prior.items()}
        return {"alpha": np.asarray(prior, dtype=float).copy()}


FAMILIES: dict[str, Family] = {
    "gamma": ScalarPrior("gamma", ("shape", "rate")),
    "beta": ScalarPrior("beta", ("a", "b")),
    "dirichlet": Dirichlet(),
    "niw": NIWFamily(),
    "component_niw": ComponentNIWFamily(),
    "mniw": MNIWFamily(),
    "sqrt_mniw": SquareRootMNIWFamily(),
    "component_sqrt_mniw": ComponentSquareRootMNIWFamily(),
    "component_mniw": ComponentMNIWFamily(),
    "pg_weights": PGWeightsFamily(),
}
