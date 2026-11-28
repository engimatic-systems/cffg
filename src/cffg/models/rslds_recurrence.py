"""Host-side recurrence parameter shapes and initialization for rSLDS models."""

import numpy as np

from cffg.core.recurrence_tree import RecurrenceOwners, RecurrenceTree


def coefficient_shape(
    regimes: int, tree: RecurrenceTree | None, owners: RecurrenceOwners | None
) -> tuple[int, ...]:
    """Leading coefficient axes in the point blobs and conjugate posterior."""
    if tree is not None and (
        not isinstance(tree, RecurrenceTree) or tree.cardinality != regimes
    ):
        raise ValueError("recurrence_tree must match the regime count")
    if owners is not None:
        if not isinstance(owners, RecurrenceOwners) or len(owners.indices) != regimes:
            raise ValueError("recurrence_owners must match the regime count")
        return owners.coefficient_shape
    return (regimes, regimes - 1)


def initial_offsets(
    counts: np.ndarray, tree: RecurrenceTree | None, owners: RecurrenceOwners | None
) -> np.ndarray:
    """Fit constant gate logits to smoothed source/destination counts."""
    regimes = counts.shape[0]
    tree = tree or RecurrenceTree.decision_list(regimes)
    masses = {leaf: counts[:, leaf].astype(np.float64) for leaf in range(regimes)}
    accept = np.empty((regimes, regimes - 1), dtype=np.float64)
    reject = np.empty_like(accept)
    for index in reversed(range(len(tree.gates))):
        gate = tree.gates[index]
        accept[:, index] = masses.pop(gate.accept)
        reject[:, index] = masses.pop(gate.reject)
        masses[gate.name] = accept[:, index] + reject[:, index]
    if owners is not None and not owners.is_source_specific():
        index = np.asarray(owners.indices).ravel()
        accept = np.bincount(index, weights=accept.ravel(), minlength=owners.count)
        reject = np.bincount(index, weights=reject.ravel(), minlength=owners.count)
    return (np.log(accept) - np.log(reject)).astype(counts.dtype)
