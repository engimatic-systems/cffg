"""Host validation of covariance and precision matrices in source precision."""

import numpy as np


def _working_float(array: np.ndarray) -> np.ndarray:
    if np.issubdtype(array.dtype, np.floating):
        return array
    return array.astype(np.float64)


def _symmetry_ok(matrices: np.ndarray) -> bool:
    dtype = matrices.dtype
    scale = np.max(np.abs(matrices), axis=(-2, -1))
    scale = np.maximum(scale, np.finfo(dtype).tiny)
    error = np.max(
        np.abs(matrices - matrices.swapaxes(-1, -2)), axis=(-2, -1)
    )
    # Admit only the roundoff that a dtype-sized matrix comparison accumulates.
    tolerance = 16.0 * matrices.shape[-1] * np.finfo(dtype).eps * scale
    return bool(np.all(error <= tolerance))


def _validate_covariance(value: np.ndarray, name: str) -> None:
    working = _working_float(value)
    if (
        working.ndim < 2
        or working.shape[-1] != working.shape[-2]
        or not np.all(np.isfinite(working))
    ):
        raise ValueError(f"{name} must contain finite square covariance matrices")
    if not _symmetry_ok(working):
        raise ValueError(f"{name} must be symmetric")
    try:
        # Preserve source-dtype symmetry tolerance; host linalg also accepts f16.
        np.linalg.cholesky(np.asarray(working, dtype=np.float64))
    except np.linalg.LinAlgError:
        raise ValueError(f"{name} must be positive definite") from None


def _cholesky(matrices):
    """Isolate failed LAPACK factorizations without losing the other rows."""
    try:
        return np.linalg.cholesky(matrices)
    except np.linalg.LinAlgError:
        if matrices.ndim == 2 or len(matrices) == 1:
            return np.full_like(matrices, np.nan)
        middle = len(matrices) // 2
        return np.concatenate((_cholesky(matrices[:middle]), _cholesky(matrices[middle:])))


def _resolved_correlation(matrix):
    """Test each matrix at its stored precision independently of coordinate units."""
    dim = matrix.shape[-1]
    scale = np.sqrt(np.diagonal(matrix, axis1=-2, axis2=-1).astype(np.float64))
    correlation = (matrix / scale[..., :, None]) / scale[..., None, :]
    transpose = correlation.swapaxes(-2, -1)
    eps = np.finfo(matrix.dtype).eps
    valid = np.isfinite(correlation).all(axis=(-2, -1))
    valid &= (np.max(np.abs(correlation - transpose), axis=(-2, -1))
              <= 16 * dim * eps * np.max(np.abs(correlation), axis=(-2, -1)))
    correlation = (correlation + transpose) / 2
    guarded = correlation.copy()
    if not valid.all():
        guarded[~valid] = 0
    # Reserve source-dtype roundoff in each Cholesky pivot for admission only.
    diagonal = np.arange(dim)
    guarded[..., diagonal, diagonal] = 1 - dim * eps
    valid &= np.isfinite(_cholesky(guarded)[..., -1, -1])
    return correlation, scale, valid


def resolved_cholesky(source, name):
    """Validate a stored covariance or precision and factor its unmodified correlation."""
    if (source.ndim != 2 or not len(source) or source.shape[0] != source.shape[1]
            or source.dtype.kind not in "fiu" or not np.isfinite(source).all()
            or (source.diagonal() <= 0).any()):
        raise ValueError(f"{name} must be finite, symmetric and positive definite")
    if source.dtype.kind != "f":
        source = source.astype(np.float64)
    # Use the same dimension- and storage-dtype-scaled correlation guard as Gaussian
    # readouts. Only the unshifted matrix enters the subsequent likelihood calculation.
    corr, scale, admitted = _resolved_correlation(source)
    if not admitted:
        raise ValueError(f"{name} is asymmetric or unresolved at stored precision")
    return scale[:, None] * np.linalg.cholesky(corr)
