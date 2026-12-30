"""Strict, versioned numeric artifacts for snapshots and bundles."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np


def array_digest(arrays):
    digest = hashlib.sha256()
    for name, value in sorted(arrays.items()):
        value = np.ascontiguousarray(value)
        descriptor = json.dumps([name, value.dtype.str, value.shape], separators=(",", ":"))
        digest.update(descriptor.encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def write_artifact(path, metadata, arrays, *, verify=None):
    payload = {**arrays, "metadata": np.asarray(json.dumps(metadata, sort_keys=True, allow_nan=False))}
    write_snapshot(path, payload, verify=verify)


@contextmanager
def atomic_output(path, *, verify=None):
    """Publish one complete file and remove the temporary on any failure."""
    path = Path(path)
    stream = tempfile.NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        if verify is not None:
            verify(temporary)
        os.replace(temporary, path)
        if hasattr(os, "O_DIRECTORY"):
            directory = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def write_snapshot(path, arrays, *, verify=None):
    """Read back a complete numeric snapshot before one same-directory replacement."""
    payload = {key: np.asarray(value) for key, value in arrays.items()}
    if any(value.dtype.hasobject for value in payload.values()):
        raise ValueError("numeric snapshots cannot contain Python objects")

    def check(temporary):
        with np.load(temporary, allow_pickle=False) as saved:
            if len(saved.files) != len(payload) or set(saved.files) != set(payload):
                raise ValueError("incomplete checkpoint inventory")
            for name, expected in payload.items():
                actual = saved[name]
                if (actual.dtype != expected.dtype or actual.shape != expected.shape
                        or actual.tobytes() != expected.tobytes()):
                    raise ValueError(f"checkpoint verification failed for {name!r}")
        if verify is not None:
            verify(temporary)

    with atomic_output(path, verify=check) as stream:
        np.savez_compressed(stream, **payload)


def read_artifact(path, *, format_name, fields, optional_group=()):
    with np.load(path, allow_pickle=False) as archive:
        if "metadata" not in archive.files:
            raise ValueError(f"incompatible {format_name} checkpoint: missing versioned metadata; legacy migration required")
        if set(archive.files).intersection(optional_group):
            fields = {*fields, *optional_group}
        if len(archive.files) != len(set(archive.files)) or set(archive.files) != {"metadata", *fields}:
            raise ValueError(f"{format_name} checkpoint array inventory mismatch")
        raw = archive["metadata"]
        if raw.shape != () or raw.dtype.kind != "U":
            raise ValueError(f"{format_name} checkpoint metadata must be a scalar JSON string")
        metadata = json.loads(str(raw))
        if (not isinstance(metadata, dict) or metadata.get("format") != format_name
                or type(metadata.get("version")) is not int or metadata["version"] != 1):
            raise ValueError(f"incompatible {format_name} checkpoint format or version")
        arrays = {name: archive[name].copy() for name in fields}
    return metadata, arrays
