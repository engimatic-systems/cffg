"""Bounded local JAX executable storage for the dashboard's pytest processes."""

from __future__ import annotations

import os
import sqlite3
import stat
import sys
import threading
import time
import warnings
from pathlib import Path

MAX_BYTES = 2 * 1024**3
MIN_COMPILE_SECONDS = 0.01


def default_directory() -> Path:
    if sys.platform == "darwin":
        root = Path.home() / "Library" / "Caches"
    else:
        root = Path(os.environ.get("XDG_CACHE_HOME", ""))
        if not root.is_absolute():
            root = Path.home() / ".cache"
    return root / "cffg" / "jax-tests"


def private_directory(path: Path) -> None:
    # JAX deserializes executable code. Never adopt a shared or symlinked directory.
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError(f"expected an owner-only cache directory at {path}")


class ExecutableCache:
    """One SQLite file shared by workers, bounded including its indexes and free pages.

    JAX 0.10.2's bounded file cache scans every entry under a lock per insertion.
    With tens of thousands of entries this costs more than compiling the suite.
    Keep JAX's keys and opaque values, and index only their access times here.
    """

    def __init__(self, path: Path, *, max_size: int):
        self._path = path
        self._lock = threading.Lock()
        self._db = sqlite3.connect(
            self._path / "executables.sqlite3", timeout=30, check_same_thread=False
        )
        db = self._db
        db.execute("PRAGMA page_size = 4096")
        page_size = db.execute("PRAGMA page_size").fetchone()[0]
        pages = max_size // page_size
        # The limit is connection-local, so every worker must install it.
        if pages < 4 or db.execute(f"PRAGMA max_page_count = {pages}").fetchone()[0] > pages:
            db.close()
            raise ValueError("cache size limit is smaller than the existing database or schema")
        # Keep room for the schema, table and two indexes before admitting a blob.
        self._max_entry = (pages - 4) * page_size
        db.execute("PRAGMA journal_mode = TRUNCATE")
        db.execute("PRAGMA synchronous = NORMAL")
        db.execute("CREATE TABLE IF NOT EXISTS entries (key TEXT PRIMARY KEY, used INTEGER, data BLOB)")
        db.execute("CREATE INDEX IF NOT EXISTS recent ON entries(used)")

    def get(self, key: str) -> bytes | None:
        with self._lock:
            row = self._db.execute("SELECT data FROM entries WHERE key = ?", (key,)).fetchone()
            if row is None:
                return None
            try:
                with self._db as db:
                    db.execute("UPDATE entries SET used = ? WHERE key = ?", (time.time_ns(), key))
            except sqlite3.OperationalError as error:
                # Splitting the recency index can need another page. Keep the hit
                # with its old timestamp if the database is already full.
                if error.sqlite_errorcode != sqlite3.SQLITE_FULL:
                    raise
            return row[0]

    def put(self, key: str, value: bytes) -> None:
        if len(value) > self._max_entry:
            return
        needed = 0
        with self._lock:
            while True:
                try:
                    with self._db as db:
                        if needed:
                            # Keep another worker from claiming the freed pages.
                            db.execute("BEGIN IMMEDIATE")
                            if db.execute("SELECT 1 FROM entries WHERE key = ?", (key,)).fetchone():
                                return
                            self._evict(needed)
                        db.execute(
                            "INSERT OR IGNORE INTO entries VALUES (?, ?, ?)",
                            (key, time.time_ns(), value),
                        )
                    return
                except sqlite3.OperationalError as error:
                    if error.sqlite_errorcode != sqlite3.SQLITE_FULL:
                        raise
                    # SQLite rolls back the whole transaction on SQLITE_FULL.
                    # Fragmentation can require more than the payload size.
                    if needed >= self._max_entry:
                        return
                    needed = max(len(value), 2 * needed, 4096)

    def _evict(self, needed: int) -> None:
        victims = []
        for rowid, size in self._db.execute("SELECT rowid, length(data) FROM entries ORDER BY used"):
            victims.append((rowid,))
            needed -= size
            if needed <= 0:
                break
        self._db.executemany("DELETE FROM entries WHERE rowid = ?", victims)

    def close(self) -> None:
        self._db.close()


def configure_cache(config) -> None:
    """Install the local store only for this pytest process, before any JAX dispatch."""
    import jax
    import pytest

    # Direct opt-in pytest runs also need to pass the override to xdist
    # workers without enabling the native file cache in other children.
    environment = pytest.MonkeyPatch()
    config.add_cleanup(environment.undo)
    if directory := os.environ.get("JAX_COMPILATION_CACHE_DIR"):
        environment.setenv("CFFG_SUITE_CACHE_DIR", directory)
    environment.delenv("JAX_COMPILATION_CACHE_DIR", raising=False)

    if not jax.config.jax_enable_compilation_cache:
        return

    def disable():
        environment.setenv("JAX_ENABLE_COMPILATION_CACHE", "false")
        jax.config.update("jax_enable_compilation_cache", False)
        config.add_cleanup(lambda: jax.config.update("jax_enable_compilation_cache", True))

    limit = jax.config.jax_compilation_cache_max_size
    if limit == 0:
        disable()
        return
    limit = min(MAX_BYTES, limit) if limit > 0 else MAX_BYTES
    path = Path(
        jax.config.jax_compilation_cache_dir
        or os.environ.get("CFFG_SUITE_CACHE_DIR")
        or default_directory()
    )
    try:
        # JAX has no public storage hook. Keep its key generation, serialization
        # and verification intact, substituting just the local cache constructor.
        from jax._src import compilation_cache

        original = compilation_cache.LRUCache
        if not path.is_absolute():
            raise ValueError("a local absolute cache path is required")
        private_directory(path)
        cache = ExecutableCache(path, max_size=limit)
    except (AttributeError, ImportError, OSError, ValueError, sqlite3.Error) as error:
        warnings.warn(f"Running without the JAX suite cache: {error}", stacklevel=2)
        disable()
        return

    def open_cache(directory, *, max_size):
        if Path(directory) == path:
            return cache
        return original(directory, max_size=max_size)

    settings = {
        "jax_compilation_cache_dir": str(path),
        # Auxiliary CUDA caches would write outside the database budget.
        "jax_persistent_cache_enable_xla_caches": "none",
    }
    if "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS" not in os.environ:
        settings["jax_persistent_cache_min_compile_time_secs"] = MIN_COMPILE_SECONDS
    previous = {key: getattr(jax.config, key) for key in settings}

    def restore():
        compilation_cache.reset_cache()
        compilation_cache.LRUCache = original
        for key, value in previous.items():
            jax.config.update(key, value)
        cache.close()

    config.add_cleanup(restore)
    compilation_cache.reset_cache()
    compilation_cache.LRUCache = open_cache
    for key, value in settings.items():
        jax.config.update(key, value)
