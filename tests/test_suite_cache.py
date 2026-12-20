"""The dashboard stores compiled programs only. Every test still runs."""

from contextlib import ExitStack, closing
import multiprocessing
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from textwrap import dedent
from types import SimpleNamespace

import pytest

from suite_cache import (
    MAX_BYTES,
    ExecutableCache,
    configure_cache,
    default_directory,
    private_directory,
)


@pytest.mark.parametrize(
    "platform,xdg,expected",
    [
        ("darwin", "/ignored", "Library/Caches"),
        ("linux", "", ".cache"),
        ("linux", "relative", ".cache"),
        ("linux", "/scratch/cache", "/scratch/cache"),
    ],
)
def test_cache_location_is_stable_across_checkouts(monkeypatch, tmp_path, platform, xdg, expected):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CACHE_HOME", xdg)
    monkeypatch.setattr(sys, "platform", platform)
    assert default_directory() == tmp_path / expected / "cffg" / "jax-tests"


def test_executable_storage_requires_a_private_directory(tmp_path):
    cache = tmp_path / "private"
    private_directory(cache)
    assert cache.stat().st_mode & 0o077 == 0
    link = tmp_path / "link"
    link.symlink_to(cache, target_is_directory=True)
    with pytest.raises(PermissionError):
        private_directory(link)
    cache.chmod(0o777)
    with pytest.raises(PermissionError):
        private_directory(cache)


def test_size_limit_and_recency_survive_reopening(tmp_path):
    assert MAX_BYTES == 2**31
    limit = 64 * 1024
    value = bytes(15000)
    cache = ExecutableCache(tmp_path, max_size=limit)
    for key in "abc":
        cache.put(key, value)
    assert cache.get("a") == value
    cache.close()
    cache = ExecutableCache(tmp_path, max_size=limit)
    try:
        cache.put("d", value)
        assert cache.get("b") is None
        cache.put("large", bytes(limit + 1))
        assert cache.get("large") is None
        for key in "acd":
            assert cache.get(key) == value
    finally:
        cache.close()
    assert sum(p.stat().st_size for p in tmp_path.iterdir()) <= limit


def test_hit_survives_a_recency_index_split_at_capacity(tmp_path):
    # Fill several index leaves, then reopen with no room for another page.
    database = tmp_path / "executables.sqlite3"
    with closing(ExecutableCache(tmp_path, max_size=2**21)) as cache:
        for i in range(1000):
            cache.put(str(i), i.to_bytes(1024))
    limit = database.stat().st_size
    with closing(sqlite3.connect(database)) as db:
        assert db.execute("PRAGMA freelist_count").fetchone() == (0,)
    with closing(ExecutableCache(tmp_path, max_size=limit)) as cache:
        for i in range(1000):
            assert cache.get(str(i)) == i.to_bytes(1024)
    assert database.stat().st_size <= limit


def _write_cache_entries(path, limit, ready, worker):
    with closing(ExecutableCache(path, max_size=limit)) as cache:
        for step in range(30):
            ready.wait()
            key = f"{worker}-{step}"
            data = key.encode() * 1000
            cache.put(key, data)
            # Four new entries fit. No worker can start the next batch yet.
            assert cache.get(key) == data


def test_workers_share_one_storage_limit(tmp_path):
    limit = 128 * 1024
    context = multiprocessing.get_context("spawn")
    ready = context.Barrier(4, timeout=15)
    workers = [
        context.Process(target=_write_cache_entries, args=(tmp_path, limit, ready, i))
        for i in range(4)
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert all(worker.exitcode == 0 for worker in workers)
    with closing(sqlite3.connect(tmp_path / "executables.sqlite3")) as db:
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    assert 0 < sum(p.stat().st_size for p in tmp_path.iterdir()) <= limit


@pytest.mark.parametrize("location,limit,warning", [
    ("shared", -1, "owner-only"),
    ("relative", -1, "absolute"),
    ("private", 4096, "smaller"),
    ("private", 0, None),
])
def test_disabled_cache_protects_children_and_restores_settings(
    tmp_path, monkeypatch, recwarn, location, limit, warning
):
    import jax

    path = Path(location) if location == "relative" else tmp_path / location
    if location == "shared":
        path.mkdir()
        path.chmod(0o777)
    monkeypatch.setenv("JAX_ENABLE_COMPILATION_CACHE", "1")
    monkeypatch.setenv("JAX_COMPILATION_CACHE_DIR", str(path))
    monkeypatch.delenv("CFFG_SUITE_CACHE_DIR", raising=False)
    settings = {
        "jax_enable_compilation_cache": True,
        "jax_compilation_cache_dir": str(path),
        "jax_compilation_cache_max_size": limit,
    }
    with ExitStack() as restore:
        for key, value in settings.items():
            restore.callback(jax.config.update, key, getattr(jax.config, key))
            jax.config.update(key, value)
        with ExitStack() as cleanup:
            configure_cache(SimpleNamespace(add_cleanup=cleanup.callback))
            if warning:
                assert warning in str(recwarn.pop(UserWarning).message)
            assert not recwarn
            assert not jax.config.jax_enable_compilation_cache
            subprocess.run([sys.executable, "-c", dedent("""
                import os
                assert 'JAX_COMPILATION_CACHE_DIR' not in os.environ
                assert os.environ['JAX_ENABLE_COMPILATION_CACHE'] == 'false'
            """)], check=True)
        assert jax.config.jax_enable_compilation_cache
        assert os.environ["JAX_ENABLE_COMPILATION_CACHE"] == "1"
        assert os.environ["JAX_COMPILATION_CACHE_DIR"] == str(path)
        assert "CFFG_SUITE_CACHE_DIR" not in os.environ
    assert not any(p.stat().st_size for p in tmp_path.rglob("executables.sqlite3"))


def test_jax_reuses_programs_and_detects_an_edit_in_a_fresh_process(tmp_path):
    directory = tmp_path / "cache"
    env = dict(
        os.environ, JAX_PLATFORMS="cpu",
        JAX_ENABLE_COMPILATION_CACHE="true", JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="0",
        JAX_RAISE_PERSISTENT_CACHE_ERRORS="true",
        PYTHONPATH=str(Path(__file__).resolve().parents[1] / "tools"),
    )
    env.pop("JAX_COMPILATION_CACHE_MAX_SIZE", None)
    env.pop("CFFG_SUITE_CACHE_DIR", None)
    env.pop("JAX_COMPILATION_CACHE_DIR", None)
    script = dedent("""
        from contextlib import ExitStack
        from types import SimpleNamespace
        import os
        import subprocess
        import sys
        import jax
        from jax import monitoring
        from jax._src import compilation_cache
        import numpy as np
        from suite_cache import configure_cache

        directory = os.environ.get('JAX_COMPILATION_CACHE_DIR')
        with ExitStack() as stack:
            configure_cache(SimpleNamespace(add_cleanup=stack.callback))
            assert jax.config.jax_compilation_cache_dir == sys.argv[2]
            assert os.environ['CFFG_SUITE_CACHE_DIR'] == sys.argv[2]
            subprocess.run([sys.executable, '-c',
                "import os; assert 'JAX_COMPILATION_CACHE_DIR' not in os.environ"], check=True)
            assert jax.config.jax_persistent_cache_enable_xla_caches == 'none'
            events = []
            monitoring.register_event_listener(lambda name, **kw: events.append(name))
            shift = int(sys.argv[1])
            fn = jax.jit(lambda x: x + shift)
            x = np.arange(16, dtype=np.float32)
            np.testing.assert_array_equal(fn(x), x + shift)
            print(events.count('/jax/compilation_cache/cache_hits'))
            assert jax.config.jax_compilation_cache_max_size == -1
            native, _ = compilation_cache.get_file_cache(sys.argv[2] + '-other')
            native.put('test', b'native')
            assert native.get('test') == b'native'
        assert os.environ.get('JAX_COMPILATION_CACHE_DIR') == directory
    """)

    def hits(shift, variable="CFFG_SUITE_CACHE_DIR"):
        return int(subprocess.check_output(
            [sys.executable, "-c", script, str(shift), str(directory)],
            text=True, env={**env, variable: str(directory)},
        ))

    assert hits(1, "JAX_COMPILATION_CACHE_DIR") == 0
    assert hits(1) > 0
    assert hits(2) == 0
    db = sqlite3.connect(directory / "executables.sqlite3")
    try:
        assert db.execute("SELECT count(*) FROM entries").fetchone()[0] >= 2
    finally:
        db.close()
