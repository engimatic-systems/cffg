# JAX persistent compilation cache on the default suite

**2026-12-19 · cff-grun · main `69de1517` · Apple M2 Max, 12 CPUs and 64 GiB**

**Use a stable, private cache with a 10 ms threshold for repeated local tests.**
Median dashboard time fell from 770 to 322 seconds. The same cache directory
worked across worktrees and substantive edits. A first run with an empty
cache still exceeded the 600-second goal. These measurements predate the
[bounded dashboard cache](../../docs/architecture/tooling-and-studio.md#dashboard-compilation-cache).

## Reproduce the original experiment at `69de1517`

Use the usual project environment with Studio installed for zero-skip parity.
The ticket dashboard test also imports the live `~/agent-share/ticket_dashboard.py`.

```sh
mkdir -p -m 700 "$HOME/Library/Caches/cffg/jax-tests"
JAX_COMPILATION_CACHE_DIR="$HOME/Library/Caches/cffg/jax-tests" \
JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0.01 \
uv run python tools/dashboard.py --run-suite
```

The variables apply to that command and its workers. Keep the **same absolute
cache path** across checkouts. Every selected test still executes. The cache
stores compiled programs. It confers no validation credit on a later revision.

[JAX treats cache writers as trusted](https://docs.jax.dev/en/latest/persistent_compilation_cache.html).
Keep the location owner-only. Never share it with untrusted code or jobs.
Use a fresh directory or disable caching when diagnosing compilation behavior.
Disk use can grow across edits. The pinned environment lacks `filelock`,
which JAX 0.10.2 requires for its optional size-based eviction. The later
dashboard implementation uses a bounded SQLite database instead.

## Measurements

The dashboard measured four pytest workers with whole-file scheduling.
Numbers are elapsed seconds per complete run, rounded to one decimal.
A warm run uses a new Python process after a previous full run on that revision.
The cross-revision column uses an independent cache seeded only on `05d32111`.

| Minimum compile time | Empty cache | Same revision, same checkout | Same revision, other checkout | After source and test changes |
|---|---|---|---|---|
| No persistent directory | 770.1, 770.2, 764.1 | — | — | — |
| 1 s (JAX default) | 755.4 | 635.6 | — | — |
| 100 ms | 745.1, 744.2 | 476.0, 480.4 | 498.0, 468.1 | 602.5 |
| **10 ms** | **680.8, 702.4** | **312.0, 322.0, 331.7** | **328.3, 316.0** | **460.4, 463.9** |
| 0 s | 676.5 | 329.5 | 310.6 | — |

- **Repeat runs** saved a median 448.1 seconds (58.2%) at 10 ms.
  Including the dashboard wrapper, medians were 770.304 and 322.221 seconds.
  A zero threshold showed no clear additional benefit and wrote roughly
  4,100 more files on the first run.
- **Changed code** included 38 source files and 21 test files, adding 60
  selected cases. The 10 ms trials saved about 40% relative to the uncached
  current tree. The two 10 ms seed runs on the earlier tree took 634.0 and
  622.8 seconds. The 100 ms seed took 714.1 seconds. Other edits may reuse
  different amounts of compiled code.
- **Moving the directory** caused an extra 683.8-second run, listed separately
  because it began with files present. A small fresh-process JAX probe missed
  after a directory rename, then hit on replay. The probe retained its hit
  across a rename with auxiliary XLA caches disabled. The recommendation keeps
  the path fixed and leaves those settings alone.

The 10 ms trials used 406–408 MiB of allocated disk space after a clean fill,
426–441 MiB after repeated same-source runs, and up to 550 MiB with both
revisions. No system swap-outs were recorded during accepted runs.
The measured maximum resident set from `/usr/bin/time -l` ranged from
13.96 to 17.27 GiB. This does not measure simultaneous worker memory.

## Correctness and reproducibility

The host used macOS 15.7.5 arm64, Python 3.12.13, uv 0.11.16, JAX 0.10.2,
pytest 9.1.1 and xdist 3.8.0. Worktrees used `uv sync --locked --extra studio`.
Runs were sequential with the same lockfile. Most used private home directories.
The two final local trials used the ordinary home. The first comparisons enabled
strict cache errors. The final 10 ms repeat, upgrade and local trials used only
the two JAX variables shown above. Cold refers to the JAX directory only.

| Check | Result |
|---|---|
| Full reports | 25 runs on `69de1517` passed all 3,862 cases. Three seed runs on `05d32111` passed all 3,802. Each had exit zero, four workers, complete matching IDs for its revision and zero skips. Serial collection agreed with the current parallel selection. |
| Precision and mutable inputs | Nine focused checks passed in both orders and separate worktrees. They exercised float32/64, member masks, rebinding, kernel metrics, capacity and streaming restart. JAX reported 933 persistent hits during reverse replay. |
| Opt-in cases | Three slow cases passed in both orders, including changed observations, solver divergence and the float64 mask case. JAX recorded 60 hits during reverse replay. |
| Deliberate regression | Reversing the Gaussian interior-edge entropy sign in a disposable source copy failed the Kalman likelihood oracle warm and uncached. Both returned −16.239127 against 5.412684. Restoring the sign passed with caching. |
| Excluded setup attempt | The first isolated home lacked the live ticket dashboard helper. One test failed. After copying the existing helper, that test passed and the comparison restarted. |
| Teardown warnings | Runs 04, 14 and 24 logged an unraisable KeyboardInterrupt in JAX garbage collection at 100%. Both pytest and the dashboard exited successfully with full reports. The cause is unresolved. These times include teardown. No 10 ms warm run had this warning. |

The dashboard's temporary JUnit files were retained by hard link and checked
again with `tools.suite_selection.validate_junit`. Current-tree selection digest
`42d0e0ef1a83354a4f48e377ab6315ae8c62b924e8a681f2951518b51c32e529`.
Local receipts live under `~/agent-share/cffg-jax-study-69de1517/`, including
`runs.csv`, per-file worker durations in `files.csv`, the XML reports,
focused checks and measurement scripts. Worker durations overlap.

## Bounded dashboard verification at `282af4a5`

The dashboard now uses the same 10 ms threshold with an indexed 2 GiB store.
The native JAX 0.10.2 bounded file store took 541–564 ms to insert a single
entry with 23,000 entries already present. Its eviction pass scans the whole
directory on each insert and requires access-time files absent from the
unbounded trial. The dashboard uses SQLite's page limit and an access-time
index while JAX keeps its keys and executable format.

| Check | Result on the same M2 Max |
|---|---|
| Empty store | 3,872 passed, zero skips, 686.944 s. The JAX garbage collection warning recurred after 100% with a complete report and exit zero. |
| Warm replay | 3,872 passed, zero skips, 327.085 s. The database occupied 418.4 MiB with 23,470 entries. Integrity check passed. |
| Capacity | Three trials each wrote 300 distinct 8 MiB payloads from four processes. Each retained 255 entries in 2,141,343,744 bytes and passed SQLite integrity checks. |
| Opt-in checks | Three slow CSTR and float64 mask cases passed in 53.40 s with a fresh database and 17.36 s on replay. |

These measurements used Apple silicon. The tests also cover Linux directory
selection and preservation of the CUDA platform setting. No NVIDIA hardware
was measured. Cold-start performance remains tracked in `cff-26gs`.
