---
id: cwp-wath
status: closed
deps: [cff-r864]
links: []
created: 2026-12-26T07:57:06Z
type: task
priority: 1
assignee: coopwilliams
tags: [architecture, hygiene, facade]
---
# Organize flat src/cffg/ into 6 layered subpackages, enforce import DAG, and slim modeler facade

## Why / Capability

`src/cffg/` has 165 flat top-level `.py` files (43k LOC) and a 44-symbol
top-level `cffg.__all__` that exposes 18 kernel-author dataclasses while
omitting `Template`, `Learnables`, `Colony`, and `viz`. Grouping flat modules
into strict acyclic layers with an automated import boundary makes a ~100k
LOC codebase reason like six ~15k LOC packages.

## Acceptance Criteria

- **Commit 1 (layer leaks):** Resolve the two `core -> non-core` imports
  (`core/validate.py -> cffg.ef, cffg.kernels`; `core/serialize.py ->
  cffg.mean_functions`) by passing family metadata down, and move the two
  pure-numpy `cffg.goals` helper leaks (`goals/native_gaussian.py ->
  readouts.gaussian._resolved_correlation`; `goals/native_interval.py ->
  interval_plan.source_message`) into `cffg.core` so `core` is strictly
  JAX-free bottom-layer and `goals` depends only on `core` (+ kernel metadata).
- **Commit 2 (mechanical package moves only, zero API changes):** Organize
  flat `src/cffg/*.py` into the acyclic layers `core` → `kernels` →
  `compiler` → `vm` → `agents` plus side packages `goals`, `models`, `viz`,
  and optional `studio`. Merge trivial `<50`-line splinter files without
  leaving legacy internal shim modules. Enforce one-way layer imports
  (including deferred imports), JAX-free `cffg`/`core`/`goals`/`viz` startup,
  and one-way `studio -> public cffg` isolation via AST checks in
  `tests/test_hygiene.py`.
- **Commit 3 (facade & builder ergonomics, separate from moves):** Slim
  top-level `cffg.__all__` to ~18 everyday modeler symbols (moving kernel
  extension plumbing to `cffg.kernels`), add `viz` to `_SUBPACKAGES`, add
  `cffg.goals` to `docs/CAPABILITIES.md` §5 and `tools/check_docs.py`, qualify
  `README.md` entry points, sync `ir-and-compiler.md`, add `cffg.goals.lower`
  shorthand `bindings={"pos": "x1"}` auto-inference plus one runnable
  `examples/` script using `cffg.goals`, and standardize builder time args
  (`build_tmaze`, `build_gridworld`, `lgssm`) to explicit keyword-only names
  without silently reinterpreting positional arguments.
- Pass `tools/check_docs.py`, `tests/test_hygiene.py`, `tests/test_readme.py`,
  and `uv run python tools/dashboard.py --run-suite`.

## Design & Guardrails

- Absorbs `cff-ycpt`, `cff-ljbz`, and `cff-o3uo`. Keep `studio/` in-repo
  behind `[studio]` unless it outgrows ~15k LOC. Report file moves separately
  from LOC deletions in PR summary.
- Change-path rows: public package facades and `tests/test_hygiene.py`.
  Duplicated execution surfaces: `N/A` (zero numerical behavior change).

## Notes

**2026-12-27T06:45:09Z**

Pre-code design check — Public facades and hygiene. No numerical IR/Arena/Engine changes or duplicated execution surfaces. Cut upward edges with shared built-in metadata plus live registry lookup, host covariance and interval checks, common parameter packing and learning-family definitions. Move modules and genuine small companions to one owner without old-path shims. Only then narrow root exports, infer role bindings from topology and require keywords. Side probes at 217b0f2a and 4f096ecf found extra core/serialize kernel imports, confirmed live unregister and mean version semantics in tests/test_{kernels,nonlinear_schema,physical_mean_training}.py and existing past/steps semantics in agent.py. Use a cold import oracle and AST checks including deferred imports. High confidence on dependency cuts and time meanings, discretion on the exact everyday export set.

**2026-12-27T07:10:34Z**

12af8ecb separates executable registrations from portable metadata, 144eab05 moves modules without forwarding shims, df5ba811 updates the facade and builders. The 18-name modeler API has separate cffg.kernels extension exports. Use steps/past for windows and n_steps for LGSSM states, by keyword. Shorthand matches explicit goal wiring, including Gaussian mixtures and interval admission. Mapped 14 open tickets to moved files. The interim suite caught the old example namespace check. Fixed it, then 9 slow examples, 19 hygiene/import/README checks, isolated wheel inference and uv run python tools/dashboard.py --run-suite all passed (3960 in 323s). Docs, diagram regeneration, cycles and whitespace clean. Next cpr-k1ou uses vm/engine.py and the shared run-result path.
