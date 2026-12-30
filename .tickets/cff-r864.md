---
id: cff-r864
status: closed
deps: [cff-5xmr]
links: [cwp-f7sb, cwp-e76h]
created: 2026-12-21T19:03:37Z
type: task
priority: 1
assignee: coopwilliams
tags: [architecture, firewall, facade, axiom]
---
# Enforce Scope Firewall by extracting AXIOM, motif fragments, and domain environments from src/cffg/

## Why / Capability

`docs/NORTH_STAR.md` establishes a strict **Scope Firewall**: `cffg` is the
domain-agnostic mathematical workbench, while *"Opinionated cognitive
architectures, safe motif libraries, perceptual encoders, and LLM
tool/post-training harnesses belong in downstream packages that depend on cffg --
never as application-specific abstractions inside `src/cffg/`."* Today, however,
the installed `src/cffg/` wheel ships and documents application-specific RGB
Gameworld slot-tracking and perceptual regression (`cffg.axiom_agent`,
`cffg.axiom_checkpoint`, `cffg.frame_regression`, 15
`src/cffg/experiments/axiom_*.py` modules, and `D04.3`), developmental-psychology
core-knowledge motif factories (`cffg.structure_fragments`: `object_persistence`,
`contact_causality`, `agency`), physiological benchmark harnesses
(`cffg.benchmarks.glucose*`), and a toy environment simulator (`CorridorEnv` in
top-level `cffg.__all__`). Extracting these domain layers before cutting the 1.0
compatibility floor (`cff-1xig`) keeps `src/cffg/` faithful to `NORTH_STAR.md`.

## Acceptance Criteria

1. Relocate application-specific perceptual/cognitive stacks (`axiom_agent.py`,
   `axiom_checkpoint.py`, `frame_regression.py`, `experiments/axiom_*.py`),
   the 7 remaining non-AXIOM `src/cffg/experiments/*.py` test oracles (into
   `tests/oracles/`, deleting `src/cffg/experiments/` from the wheel),
   opinionated core-knowledge motif builders (`structure_fragments.py`),
   physiological/scheduling domain benchmarks (`benchmarks/`), and `CorridorEnv`
   out of `src/cffg/` (into non-wheel packages, `tests/oracles/`, `examples/`,
   or `tools/` harnesses as appropriate, updating `tools/axiom/*`, tests, and
   parked `cff-cr8s` / `cff-t2g3` paths without losing regression coverage).
2. Retain strictly domain-agnostic mathematical and structural primitives inside
   `src/cffg/` (including `MixedBank` / `RoundedBank`, `ComponentBank` /
   `DeviceBank` required by `cff-qmx7`, `SquareRootMNIW`, and generic `Template`
   `compose` / `edits` / `structure_proposals` / `structure_scoring` primitives).
3. Remove `CorridorEnv` from top-level `cffg.__all__` and `cffg.models.__all__`,
   update `docs/CAPABILITIES.md`, `docs/guides/02-discrete-aif.md`,
   `docs/guides/04-learning-and-bundles.md`, `docs/architecture/`, and
   `docs/derivations/D04-gaussian-conjugate-learning.md`, and add an automated
   Scope Firewall hygiene check in `tests/test_hygiene.py` preventing domain
   harnesses, `experiments/`, or simulators from re-entering `src/cffg/`.
4. Verify relocated checkpoint compatibility across both legacy `v1` evaluation
   archives and current `v2` `"cffg.axiom.agent"` exact/compact archives by
   running both the default selection
   `uv run pytest tests/test_axiom_evaluation_checkpoint.py` and the slow
   fresh-process restart selection
   `uv run pytest tests/test_axiom_evaluation_checkpoint.py -m slow` (skipped by
   the default short gate), plus `uv run python tools/check_docs.py` and
   `uv run python tools/dashboard.py --run-suite`.

## Design & Guardrails

- Do not delete AXIOM or structure-fragment test coverage; re-home those suites
  against the extracted package/harness boundary while keeping `src/cffg/`
  imports domain-free. Aelfrice owns reusable agent patterns (`ael-9l16`);
  FGBench owns neutral adapters and scored benchmarks. Require a pinned
  external replay before retiring an old path.
  Keep independent mathematical oracles local. No reverse dependency or
  silent archive conversion. Leave parked application work parked.
- Change-path rows: **Learnable or checkpoint feature** and public package
  facades (`docs/architecture/README.md`, `src/cffg/__init__.py`,
  `src/cffg/models/__init__.py`, `pyproject.toml`, `docs/CAPABILITIES.md`).
- Duplicated execution surfaces: `current/legacy checkpoint` — `restore` in
  `src/cffg/axiom_checkpoint.py:203-219` (and `tools/axiom/evaluation_checkpoint.py`)
  decodes both legacy `v1` evaluation files and current `v2` `"cffg.axiom.agent"`
  exact/compact files (`tests/test_axiom_evaluation_checkpoint.py` default and
  `-m slow` cases); `host/JIT`, `flooding/scheduled`, and `single-instance/vmap`
  are `N/A` for core inference kernels.

## Notes

**2026-12-27T06:26:54Z**

Pre-code design check — Learnable or checkpoint feature and public package facades. No IR, Arena or Engine extension. Move the existing AXIOM stack intact to tools/axiom/axiom_models, seven independent oracles and motif fixtures to tests/oracles, benchmarks to tools and the corridor environment to examples. Delete domain exports without shims. Keep generic model factories, proposal/score, bank and conjugate primitives. Validate current exact/compact v2 and legacy v1 checkpoint readers in-process and after restart. No new numerical rule. Host/JIT, flooding/scheduled and single/vmap inference N/A. Static audit at 217b0f2a found process-local import roots and candidate hashing in tools/axiom/{acted_smoke,evaluation_campaign,scene_replay,checkpoint_cost}. Update provenance alongside relocation, keep archive identifiers and parked status. High confidence from the import and checkpoint call sites.

**2026-12-27T06:35:13Z**

Extracted clients, fixtures and benchmark harnesses in b52b8834. No retired replay or changed wire formats. Keep the local tools until a pinned external replay is available. Generic bank, conjugate and structural primitives remain installed. Built the wheel with uv build --wheel and imported directly in isolated Python, checked manifest and both facades. uv run pytest tests/test_axiom_evaluation_checkpoint.py (3 passed) and -m slow (3 passed) cover v1 plus v2 exact/compact. 48 focused client tests and 10 hygiene/readme tests passed. uv run python tools/dashboard.py --run-suite passed all 3943 in 324s. Docs, cycles and whitespace clean. Next cwp-f7sb preserves these paths and prunes historical tools.
