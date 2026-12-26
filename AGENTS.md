# AGENTS.md — Ground Rules for the CFFG Project

This project is a collaboration with a user named Cooper.

This repository implements **Constrained Forney-style Factor Graphs (CFFGs)** and
**Lagrangian Active Inference (LAIF)** in JAX, following:

- *Realising Synthetic Active Inference Agents, Part I: Epistemic Objectives and
  Graphical Specification Language* (Koudahl, van de Laar, de Vries — arXiv:2306.08014)
- *Part II: Variational Message Updates* (van de Laar, Koudahl, de Vries)

Both papers live in `notes/` (PDFs plus extracted text).

## Session bootstrap

Before creating a work branch, update its intended base so upstream changes and
conflicts surface before implementation instead of as a late rebase surprise:

```sh
BASE_BRANCH=main  # replace when the ticket names another base
git switch "$BASE_BRANCH"
git pull --ff-only origin "$BASE_BRANCH"
```

## Rules

1. **Package management: `uv` only.** Use `uv add`, `uv run`, `uv sync`.
   Never call `pip` directly, never hand-edit lockfiles. The venv is managed by uv.

2. **Atomic git commits.** One logical change per commit — a commit should build and
   pass tests on its own. Commit early and often; keep refactors separate from
   behavior changes. Reference ticket IDs in commit messages (e.g. `cff-woop: ...`).

3. **Tickets via `tk`.** All work is tracked in the `tk` ticket system (`tk --help`
   for usage). Break work into small tickets with dependency links, use epics for the
   major milestones, and close tickets in the same session as the commit that
   resolves them. Write concise, human-reviewable tickets following **Ticket and
   roadmap authoring** below. Before starting work, check `tk` for ready tickets.

4. **Act autonomously on routine execution.** The agent has broad access to this
   machine and should use it: run tests, install deps, create tickets, and commit
   without asking permission on routine steps.

5. **GitHub access: use authenticated `gh` for this private repository.** The
   official GitHub skill's app connector currently returns `404 Not Found` for
   `engimatic-systems/cffg` on both reads and writes, including PR lookup and
   creation. When a skill requires connector-first access, make that call once;
   after this known repository-specific 404, do not retry it or infer that the
   repository is absent. Fall back immediately to `gh`.

6. **Side research goes to sub-agents.** Delegate background reading under
   **Sub-agent research protocol** below. Do not read whole papers into the
   main context window mid-task.

7. **De-weight development costs.** When making technical decisions, do not give much weight to development cost and give more weight to quality, simplicity, correctness, scalability, and long-term maintainability.

## Coding style
- The code should be idiomatic
- Code should be self-explanatory. prefer code readability over comments
- Comments should be short, to the point
- Comments shouldn't include ticket numbers
- Comments shouldn't include made up words and phrases not in the english dictionary, math, or science
- New files shouldn't extend over 1000 lines of code (excluding comments and whitespaces)
- Think twice before adding code to files where the number of lines in a file already surpass 700
- Unit tests are nice, but don't write tests just for the sake of writing tests
- If you need to stuff multiple features or related changes into a PR, organize them into separate commits


## Session protocol (context hygiene)

This project will span many context windows. The rule that makes that survivable:
**tickets are the shared memory; the repo carries no session state.**

- **Holds override ready work.** After bootstrap and before work, stages or landing, check `D=$HOME/.local/state/cffg-comparisons` on the coordinator.
  Only if the coordinator verifies setup has never begun may non-experiment work proceed without stores. Every study, pilot or builder needs matching active `comparison-run` tickets.
  Once setup begins, the coordinator [checks both live stores](docs/ROADMAP.md#experiment-comparisons) with `TICKETS_DIR="$D/cffg"` and `TICKETS_DIR="$D/aelfrice"`. Require fresh clearance for each worker. Never trust branch files.
  Any `open` or `in_progress` `comparison-hold`, access denial or missing, uncertain or inconsistent state stops both projects. Only Cooper may release a miss.
- Skip already supplied `AGENTS.md`. Run `tk ready`, pick one ticket (or a few
  tiny ones) and follow **Session bootstrap** before branching. Use the ticket,
  design notes and comments as the handoff. Reference its ID in atomic commits.
  Split discoveries into new tickets with dependencies.
- If a word seems overloaded, add one line to the current `tk` handoff.
  `OVERLOAD? <term> — <sense A @ site> vs <sense B @ site> — here <meaning>`
  Review with `rg -F 'OVERLOAD?' .tickets/`. No rename required. See [time terms](docs/architecture/time.md).
- **Before implementation**: check `docs/NORTH_STAR.md`; the ticket handoff names
  the applicable row in the `docs/architecture/README.md` change-path index and
  lists each duplicated execution surface affected (`N/A` where inapplicable).
- **During implementation**, run focused test files as often as useful for the
  changed component. After a failing case passes, run a targeted suite of
  related cases when useful to check the fix and nearby behavior.
- **Final validation for code outside the isolated-tooling exception below**
  requires one passing `uv run python tools/dashboard.py --run-suite` after
  the final code change. It runs the full `not slow` selection, records wall
  time and refreshes `~/agent-share/cffg-tests.html`. Add new test files to
  `EPIC_FILES`. The dashboard uses four pytest workers with whole-file
  scheduling on Apple silicon Macs reporting at least 12 logical CPUs and
  64 GiB of RAM. It defaults to serial execution elsewhere or when the host
  size is unknown. Add `--workers 1` for the serial reference.
  Both modes require successful process exit and complete results for every
  selected test. A failed worker or incomplete collection fails the gate.
- **Local JAX cache.** Dashboard runs share a private 2 GiB compilation cache
  across trusted worktrees. Every selected test still executes. Use
  `--no-jax-cache` for untrusted checkouts or to diagnose compilation issues.
  See [cache settings](docs/architecture/tooling-and-studio.md#dashboard-compilation-cache).
- **Wait for the suite process to exit.** Before launch, read only
  `latest.wall_seconds` and `suggested_wait_seconds` in
  `tools/test-suite-runtimes.json`. Announce the launch and wait budget once,
  then wait quietly on the process completion event. Use the suggested duration
  as timeout headroom. Read the result as soon as the process exits. If a wait
  times out while the process is running, continue waiting on the same run.
  Skip periodic status messages and polling of the process, logs or dashboard.
- **Reuse a passing result at the same head** when opening or updating a PR.
  If a complete passing short suite already produced a JUnit report, refresh
  the dashboard with `uv run python tools/dashboard.py --junitxml /tmp/cffg-tests.xml`
  using that report's path. A later code change requiring the gate gets a
  fresh final run.
- **Isolated tooling changes** use focused tests and changed-artifact checks
  instead of the full short suite. Examples include runtime-history storage,
  developer reports, and formatting helpers. Record the isolation rationale,
  commands, and results in the ticket and PR. Being under `tools/` is not enough:
  changes affecting engine/model/numerical/serialization behavior, shared
  dependencies, test discovery/selection/execution, or pass/fail interpretation
  still require the full gate. If isolation is uncertain, use the full gate.
  Validate after the final relevant edit; never publish focused results as if
  they were a fresh full-suite result.
- **Short-suite time target.** Aim for an end-to-end wall time under 600 seconds
  on the qualified host. Assess the target using a measured, complete dashboard
  run. If it misses, use per-test timings to address the cost while preserving
  required correctness and numerical robustness coverage. Report estimates
  separately and consult Cooper before trading coverage for speed.
- **Slow tests are opt-in.** Mark long behavioral, multi-trial, and globalization
  regressions with `@pytest.mark.slow`; pytest excludes them by default. Run
  them explicitly with `uv run pytest -m slow` only when the changed behavior
  needs that validation. They are not part of the default PR gate.
- **Ticket- and documentation-only changes** do not require the short test suite.
  Validate changed artifacts with `uv run python tools/check_docs.py`,
  `uv run pytest tests/test_hygiene.py tests/test_readme.py`, `tk dep cycle`, and
  `git diff --check`.
- **End of session**: leave `main` green and the tree clean. Update the ticket
  with a handoff comment — what's done, what's next, any gotcha — then close it
  or leave it `in_progress` with that comment as the resume point. A session
  that ends with uncommitted work or an un-updated ticket has failed its
  landing.

### Bounded reads

- Reuse unchanged repository text and ticket content already available in
  context. Refresh when relevant content changes through an edit, branch switch,
  or pull, or when the needed text is missing after context compaction. If
  freshness is uncertain, check a diff or file hash before reloading it.
- Find filenames, headings, or symbols first; then read the needed section or
  function. Use the architecture change-path index before opening large modules.
  For PRs, inspect the changed-path list before requesting patches.
  Re-read to resolve missing evidence, not merely because a new turn starts.
- Return relevant matches, counts, and failures from tools. Keep long diagnostic
  detail in artifacts and return their paths instead of repeatedly printing it.
- Track prior reads in working context only; do not create repository read logs.

### Ticket and roadmap authoring

- **Keep tickets concise and human-reviewable (~30–60 lines).** Cooper should be
  able to read an entire ticket end-to-end in under a minute and verify that its
  scope matches intent:
  - **Why / Capability:** State the concrete modeling, mathematical, or runtime
    workflow unlocked in plain English.
  - **Acceptance Criteria:** List the end-to-end behavioral and invariant
    gates (including the **Numerical robustness contract** below when touching
    rules, solvers, or objectives). Write outcomes around real graph workflows
    so they cannot be satisfied by shrinking the input domain to toy stumps or
    returning `"unsupported"` on normal models.
  - **Design & Guardrails:** Note optional implementation direction, explicit
    generality/anti-shortcut boundaries aligned to `docs/NORTH_STAR.md`, and the
    applicable `docs/architecture/README.md` change-path row plus duplicated
    execution surfaces (`N/A` where checked and inapplicable).
- A roadmap-refinement change includes a compact ASCII dependency tree in its
  ticket note or PR description. State the arrow direction and show the ready
  roots, parallel work, immediate blockers, and downstream roadmap
  feature/epic. For example:

  ```text
  Legend: prerequisite --> dependent

  [x] foundation
        |
        +--> [ ] interface (ready)
                  |
                  +--> [ ] feature
                            |
                            +--> [ ] roadmap epic
  ```

  Build the explanation from `tk dep tree --full`, `tk ready`, and `tk blocked`,
  then run `tk dep cycle`. The `tk` dependency records remain the source of
  truth; the ASCII tree is their human-readable companion.

### Sub-agent research protocol

- Spawn research sub-agents with **specific questions**, not topics ("What update
  rule does PGMax use for factor-to-variable messages and how are its arenas
  indexed?" — not "read about PGMax").
- Supply only the needed facts and source paths. Include full conversation
  history only when the research question needs it.
- The sub-agent's report gets **distilled into the ticket that needed it** as a
  comment (question → answer → source → confidence). Durable engine-relevant
  conclusions go into docstrings next to the code they justify.
- Never paste a paper or long raw report into the main context; never let a
  sub-agent's full output become a new markdown file.

### Document policy & style budgets

Sanctioned documentation layout (enforced by `tools/check_docs.py` and `tests/test_hygiene.py`):
- **Root & overview files (strict line caps):** `AGENTS.md` (<=300), `README.md` (<=200),
  `docs/NORTH_STAR.md` (<=220, Cooper-owned vision), `docs/ROADMAP.md` (<=250,
  Waves 0–3 & `tk` tracks), `docs/CAPABILITIES.md` (<=260, cross-consumer matrix &
  factor/facade inventories), `docs/LIMITATIONS.md` (<=260, `H1–H9` & soft-gap
  tables), `docs/READING.md` (<=160).
- **Indexed topic directories:** `docs/guides/*.md` (<=420 lines each, linked from
  `README.md`), `docs/architecture/*.md` (<=750 lines, indexed in
  `docs/architecture/README.md`), `docs/derivations/*.md` (<=600 lines, indexed in
  `docs/derivations/README.md`), `notes/benchmarks/*.md` (empirical/timing receipts),
  and `docs/todo-notes/*.md` (future-only notes naming a `tk` ticket; delete on landing).
- **Scannability rules (no prose walls):**
  1. Use Markdown tables for any comparison or list of >=3 modes, limits, or rules.
  2. Cap paragraphs in `README.md`, `CAPABILITIES.md`, `LIMITATIONS.md`, and
     `docs/guides/` at **3 sentences**; put formal proofs in `docs/derivations/`
     and benchmark timings/seed receipts in `notes/benchmarks/`.
  3. **Cross-consumer honesty:** Update the affected `docs/CAPABILITIES.md` matrix
     row (`Engine`, `RollingAgent`, `Learnables`, `Goals`, `Colony`, `Studio`) and
     clear closed `🚧` ticket badges in the commit that delivers the capability.
  4. Regenerate `docs/assets/*.svg` via `uv run python tools/render_doc_diagrams.py`
     if a canonical diagram template changes.
  5. **No changelog barnacles in README:** Never use `README.md` (especially
     Quickstart) as a per-ticket changelog; edge-case statuses and feature flags
     belong in `LIMITATIONS.md`, `CAPABILITIES.md`, `docs/guides/`, or
     `docs/architecture/`.
  6. **Section hierarchy in architecture & derivations:** Place
     `docs/architecture/*.md` subsections under their owning `##` subsystem
     heading (never above `## 1.` or appended after terminal policy sections),
     and start every `docs/derivations/D*.md` file with
     `[← Back to Derivations Index](README.md)` and a `| Field | Summary |` table.

## HTML reports

If and only if the user requests a report, save it as an HTML document in a
subfolder of `~/agent-share/`, such as `~/agent-share/<report-name>/index.html`.

- Give each report a unique colored favicon so its browser tab is easy to spot.
- Make each finding, ticket candidate, paper lead, or other substantive item a
  separate record with consistent field names so scripts can parse and query
  entries directly. For example, embed a JSON array of objects in a
  `<script type="application/json">` element.

## Technical invariants

- **True Bethe/Generalised free energy.** No shortcuts in the objective: free-energy
  evaluation must follow the papers' definitions (node-local BFE terms, edge-entropy
  overcounting corrections, P-substitution for GFE nodes). FE values are the
  convergence signal and the policy-scoring quantity — treat them as first-class
  outputs, and test them against analytically known cases.
- **Messages in log-space** wherever feasible; normalize aggressively; explicit JAX
  PRNG keys for anything stochastic (e.g. importance-sampled messages) so runs are
  reproducible.
- **Serialization is the source of truth.** Model structure lives in the template
  format (no large blobs inline — blobs are file paths); the compiled JAX arena is a
  derived artifact and must always be reconstructible from the template + data.

## Numerical robustness contract

Adopted 2026-07-09 after a divergent solver was reported as converged and four
stacked defects went undetected. Their shared root: rules were only ever
exercised inside the test fixtures' comfort zone. Every message rule, solver,
and energy term — including all future factor families on the roadmap — ships
against this contract.

- **Hostile-inputs checklist at planning time.** A rule ticket states, before
  implementation, what happens at: sparse/zero support (exact log-zeros),
  improper or vacuous incoming messages, float32 (the test suite forces x64;
  consumers get JAX's default), and 10–100× the fixture's domain size.
  "Provably N/A" is an acceptable answer; not asking is not. Answers become
  acceptance criteria.
- **Guards scale with the dtype.** No absolute numeric literals as floors,
  ridges, or clamps: 1e-300 is exactly zero in f32, and a 1e-9 ridge sits
  below f32's machine epsilon (numerically singular). Derive guards from
  `jnp.finfo(dtype)`, and comment which invariant each one protects — a guard
  whose purpose isn't stated can't be reviewed.
- **Convergence claims are falsifiable.** Any iterative loop distinguishes
  converged / budget-exhausted / diverged, and a non-finite delta or FE is
  divergence — loud, never a returned state that looks like success. The
  existing "FE is the convergence signal" invariant is enforced in code, not
  prose.
- **Inner solvers get globalization by default.** A fixed iteration count
  tuned on a small fixture is a scale trap. Newton-type solves take
  backtracking/damping unless the ticket argues the domain is provably safe;
  gauge freedoms (shift-invariant residuals) are projected out explicitly,
  not left to a ridge.
- **Test the contract, not just goldens.** Each rule family carries at least
  one sparse-support case, one float32 case, and one case at uncomfortable
  scale. Golden parity on small models proves correctness; these prove
  survival. When a defect is found, the regression test reproduces the
  *mechanism* (the hostile input), not the incident.
