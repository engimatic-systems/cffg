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
   GitHub app connector returns `404` for `engimatic-systems/cffg`; if a skill
   requires connector-first access, try once and fall back immediately to `gh`.

6. **Side research goes to sub-agents.** Delegate background reading under
   **Sub-agent research protocol** below. Do not read whole papers into the
   main context window mid-task.

7. **De-weight development costs.** When making technical decisions, do not give much weight to development cost and give more weight to quality, simplicity, correctness, scalability, and long-term maintainability.

## Coding style
- Write idiomatic, self-explanatory code; prefer readability over comments.
- Keep comments short and to the point—never include ticket numbers or made-up words outside standard English, math, or science.
- Keep new files `<= 1000` lines of code (excluding comments/whitespace); think twice before growing files already over `700` lines.
- Don't write tests merely for the sake of writing tests.
- **No ticket-shaped code in `src/cffg/`.** Keep ticket-specific toy scenarios, fixture names, and harness glue strictly in `tests/`. Reject any PR that embeds a ticket scenario in `src/cffg/` or adds a one-ticket wrapper class instead of extending an existing primitive (a renamed fixture is still a fixture).
- **Domain-agnostic math & Single-Domain Red Flag.** CFFG tickets and roadmap tables may cite motivating benchmarks (e.g. poker, NetHack, YOMI, ARC-AGI-3, rover) for human readability, **but every `src/cffg/` primitive and public API must be domain-agnostic**. If a proposed capability's actual math or API only makes sense in a single domain, treat it as a **Red Flag** and escalate to Cooper instead of shipping it in CFFG (relocate to Aelfrice as a Scion/Scaffold or to FGBench).

## PR writing
- **Subtraction & modularity check:** every feature or refactor PR states:
  1. Which existing layer (`core`, `kernels`, `compiler`, `vm`, `agents`, `goals`, `viz`) absorbs the change and why no new parallel runtime or duplicate wrapper is needed.
  2. Net LOC delta (additions minus deletions) in core `src/cffg/` against the **100k–120k LOC soft ceiling**—reporting file moves separately from deletions so relocation cannot masquerade as deletion—plus what existing code was unified or deleted.
  3. Applicable `docs/architecture/README.md` change-path row, duplicated execution surfaces checked, and validation commands run.
- Organize multi-feature or refactor-plus-behavior PRs into separate atomic commits.


## Session protocol (context hygiene)

This project will span many context windows. The rule that makes that survivable:
**tickets are the shared memory; the repo carries no session state.**

- **Holds override ready work.** After bootstrap and before work, stages or landing, check `D=$HOME/.local/state/cffg-comparisons` on the coordinator.
  Only if the coordinator verifies setup has never begun may non-experiment work proceed without stores. Every study, pilot or builder needs matching active `comparison-run` tickets.
  Once setup begins, the coordinator [checks both live stores](docs/ROADMAP.md#experiment-comparisons) with `TICKETS_DIR="$D/cffg"` and `TICKETS_DIR="$D/fgbench"`. Require fresh clearance for each worker. Never trust branch files.
  Any `open` or `in_progress` `comparison-hold`, access denial or missing, uncertain or inconsistent state stops `CFFG` and `FGBench` (unscored prototyping in `Aelfrice` stays unblocked). Only Cooper may release a miss.
- Skip already supplied `AGENTS.md`. Run `tk ready`, pick one ticket (or a few
  tiny ones) and follow **Session bootstrap** before branching. Use the ticket,
  design notes and comments as the handoff. Reference its ID in atomic commits.
  Split discoveries into new tickets with dependencies.
- If a word seems overloaded, add one line to the current `tk` handoff.
  `OVERLOAD? <term> — <sense A @ site> vs <sense B @ site> — here <meaning>`
  Review with `rg -F 'OVERLOAD?' .tickets/`. No rename required. See [time terms](docs/architecture/time.md).
- **Before implementation**: check `docs/NORTH_STAR.md`; name the applicable
  `docs/architecture/README.md` change-path row and affected duplicated
  execution surfaces (`N/A` where inapplicable) in the ticket handoff. For Wave
  1.5–4 features, also record a **pre-code design check**: the smallest
  extension to existing IR/Arena/Engine primitives that passes the oracle and
  what existing code gets unified or deleted (`none` allowed with evidence).
- **During implementation**, run focused tests as often as useful, then a
  targeted suite of related cases after a failing case passes.
- **Final validation (outside the isolated-tooling exception)** requires one
  passing `uv run python tools/dashboard.py --run-suite` after the final code
  change (`not slow`, updates `~/agent-share/cffg-tests.html`; add new test
  files to `EPIC_FILES`; `--workers 1` for serial reference; `--no-jax-cache`
  for untrusted checkouts or cache diagnosis; see
  [tooling-and-studio.md](docs/architecture/tooling-and-studio.md#dashboard-compilation-cache)).
  Both modes require clean exit and complete collection/results. Aim for `< 600s`
  wall time on the qualified host; consult Cooper before trading coverage for speed.
- **Wait quietly for the suite:** read only `latest.wall_seconds` and
  `suggested_wait_seconds` in `tools/test-suite-runtimes.json`, announce launch
  and wait budget once, then wait on process completion (continue waiting if a
  wait times out; no periodic polling). Reuse a passing result at the same head
  via `--junitxml /tmp/cffg-tests.xml` when opening/updating a PR.
- **Isolated tooling changes** (e.g. runtime history, reports, formatters) use
  focused tests + changed-artifact checks with isolation rationale, commands,
  and results recorded in ticket and PR; any change affecting engine/model/
  numerical/serialization behavior, shared deps, test discovery/selection/
  execution, or pass/fail interpretation requires the full gate. If isolation
  is uncertain, use the full gate; never publish focused results as a full run.
- **Slow tests** (`@pytest.mark.slow`) are opt-in (`uv run pytest -m slow`),
  excluded from the default PR gate.
- **Ticket- and doc-only changes** validate with `uv run python tools/check_docs.py`,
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
  - **Why / Capability (4 labeled plain-English bullets; no per-ticket glossaries;
    linted on open tickets with `created >= 2027-01-01`):**
    - **User story:** One existing motivating scenario (e.g. rover, poker, NetHack)
      *plus* one invented science, industry, or business use case showing the same
      domain-agnostic need and decision unlocked.
    - **Approach & North Star:** Plain-English mechanism and which North Star aim
      it advances.
    - **Before vs. after:** Best existing CFFG option today, why it falls short,
      and what actually works once closed.
    - **Not included yet:** Only the 1–2 closest adjacent capabilities a reader
      could reasonably assume are included—or a binding approximation/cost ceiling—
      noting whether each is tracked (`<id>`), parked, or unscheduled. Write
      `None (within H1–H9)` if genuinely complete; never invent contrived limits.
  - **Acceptance Criteria:** List the end-to-end behavioral and invariant
    gates (including the **Numerical robustness contract** below when touching
    rules, solvers, or objectives). Write outcomes around real graph workflows
    so they cannot be satisfied by shrinking the input domain to toy stumps or
    returning `"unsupported"` on normal models.
  - **Design & Guardrails:** Note optional implementation direction, explicit
    generality/anti-shortcut boundaries aligned to `docs/NORTH_STAR.md`, and the
    applicable `docs/architecture/README.md` change-path row plus duplicated
    execution surfaces (`N/A` where checked and inapplicable).
- **Authoring split & review-queue pricing:** Neon or Carbon drafts human-facing
  docs (`README`, `CAPABILITIES`, `LIMITATIONS`, `guides/`), roadmap tickets, and
  PR bodies; Astra audits mathematical/contract fidelity. Every roadmap or
  working-group topic brief states its **`PR-queue & displacement cost`**
  (estimated PRs added to Cooper's review queue and what gets delayed).
- **Pre-1.0 release versioning (`publish.yml`):** Immutable tags matching
  `pyproject.toml` (`"dev release"`/`"alpha"` → `v0.(Y+1).0aN` or CI `.dev<run_id>`,
  `"patch"` → `v0.Y.(Z+1)`, `"wave release"`/`"minor"` → `v0.(Y+1).0`,
  `"1.0"` → `v1.0.0` locking `cff-1xig`).
- A roadmap-refinement change includes a compact ASCII dependency tree in its
  ticket note or PR description (`prerequisite --> dependent`, e.g.
  `[x] foundation --> [ ] interface (ready) --> [ ] feature --> [ ] epic`),
  built from `tk dep tree --full`, `tk ready`, and `tk blocked`, verified with
  `tk dep cycle`. The `tk` dependency records remain the source of truth.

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
  factor/facade inventories), `docs/LIMITATIONS.md` (<=260, Composability Matrix,
  `H1–H9` & plain-English gaps), `docs/READING.md` (<=160).
- **Indexed topic directories:** `docs/guides/*.md` (<=420 lines each, linked from
  `README.md`), `docs/architecture/*.md` (<=750 lines, indexed in
  `docs/architecture/README.md`), `docs/derivations/*.md` (<=600 lines, indexed in
  `docs/derivations/README.md`), `notes/benchmarks/*.md` (empirical/timing receipts),
  and `docs/todo-notes/*.md` (future-only notes naming a `tk` ticket; delete on landing).
- **Archive cordon:** Ignore `notes/archive/` and any `archive/` directory during
  round-robin reviews and normal implementation unless explicitly cited.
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
  5. **No changelog barnacles in front-door docs:** Never dump per-ticket edge
     cases into `README.md`, `CAPABILITIES.md`, or `LIMITATIONS.md`; `check_docs.py`
     caps visible words (excluding URLs) at `<= 12` per `LIMITATIONS.md` §1 cell,
     `<= 18` per `CAPABILITIES.md` §1 status cell, and `<= 25` per `LIMITATIONS.md`
     §3 cell. Put rule details in `docs/guides/` or `docs/architecture/`.
  6. **Section hierarchy in architecture & derivations:** Place
     `docs/architecture/*.md` subsections under their owning `##` subsystem
     heading (never above `## 1.` or appended after terminal policy sections),
     and start every `docs/derivations/D*.md` file with
     `[← Back to Derivations Index](README.md)` and a `| Field | Summary |` table.

## HTML reports

If and only if the user requests a report, save it under `~/agent-share/<name>/index.html`
with a unique colored favicon and a machine-readable JSON array of finding/item
records in a `<script type="application/json">` element.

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
- **Use active dimensions for numerical decisions.** When a rank cutoff,
  stopping test or work limit depends on size, count only each member's
  active coordinates or occupied history. Exclude spare storage. For padded
  solvers, replay the same public input at tight and 10–100× reserve. Target
  a case where counting padding would change the decision, or show why it
  cannot. Compare work, certificates and outputs. Reorder batches if supported.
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
