# 07 · CFFG Studio Workstation & Agent CLI

[← Colony, Custom Factors & Sizing](06-colony-and-extensions.md) · [Back to README →](../../README.md)

CFFG Studio is a browser and CLI workstation for inspecting, editing, profiling, simulating, and touring factor graphs backed by Git revision history.

---

## 1. Canvas & Interactive Controls

| Action / Panel | Shortcut / Control | Behavior |
|---|---|---|
| **Command palette & panel focus** | `⌘K` (`Ctrl+K`) / `F6` | Search any command; cycle across canvas, outline, and inspector panels |
| **Highlight variable wires** | Hover any wire | Highlights all occurrences of that variable across `=` equality branches |
| **Inspect & edit plates** | **Open selected plate** | Enters a `PlateSpec` fragment; edits apply to all copies and preserve annotations |
| **Rename / resize variables** | `F2` / `Shift+R` | Renaming follows agent action and posterior wires while preserving port IDs and command labels. Resize previews affected arrays, shapes, and `Learnables` owners before **Commit change**. Supply both prior and posterior for every affected owner or explicitly reset from a supported recipe |
| **Contextual explanations** | Hold `Option` (`Alt`) + hover, or **Hover help** | Explains metrics (e.g. **Persistent state** vs. peak RSS in **Profile**) |
| **Plan hybrid actions** | **Runs** → **Plan hybrid actions** | Inspect named action probabilities and support. Choose automatic, exact or paired chain planning. Missing readings stay unobserved. |
| **Import & export** | **Open** / **Export** | Imports/exports portable `.cffgz` bundles or `.cffgstudio` projects (layout, notes, tours) |
| **Run, step & simulate** | **Run** / **Step through inference** / **Simulator** | Binds seeded or saved observation tapes, steps solver budgets, or generates isolated NumPy tapes |

For a Gaussian range, enter an ordered pair such as `[0.1, 1.5]`. Use
`[0, null]` for no upper limit, `[null, 1]` for no lower limit, or `null` for
a missing reading. Studio checks explicit readings and replayed tapes at the
worker’s precision before queueing the job.

---

## 2. Guided Tours (Human & Coding-Agent Authoring)

Choose **Tours → Copy agent prompt** in the browser (or author a command array directly) to build animated camera walkthroughs across factors, wires, and nested plates:

```json
[{
  "action": "set_tour",
  "id": "switching-dynamics",
  "title": "Follow one switching transition",
  "steps": [
    {"title": "Overview", "text": "Trace how a discrete regime switches continuous dynamics."},
    {"title": "Initial regime", "ref": "factor:z0_prior", "text": "Starting categorical regime prior."},
    {"title": "Switching step", "refs": ["factor:dynamics1", "var:x0_dynamics", "factor:switch1"], "text": "Regime and previous state drive the next transition."}
  ]
}]
```

- Discover valid anchor keys via `uv run --extra studio cffg-studio show MODEL_ID` (`metadata.anchors`), or `GET /v1/models/MODEL_ID?plate=NAME` for stops inside `"plate": "NAME"`.
- Preview and publish atomically against a base revision (`←` / `→` steps stops; `Esc` exits; **Animations** toggles camera pullback/pan).

---

## 3. Coding-Agent CLI & OpenAPI

Studio serves `/openapi.json` and `/v1/capabilities`. Remote agents authenticate via `CFFG_STUDIO_URL` and a scoped `CFFG_STUDIO_TOKEN` (`token issue NAME --scope read`, `token list`, `token revoke ID`):

```sh
uv run --extra studio cffg-studio models
uv run --extra studio cffg-studio capabilities
uv run --extra studio cffg-studio show MODEL_ID
uv run --extra studio cffg-studio preview MODEL_ID --base REVISION --commands edits.json
uv run --extra studio cffg-studio apply MODEL_ID --base REVISION --commands edits.json
uv run --extra studio cffg-studio critique MODEL_ID --base REVISION --ref var:x1 --text "Check process noise."
uv run --extra studio cffg-studio events MODEL_ID
uv run --extra studio cffg-studio run MODEL_ID --revision REVISION --kind plan_hybrid --mode auto --observations '{"goal":[2.0]}'
```

Concurrent edits against a stale `--base REVISION` return HTTP `409`; pass `--request-id` for idempotent retries or `propose` to stage commands for human review.

---

## 4. Host Installation & Simulator Container

Install the release wheel, `launchd` service, private Tailscale HTTPS listener (default port `8098`, backing bare Git repo `~/projects/cffg-models` with Git LFS for blobs $\ge 1\text{ MiB}$, and run store `~/.local/share/cffg-studio/runs`):

```sh
uv run --extra studio python tools/install_studio.py --login OWNER_LOGIN
```

To enable isolated Docker/Colima execution for generated Python/NumPy simulator scripts on arm64 macOS:

```sh
cd tools/studio-simulator
uv pip install --target packages --python-version 3.12 --python-platform aarch64-manylinux_2_28 --only-binary :all: --no-deps --require-hashes --link-mode copy -r requirements.txt
docker --context colima build --network=none -t cffg-studio-simulator:py312-numpy2.5.1-arm64 .
```
