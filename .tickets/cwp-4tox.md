---
id: cwp-4tox
status: closed
deps: [cap-d9ci]
links: [cap-wy3h, cwp-8nyk]
created: 2026-12-26T07:57:06Z
type: task
priority: 1
assignee: coopwilliams
tags: [wave15, wave2, roadmap, review]
---
# Wave 1.5 exit · Convene Cooper working group to rescope Wave 2

## Why / Capability

Wave 2–4 tickets were drafted before Wave 1.5's logical tick, scheduled
components, and unified rolling runtime exist in code. Running a brief
working-group rescoping pass right after `cap-d9ci` closes prevents
Amelia-Bedelia implementation of stale specs and holds core `src/cffg/` under
its 100k–120k LOC soft ceiling.

## Acceptance Criteria

- Notify Cooper to convene a short working group before Wave 2 fans out
  (without blocking currently ready independent Wave 2 math roots).
- Audit Wave 1.5 receipts (`cap-d9ci`, optional `cap-wy3h` evidence if
  available, and FGBench Rover `FGB-zoqz` / `CausalLatch-SL` `FGB-7o36`
  findings if landed), measure current core `src/cffg/` LOC against the
  100k–120k soft ceiling, and harvest `rg -F 'OVERLOAD?' .tickets/` into
  `docs/architecture/time.md` or a targeted cleanup.
- Review Wave 2–4 tickets—explicitly including `cap-a2pw`, `cwp-wgcm`,
  `cwp-xbdp`, `cwp-v9kp`, `cwp-1kt5`, `cwp-la1v`, and any parked leaves—and
  record keep, merge, cut, or reorder decisions calibrated to the real Wave
  1.5 APIs and current coding-agent capabilities.
- Close only on Cooper's explicit sign-off with updated `tk` links and
  passing doc/dependency hygiene checks.

## Design & Guardrails

- Planning and review gate only; zero runtime code changes, no downstream
  FGBench or Aelfrice prerequisite, and no mass dependency rewrite of ready
  Wave 2 roots.
- Change-path row and duplicated execution surfaces: `N/A`.

## Notes

**2026-12-29T07:38:00Z**

Working-group Wave 2 rescoping draft (`Neon`, `Astra`, `Carbon`, `g-sbtrktr`) prepared atop `wave15/25-anderson-rank` (`46f6a437`); kept `in_progress` pending Cooper's explicit sign-off (`~/agent-share/aelfrice/board/wave2-morning-decisions.md`).

- **Wave 1.5 baseline (`46f6a437`):** `57,805` non-blank/comment core LOC (`71,004` raw `src/cffg/` incl. `studio/`), `17,944` `tools/` LOC, 6 AST-enforced layers (`core -> kernels -> compiler -> vm -> agents` + `goals`/`models`/`viz`/`studio`), 18-symbol lazy `cffg.__all__`, `4,178` short-suite tests in `390s` warm (`< 600s`), `0` `OVERLOAD?` tags across `.tickets/`.
- **Rescope & stale-AC edits:** Trimmed `cap-sflr` (dropped stale `Hierarchy` root re-export AC; `<= 0` net LOC target while preserving fallback consent); made `cap-uqt0` audit-only by default (no speculative incremental recompiler without measured bottleneck) and consolidated retrace benchmarking there; shrunk `cff-464o` over shipped `run_tick`/checkpoints (checking revision + evidence cutoff beyond tick equality) and added `cff-464o --> cwp-8nyk`; authorized 3 atomic PRs under `cff-m3xj` (BMR, `FactorAxisMap` edits, `Δη` migration); shrunk `cap-a2pw` to 0-core-LOC qualification incl. large coprime periods (leaving late-packet replay in `cwp-9w2u`); added `ClockSpec` menu-hashing note to `cwp-xbdp` and `links: [cwp-v9kp]` on `cwp-mm2t`; updated `cwp-h6o0`/`cff-831g`/`cwp-f4cu` to unified `RollingAgent`; refined `cdr-d5zu` (isolated softplus, mismatch bound/fallback, tiny-variance curvature) and `cff-toie` (explicit/absorbed parity per approximation); demoted `cdr-9z9j`, `chgr-jy7r`, and `cff-1710` to parked `P3`; re-tagged `cwp-d5o8` to `wave4`; cleared pre-`cwp-wath` paths and closed `cff-7i74`/`cwp-184a` doc leftovers.
- **LOC & suite guardrails:** Target `<= 68k` non-blank core LOC after Base + 2A + 2B (`<= 70k–75k` if 2C/2D run; reassess at `100k` before `120k`), warm suite `< 500s` (profile above `500s`, mark redundant 100× sweeps `@pytest.mark.slow`).

Open Wave 2 dependency graph (`prerequisite --> dependent`, `*` ready in `tk`, keeping independent roots unblocked):

    [*] cap-sflr --> [ ] cap-uqt0 ------------------------------------+
    [*] cwp-a33l -----------------------------------------------------+
    [*] cwp-zxso -----------------------------------------------------+--> [ ] cwp-8nyk (2A exit)
    [*] cff-464o -----------------------------------------------------+
    [*] cwp-wdcz -----------------------------------------------------+
    [*] cff-m3xj (3 atomic PRs: BMR, edits, Δη migration) ------------+

    [*] cdr-d5zu (shared softplus + MI; 2B tip check for cff-toie)
    [*] cap-sflr --> [ ] cwp-h6o0 ------------------------------------+
    [*] cff-831g -----------------------------------------------------+
    [*] cwp-f4cu -----------------------------------------------------+--> [ ] cwp-vsda (2B exit; also waits on cwp-4tox)
    [*] cwp-b6s3 + [*] cff-toie --> [ ] cwp-rvqi ---------------------+

    Recommended stacked zipper sequence atop wave15/25-anderson-rank (#386):
      Base (2):  cwp-4tox --> cap-sflr
      2A1  (4):  cwp-a33l --> cwp-zxso --> cap-uqt0 --> cff-464o
      2A2  (5):  cwp-wdcz --> cff-m3xj [3 PRs] --> cwp-8nyk
      2B1  (4):  cdr-d5zu --> cwp-b6s3 --> cff-831g --> cwp-f4cu
      2B2  (4):  cwp-h6o0 --> cff-toie --> cwp-rvqi --> cwp-vsda
      2C  (opt): [*] cdr-x1ei, [*] cwp-dd3u, [*] cpi-l6nv --> [ ] cff-dft8, [*] cwp-0t4k, [*] cff-6hy0
      2D  (opt): [*] cap-a2pw (0-LOC test), [*] cwp-v9kp (D25), [*] cwp-9w2u, [*] cwp-7sud --> [ ] cwp-wgcm, [*] cwp-xbdp

**2026-12-30T06:40:00Z**

Closed on Cooper's explicit sign-off (`post-fork-transcript-2026-12-29.md`):
- Rebased cleanly onto `main` (`39f2560a`, after merging `#361`–`#387`).
- Writing-condition trial (`~/agent-share/writing-trial/report.md`, 16 distinct Wave 2–4 tickets, `fd-42qt` writer, `fd-c3q2` blind judge): **INCONCLUSIVE / FAILED** for a chat advantage (file 10 vs. chat 2 vs. 4 ties; nominalizations 8/8 dead even, paired t p=0.70/0.89). Proceeding business as usual (interactive blind HTML quiz ready at `~/agent-share/writing-trial/index.html` for Cooper).
- Wave 2 execution scope locked to **Base (`cap-sflr`) + 2A (`cwp-8nyk`) + 2B (`cwp-vsda`) + 2C (`cdr-x1ei`, `cwp-dd3u`, `cpi-l6nv -> cff-dft8`, `cwp-0t4k`, `cff-6hy0`)**; **Wave 2D (`cwp-{9w2u,7sud,wgcm,xbdp}`) parked `P3`** (`cap-a2pw` and `cwp-v9kp` stay non-blocking test-only leaves); **1.0 / `cff-1xig` deferred** pending DevOps review.
- Added Domain-Agnostic Math & Single-Domain Red Flag rule to `AGENTS.md` (keeping motivating benchmark names in public CFFG while banning single-domain math/APIs from `src/cffg/`). Relocated Simglucose (`cff-21ta`, `cff-cr8s`, `cff-t2g3`, `docs/todo-notes/glucose-cffg-agent.md`) to FGBench `FGB-vu0t` (`P3`) and Aelfrice `ael-d60q` (`P3`). Confirmed `cwp-0gu0` stays strictly generic information-set math.
- Aligned all three repos on the **Research Workbench (`CFFG`) / Tool (`CFFG + Aelfrice`: `Templates`, `Scaffolds`, `Scions`, `Tomes` × `wind-up | symbiont | both`) / Neutral Referee (`FGBench`)** North Stars.
