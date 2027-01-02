---
id: cff-fqqd
status: open
deps: [cff-zqn3]
links: []
created: 2027-01-02T07:11:29Z
type: feature
priority: 1
assignee: coopwilliams
tags: [wave25, switching, hybrid, planning]
---
# Optimize shared preventive actions across coupled switching dynamics, retiring RegimeFilter and _GaussianWindows

## Why / Capability

- **User story:** On the solar rover approaching an icy slope or obstacle, one chosen motor command $u_0$ steers continuous state $x_1$ away from triggering a slip regime $z_2$, whereas averaging per-mode commands would drive straight into the hazard; similarly, a chemical-reactor controller chooses one shared feed rate $u_0$ that avoids pushing temperature $x_1$ across a thermal-runaway switching boundary $z_2$ rather than averaging nominal and emergency setpoints.
- **Approach & North Star:** Enable `Engine` planning to optimize one shared action $u_0$ jointly across coupled recurrent switching transitions (`u_0 → x_1 → z_2`), ban host-side command averaging ($\sum_j w_j u^{(j)}$), and delete the remainder of `RegimeFilter` and `_GaussianWindows` factor/plate whitelists—advancing North Star unified Engine planning and net code subtraction.
- **Before vs. after:** Today `RegimeFilter.propose` averages per-branch commands on the host and `_GaussianWindows` (`src/cffg/agents/gaussian_agent.py`, `src/cffg/core/gaussian_agent.py`, ~950 LOC) restricts hybrid rolling to hardcoded factor/plate whitelists without recurrent `u_0 → x_1 → z_2` planning. Afterward, `Engine` optimizes shared preventive controls directly over composed hybrid graphs, thin `RollingAgent` handles lifecycle only, and `RegimeFilter` + `_GaussianWindows` whitelists are deleted at full parity.
- **Not included yet:** Epistemic recurrent active probing (requires `cdr-d5zu`-style MI enclosure + P-substitution across `x → z`, unscheduled) and migrating standalone offline `models/rslds_{fit,init,coordinate}.py` to Aelfrice (tracked separately in Aelfrice).

## Acceptance Criteria

- **Witness W3a (Preventive `u_0 → x_1 → z_2` control):** On a model with equal direct control costs and anchored regime labels, verify `Engine` chooses the preventive action $u_0$ that steers $x_1$ away from the high-cost switching regime $z_2$, and verify that preference vanishes identically when the recurrence gate is state-independent.
- **Witness W3b (Bimodal obstacle — no host command averaging):** On a symmetric bimodal hazard where per-mode optimal commands point left/right around an obstacle while their weighted average $\sum_j w_j u^{(j)}$ hits the obstacle, verify shared-$u_0$ optimization selects a safe non-averaged command and strictly beats host command averaging on the declared objective.
- **Full subtraction & Wave 2 parity:** Delete `src/cffg/agents/regime_filter.py` (`RegimeFilter`) and the `_GaussianWindows` factor/plate whitelist machinery (~950+ LOC subtraction in `src/cffg/`), keeping thin `RollingAgent` lifecycle only (zero inference/planning math), while keeping `cff-ic9i`, `cap-d9ci`, `cwp-8nyk`, `cwp-h6o0`, `cwp-f4cu`, `cwp-rvqi`, and `cwp-vsda` 100% green (including plated hybrid rolling `L12`).
- Numerical robustness: check zero-weight regimes (sparse support), vacuous/improper goals or incoming cavities (loud refusal / rollback), `float32` and `float64` agreement, `10×` horizon/action count scale, falsifiable optimizer convergence (`CONVERGED` / `BUDGET_EXHAUSTED` / `DIVERGED`), and active-dimension invariance under padded plates.

## Design & Guardrails

- **Pre-code design check:** Record in `tk` the exact deletion inventory (`regime_filter.py`, `_GaussianWindows`, whitelist predicates) and verify net negative `src/cffg/` LOC against `cff-zqn3`.
- **Architecture change-path row:** `Derived component coordinate`, `Runtime numerical or status invariant`, and `Learnable or checkpoint feature` (`docs/architecture/README.md`). Check all four duplicated surfaces: host vs. JIT, flooding vs. scheduled, `Engine` vs. `Colony`, and current vs. legacy checkpoints.
- Update `docs/CAPABILITIES.md` and `docs/LIMITATIONS.md` (`L8`, `L12`, Row 5/6 matrix cells) on delivery; zero domain-specific fixtures in `src/cffg/`.
