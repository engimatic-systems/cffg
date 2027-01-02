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
- **Approach & North Star:** Enable `Engine` planning to optimize one shared action $u_0$ jointly across coupled recurrent switching transitions (`u_0 → x_1 → z_2`) distinct from existing mode-weighted posterior-mean contracts, ban host-side command averaging ($\sum_j w_j u^{(j)}$) in preventive planning, and delete the remainder of `RegimeFilter` and `_GaussianWindows` factor/plate whitelists—advancing North Star unified Engine planning and net code subtraction.
- **Before vs. after:** Today `RegimeFilter.propose` averages per-branch commands on the host and `_GaussianWindows` (`src/cffg/agents/gaussian_agent.py`, `src/cffg/core/gaussian_agent.py`) restricts hybrid rolling to hardcoded factor/plate whitelists without recurrent `u_0 → x_1 → z_2` planning. Afterward, `Engine` optimizes shared preventive controls directly over composed hybrid graphs, thin `RollingAgent` handles lifecycle only, and `RegimeFilter` + `_GaussianWindows` whitelists are deleted at full parity.
- **Not included yet:** Epistemic recurrent active probing (requires `cdr-d5zu`-style MI enclosure + P-substitution across `x → z`, unscheduled) and migrating standalone offline `models/rslds_{fit,init,coordinate}.py` to Aelfrice (tracked separately in Aelfrice).

## Acceptance Criteria

- **Witness W3a (Preventive `u_0 → x_1 → z_2` control):** On a model with equal direct control costs and anchored regime labels, verify `Engine` chooses the preventive action $u_0$ that steers $x_1$ away from the high-cost switching regime $z_2$, and verify that preference vanishes identically when the recurrence gate is state-independent.
- **Witness W3b (Bimodal obstacle — shared-$u_0$ optimization vs. command averaging):** On a symmetric bimodal hazard with an **independent shared-action objective grid** and an **explicit symmetric tie rule** (where per-mode optimal commands point left/right while their weighted average $\sum_j w_j u^{(j)}$ hits the obstacle), verify shared-$u_0$ optimization matches the grid optimum and strictly beats host command averaging. Preserve posterior-mean readouts for existing switched-control contracts (`tests/test_switched_control.py`) while keeping preventive optimization explicitly distinct.
- **Full subtraction, parity & new plated coverage:** Delete `src/cffg/agents/regime_filter.py` (`RegimeFilter`) and the `_GaussianWindows` factor/plate whitelist machinery (requiring net-negative `src/cffg/` LOC vs. `cff-zqn3`), keeping thin `RollingAgent` lifecycle only (zero inference/planning math), while keeping `cff-ic9i`, `cap-d9ci`, `cap-a2pw`, `cwp-8nyk`, `cwp-h6o0`, `cwp-f4cu`, `cwp-rvqi`, `cwp-vsda`, and landed Wave 2.5 rolling tests (`cff-xwu0`) green, and adding new plated hybrid rolling coverage (`L12`).
- Numerical robustness: check zero-weight regimes (sparse support), valid signed/vacuous cavities when active tilts and separators remain proper (matching `cff-zqn3`), improper combined/active states or invalid goals (loud `DIVERGED` / refusal with rollback), `float32` and `float64` agreement, `10×` horizon/action count scale, falsifiable optimizer convergence (`CONVERGED` / `BUDGET_EXHAUSTED` / `DIVERGED`), and active-dimension invariance under padded plates.

## Design & Guardrails

- **Pre-code design check:** Record in `tk` the exact deletion inventory (`regime_filter.py`, `_GaussianWindows`, whitelist predicates) and verify net-negative `src/cffg/` LOC against `cff-zqn3`.
- **Architecture change-path row:** `Derived component coordinate`, `Runtime numerical or status invariant`, and `Learnable or checkpoint feature` (`docs/architecture/README.md`). Check all four duplicated surfaces: host vs. JIT, flooding vs. scheduled, `Engine` vs. `Colony`, and current vs. legacy checkpoints.
- Update `docs/CAPABILITIES.md` and `docs/LIMITATIONS.md` (`L8`, `L12`, Row 5/6 matrix cells) on delivery; zero domain-specific fixtures in `src/cffg/`.
