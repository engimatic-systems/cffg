---
id: cff-fqqd
status: closed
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

## Notes

**2027-01-02T12:15:47Z**

Pre-code design check on 6881b9ed. North Star and architecture rows Derived component coordinate, Runtime numerical or status invariant and Learnable or checkpoint feature. Give Engine.plan explicit finite candidate vectors on one or more Gaussian DATA actions. Bind a single vector across all declared edges and modes before the complete inference run. Compare the final signed ledger including terminal preferences once. Enumerate the whole grid, retain scores and deterministic lexicographic ties within a dtype-scaled roundoff bound. No continuous or exact-evidence optimality claim. Exhaustion or a failed active solve cannot publish a winner. Preserve existing posterior mean calls and checkpoint formats. Use existing Engine and member execution in both schedules, host/JIT, Colony, active and padded layouts. Keep RollingAgent lifecycle thin.

Deletion inventory vs 6881b9ed. Delete agents/regime_filter.py:1–152 including propose:120–145 and both _GaussianWindows references at agents/agent.py:105–107. Remove agents/gaussian_agent.py:126–130 and 136–152 factor, bead and plate lists, replace constructor 279–281, consolidate dispatch/readout 432–543 and staging 614–651. Keep function-version identity 131–135,240–260. Replace redundant core/gaussian_agent.py:194–213 equality traversal and hardcoded selector filter admission in 424–447 with topology and binding checks. Share graph validation across compilation and rolling. Count moved validation separately, require net negative src/cffg vs 6881b9ed.

Side research (high confidence, sources D12 §§1–3, tests/test_recurrent_regions.py, test_switched_control.py, test_shared_context.py, vm/planning.py, vm/conditional.py, _gaussian_agent_checkpoint.py). Finite commands use the complete FE, not an additional expected terminal cost. Preserve source-specific conditional means, exact-zero log mass, posterior tilt, status, sparse frozen/learned checkpoint dtypes and custom Engine.run hooks. Reject undeclared hidden state and inconsistent selectors. Use actual plated rolling with restart.

Predeclare W3. x1=x0+u+b_i+noise, x0 and noise independent N(0,1/16), fair i, hazard sigmoid(s_i x1), terminal categorical [.1,.9]. W3a b=(0,0), s=(1,1), flat if s=0. W3b b=(1,−1), s=(1,−1). Grid −2 to 2, equal direct costs. Compare whole curve to 64-node logistic quadrature within .006 on this fixture, endpoint tie in either grid order, conditional mean control loses. Check f32/f64, sparse, signed/vacuous, improper active channel, invalid goals, 10× actions/horizon and budget rollback.

**2027-01-02T12:57:27Z**

Delivered the shared command comparison over finite Gaussian DATA vectors. Engine.plan scores the complete signed ledger for a single command across modes, supports clocked replay with the actual carried prior and publishes no command on unresolved solves. Existing posterior means stay separate. D12 is approximate, with no continuous optimality or global evidence claim. See tests/test_preventive_actions.py and docs/architecture/arenas-and-hybrid.md.

W3a and W3b used anchored labels and a 64-node independent sigmoid-normal integral. Maximum f64 errors under .005172 and .002953 (budget .006). Flat gate tied at log(2). The bimodal conditional optima average to zero, hazard probability .72561. Either endpoint reduces this to .612187. Lexicographic −2 in either order. Checked both dtypes, sparse and signed support, failed tilts, bad goals, exhaustion, hostile nonfinite ledgers, 51×20 extrapolation, simultaneous plate actions vs Colony, forecast parity after override and restart, and ordinary current/legacy checkpoints.

Subtraction vs 6881b9ed, +418/−431 net −13 under src/cffg (84,626 lines, 79,139 Python). No file moves. RegimeFilter deletion −152 includes conditional receipt and state validation replaced in vm/conditional.py (+133/−6). Unified graph connectivity and clock preparation, removed _GaussianWindows lists and host-side proposal iteration. VM owns inference and proposals. Agents retain lifecycle. The pre-code change paths and surfaces above were exercised.

`uv run pytest` passed 92 focused checks and a separate `-m slow` run passed 14, including 2,400 applied ticks. `uv run python tools/dashboard.py --run-suite` passed 4,693 with 3 skips in 577.194 s. Documentation, ticket graph and diff checks passed. Next step is stacked zipper review. Merges wait for Cooper.

**2027-01-02T13:45:13Z**

Rebased #426 on the approved #425 revision `0bdcf467`. The only conflict was the generated dashboard timing history. I kept the reviewed base’s history and refreshed it from the new full run.

On the symmetric preventive model, I compared `csp.clamp_edge` on each of `label0`, `branch`, `dest0`, `sel0` and `seen` to the corresponding `seen` DATA observation. Both labels × five placements × two precisions gave identical five-score curves, with max absolute difference zero. The conditional choices remained −2 and +2.

61 focused checks passed after the rebase. The full dashboard passed 4,695 tests with 3 skips in 578.716 s. Core change against `0bdcf467` remains +418 / −431, net −13 with zero file moves (84,632 tracked lines, 79,145 Python).
