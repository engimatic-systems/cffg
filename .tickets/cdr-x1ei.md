---
id: cdr-x1ei
status: closed
deps: [cw-q75k, cw-dklw]
links: [cff-gftu, cw-q75k]
created: 2026-12-17T19:57:30Z
type: feature
priority: 1
assignee: coopwilliams
tags: [derivation, csp, alldifferent, scale]
---
# Execute exact narrow-frontier alldifferent minor DP past n, K <= 10 on sparse supports

## User Story

As a multi-target perception engineer associating 24+ sensor detections to 24+ spatial tracks where gating restricts each detection to nearby tracks, I want CFFG to compile and run exact `alldifferent` sum-product marginals, zero-incoming cavity messages, and exact `-log Z` Bethe energy without hitting the `n, K <= 10` compiler cap or degrading sparse gated associations to an approximate permanent.

## Why / Capability

`src/cffg/compiler/specialized/constraints.py:74` rejects every `alldifferent` factor with `n > 10` or `K > 10` because `_alldiff_raw` tracks all $2^K$ value subsets, and `src/cffg/vm/runtime_checks.py:119` runs exponential backtracking for feasibility. When row/column-ordered active support has bounded column-frontier width $w \le w_{\max}$ (e.g. $w \le 12$), frontier-occupancy DP computes the exact permanent $Z$ and every $(i, j)$ cofactor minor in $O(n K 2^w)$ states—solving the $24 \times 24$ tridiagonal assignment ($Z = F_{25} = 75{,}025$) and all 576 Fibonacci minors exactly, including outgoing weight `1` at the zero-incoming $(1, 24)$ entry.

## Acceptance Criteria

1. Replace `src/cffg/vm/runtime_checks.py:119`'s exponential `alldifferent` backtracking check with polynomial bipartite maximum matching (Hopcroft–Karp / Hall's marriage check) for all `n <= K`, so exact empty-support (`INFEASIBLE`) detection scales past `K = 10`.
2. Derive (in `docs/derivations/`) and implement exact log-space frontier-occupancy DP in `src/cffg/vm/csp.py` for square and rectangular (`n <= K`) `alldifferent` across both sum-product (`logsumexp`) and `semiring='max'`, computing exact Bethe node energy $\sum_i \mathbb{E}_{q_i}[\log A_i] - \log Z$ and every $(i, j)$ cofactor minor by deleting row $i$ and column $j$—explicitly including positions with incoming weight $A_{ij} = \text{NEG}$ (never dividing posterior marginals by zero).
3. Admit `n, K > 10` in `specialized/constraints.py` whenever structurally guaranteed `NEG` support yields frontier width $w \le w_{\max}$ (or dynamically re-verify support width if accelerated from cavity zeros, failing closed with a clear diagnostic pointing to `cff-cupz` `approx='bethe_permanent'` when dense support exceeds $w_{\max}$).
4. Qualify on the $24 \times 24$ tridiagonal assignment ($Z = 75{,}025$, all 576 minors $F_{\min(i,j)}F_{25-\max(i,j)}$ including $(1, 24) \mapsto 1$ at incoming `0`), 30 sparse square and rectangular ($K > n$) matrices against exact permutation enumeration, Hall-infeasible gated tracks (`INFEASIBLE` with factor attribution), vacuous cavities, `float32`/`float64` guards, and $n = 48$ banded tracking.
5. Recheck the support-width certificate after mask removal, slot reuse and
   restore. Bound workspace and total work for all minors separately from
   one partition pass. Local node energy implies exact global evidence
   only in the exact regime.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Change-path rows: **New factor or rule family** and **Runtime numerical or status invariant** (`src/cffg/vm/csp.py`, `src/cffg/compiler/specialized/constraints.py`, `src/cffg/vm/runtime_checks.py`, `src/cffg/vm/ledger.py`, `docs/derivations/`, `docs/CAPABILITIES.md`, `docs/LIMITATIONS.md`).
- Duplicated execution surfaces: verify `host/JIT`, `flooding/scheduled`, `single-instance/vmap` (`Colony`), and `current/legacy checkpoint` `.cffgz` bundle reload.

## Notes

**2026-12-30T22:38:37Z**

Pre-code design check — New factor or rule family and Runtime numerical or status invariant. Extend the existing constraint plan, message dispatcher, support check and signed ledger. Keep the template, semiring, immutable layout and .cffgz format unchanged. Compute the active cut from each actual cavity, including after rebinding and reuse. Seed facing unary potentials before the initial check. Omit one column per scan, join prefixes and suffixes while skipping each row, and share the resulting log minors across sum/max and energy. Bound live width and report a named unsupported-width error on overflow. Replace backtracking and device full-subset reachability with augmenting paths. Bound forest traceback while preserving exact costs and ties. Verify host/JIT, flood/auto, single/vmap/Colony, current/legacy restore, mask removal and support expansion, NEG and empty support, vacuous inputs, f32/f64, all 24² minors, rectangular enumeration and 48+ scale. No new domain API. No iterative solver or convergence change.

**2026-12-30T22:38:37Z**

How can every minor survive absent incoming weight? Fix each forbidden column in turn. Store cut occupancy for columns seen on both sides. In the reverse scan skip the target row and combine its forward prefix with the suffix indexed by carried occupancy. Collapse row-private choices by exclusive prefix and suffix reductions. O(n K (w+1) 2^w) work, O(nK + (n+w) 2^w) streamed auxiliary space. NEG before arithmetic, internal -inf, restore exact support. Sources vm/csp.py, vm/execution/support.py. High confidence by decomposition.
Where can width be trusted? Only on actual native-dtype gathers. Reseed facing unary potentials on live params and preserve DATA and clamps on reset. Recheck width for every update and ledger. Replace exponential Hall checks in both StateChecks and execution/support, and avoid full masks when traceback requests bare rows. Colony members can have different arrays with shared topology, and bundles restore data after compilation. Sources vm/{lifecycle,tree_map,runtime_checks,schedule_program,ledger_terms}, agents/colony.py, compiler/specialized/constraints.py. High confidence by inspection.

**2026-12-30T22:40:20Z**

The host and compiled check now share alternating-path matching. Exact tree traceback uses sparse Hungarian augmentation with integer costs encoding the full lexicographic tie after the exact rational energy. This also removes an exponential fallback in the bare-support witness. Existing CSP and iteration checks passed (62), followed by 27 checks including enumerated rectangular minima, exact sub-ulp ties and 48-row Hall witnesses.

**2026-12-30T23:18:32Z**

Each alldifferent message now includes the exact cofactor even where its incoming weight is zero. The two log-semiring scans support rectangular and square graphs through live cut width 12. An alternating-path check proves empty support independently. A wider feasible cut returns UNSUPPORTED with assignment_width, while coherent tree traceback preserves exact cost ties. D21 derives the signed node term, all-minor recurrence and bounds.

The VM replaces full-label subset scans, backtracking and the tree used-mask dictionary. ConstraintPlan, serialized factors, parameters and the existing ledger remain authoritative. One frontier implementation serves both semirings and the energy. cw-q75k invalidates old messages on simultaneous DATA changes. cw-dklw schedules independent replay and control tests in separate files without touching test logic or the scheduler.

Against `wave2/18-cwp-vsda`, `src/cffg/` has +416 / −103 lines (net +313). No file moves. Core totals 61054 nonblank, non-comment Python lines excluding Studio, within the 75,000-line limit through 2C.

New factor or rule family and Runtime numerical or status invariant. Native support is checked inside the JIT gather, with mapped members choosing their own width. Tested mixed and flood, single and Colony, tight and reserved layouts, live parameter changes, user masks, reload and existing schema-one refusal. No silent approximation. Exact tree evidence does not extend to arbitrary loops.

Validation — uv run pytest on assignment frontier, iteration, CSP, Colony, bundle and failure diagnostic files passed 116 tests. Includes all 576 band minors and a 48×48 float32 case, 30 permutation oracles, the zero-entry corner, a 120-label rectangular window, derivatives, exact near-ties and Hall failure. uv run python tools/dashboard.py --run-suite passed (4,440 passed and 3 skipped), 751s first, 506s warm before balancing and 487s with the final test layout. Both files retain all eight cases, with matching syntax trees for all ten definitions. Documentation, dependency and hygiene checks passed.

Next in 2C is cwp-dd3u on this branch. The separate approximation track cff-cupz remains unimplemented.
