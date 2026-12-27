---
id: cwp-184a
status: closed
deps: []
links: [cap-d9ci, cap-sflr, cwp-a33l]
created: 2026-12-23T20:50:50Z
type: task
priority: 1
assignee: coopwilliams
tags: [wave15, topology]
---
# Run disconnected model components and a connected model through one public path

## Why / Capability

Learn how far public compilation already goes before inventing a component
framework. An author should be able to run many independent components or wire
their evidence into one model without writing inference code.

## Acceptance Criteria

- Run 2, 32 and 128 binary or mixed components independently and as a
  disconnected Template. Compare scoped data, beliefs, factor and edge terms,
  FE additivity and deterministic replay under component permutation. Keep
  separate Engine and Colony members distinct from connected random variables.
- Connect components in one tree with a normalized neutral link preserving
  each prior. Require identical marginals and total FE, accounting for any
  extra owners. Replace the links with informative ones and verify remote
  posterior and signed ledger against elimination.
- Use independent fair bits and 90% accurate sensors. With 90% copying from
  the root, a positive branch observation gives root .82, another branch .756
  and total log 2 nats. Clearing evidence restores .5. Vary link strength and
  cardinality beyond this example.
- Inject one impossible component. Record available attribution and require
  truthful global status. cwp-a33l owns exact localization. Verify
  independent runs and rollback. No posterior for an impossible joint.
  Include exact zeros, vacuity, f32/f64, memory and compile scaling.

## Design & Guardrails

- **Test-only qualification (`0` `src/cffg/` LOC):** do not invent a new
  component framework or wrapper in `src/cffg/`. Use existing `compose`,
  `fan_out`, `Engine`, and diagnostics; split any missing engine guarantee
  into a minimal reproducer ticket.
- Runtime numerical or status invariant (`AGENTS.md` standing contract;
  current/legacy state schema N/A). No Aelfrice dependency.

## Notes

**2026-12-27T09:27:33Z**

Pre-code design check — Runtime numerical or status invariant. Zero src/cffg LOC. Qualify existing scoped, merge, compose and fan_out with actual Engine and Colony members. Compare independent terms and exact star elimination against every signed factor and interior correction, accounting for added neutral link and equality owners. Reuse public FE readouts, status and run_tick rollback, no component API or inference code in the caller. Any missing engine guarantee gets a separate minimal reproducer. Test host/JIT, auto/flood, explicit singles and vmap, 2/32/128, f32/f64, exact zeros, missing and contradictory DATA, order and scoped replay. No schema change or legacy reader. Record compile cost and array storage. Next proof can reuse the test graph under cwp-ploz.

**2026-12-27T09:36:46Z**

Qualified public composition without production changes. Independent solves and vmapped Colony members match disjoint forests. Normalized conditional columns preserve distinct sparse priors. Informative copies change remote marginals and every signed ledger term agrees with elimination. Impossible input gave INFEASIBLE, empty_support at initialization, factor=None and +inf. No posterior committed. Separate members succeeded independently. cwp-a33l owns localization. Measured storage and timing in notes/benchmarks/schedules-and-colony.md.
23 focused + 4 explicit slow passes (2/32/128 components), uv run python tools/dashboard.py --run-suite 4053 passed in 344s. Next reuse the graph under clocks and a decision boundary in cwp-ploz.
