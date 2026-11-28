---
id: cehg-juww
status: in_progress
deps: [cpgh-tday]
links: [cpgh-81gw]
created: 2026-11-28T21:32:42Z
type: feature
priority: 1
assignee: coopwilliams
parent: cff-ahps
tags: [hybrid, planning, approximate-inference]
---
# Carry partial goals backward with a compact approximate message

## Background in Plain English

Cooper wants approximate inference to be the primary planning workflow. In the retained position-and-velocity example, the ordinary solver can lose the influence of a later position goal. The short-horizon exact planner in #272 tells us how much information that approximation lost. The next capability is to guide earlier actions with a message whose size stays bounded as the horizon grows.

## Outcomes / Acceptance Criteria

1. On the existing two-step fixture, changing only the final destination changes the preferred first action in the correct direction through an approximate planning workflow. Report the action probabilities and their discrepancies against the nine-path reference using accuracy criteria appropriate to the intended use.
2. Derive the message and its free-energy contribution for the declared approximation. Check the reported energy against that derivation and measure its gap from exact goal evidence separately.
3. For fixed state size and action count, bound message size independently of the horizon. Check linear work per sweep on a horizon series and report the actual iteration counts, time to convergence and failure statuses separately.
4. Establish the supported goal and transition geometries. Test missing goals, unconstrained directions, multiple informative directions, excluded actions and real float32/float64 inputs. Exercise the mechanism at a horizon beyond practical exact enumeration.

## Methodological Suggestions

Start from D3.3 and the comparison in #218. Its compact candidate recovered the two-step action switch and overstated the 15-step log evidence by 67.785 nats on one target. Use those as separate behavior and scoring checks. An exact planner is available as a small-case reference. Keep path enumeration out of the approximate execution path. Before adopting a rule, specify measurable action-quality and cost criteria for its intended use.

The relevant architecture change paths are factor semantics and runtime numerical or status invariants. Review the mixture updates, ledger and readouts together, including scheduled/flooding and single/batched execution, JIT and host validation, and admission for serialized models. Unsupported inputs need explicit behavior.

Arrows point from prerequisite to dependent. The exact planner is a linked reference.

```text
[done] cpgh-tday  Compare partial-goal methods
    +--> [ready] cehg-juww  Compact approximate planning

Parent roadmap: cff-ahps  Universal factor library
```

## Future work

The supported geometry and observed errors will determine which broader hybrid models can use the rule. The full-tilt work in cff-ulbz has its own prior disposition.

## Definitions

- A **partial goal** specifies some aspects of a future state, such as position with arrival velocity free.
- A **sweep** updates the messages across the planning horizon once.
- **Exact goal evidence** is the total probability density of the observed goals under the specified model.

## Notes

**2026-11-28T21:43:21Z**

First research check, before scoring. Use the retained model with shared dynamics matrices/noise across actions and different pushes. Keep the continuous conditional given actions and goals exact, approximate the action distribution by one categorical marginal per step, and compute the variational free energy for that distribution. Primary screen: both two-step destinations produce the correct first choice and maximum absolute first-action probability discrepancy under 0.05. This is an engineering screening choice. Independently check absolute free energy by summing over the nine paths, monotonic coordinate sweeps, exact zero support and singleton behavior. Compare the 15-step energy gap and action probabilities to the frozen reference and report convergence at 150 steps without enumerating paths. A passing screen qualifies a candidate for later integration. This phase only adds an isolated research calculation, with no engine, test selection or dependency changes.
