---
id: cgfs-qdj0
status: in_progress
deps: []
links: [cglr-jsl0]
created: 2026-12-02T18:42:33Z
type: feature
priority: 1
assignee: coopwilliams
---
# Author and lower categorical sample goals through cffg.goals

## Background in Plain English — WHY

A model builder should be able to name a categorical action, state or outcome, attach a preference and run the resulting graph. PR #279 establishes the language. This first implementation covers one graph slice with fixed finite categories.

## Outcomes / Acceptance Criteria — WHAT

1.1 One fluent public interface handles a flat goal, fixed utilities, utility bands, membership, hard support and fixed penalties. Demonstrate a small native inference case and a saved/reloaded model.
2.1 Supported role-based lowering preserves the source model, combines compatible fixed preferences, keeps masks exact and attaches each qualified sensor information term once. Unsupported bindings fail by name.
3.1 Exercise empty support, large common utility shifts, float32 range loss, nontrivial label mappings and many outcomes. Document the implemented subset beside a runnable example.

## Methodological Suggestions — HOW

Architecture change paths: IR/source reconstruction and runtime numerical invariants. Lower to existing schema and rules. Host authoring and normal compile/Engine entry points must agree. Check source round trip. New JIT rule, schedule, batched rule and learning checkpoint format are N/A.

## Future work

cgfs-oqid covers rolling feedback and timing. cgfs-ot9h covers numeric goal families. cgfs-11ol supplies formulation experiments.

## Definitions

A nat is a log-weight unit. Lowering turns an authoring rule into native model factors and parameter arrays.
