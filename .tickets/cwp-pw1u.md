---
id: cwp-pw1u
status: open
deps: [ctmr-wqr8, cff-94mg]
links: [cff-vwy9]
created: 2026-12-24T18:48:15Z
type: feature
priority: 2
assignee: coopwilliams
parent: cff-gftu
tags: [wave4, discrete, selection]
---
# Compute indexed categorical selection without a Cartesian table

## Why / Capability

When the identity of a source is uncertain, infer both the selected value and
which candidate produced it. Unselected inputs still carry uncertainty.

## Acceptance Criteria

- Derive all directions of out=x[selector] for n distinct K-state inputs.
  Compute sum-product, max messages, conditional traceback and the local
  ledger in O(n K) work and storage without dividing by a possibly zero
  incoming mass.
- For fair selection between constants 0 and 1, observing 1 fixes the
  selector. With two ones it preserves the selector prior. Verify all unchosen
  sources contribute correctly to the entropy. Compare every message and term
  to dense enumeration on small trees including unnormalized incoming
  measures.
- Use a repeated source via explicit equality. Separate exact local identities
  from a loopy graph estimate. Compare normalization, support, ties, sparse
  and empty inputs, vacuity, improper values, f32/f64, 10–100× operands and
  active masks. Prove no Cartesian intermediate.
- Use as a compiled primitive or a proven composition. No external search over
  the selector. Keep named failure attribution and verify archive
  reconstruction.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- New factor or rule family. Check compiler, discrete rules, ledger, semiring
  and traceback. Test host/JIT, flooding/scheduled and two-pass, single/vmap,
  current/legacy archives.
- Fixed arity per solve. A known index is a wiring choice. A hidden index is a
  random variable.

## Notes

**2026-12-24T18:48:33Z**

Can every incoming normalization be retained? For an unselected partial sum A and a selected sum B, update (A,B) to (A S_i, B S_i + A u_i <q_i,y>), where S_i sums input q_i, u_i weights selector i and y weights output. Start at (1,0). B matched 96 enumerated partitions including zeros (n=1…4, K=2…4, seed 7). High confidence for the partition. Verify all cavities and the max trace separately.
