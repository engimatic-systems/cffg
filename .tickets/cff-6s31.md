---
id: cff-6s31
status: closed
deps: [cff-cpxj, cff-d56d, cff-j7mm, ccpr-m0bu, ccpr-u190, cpsa-kghq]
links: [cff-9xmq, cff-5mf2]
created: 2026-07-09T22:04:18Z
type: feature
priority: 3
assignee: coopwilliams
parent: cff-ahps
---
# Plates phase 2: index-table expansion — compile without materializing copies

## Background in Plain English

Plate specifications keep repeated models compact on disk, but the phase-1 compiler expands every copy into Python variables, factors, ports, and blobs before it builds the JAX arena. That work wastes time and host memory because each copy has the same structure. This ticket makes the compiler derive group membership, slot addresses, parameter rows, wiring, and resource counts directly from the compact plate dimensions.

The compact path must keep phase-1 names and numerical meaning. The pixel grid, mixture bank, sensor array, resize edit, homogeneous HMM chain, tied parameters, per-copy parameters, constraints, schedules, serialization, and free-energy ledger must behave as they do after `expand_plates`. Remove the phase-1 nested-plate guard after recursive namespaces, blob inventories, compiled structure, and free energy work at nesting depth two or greater.

This ticket does not redesign plate wiring. `Broadcast` uses the balanced equality tree shipped by cff-9xmq. The current public expansion is the reference for names, connections and schedule depth. Unrolling also remains separate because its time slices need not be homogeneous.

## Outcomes / Acceptance Criteria

1. The prerequisite contracts are satisfied before this ticket closes.
   1.1. cff-cpxj remains closed with its four phase-1 validation models serving as the semantic reference.
   1.2. cff-d56d remains closed with deterministic schedule construction and sealed schedule index tables.
   1.3. cff-j7mm is closed with exact named byte accounting for every compiled state arena.
2. Plate compilation uses a compact index plan instead of a materialized flat `Template`.
   2.1. `compile_template` compiles a template containing plates without calling `expand_plates`.
   2.2. A test trap on the phase-1 copy-scoping helper remains untriggered during compact plate compilation.
   2.3. Plateless templates continue through their current compiler path.
   2.4. The compact plan assigns copy ordinals in NumPy row-major order.
   2.5. The compact plan derives each copied variable name from its complete plate namespace and multidimensional index.
   2.6. The compact plan derives each copied factor name from its complete plate namespace and multidimensional index.
   2.7. The compact plan derives each exposed port name from its complete plate namespace and multidimensional index.
   2.8. One tied fragment blob produces one parent-level parameter identity across its plate copies.
   2.9. One per-copy fragment blob produces one indexed parameter identity per plate copy.
   2.10. The `{index}` token in a per-copy blob path resolves to the copy's complete multidimensional index.
   2.11. A copied constraint targets the corresponding scoped variable or factor.
   2.12. A learnable over tied blobs produces one compiled posterior plan that accumulates statistics from each copy.
   2.13. A learnable over per-copy blobs produces one compiled posterior plan per copy.
   2.14. A learnable that mixes tied and per-copy blobs fails with the phase-1 diagnostic.
   2.15. A `Chain` bond derives neighbor addresses from its declared axis and offset.
   2.16. A `Chain` bond leaves its phase-1 boundary ports exposed.
   2.17. A `Broadcast` with one copy derives the phase-1 direct hub edge.
   2.18. A `Broadcast` with two copies derives the phase-1 ternary equality node.
   2.19. A `Broadcast` with three or more copies derives the balanced equality tree produced by the current public expansion, including its branch order and generated names.
   2.20. `Expose` derives the same indexed parent ports as phase 1.
   2.21. A generated-name collision fails before arena allocation.
   2.22. The generated-name collision diagnostic names the colliding namespace.
3. The compact compiler matches a test-only phase-1 expansion oracle.
   3.1. The compact and phase-1 paths produce the same sorted edge names.
   3.2. The compact and phase-1 paths produce equal `EdgeInfo` metadata for each edge.
   3.3. The compact and phase-1 paths produce bitwise-identical discrete message prefix tables.
   3.4. The compact and phase-1 paths produce bitwise-identical Gaussian eta prefix tables.
   3.5. The compact and phase-1 paths produce bitwise-identical Gaussian precision prefix tables.
   3.6. The compact and phase-1 paths produce bitwise-identical Gaussian observation prefix tables.
   3.7. The compact and phase-1 paths produce the same factor-group keys.
   3.8. The compact and phase-1 paths produce the same ordered factor members within each group.
   3.9. The compact and phase-1 paths produce bitwise-identical gather index arrays.
   3.10. The compact and phase-1 paths produce bitwise-identical scatter index arrays.
   3.11. The compact and phase-1 paths produce the same DATA-port maps.
   3.12. The compact and phase-1 paths produce the same parameter-stack keys.
   3.13. The compact and phase-1 paths produce bitwise-identical parameter-stack values.
   3.14. The compact and phase-1 paths produce bitwise-identical hard-constraint plans.
   3.15. The compact and phase-1 paths produce bitwise-identical Dirichlet parameter-edge plans.
   3.16. The compact and phase-1 paths produce bitwise-identical GFE composite plans.
   3.17. The compact and phase-1 paths produce bitwise-identical hybrid plans.
   3.18. The compact and phase-1 paths produce equal `member_of` mappings.
   3.19. The compact and phase-1 paths produce bitwise-identical learnable plans.
   3.20. The compact and phase-1 arenas produce the same schedule description.
   3.21. The compact and phase-1 arenas produce the same schedule content fingerprint.
   3.22. Compact compilation does not mutate its input template.
   3.23. Compact compilation leaves the input template's structure hash unchanged.
4. The phase-1 validation models retain their observable results.
   4.1. The pixel-grid model accepts the phase-1 aggregated image binding keys.
   4.2. The pixel-grid model binds the phase-1 observed values to those keys.
   4.3. Each pixel-grid latent marginal agrees with its phase-1 value within the stated dtype tolerance.
   4.4. The pixel-grid BFE agrees with its phase-1 value within the stated dtype tolerance.
   4.5. The mixture-bank model resolves the same per-copy parameter values as phase 1.
   4.6. The mixture-bank hub marginal agrees with its phase-1 value within the stated dtype tolerance.
   4.7. The mixture-bank BFE agrees with its phase-1 value within the stated dtype tolerance.
   4.8. The sensor-array posterior mean agrees with its phase-1 value within the stated dtype tolerance.
   4.9. The sensor-array posterior covariance agrees with its phase-1 value within the stated dtype tolerance.
   4.10. The sensor-array BFE agrees with its phase-1 value within the stated dtype tolerance.
   4.11. `SetPlateDims` changes the compact template's structure hash.
   4.12. `SetPlateDims` rebuilds arena index tables for the new dimensions.
   4.13. The resized plate's marginals agree with phase-1 expansion within the stated dtype tolerance.
   4.14. A homogeneous HMM chain plate produces the phase-1 smoothed marginals.
   4.15. A homogeneous HMM chain plate produces the phase-1 BFE.
   4.16. Each validation model returns the same `RunStatus` under compact and phase-1 compilation.
5. Recursive and N-dimensional plates use the same compact semantics.
   5.1. Validation accepts a plate fragment that contains another valid plate.
   5.2. Validation accepts a nonempty dimensions tuple with three or more axes.
   5.3. A nested copy's namespace includes each enclosing plate name and index in outer-to-inner order.
   5.4. Nested dimensions produce the Cartesian product of their copy counts.
   5.5. A blob tied inside the inner plate retains one identity within its declared enclosing scope.
   5.6. A per-copy blob inside the inner plate receives one identity for each complete outer-and-inner index.
   5.7. Nested `Chain` bonds address neighbors on the declared nesting level.
   5.8. Nested `Broadcast` bonds expose their hub on the declared nesting level.
   5.9. A depth-two plate produces the same arena structure as recursive phase-1 materialization in a test oracle.
   5.10. A depth-two plate produces the same marginals as recursive phase-1 materialization within the stated dtype tolerance.
   5.11. A depth-two plate produces the same BFE as recursive phase-1 materialization within the stated dtype tolerance.
   5.12. JSON round-trip preserves nested plate specifications.
   5.13. JSON round-trip preserves the nested template's structure hash.
   5.14. Serialized JSON contains no generated copy name from a nested plate.
   5.15. `.cffgz` round-trip preserves nested plate specifications.
   5.16. `.cffgz` round-trip preserves the nested template's structure hash.
   5.17. A bundled `model.json` contains no generated copy name from a nested plate.
   5.18. A `.cffgz` manifest inventories each nested tied blob once at its declared scope.
   5.19. A `.cffgz` manifest inventories each nested per-copy blob at its complete indexed identity.
   5.20. A template and arrays loaded from `.cffgz` reproduce the pre-save compact arena structure.
   5.21. Saving rejects a missing nested tied blob before creating the destination.
   5.22. Saving rejects a missing nested per-copy blob before creating the destination.
   5.23. Loading rejects a missing nested blob member.
   5.24. Loading rejects a tampered nested blob member.
   5.25. A fragment-level `AgentSpec` remains invalid because the complete host template owns the runtime interface.
6. Resource accounting and compile performance scale from the compact specification.
   6.1. The resource estimator accepts a compact plate template without compiling it first.
   6.2. The resource estimator obtains plate copy counts by integer arithmetic over `dims`.
   6.3. The resource estimator obtains `Chain`-generated edge and port counts without enumerating copies.
   6.4. The resource estimator obtains `Broadcast`-generated equality, edge, and port counts without enumerating copies.
   6.5. The resource estimator reports tied parameter bytes once per tied blob.
   6.6. The resource estimator reports per-copy parameter bytes once per indexed blob.
   6.7. The estimator's named persistent byte counts equal the compiled 64-by-64 pixel-grid arena's state leaves.
   6.8. The estimator's named parameter byte counts equal the compiled mixture-bank parameter leaves.
   6.9. The estimator's named state byte counts equal the compiled depth-two plate fixture's state leaves.
   6.10. The estimator's named parameter byte counts equal the compiled depth-two plate fixture's parameter leaves.
   6.11. A benchmark reports validation, compact planning, array resolution, arena assembly, and total compile time separately.
   6.12. The median total `compile_template` time for a 64-by-64 pixel grid is at most 1.5 seconds across five runs on the recorded M2 Max CPU/x64 benchmark host.
   6.13. Instrumentation confirms that the 64-by-64 compile allocates no copied `VariableSpec`, `FactorSpec`, `PortSpec`, or `ConstraintSpec` objects.
   6.14. Repeated compilation of the same compact template produces bitwise-identical index tables.
7. Compact plate planning obeys the numerical robustness contract.
   7.1. A sparse discrete plate preserves the exact `NEG` sentinel on excluded states.
   7.2. A discrete plate with empty support reports `INFEASIBLE` under compact compilation.
   7.3. An unobserved Gaussian plate preserves the exact vacuous message `(eta, Lambda) = (0, 0)`.
   7.4. A Gaussian plate with an improper required belief returns the established improper-belief outputs.
   7.5. A non-finite plate message produces `DIVERGED` rather than `CONVERGED`.
   7.6. A non-finite plate BFE produces `DIVERGED` rather than `CONVERGED`.
   7.7. Float32 discrete messages agree between compact and phase-1 compilation within the stated float32 tolerance.
   7.8. Float32 Gaussian messages agree between compact and phase-1 compilation within the stated float32 tolerance.
   7.9. The 64-by-64 pixel grid is the uncomfortable-copy-count fixture.
   7.10. Dimensions containing zero or a negative value fail before planning.
   7.11. A `Chain` axis outside the dimensions tuple fails before planning.
   7.12. A `Chain` offset below one fails before planning.
   7.13. A copy-count product above `numpy.iinfo(numpy.int64).max` fails before allocation.
   7.14. The copy-count overflow diagnostic reports the dimensions.
   7.15. A generated slot address outside its arena prefix table fails compilation.
   7.16. The implementation introduces no numeric floor, ridge, or clamp because plate planning performs structural integer arithmetic only.
8. Every affected execution and persistence surface is checked.
   8.1. Discrete BP plate messages agree between host and JIT execution within the stated dtype tolerance.
   8.2. Gaussian BP plate messages agree between host and JIT execution within the stated dtype tolerance.
   8.3. Plate marginals agree between flooding and scheduled execution within the stated dtype tolerance.
   8.4. Plate BFE agrees between flooding and scheduled execution within the stated dtype tolerance.
   8.5. Sequential and `vmap` plate execution agree within the stated dtype tolerance.
   8.6. Sum-product plate compilation preserves the phase-1 arena.
   8.7. Sum-product plate compilation preserves the phase-1 BFE.
   8.8. Max-product plate compilation preserves the phase-1 arena.
   8.9. Max-product plate compilation preserves the phase-1 decoded assignment.
   8.10. A current-schema checkpoint restores into an arena compiled from the same compact plate template.
   8.11. Legacy checkpoint decoding remains unchanged because this ticket adds no checkpoint field or migration.
   8.12. Current JSON decoding remains unchanged because this ticket adds no serialized IR field.
   8.13. Plateless `.cffgz` loading remains unchanged.
   8.14. The implementation adds no runtime dependency.
   8.15. The implementation adds no development dependency.
9. Durable documentation and executable evidence cover the completed change.
   9.1. `docs/ARCHITECTURE.md` describes compact plate planning between validation and arena assembly.
   9.2. `docs/ARCHITECTURE.md` identifies `PlateSpec` as the source of truth and the arena index plan as derived state.
   9.3. `README.md` documents the unchanged plate modeling API.
   9.4. `README.md` documents the 64-by-64 compact-compilation benchmark result.
   9.5. `docs/LIMITATIONS.md` removes the phase-1 nested-plate restriction after recursive evidence passes.
   9.6. `docs/LIMITATIONS.md` describes the compact compiler's measured scope and the balanced `Broadcast` topology shipped by cff-9xmq.
   9.7. Focused plate, compiler, bundle, estimator, schedule, serialization, learning, runtime-status, and hostile-input tests pass.
   9.8. The dashboard-backed short suite passes after the final code change.

## Methodological Suggestions

These suggestions are optional. Another method is acceptable if it satisfies the numbered outcomes with equivalent artifacts and executable evidence.

- Use the **New IR field** row in `docs/ARCHITECTURE.md` as the closest change path for the existing `PlateSpec` authority. The schema is unchanged, but validation, serialization and hashing, plate scoping, compiler plans, bundles, learnables, estimator accounting, and runtime consumers still need review.
- Introduce a compact read-only grounding view that yields scoped specifications and contiguous index ranges without constructing one dataclass graph per copy. Keep the phase-1 `expand_plates` function as a test oracle until parity is established.
- Derive group rows in plate-major row-major blocks, then concatenate them with the host template's ordinary rows before the existing arena builders run. This keeps JAX rule code independent of whether a row came from a plate.
- Represent nested scopes as an index-product plan whose name rendering and blob rendering share one authoritative path. Reuse that path for bundle inventories and resource estimates.
- Compare the arena projection listed in criterion 3 instead of comparing dataclass object identity.
- Benchmark `compile_template` in a dedicated process on the recorded M2 Max CPU/x64 host. Report medians and each phase separately so array I/O or JAX initialization cannot masquerade as compact-planning cost.
- Check the deliberate execution pairs: host/JIT, flooding/scheduled, single-instance/`vmap`, and current/legacy checkpoint decoding. Record why a pair is structurally irrelevant if one does not apply.
- Run focused tests during implementation. After the final code change, run the dashboard-backed short suite once under the `AGENTS.md` protocol.

## Future work

- cff-9xmq shipped the balanced Broadcast tree. Preserve its topology during compact compilation.
- cff-ahps consumes compact plate compilation as part of the universal-factor-library roadmap.
- Unrolling remains a separate mechanism under the decision recorded in cff-cpxj; no migration ticket is identified.
- No other future work is identified.

## Definitions

- **Arena:** Flat, shape-segmented JAX state arrays plus static group and addressing plans derived by the compiler.
- **Bethe free energy (BFE):** The factor-local objective terms plus edge-entropy overcounting corrections used for convergence and model scoring.
- **Compile benchmark:** Five timed `compile_template` calls after imports in one dedicated process, with no JIT execution included; the reported result is the median total wall time.
- **Compact grounding view:** A compiler input that represents repeated scoped graph items by a fragment and index ranges instead of copied Python graph objects.
- **Copy ordinal:** One integer position assigned to a multidimensional plate index in row-major order.
- **Balanced equality tree:** A `Broadcast` connects N branch edges to one hub with N−1 ternary equality factors. A single branch aliases the hub.
- **Grounding:** Resolving a reusable template into concrete names, connections, parameters, constraints, and compiler rows.
- **Host/JIT pair:** Direct Python-host execution compared with JAX-compiled execution of the same rule path.
- **Index table:** A static integer array that tells compiled rules which arena slots to gather or scatter.
- **Nested plate:** A plate whose fragment contains another `PlateSpec`.
- **Per-copy blob:** A parameter array whose identity is indexed separately for each plate copy.
- **Plate:** A compact declaration that repeats one homogeneous template fragment across declared dimensions.
- **Row-major order:** The last dimensions index changes fastest, matching `numpy.ndindex`.
- **Schedule content fingerprint:** A digest that covers each executable schedule stage and its complete row-index tables.
- **Structure hash:** The deterministic serialized-model identifier; it covers plate specifications and dimensions but excludes parameter values and blob paths.
- **Stated dtype tolerance:** `atol=rtol=1e-10` for float64 and `atol=rtol=1e-5` for float32 unless a retained phase-1 test sets a stricter bound.
- **Tied blob:** One parameter identity shared by each copy in its declared plate scope.
- **`vmap`:** JAX's transformation for applying one compiled function across a batch.

## Notes

**2026-07-11T18:30:45Z**

Follow-up from cff-vamy/PR #18: phase-1 validation now rejects any PlateSpec whose fragment declares plates, because expand_plates does not recurse and would otherwise ground an empty/incomplete model. When implementing phase-2 index-table grounding, deliberately lift this guard only after recursive plate namespaces, tied/per-copy blob resolution, bundle inventories, arena parity, and FE parity are covered at depth >= 2.

**2026-08-08T04:51:13Z**

Intelligible-ticket review retained 38 scan candidates because their local meanings are bounded: `preserve` means exact serialized/value identity or the named unchanged behavior; `reusable` means a repeated fragment or shared helper; `same` means value or artifact equality under the stated comparison; `expose` means the `Expose` wiring rule or a derived parent port; `implement` means the work required by this ticket or the preserved historical plan; `support` means feasible probability states; `complete` means an exhaustive namespace/index or acceptance completion; `remaining` means a named preserved or excluded behavior; `close` means ticket closure after the listed prerequisites and outcomes; `check` means the named execution-pair or artifact comparison; `converge` means the explicit runtime status; `equivalent` means acceptance artifacts that prove the numbered outcome; `estimate` means the resource estimator; `evidence` means named tests, projections, hashes, or benchmark output; `exact` means literal sentinel/value identity or exact byte accounting; `match` means equality with the phase-1 reference; `oracle` means the test-only phase-1 expansion path; `parity` means tolerance or structural equality in the preserved note; `pass` means automated test success or message-passing terminology; `reproduce` means equal pre-save arena structure; `robust` means the repository numerical-robustness contract; `test` means a named automated fixture, trap, oracle, or selection; `validate` means PlateSpec input validation; `accumulate` means statistics from distinct plate copies entering one tied posterior; `learn` refers to the focused learning test surface; `learnable` means the declared parameter artifact and its compiled plan; `performance` means measured compile wall time; `scale` means increasing plate copy count; `speed` means row-major index ordering; `explicit_owner` identifies cff-9xmq or the complete host Template as stated; `follow_up` identifies the completed cff-vamy review note; `named_ticket_handoff` assigns balanced Broadcast work to cff-9xmq; `any` is the universal quantifier in the preserved historical note; `every` distributes over the locally named copies or arena leaves; `only` marks the test-oracle scope or the guard-lifting condition; `current` means the schema, checkpoint, or base-revision compiler path active when this ticket was rewritten; `existing` means the base-revision PlateSpec or arena builder; and `read` is part of `read-only`, meaning the suggested compiler view does not mutate its source. Capability ownership was checked separately: cff-6s31 owns compact plate compilation, recursive and N-dimensional plate grounding, analytic plate resource counts, and phase-1 parity; cff-j7mm owns the prerequisite exact compiled-arena estimator; cff-9xmq owns balanced Broadcast topology; cff-ahps owns the downstream roadmap; unrolling stays separate under cff-cpxj's recorded decision.

Intelligible-ticket review: complete.

**2026-11-28T05:57:48Z**

The current public expansion on #217 already contains the balanced Broadcast from cff-9xmq. The implementation must preserve the actual tree and its generated names. #206 supplies the separately reviewed named-byte estimator for cff-j7mm. It is a prerequisite for storage reporting, while direct addressing can proceed on #217 now.

Prerequisite --> dependent. The parent still owns every numbered acceptance item.

    cff-cpxj [closed] --> ccpr-rl0k [ready: grid addressing]
                            +--> ccpr-ojza [one-level compiler] --> ccpr-m0bu [nested models]
                            |       ^                           |
                            |       |                           +--> cff-6s31
                            |  cff-d56d / cff-9xmq / cff-b2fz         |
                            |                                         +--> cff-ahps
                            +--> ccpr-u190 [storage counts] --------------> cff-6s31
                                  ^
                                  |
                              cff-j7mm (#206)

The address ticket covers 2.4–2.10, 2.15–2.16 and 7.10–7.14 together with later compiler integration. One-level compilation covers sections 2–4, applicable items of 7–8 and the compile-time measurement in 6.11–6.14. Nesting covers section 5 and the related persistence checks. Storage estimation covers 6.1–6.10, including the nested case at integration. The parent verifies documentation, final timing and the full matrix before closure.

**2026-11-28T13:55:44Z**

Integration verification is in progress on 8b826f9. The running code includes the estimator from 560767f, the #235 grid-index implementation, #238 one-level compiler, #239 nested scopes, source-based storage estimates, and cpsa-kghq slot validation. Copied the exact missing ticket closeouts from their reviewed refs 0774e6a, 54b8fa1, and 1a79bb0. The one-level 64-by-64 comparison recorded 1.478744 s for public expansion and 0.759358 s for direct compilation. The baseline allocated 8,192 variables, 8,192 factors and 4,096 ports as source objects. Direct compilation allocated zero of these. The final joined measurement repeats five warm public calls, checks bit-identical index tables, and accounts separately for validation, planning, numerical packing and assembly; it will be reported after completion. The full suite and compiled byte-accounting comparisons are owned by the combined estimator branch.

**2026-11-28T14:55:15Z**

Compile-time outcome 6.11–6.14 passed at 8b826f9022b602bd10372aa28e8706a3404a08a8 on the Apple M2 Max CPU, JAX 0.10.2 with x64 enabled. One initial call took 0.764830 s. Five subsequent complete calls took 0.731539, 0.733316, 0.742244, 0.737124 and 0.738400 s, for a 0.737124 s median against the 1.5 s target. The earlier expansion baseline was 1.478744 s. All six layouts produced the same prefix/gather/scatter digest 51c73e7c3f69de4c3526cb02f493957ac61a10de671876eec914816a25ebf26e. A separate instrumented call counted zero copied VariableSpec, FactorSpec, PortSpec and ConstraintSpec objects. It measured 36.3 ms of model validation, 5.1 ms of generated-slot validation, 220.0 ms of additional compact planning, 232.8 ms of array resolution and 8.4 ms of arena assembly. Other compiler work includes group discovery and lowering. The output contains 8,192 edges, 8,192 factors, 4,096 DATA ports, 16,384 slots and 40,960 message values. Commands, all times and the probe are at ~/agent-share/plate-release-8b826f9-2gik0n. The joined suite and remaining section 7–8 checks have separate receipts.

**2026-11-28T16:38:05Z**

Release review, qualified engine 8b826f9 on #256.

1. Phase-1 semantics (cff-cpxj), sealed schedules (cff-d56d) and compiled State storage (cff-j7mm) are closed. All five implementation children are closed.

2. #235 and #238 implement checked row-major addressing and compact lowering. tests/test_plate_grid.py covers neighbor arithmetic and overflow. tests/test_plate_lowering.py traps public expansion and copy constructors on the built-in cold compile and cached Colony spawn. tests/test_plates.py covers balanced Broadcast, boundary names and collision diagnostics. Tied/private learner and source owners follow lexical scope. External pack/configuration callbacks that require concrete source records can allocate them.

3. The direct-versus-expanded arena oracle compares each represented field, including raw array bytes, prefixes, groups, members, parameters and schedule. The release probe exercises populated hard-constraint, Dirichlet-edge, discrete GFE, Gaussian-mixture and hybrid-GFE plans. It also compares schedule fingerprints and checks that compilation preserves the input JSON and structure hash.

4. The pixel grid, resized grid, private mixture bank, sensor array and homogeneous HMM chain have direct public compact/expanded comparisons for bound data, status, posterior and BFE.

5. tests/test_nested_plates.py and tests/test_nested_plate_bundle.py cover depth-two independent flat references, 3D/multi-axis grids, inner and outer wiring, missing/corrupt members, path tokens, owner identities, learned counts, bundle restore and JSON identity. The complete host owns the agent interface.

6. The joined estimator compared every named initialized State leaf in both precisions, including the 64×64 grid and three nested ownership cases. At f64 the grid has 622,592 persistent bytes and 72 bytes of logical source data. Five timed post-first compiles had median 0.737124 s on M2 Max CPU/x64, below 1.5 s. Six calls produced the same index digest. The separately instrumented build created zero copied variable/factor/port/constraint IR records. The full arrays and public name tables scale with copy count. Receipt: ~/agent-share/plate-release-8b826f9-2gik0n/result-64.json.

Sections 3 and 4 were also executed on the release worktree with identical production and test files to 8b826f9. All ten comparisons converged. The maximum observed differences in the stated readouts and BFE were both zero. Source and per-case results are in ~/agent-share/plate-final-acceptance-8b826f9/sections3_4.py and sections3_4.json (result SHA256 5a4479d7011ba8746b2b7b95ac00e739ddbe1d5d3aaacb6bb2b63db14a12c684).

7. In the independent float32 checks, excluded categories retained NEG, vacuous Gaussian information remained exactly zero and an improper Gaussian marginal returned the established NaNs. A nonfinite BFE with all messages finite reported DIVERGED with nonfinite_objective. Invalid external DATA slot 9 for p/0/x failed at compile time on the joined head. The pre-fix/corrected receipts preserve the original reproduction. Retained tests cover empty support, message divergence, hostile grid size, invalid axes/offsets and signed-width overflow.

8. Eager and JIT messages agreed exactly on the tested discrete and Gaussian plates. Distinct observations went through a real two-member batch with maximum scaled State difference 3.902e-8 versus sequential solves. Exact Learnables restore reproduced the next updated posterior. Retained checks cover scheduled/flooding execution, sum/max, legacy checkpoint decode, JSON and plateless bundle loading. Dependency files are byte-identical to the compact-roadmap base. The 31-item execution and robustness coverage map is ~/agent-share/plate-qualification-07b7c37/coverage-before-spot-checks.tsv. Read it with the six completed witnesses in spot-checks-8b826f9.json (SHA256 314b827d9f11f48128a2ec1935571e0ddd0adf71bafb538a824b59cf2fb23aa3). Structural claims about dependency/schema changes are checked by source comparison.

9. README documents the modeling API, nested ownership, estimator and matched benchmark. ARCHITECTURE documents direct planning from PlateSpec; LIMITATIONS records scaled storage, balanced Broadcast and fallback boundaries. The focused lowerer run passed 114 checks, the joined estimator run passed 40 (one deselected), and all five README checks passed. The canonical dashboard gate passed 2,918 tests in 435.25 s at 8b826f9. This docs/ticket-only review on #256 reuses its verified result. The parent release criteria are complete. cff-ahps owns the downstream library roadmap.
