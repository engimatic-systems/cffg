# Benchmark and Qualification Receipts

Historical empirical studies, preregistered readiness tables, and hardware-specific timing medians relocated out of user-facing docs so `README.md`, `docs/CAPABILITIES.md`, and `docs/LIMITATIONS.md` stay concise.

For retired scripts, use the [pre-pruning source tree](https://github.com/engimatic-systems/cffg/tree/bc4868af9bf35e0521b7f39972894a383214920b) with its matching library layout. Study-specific pins take precedence.

| Study Note | Scope | Key Reproducers / Artifacts |
|---|---|---|
| [changing-corridor.md](changing-corridor.md) | Preregistered changing-transition warmup readiness & exact reset-history replay | [`tools/changing_corridor_exact_replay.py`](https://github.com/engimatic-systems/cffg/blob/bc4868af9bf35e0521b7f39972894a383214920b/tools/changing_corridor_exact_replay.py), `notes/changing-corridor-readiness/` |
| [interval-ep.md](interval-ep.md) | Fifteen coupled coolant bounds, tick 20 replay and connected 500-site EP | [`tools/qualify_interval_ep.py`](https://github.com/engimatic-systems/cffg/blob/bc4868af9bf35e0521b7f39972894a383214920b/tools/qualify_interval_ep.py), `tools/cstr_box_moments.py` |
| [cstr-runtime.md](cstr-runtime.md) | CSTR nonlinear RK4 envelope, bounded coolant fixture, and directed-chain M2 Max speedups | `tools/cstr_runtime_fixture.py`, [`tools/benchmark_adaptive_runtime.py`](https://github.com/engimatic-systems/cffg/blob/bc4868af9bf35e0521b7f39972894a383214920b/tools/benchmark_adaptive_runtime.py) |
| [gaussian-and-hybrid-studies.md](gaussian-and-hybrid-studies.md) | Float32 equality-cavity certification, partial-goal hybrid cliques, SquareRootMNIW & two-word checkpoints | `tests/test_first_order_precision.py`, `tests/test_square_root_mniw.py` |
| [schedules-and-colony.md](schedules-and-colony.md) | `H=5..25` corridor sweep depth, 32-member Colony throughput, fused `T=256` HMM scan and up to 320 sensors with held decisions | `tools/benchmark_ordinary_iteration.py`, [`tools/benchmark_hmm_scan.py`](https://github.com/engimatic-systems/cffg/blob/bc4868af9bf35e0521b7f39972894a383214920b/tools/benchmark_hmm_scan.py) |
| [rslds-and-scale-validation.md](rslds-and-scale-validation.md) | 784-leaf broadcast tree scaling, `T=10,000` NASCAR validation, and balanced-tree vs. decision-list rSLDS fits | [`tools/rslds_topology_protocol.json`](https://github.com/engimatic-systems/cffg/blob/bc4868af9bf35e0521b7f39972894a383214920b/tools/rslds_topology_protocol.json), `notes/rslds-topology-comparison/` |
| [mixed-learning-and-studies.md](mixed-learning-and-studies.md) | Compensated vs. rounded `MixedBank` timings, CPU thread-pool scaling, AXIOM & navigation study scripts | `tools/axiom/mixed_learning_speed.py`, [`tools/navigation/`](https://github.com/engimatic-systems/cffg/tree/bc4868af9bf35e0521b7f39972894a383214920b/tools/navigation) |
| [jax-persistent-cache.md](jax-persistent-cache.md) | Full default suite with private JAX compilation caches, worktree reuse, source changes and numerical checks | `tools/dashboard.py --run-suite`, `tools/suite_selection.py` |
