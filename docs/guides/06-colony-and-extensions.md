# 06 · Colony Batching, Custom Kernels, Rendering & Sizing

[← Hard Constraints & MAP](05-constraints-and-map.md) · [Next: CFFG Studio Workstation →](07-studio.md)

---

## 1. Batched Population Execution (`Colony`) & CPU Thread Pools

`Colony` uses `structure_hash` to find candidate engines. It checks declarations,
registered implementations, precision, learning schema and execution settings
before reuse. Matching ordinary iterative runs share `jax.vmap` and keep
per-member stopping criteria, statuses and traces. See the
[reuse measurements](../../notes/benchmarks/schedules-and-colony.md#7-reuse-and-invalidation).

```python
import jax
from cffg import Colony, RunStatus

colony = Colony(reserve=False)
id_a = colony.spawn(template, arrays_a, mu3_key=jax.random.key(11))
id_b = colony.spawn(template, arrays_b, mu3_key=jax.random.key(12))

results = colony.run(80, tol=1e-7, outer_solver="compiled_trust_region")
if results[id_a].status is RunStatus.CONVERGED:
    beliefs = colony.marginals(id_a)
```

| Execution Path | Current `Colony` Behavior |
|---|---|
| Ordinary iterative discrete / Gaussian / hybrid sweeps | Vectorized via `jax.vmap` across matching state layouts |
| Deterministic mixed-GFE (`outer_solver="compiled_trust_region"`) | Batches members sharing chart layout and active support face |
| Exact two-pass trees, adaptive nonlinear charts, functional `mu3` | Runs per member on host to preserve exact/stochastic certificates (full `vmap` unification scheduled in Wave 3 `cff-6lri`) |
| Independent CPU thread pool (`ThreadPoolExecutor`) | Share one warmed `Engine` across Python threads with immutable `State` inputs (`jax.block_until_ready(result.state)`) |

---

## 2. Registering Custom Single-Arena Factors (`FactorKernel`)

`FactorKernel` lets you plug custom discrete, Gaussian, or scalar exponential-family factors into the compiler and ledger without editing engine dispatch tables (multi-arena and GFE rules remain specialized engine modules; see [factor-kernels.md](../architecture/factor-kernels.md)):

| Component (`cffg`) | Role |
|---|---|
| `DiscreteBinding` | Single-arena discrete BP/VMP potential, message updates, node energy, assignment score, optional readout |
| `GaussianBinding` | Gaussian information-form conditioning rule, parameter schema, optional iterative flags |
| `EFBinding` | Scalar exponential-family natural-parameter message rule & log-partition energy |
| `HostileInputs` | Mandatory declaration of exact-zero support, vacuous cavity, `float32`, and $10\text{–}100\times$ scale behavior |
| `FactorKernel` + `register_kernel` | Connects the binding to a registered `FactorType`; expose custom diagnostics via `engine.kernel_readouts(state)` |

---

## 3. Paper-Style Diagram Rendering (`cffg.viz`)

Render deterministic Part I TikZ-style SVGs (or schedule overlays) directly from any `Template`:

```python
from cffg.viz import build_scene, derive_schedule_overlay, render_svg

svg_text = render_svg(template)  # Template -> standalone SVG string
overlay = derive_schedule_overlay(template, engine)
scheduled_svg = render_svg(template, overlay=overlay.select_step(0))  # Red arrows mark GFE writes
```

- Pass `expand_plates(template)` when rendering per-copy schedule arrows inside a compact plate.
- PNG rasterization (`save_png`) uses the optional `viz` extra (`uv run --extra viz ...`).

---

## 4. Resource Sizing (`cffg.vm.estimate`) & Reproducibility Checklist

```python
from cffg.vm.estimate import estimate, estimate_plate_storage

plate_bytes = estimate_plate_storage(plated_template, dtype="float32", reserve=True)
profile = estimate(engine)
print(plate_bytes["active_state_bytes"], plate_bytes["padding_bytes"], plate_bytes["state_bytes"])
```

- `estimate_plate_storage` counts active and reserved State storage without expanding copies. Pass the same reserve option as compilation. Source blobs count separately, excluding peak workspace.
- `estimate(engine)` inventories `State` leaves, queries XLA executable FLOP/buffer reports where available, and calibrates cold vs. warm run latency.

### Reproducible Experiment Checklist

Record these six items whenever publishing or comparing an experiment:
1. Git commit SHA, Python/JAX versions, backend device, dtype, and pre-import `JAX_ENABLE_X64`.
2. Serialized `.cffgz` / `structure_hash`, dimensions, schedule, `damp`, `n_iters`, `tol`, and explicit JAX PRNG keys.
3. `RunStatus`, iteration count, residual & FE traces, plus `.proper`, ESS, and root/adjoint diagnostics.
4. `engine.objective_contract` and `engine.objective_metadata` alongside scalar `bfe(state)`.
5. Cold compile/first-call latency separated from synchronized warm execution latency.
6. Exact learning cadence (`accumulate` vs. `replace` vs. `set_params`) and the artifact required to resume.
