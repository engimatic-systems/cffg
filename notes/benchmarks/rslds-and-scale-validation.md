# Consumer Scale Harnesses & rSLDS / NASCAR Validation

[← Benchmarks Index](README.md)

All CPU benchmarks below ran on an Apple M2 Max (`float64`, JAX 0.10.2).

## 1. Sibling Consumer Harness Highlights
- **Balanced `Broadcast` equality trees (`784`-pixel plate classifier):** Switching from a 48-hop linear equality chain to a balanced $\lceil\log_2 N\rceil$ tree (`11` hops) cut synchronous sweeps from `80–81` to `43–44`, raising flooding throughput from `20.4 / 28.2` to `36.2 / 47.7 images/s` (single / batch-128) and exact two-pass throughput to **`263.9 / 273.1 images/s`** ($< 5 \times 10^{-13}$ posterior discrepancy, `401,648` state bytes).
- **Compile-once parameter swapping:** Reduced multi-trial loops from `~90 s` to `~2 s` and sustained `~455 steps/s` with flat memory across $10^5$ streaming filter ticks.
- **Active sensor selection (`eig`):** Reached `84%` of full-observation accuracy using `25%` of sensors (`+27` points over random selection).

---

## 2. Canonical `T = 10,000` NASCAR Validation (`K = 4, d = 2, dy = 10`)

| Mode | Result Summary |
|---|---|
| **Known generating parameters** | Converged in 248 mixed-schedule sweeps: latent RMSE **`0.001264`**, MAP regime accuracy **`99.95%`**, regime NLL **`0.001223`**. |
| **Observed-only `fit_rslds` (`8,000 / 2,000` split)** | Beat same-$K$ SLDS on held-out log-likelihood by **`+0.3133 nats/step`** (vs. `+0.005` preregistered threshold) and produced bounded 10,000-step rollouts (`periodicity = 0.518`), while trailing SLDS slightly on aligned recovery (`RMSE 0.00158` vs. `0.00156`, regime accuracy `86.3%` vs. `88.9%`). Total fit wall time: `2,063 s`, `5.16 GB` peak RSS. |
| **Incidence-indexed lowering speedup** | Removing quadratic degree/port rescans cut `T=10,000` cold setup from `741.4 s` to **`24.1 s` (30.8× speedup, `1.95 GiB` RSS)** with identical messages and BFE; warm converged solve took `27.0 s`. |

---

## 3. Recurrence Tree Topology Tradeoffs (Balanced Tree vs. Decision List)

Two-seed means (64 training ticks, 4 outer EM updates, 32-step held-out suffix, source-tied 2D gates; $\Delta =$ `balanced - list`):

| Generator | Fitted $K$ | Cold Fit Seconds (`list / balanced`) | Peak RSS MiB (`list / balanced`) | $\Delta$ Held-Out Nats / Obs | $\Delta$ Latent RMSE | $\Delta$ Regime Accuracy (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Matched $K$ | 4 | 14.24 / 15.57 | 1,615 / 1,728 | +0.0083 | +0.00038 | −6.25 |
| Matched $K$ | 8 | 15.35 / 16.55 | 1,644 / 1,727 | −0.0013 | −0.00035 | −3.13 |
| Matched $K$ | 16 | 15.96 / 17.84 | 1,635 / 1,722 | +0.0132 | +0.00107 | 0.00 |
| Matched $K$ | 32 | 17.98 / 19.98 | 1,667 / 1,759 | +0.0130 | −0.00135 | −10.94 |
| 4-Mode NASCAR | 4 | 14.56 / 16.27 | 1,621 / 1,692 | +0.2091 | −0.01383 | −23.44 |

**Artifacts:** [rslds_topology_protocol.json](https://github.com/engimatic-systems/cffg/blob/bc4868af9bf35e0521b7f39972894a383214920b/tools/rslds_topology_protocol.json) · [campaign.json](../rslds-topology-comparison/campaign.json) · [receipts.zip](../rslds-topology-comparison/receipts.zip).
