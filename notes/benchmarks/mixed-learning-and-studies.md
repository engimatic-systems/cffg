# Mixed-Learning Compensation, Host Threading, and Navigation Studies

Historical benchmark tables and study replay commands relocated from `README.md`.

## Compensated vs. Rounded Mixed-Learning Throughput

Warm milliseconds per update on an Apple M2 Max CPU (JAX 0.10.2, NumPy 2.5.1; 1 record/update, 32 slots with 28 active, 6 continuous features, 2 categorical fields):

| Precision | Work per tick | Compensated ms | Rounded ms | Rounded / compensated |
| --- | --- | ---: | ---: | ---: |
| float32 | Update with fixed weights | 0.057 | 0.034 | 0.59 (0.55–0.71) |
| float32 | Score, then update | 0.165 | 0.102 | 0.62 (0.59–0.66) |
| float64 | Update with fixed weights | 0.068 | 0.039 | 0.56 (0.51–0.60) |
| float64 | Score, then update | 0.189 | 0.104 | 0.56 (0.54–0.57) |

Starting at count $2^{22}$ (`float32`) or $2^{51}$ (`float64`), four weight-$\tfrac{1}{4}$ updates add `1` under compensated `MixedBank` and `0` under single-word `RoundedBank`. Reproducer: `tools/axiom/mixed_learning_speed.py`.

## Independent CPU Solves With Host Threads

32 independent Hallway priors sharing one warmed `Engine` for 60 damped sweeps (`tol=None`, Apple M2 Max CPU, `float64`):

| Host workers | Wall time (32 solves) | Solves/s | Member p95 (excl. queue) | Peak RSS |
|---|---:|---:|---:|---:|
| Serial | 2.490 s | 12.9 | 79 ms | 439 MiB |
| 4 | 0.877 s | 36.5 | 112 ms | 513 MiB |
| 8 | 0.748 s | 42.8 | 194 ms | 512 MiB |

## AXIOM Pilot & Navigation / Movement-History Studies

- **AXIOM 10,000-step Explode pilot:** At action 9,500 (339 / 5,000 live interaction rows), public exact vs. compact checkpoints occupied `1,227,185` vs. `1,183,171` bytes with warm restore medians of `87.4` vs. `79.7` ms (`tools/axiom/checkpoint_cost.py`, `tools/axiom/explode_report.py`).
- **Learned-place navigation pilot:** [`tools/navigation/study.py`](https://github.com/engimatic-systems/cffg/blob/bc4868af9bf35e0521b7f39972894a383214920b/tools/navigation/study.py) and [`tools/navigation/audit.py`](https://github.com/engimatic-systems/cffg/blob/bc4868af9bf35e0521b7f39972894a383214920b/tools/navigation/audit.py).
- **Movement-history transfer study:** [`tools/navigation/history_study.py`](https://github.com/engimatic-systems/cffg/blob/bc4868af9bf35e0521b7f39972894a383214920b/tools/navigation/history_study.py) (4,128 exploration actions evaluated on two unseen layouts: mean endpoint surprise `1.857` nats with history, `1.842` appearance-only, `0.761` observed tile map).
