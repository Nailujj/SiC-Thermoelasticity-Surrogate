# Inference cost vs. grain count: surrogate against FEM

Both measured on one CPU thread of the same node (node01.cluster, Intel Xeon
Gold 6336Y, 2.40 GHz), 2026-12-01.

- `surrogate_cpu_times.json`: output of `scripts/time_surrogate_standalone.py`
  (torch 2.8.0, e3nn 0.6.0, 20 repeats, median). One point per
  (dataset, target, arm, grains) for grains 10 … 10 000: median / min / max
  wall time of one forward call in ms, µs per grain. Untrained copies of the
  networks on random nearest-neighbour graphs with the datasets' average
  degree; forward pass only, feature construction excluded (fixed ~1–2 ms on
  the CPU; agreement with the in-repo end-to-end pipeline within ~10 %).
- `surrogate_gpu_times.json`: same script with `--device cuda:0` on an NVIDIA
  RTX A5000 (potato, torch 2.11.0), same grain grid plus 750, 20 repeats,
  every call synchronized.
- `fem_solve_times_{2d,3d}.csv`: FEM assembly + linear solve, no meshing or
  I/O, constant mesh resolution per grain, 5 trials per grain count for
  10, 25, 50, 100, 250, 500, 750 grains. Columns `mech_solve` and
  `thermal_solve` in seconds; the remaining columns are the solved
  functionals.

Figure: `paper/fig_results_cost.py` → `paper/figs/fig_results_cost.pdf`
(whole problem: FEM thermal + mechanical against the sum of the three
surrogate models Φ + Π + Ψ, CPU and GPU, window 10–750 grains).

## Whole problem: FEM (thermal + mechanical) vs Φ + Π + Ψ

Seconds per realization; 750-grain surrogate value interpolated on the log-log
line between 400 and 1000 for the CPU. Exponent = log-log slope, FEM 100 → 750,
surrogates 100 → 1000.

| | 10 grains | 100 grains | 750 grains | exponent | speed-up @100 | speed-up @750 |
|---|---|---|---|---|---|---|
| 2D FEM | 0.045 | 0.251 | 4.22 | 1.40 | | |
| 2D lab / invariant, CPU | 0.0042 | 0.0168 | 0.112 | 0.94 | 15× | 38× |
| 2D lab / invariant, GPU | 0.0052 | 0.0054 | 0.0052 | 0.0 | 47× | 805× |
| 2D parity GNN, CPU | 0.0070 | 0.0196 | 0.127 | 0.94 | 13× | 33× |
| 2D parity GNN, GPU | 0.0100 | 0.0102 | 0.0102 | 0.0 | 25× | 413× |
| 3D FEM | 1.10 | 15.5 | 250 | 1.38 | | |
| 3D lab / invariant, CPU | 0.0047 | 0.0319 | 0.251 | 1.05 | 486× | 998× |
| 3D lab / invariant, GPU | 0.0053 | 0.0054 | 0.0057 | 0.1 | 2870× | 44 000× |
| 3D equivariant GNN, CPU | 0.046 | 0.225 | 1.81 | 1.04 | 69× | 138× |
| 3D equivariant GNN, GPU | 0.109 | 0.108 | 0.107 | 0.0 | 143× | 2330× |

On the GPU the time is independent of N up to about 1000 grains (fixed cost
1.7 ms per call, 35 ms for the 3D equivariant GNN); above that it is linear
and 30–45× below one CPU thread. The in-repo end-to-end pipeline (features +
mean-field + network, `scratch/inference_scaling/scaling_*.json`) gives
2.6 ms per GPU call instead of 1.7 ms, the difference being feature
construction and the mean-field baseline.

## Numbers

Median wall time per realization in seconds. Surrogate: Φ model, lab frame
(invariant frame is the same network) and exact model; Ψ and Π are within
15 %. Surrogate grain counts are the nearest grid point.

| | grains (FEM) | FEM mech | FEM thermal | grains (surr.) | MPNN | exact | thermal / MPNN | thermal / exact |
|---|---|---|---|---|---|---|---|---|
| 2D | 10 | 0.034 | 0.0106 | 10 | 0.00136 | 0.00228 | 8× | 5× |
| 2D | 50 | 0.104 | 0.0287 | 50 | 0.00307 | 0.00393 | 9× | 7× |
| 2D | 100 | 0.198 | 0.0527 | 100 | 0.00542 | 0.00634 | 10× | 8× |
| 2D | 500 | 1.99 | 0.408 | 400 | 0.0195 | 0.0207 | 21× | 20× |
| 2D | 750 | 3.55 | 0.671 | 1000 | 0.0457 | 0.0534 | 15× | 13× |
| 3D | 10 | 0.381 | 0.722 | 10 | 0.00151 | 0.0149 | 479× | 49× |
| 3D | 50 | 0.79 | 3.46 | 50 | 0.00553 | 0.0407 | 625× | 85× |
| 3D | 100 | 3.99 | 11.5 | 100 | 0.0102 | 0.0737 | 1132× | 156× |
| 3D | 500 | 36.7 | 104 | 400 | 0.0366 | 0.304 | 2851× | 344× |
| 3D | 750 | 64.1 | 186 | 1000 | 0.117 | 0.807 | 1594× | 231× |

Log-log slope (FEM 100 → 750 grains, surrogate 100 → 1000):

| | FEM mech | FEM thermal | MPNN | exact |
|---|---|---|---|---|
| 2D | 1.43 | 1.26 | 0.93 | 0.93 |
| 3D | 1.38 | 1.38 | 1.06 | 1.04 |

Surrogate time per realization at 1000 grains, all rows (ms):

| | Φ lab | Φ inv | Φ exact | Ψ lab | Ψ inv | Ψ exact | Π lab | Π inv | Π exact |
|---|---|---|---|---|---|---|---|---|---|
| 2D | 46 | 46 | 53 | 48 | 50 | 55 | 53 | 58 | 64 |
| 3D | 117 | 117 | 807 | 112 | 108 | 821 | 128 | 129 | 824 |

The 3D FEM mechanical solve is bimodal below 250 grains (trials split into two
groups a factor ~2 apart; the thermal solve is not), see the min / max columns.
Above 500 grains all trials agree.

## Why the GPU time is flat below ~1000 grains

torch.profiler on the same forward pass (A5000, Φ model, CUDA kernels only):

| | kernels / forward | GPU busy @100 grains | wall @100 | GPU busy @10k | wall @10k |
|---|---|---|---|---|---|
| 2D MPNN | 103 | 0.35 ms | 1.7 ms | 9.6 ms | 9.6 ms |
| 2D parity GNN | 189 | 0.56 ms | 3.3 ms | 12.4 ms | 12.2 ms |
| 3D MPNN | 98 | 0.44 ms | 1.8 ms | 18.3 ms | 18.3 ms |
| 3D equivariant GNN | 1297 | 5.6 ms | 35 ms | 255 ms | 260 ms |

The kernel count is fixed by the architecture, not by N. Below ~1000 grains
each kernel finishes before the host has dispatched the next one (≈15 µs per
kernel for the MPNN, ≈25 µs for e3nn's many small per-irrep ops), so the wall
time is the launch sequence and the GPU is busy for only 15–20 % of it. Above
~1000 grains GPU busy time equals wall time and the curve turns linear. The
e3nn floor is 20× the MPNN floor because it launches 13× more kernels, not
because of arithmetic.
