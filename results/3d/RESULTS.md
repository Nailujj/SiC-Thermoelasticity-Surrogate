# Results: 3D hexagonal SiC

Held-out test realizations, metrics as in `poly/metrics.py`. R² within = within-realization R² (per-realization means removed). Baseline rows from `paper/results_numbers.json` (the OLS ladders of `scripts/stage1_ols*.py`), network rows from `eval_<run>.json`; regenerate with `python scripts/make_results_tables.py`.

## Grain dissipation (log space)

### Mean-field and linear baselines

| features | k | R² within | MSE |
|---|---|---|---|
| 0 test-mean | 0 | 0 | 1.3146 |
| mean-field | 2 | 0.7447 | 0.1141 |
| +size/context | 5 | 0.8310 | 0.0747 |
| +orientation | 7 | 0.8314 | 0.0744 |
| +misorientation | 11 | 0.8314 | 0.0744 |
| +alignment | 13 | 0.8319 | 0.0742 |
| +perim/flux | 15 | 0.8382 | 0.0714 |
| +nbr size | 20 | 0.8711 | 0.0571 |
| +centroid-dist | 23 | 0.9061 | 0.0416 |
| +bnd geometry | 32 | 0.9400 | 0.0266 |
| +2hop | 35 | 0.9429 | 0.0253 |
| +orient aggregates | 38 | 0.9429 | 0.0253 |
| floor +squares | 76 | 0.9481 | 0.0229 |

### Networks, full training set

| run | strategy | R² pooled | R² within | MSE | MAE | exp(RMSE) | corr adj / rand |
|---|---|---|---|---|---|---|---|
| `3d-dissip-e3nnv3-l5` | equivariant GNN (e3nn) | 0.9999 | 0.9996 | 0.0001716 | 0.0089 | 1.0132 | 0.074 / 0.002 |
| `3d-dissip-mpnn-h128-l5-labframe-augment` | lab frame + augmentation | 0.9992 | 0.9976 | 0.0011 | 0.0246 | 1.0333 | 0.044 / 0.005 |
| `3d-dissip-mpnn-h128-l5-labframe` | lab frame | 0.9990 | 0.9972 | 0.0013 | 0.0266 | 1.0361 | 0.113 / 0.008 |
| `3d-dissip-mpnn-h128-l5` | invariant frame | 0.9996 | 0.9988 | 0.0005199 | 0.0167 | 1.0231 | 0.030 / -1.54e-05 |

### Data efficiency

within-R² / MSE per training fraction.

| strategy | 5 % | 15 % | 50 % | 100 % |
|---|---|---|---|---|
| equivariant GNN (e3nn) | 0.9976 / 0.001 | 0.9990 / 0.000461 | 0.9995 / 0.000233 | 0.9996 / 0.000172 |
| invariant frame | 0.9936 / 0.003 | 0.9962 / 0.002 | 0.9982 / 0.00079 | 0.9988 / 0.00052 |
| lab frame + augmentation | 0.9246 / 0.033 | 0.9251 / 0.033 | 0.9953 / 0.002 | 0.9976 / 0.001 |
| lab frame | 0.9232 / 0.034 | 0.9245 / 0.033 | 0.9957 / 0.002 | 0.9972 / 0.001 |

## Grain elastic energy (J)

### Mean-field and linear baselines

| features | k | R² within | density MSE |
|---|---|---|---|
| 0 test-mean | 0 | 0 | 1.87e-27 |
| size-only | 1 | 0.4752 | 1.356e-27 |
| loading-only | 9 | 0 | 1.785e-27 |
| mean-field | 2 | 0.9868 | 1.503e-29 |
| quadratic | 36 | 0.9907 | 4.79e-30 |
| +voigt | 37 | 0.9921 | 4.068e-30 |
| +orient-couplings | 42 | 0.9921 | 4.049e-30 |
| +misorientation | 54 | 0.9921 | 4.049e-30 |
| +geometry×loading | 90 | 0.9921 | 4.049e-30 |
| floor +bnd-area | 108 | 0.9921 | 4.049e-30 |

### Networks, full training set

| run | strategy | R² pooled | R² within | density R² within | density MSE | density MAE | corr adj / rand |
|---|---|---|---|---|---|---|---|
| `3d-energy-e3nnv3-l5` | equivariant GNN (e3nn) | 1.0000 | 0.9999 | 0.9813 | 3176.4371 | 40.0404 | 0.084 / 0.007 |
| `3d-energy-mpnn-h128-l5-augment` | lab frame + augmentation | 0.9997 | 0.9990 | 0.8749 | 2.116e+04 | 105.5448 | 0.241 / 0.005 |
| `3d-energy-mpnn-h128-l5-canon` | invariant frame | 0.9996 | 0.9987 | 0.8331 | 2.821e+04 | 121.9279 | 0.228 / 0.003 |
| `3d-energy-mpnn-h128-l5` | lab frame | 0.9997 | 0.9987 | 0.8429 | 2.667e+04 | 118.8730 | 0.238 / 0.008 |

### Data efficiency

density within-R² / density MSE per training fraction.

| strategy | 5 % | 15 % | 50 % | 100 % |
|---|---|---|---|---|
| equivariant GNN (e3nn) | 0.8918 / 1.87e+04 | 0.9492 / 8631.834 | 0.9744 / 4338.111 | 0.9813 / 3176.437 |
| lab frame + augmentation | -0.0030 / 1.7e+05 | 0.1297 / 1.47e+05 | 0.1400 / 1.45e+05 | 0.8749 / 2.12e+04 |
| invariant frame | 0.6458 / 6.06e+04 | 0.6960 / 5.15e+04 | 0.7617 / 4.03e+04 | 0.8331 / 2.82e+04 |
| lab frame | -0.0053 / 1.72e+05 | 0.1108 / 1.51e+05 | 0.7758 / 3.8e+04 | 0.8429 / 2.67e+04 |
| no orientation input (control) | — | — | — | -0.0006263 / 1.69e+05 |
| lab frame + augmentation, h192/6 layers (control) | — | — | — | 0.9121 / 1.49e+04 |
| invariant frame, h192/6 layers (control) | — | — | — | 0.8500 / 2.54e+04 |
| lab frame, h192/6 layers (control) | — | — | — | 0.8555 / 2.46e+04 |

### Control runs

| run | strategy | R² pooled | R² within | density R² within | density MSE | density MAE | corr adj / rand |
|---|---|---|---|---|---|---|---|
| `3d-energy-mpnn-h128-l5-noorient-augment` | no orientation input (control) | 0.9974 | 0.9907 | -0.0006263 | 1.694e+05 | 297.5045 | 0.133 / 0.005 |
| `3d-energy-mpnn-h192-l6-augment` | lab frame + augmentation, h192/6 layers (control) | 0.9998 | 0.9993 | 0.9121 | 1.491e+04 | 88.3849 | 0.190 / 0.008 |
| `3d-energy-mpnn-h192-l6-canon` | invariant frame, h192/6 layers (control) | 0.9997 | 0.9988 | 0.8500 | 2.539e+04 | 115.0450 | 0.222 / 0.004 |
| `3d-energy-mpnn-h192-l6` | lab frame, h192/6 layers (control) | 0.9997 | 0.9988 | 0.8555 | 2.463e+04 | 113.2599 | 0.228 / 0.011 |

## Boundary dissipation (log space)

### Mean-field and linear baselines

| features | k | R² within | MSE |
|---|---|---|---|
| 0 test-mean | 0 | 0 | 5.3078 |
| theory-pinned | 1 | 0.6567 | 1.5740 |
| mean-field | 3 | 0.7316 | 1.2365 |
| +endpoint size | 5 | 0.7412 | 1.1826 |
| +orientation | 7 | 0.7428 | 1.1755 |
| +misorientation | 9 | 0.7428 | 1.1755 |
| +endpoint context | 16 | 0.7732 | 1.0349 |
| floor +squares | 32 | 0.8379 | 0.7398 |

### Networks, full training set

| run | strategy | R² pooled | R² within | MSE | MAE | exp(RMSE) | corr adj / rand |
|---|---|---|---|---|---|---|---|
| `3d-edge_dissip-e3nnv3-l5` | equivariant GNN (e3nn) | 0.9902 | 0.9886 | 0.0518 | 0.1037 | 1.2557 | 0.001 / -6.89e-05 |
| `3d-edge_dissip-mpnn-h128-l5-labframe-augment` | lab frame + augmentation | 0.9228 | 0.9102 | 0.4100 | 0.3488 | 1.8970 | 0.001 / 0.000336 |
| `3d-edge_dissip-mpnn-h128-l5-labframe` | lab frame | 0.9217 | 0.9090 | 0.4154 | 0.3495 | 1.9050 | 0.002 / 0.000541 |
| `3d-edge_dissip-mpnn-h128-l5` | invariant frame | 0.9767 | 0.9729 | 0.1235 | 0.1803 | 1.4211 | -0.003 / 9.06e-05 |

### Data efficiency

within-R² / MSE per training fraction.

| strategy | 5 % | 15 % | 50 % | 100 % |
|---|---|---|---|---|
| equivariant GNN (e3nn) | 0.8914 / 0.497 | 0.9596 / 0.184 | 0.9841 / 0.073 | 0.9886 / 0.052 |
| invariant frame | 0.9480 / 0.237 | 0.9594 / 0.185 | 0.9696 / 0.139 | 0.9729 / 0.124 |
| lab frame + augmentation | 0.8584 / 0.647 | 0.8891 / 0.506 | 0.8997 / 0.458 | 0.9102 / 0.410 |
| lab frame | 0.8277 / 0.787 | 0.8519 / 0.676 | 0.8855 / 0.522 | 0.9090 / 0.415 |
