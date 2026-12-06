# Results: 2D cubic SiC

Held-out test realizations, metrics as in `poly/metrics.py`. R² within = within-realization R² (per-realization means removed). Baseline rows from `paper/results_numbers.json` (the OLS ladders of `scripts/stage1_ols*.py`), network rows from `eval_<run>.json`; regenerate with `python scripts/make_results_tables.py`.

## Grain dissipation (log space)

### Mean-field and linear baselines

| features | k | R² within | MSE |
|---|---|---|---|
| 0 test-mean | 0 | 0 | 2.4333 |
| mean-field OLS (logA+log|g|^2) | 2 | 0.7587 | 0.2085 |
| + log n_grains | 3 | 0.7630 | 0.1996 |
| row3 | 6 | 0.7943 | 0.1736 |
| +alignment | 8 | 0.7971 | 0.1710 |
| +perim/flux | 10 | 0.8187 | 0.1528 |
| +nbr size | 15 | 0.8533 | 0.1243 |
| +centroid-dist | 18 | 0.9013 | 0.0845 |
| +bnd-len | 27 | 0.9275 | 0.0623 |
| +2hop | 30 | 0.9286 | 0.0614 |
| floor +squares | 60 | 0.9405 | 0.0500 |

### Networks, full training set

| run | strategy | R² pooled | R² within | MSE | MAE | exp(RMSE) | corr adj / rand |
|---|---|---|---|---|---|---|---|
| `dissip-mpnn-h128-l5-labframe-augment` | lab frame + augmentation | 0.9997 | 0.9991 | 0.0007919 | 0.0210 | 1.0285 | 0.407 / 0.038 |
| `dissip-mpnn-h128-l5-labframe` | lab frame | 0.9995 | 0.9986 | 0.0012 | 0.0257 | 1.0350 | 0.351 / 0.028 |
| `dissip-mpnn-h128-l5-parity` | parity GNN | 0.9998 | 0.9995 | 0.0004465 | 0.0156 | 1.0214 | 0.475 / 0.053 |
| `dissip-mpnn-h128-l5` | invariant frame | 0.9997 | 0.9993 | 0.0006532 | 0.0189 | 1.0259 | 0.382 / 0.040 |

### Data efficiency

within-R² / MSE per training fraction.

| strategy | 5 % | 15 % | 50 % | 100 % |
|---|---|---|---|---|
| invariant frame | 0.9928 / 0.006 | 0.9963 / 0.003 | 0.9990 / 0.000877 | 0.9993 / 0.000653 |
| lab frame + augmentation | 0.9057 / 0.080 | 0.9936 / 0.005 | 0.9986 / 0.001 | 0.9991 / 0.000792 |
| lab frame | 0.9868 / 0.011 | 0.9968 / 0.003 | 0.9982 / 0.002 | 0.9986 / 0.001 |
| parity GNN | 0.9967 / 0.003 | 0.9983 / 0.001 | 0.9993 / 0.000582 | 0.9995 / 0.000446 |

## Grain elastic energy (J)

### Mean-field and linear baselines

| features | k | R² within | density MSE |
|---|---|---|---|
| 0 test-mean | 0 | 0 | 3.033e-17 |
| size-only | 1 | 0.2151 | 2.622e-17 |
| loading-only | 6 | 0 | 2.95e-17 |
| mean-field | 2 | 0.9836 | 1.424e-19 |
| quadratic | 15 | 0.9839 | 1.319e-19 |
| +cos4θ×dev | 19 | 0.9840 | 1.315e-19 |
| +geometry×loading | 55 | 0.9840 | 1.315e-19 |
| +bnd-len×loading | 73 | 0.9840 | 1.315e-19 |
| floor +edge-mis | 88 | 0.9840 | 1.315e-19 |

### Networks, full training set

| run | strategy | R² pooled | R² within | density R² within | density MSE | density MAE | corr adj / rand |
|---|---|---|---|---|---|---|---|
| `energy-mpnn-h128-l5-augment` | lab frame + augmentation | 0.9998 | 0.9994 | 0.9578 | 7819.0691 | 58.8786 | 0.442 / 0.028 |
| `energy-mpnn-h128-l5-canon-parity` | parity GNN | 0.9999 | 0.9996 | 0.9692 | 5769.2079 | 50.2080 | 0.513 / 0.036 |
| `energy-mpnn-h128-l5-canon-so2` | invariant frame | 0.9999 | 0.9995 | 0.9664 | 6247.8858 | 52.3423 | 0.481 / 0.032 |
| `energy-mpnn-h128-l5` | lab frame | 0.9998 | 0.9994 | 0.9580 | 7802.8399 | 58.6390 | 0.444 / 0.030 |

### Data efficiency

density within-R² / density MSE per training fraction.

| strategy | 5 % | 15 % | 50 % | 100 % |
|---|---|---|---|---|
| lab frame + augmentation | 0.7593 / 4.41e+04 | 0.9340 / 1.22e+04 | 0.9548 / 8373.179 | 0.9578 / 7819.069 |
| parity GNN | 0.8888 / 2.05e+04 | 0.9363 / 1.18e+04 | 0.9615 / 7158.549 | 0.9692 / 5769.208 |
| invariant frame | 0.8918 / 1.99e+04 | 0.9353 / 1.19e+04 | 0.9590 / 7597.257 | 0.9664 / 6247.886 |
| lab frame | 0.0507 / 1.72e+05 | 0.9085 / 1.69e+04 | 0.9491 / 9455.772 | 0.9346 / 1.2e+04 |
| no orientation input (control) | — | — | — | -4.499e-05 / 1.81e+05 |

### Control runs

| run | strategy | R² pooled | R² within | density R² within | density MSE | density MAE | corr adj / rand |
|---|---|---|---|---|---|---|---|
| `energy-mpnn-h128-l5-nobnd` | lab frame | 0.9997 | 0.9990 | 0.9346 | 1.201e+04 | 71.3811 | 0.279 / 0.018 |
| `energy-mpnn-h128-l5-noorient` | no orientation input (control) | 0.9957 | 0.9839 | -4.499e-05 | 1.806e+05 | 280.9781 | 0.183 / 0.000797 |

## Boundary dissipation (log space)

### Mean-field and linear baselines

| features | k | R² within | MSE |
|---|---|---|---|
| 0 test-mean | 0 | 0 | 5.3514 |
| theory-pinned | 1 | 0.5251 | 2.0096 |
| mean-field | 3 | 0.5926 | 1.7440 |
| +endpoint size | 5 | 0.6185 | 1.5613 |
| +misorientation | 7 | 0.6185 | 1.5613 |
| +endpoint context | 14 | 0.6383 | 1.4809 |
| floor +squares | 28 | 0.7072 | 1.1993 |

### Networks, full training set

| run | strategy | R² pooled | R² within | MSE | MAE | exp(RMSE) | corr adj / rand |
|---|---|---|---|---|---|---|---|
| `interface-mpnn-h128-l5-labframe-augment` | lab frame + augmentation | 0.9735 | 0.9653 | 0.1419 | 0.1585 | 1.4575 | 0.004 / 0.001 |
| `interface-mpnn-h128-l5-labframe` | lab frame | 0.9800 | 0.9739 | 0.1069 | 0.1285 | 1.3867 | 0.006 / 0.000214 |
| `interface-mpnn-h128-l5-parity` | parity GNN | 0.9905 | 0.9876 | 0.0506 | 0.0733 | 1.2524 | 0.005 / 0.000292 |
| `interface-mpnn-h128-l5` | invariant frame | 0.9890 | 0.9856 | 0.0588 | 0.0853 | 1.2743 | 0.007 / -0.000372 |

### Data efficiency

within-R² / MSE per training fraction.

| strategy | 5 % | 15 % | 50 % | 100 % |
|---|---|---|---|---|
| invariant frame | 0.9465 / 0.219 | 0.9693 / 0.126 | 0.9808 / 0.079 | 0.9856 / 0.059 |
| lab frame + augmentation | 0.7225 / 1.136 | 0.7280 / 1.113 | 0.9533 / 0.191 | 0.9653 / 0.142 |
| lab frame | 0.7239 / 1.130 | 0.9194 / 0.330 | 0.9585 / 0.170 | 0.9739 / 0.107 |
| parity GNN | 0.9454 / 0.224 | 0.9714 / 0.117 | 0.9817 / 0.075 | 0.9876 / 0.051 |
