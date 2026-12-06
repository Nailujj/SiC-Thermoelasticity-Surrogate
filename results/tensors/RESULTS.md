# Apparent-tensor extraction (2D cubic + 3D hexagonal)

Each released checkpoint is probed with the fixed strain / temperature-gradient
set in `poly/homogenization/probes.py`; the summed per-grain and per-interface
predictions are fitted per specimen by a quadratic, whose coefficients are the
apparent stiffness **C** (energy route) and conductivity **K** (dissipation
route). Predicted tensors are compared with the DNS reference tensors supplied
by Spencer Wyant. The metric is the relative Frobenius error, averaged over the
paper's test cohort.

| | 2D: 4,945 specimens | 3D: 2,047 specimens |
|---|---|---|
| references | `data/tensors/2d/apparent_tensor_inputs.tar.gz` (export of 2026-08-18) | `data/tensors/3d/3d_homogenization_tensors.tar.gz` (export of 2026-10-13) |
| specimen manifest | `data/tensors/2d/specimens_2d.csv` | `data/tensors/3d/specimens_3d.csv` |
| normalization | archive area, 1e-10 m² | nominal 10 µm cube, 1e-15 m³ |

Manifests are the test realizations of the fixed split that have a reference,
built by `scripts/make_tensor_specimens.py`. Cache index equals source row in
both datasets; seed and grain count are cross-checked on every row.

## Mean relative Frobenius error (%)

| arm | 2D C | 2D K | 3D C | 3D K |
|---|---|---|---|---|
| Lab | 0.475 | 0.618 | 1.381 | 0.724 |
| Augmented | 0.434 | 0.755 | 0.738 | 0.671 |
| Invariant | 0.418 | 0.408 | 0.193 | 0.266 |
| Parity (2D) / e3nn (3D) | 0.363 | 0.410 | 0.072 | 0.114 |

Checkpoints per arm: `scripts/evaluate_tensors.py::PAPER_CHECKPOINTS`.

## Files

| file | contents |
|---|---|
| `mean_relative_frobenius.csv` | the table above, one row per case |
| `subgroup_mae.csv`, `subgroup_contributions.csv` | per-component-group mean absolute error and its share of the total |
| `reference_mean_matrices.json` | cohort-mean reference tensors |
| `paper/fig_results_tensors.py` → `paper/figs/fig_results_tensors.pdf` | paper main figure, from `mean_relative_frobenius.csv` |
| `paper/figs/fig_tensor_components_suppl.pdf` | paper supplement figure, rendered by `paper/fig_tensors.py` via `evaluate_tensors.py plot` |
| `tensors/*.npz` (gitignored) | per-case predicted and reference tensors, fit diagnostics |
| `evaluate.log` (not tracked) | run log |

## Reproduce

```bash
python scripts/make_tensor_specimens.py \
    --references-2d data/tensors/2d/apparent_tensor_inputs.tar.gz \
    --references-3d data/tensors/3d/3d_homogenization_tensors.tar.gz
python scripts/evaluate_tensors.py evaluate --checkpoint-root checkpoints \
    --cache-2d data/cache --cache-3d data/3D/cache \
    --references-2d data/tensors/2d/apparent_tensor_inputs.tar.gz \
    --references-3d data/tensors/3d/3d_homogenization_tensors.tar.gz \
    --specimens-2d data/tensors/2d/specimens_2d.csv \
    --specimens-3d data/tensors/3d/specimens_3d.csv \
    --device cuda:0 --fit-diagnostics --output results/tensors
# supplement figure only, from saved tensors (writes results/tensors/figures/, copy to paper/figs/):
python scripts/evaluate_tensors.py plot --tensors results/tensors/tensors --output results/tensors
```

Run 2026-11-29 on one GPU: about 75 min, the two 3D e3nn cases taking half of it.
