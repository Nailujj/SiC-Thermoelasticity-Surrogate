# SiC thermoelasticity surrogate

Code, trained models and result tables for the paper on symmetry-aware graph
surrogates of polycrystalline silicon carbide. The surrogates predict, per
grain and per grain boundary, the elastic energy and the thermal dissipation
of a specimen under a prescribed strain and temperature gradient, and from
these the effective stiffness and conductivity tensors follow.

![Overview](paper/figs/fig_overview.png)

Two datasets, one evaluation protocol:

| dataset | microstructure | crystal | size |
|---|---|---|---|
| `cubic` | 2D Voronoi, 10–300 grains | cubic 3C-SiC, in-plane angle | 49,418 realizations |
| `3d` | 3D Voronoi on a 10 µm cube, 50–400 grains | hexagonal 6H-SiC, uniform 3D c-axes | 9,987 realizations |

Four strategies per dataset: laboratory frame, laboratory frame with
augmentation, invariant frame, and an exactly symmetric network (parity-graded
in 2D, e3nn in 3D), each on three targets (grain energy, grain dissipation,
boundary dissipation) and at 5, 15, 50 and 100 % of the training data.

## Where everything lives

| what | where |
|---|---|
| code, configs, tests, figure scripts | this repository |
| result tables, per-run metrics, timing, tensor errors | `results/` in this repository |
| datasets: raw solver tables, caches, DNS reference tensors | Zenodo, DOI: *to be added* |
| trained checkpoints, all strategies and data fractions | GitHub release `models-v1` of this repository |

## Setup

```bash
uv pip install -e .
# torch is not a declared dependency; install the wheel matching your CUDA driver
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
# the 3D e3nn models additionally need
uv pip install e3nn
```

Fetch the data and the models (nothing below runs without the caches):

```bash
# datasets from Zenodo (caches unpack to data/cache and data/3D/cache,
# the reference tensors to data/tensors/)
scripts/fetch_assets.sh data
# checkpoints from the GitHub release (unpack to checkpoints/cubic and checkpoints/3d)
scripts/fetch_assets.sh models
```

## Reproduce

```bash
# verify the caches
python scripts/stage0_verify.py          # cubic
python -m poly.features.threed           # 3d

# tests
python -m pytest tests

# mean-field and linear baselines (CPU)
python scripts/stage1_ols.py --no-wandb
python scripts/stage1_ols_3d.py --no-wandb

# train one configuration, evaluate one checkpoint
python -m poly.train --config configs/cubic/energy_mpnn_h128l5.yaml --gpu 0
python -m poly.evaluate --ckpt checkpoints/3d/3d-energy-e3nnv3-l5.pt --gpu 0 --out-dir /tmp/reeval

# predictions under your own load states
python -m poly.predict --ckpt checkpoints/3d/3d-energy-e3nnv3-l5.pt \
    --realizations 12,57,3301 --loads loads.csv --gpu 0 --out preds/

# effective tensors of all paper models against the DNS references
python scripts/make_tensor_specimens.py \
    --references-2d data/tensors/2d/apparent_tensor_inputs.tar.gz \
    --references-3d data/tensors/3d/3d_homogenization_tensors.tar.gz
python scripts/evaluate_tensors.py evaluate --checkpoint-root checkpoints \
    --cache-2d data/cache --cache-3d data/3D/cache \
    --references-2d data/tensors/2d/apparent_tensor_inputs.tar.gz \
    --references-3d data/tensors/3d/3d_homogenization_tensors.tar.gz \
    --specimens-2d data/tensors/2d/specimens_2d.csv \
    --specimens-3d data/tensors/3d/specimens_3d.csv \
    --device cuda:0 --output results/tensors

# inference timing (CPU and GPU) against the finite-element solve times
python scripts/time_surrogate_standalone.py --help
```

Every yaml in `configs/<dataset>/` fully defines a run: dataset, target,
model, architecture, optimization, seed and the symmetry switches
(`canonical`, `labframe`, `parity`, `augment`, `train_frac`). The CLI adds only
`--gpu`, `--cache`, `--no-wandb` and `--smoke`. All settings are stored in the
checkpoint, so `poly.evaluate` rebuilds cache, features and model from the
checkpoint alone.

## Paper figures

The scripts in `paper/` regenerate every figure into `paper/figs/` from the
tables in `results/` and `paper/results_numbers.json`. Run them from the
repository root. `fig_gallery.py`, `fig_overview.py` and `fig_invframe3d.py`
additionally need the caches; `fig_gallery.py` needs saved predictions from
`poly.evaluate`.

## Layout

```
poly/            package: data loaders, features, models, train, evaluate, predict,
                 homogenization (tensor extraction)
configs/         one yaml per run, per dataset
scripts/         cache gates, baselines, tensor evaluation, timing, plots
tests/           golden tests
equivariance/    symmetry audit of the trained models and its results
data/            dataset build scripts and READMEs; caches and raw tables are not in git
results/         RESULTS.md and eval_*.json per dataset; tensors/; timing/
paper/           figure scripts and the generated figures
```

## Protocol

- Split by realization: 20 % test (rng 0), 10 % of the rest validation
  (rng 1). Test realizations are touched only by the final evaluation.
- Headline metric: within-realization R² (per-realization means of target and
  prediction removed). Energy is scored as a density.
- Every network learns the residual of a mean-field estimate; zero network
  output reproduces the baseline.
- `results/<dataset>/RESULTS.md` is generated from the saved metrics by
  `scripts/make_results_tables.py`.

## License

Code: MIT (see `LICENSE`). Datasets on Zenodo: CC BY 4.0.
