#!/usr/bin/env bash
# Ordered pipeline: verify → baselines/features → GNNs → symmetry runs →
# O(2) audit → report. Run from the repo root with the project venv active
# (or PY=path/to/python). GPU index is the single required argument.
#
#   ./scripts/run_all.sh 2
#   ./scripts/run_all.sh 2 --benchmarks   # + the symmetry-benchmark runs
#                                         # (lab-frame/augment arms, data-
#                                         # efficiency grid; ~30 extra runs)
set -euo pipefail

GPU="${1:?usage: run_all.sh <gpu-index> [--benchmarks]}"
BENCHMARKS="${2:-}"
PY="${PY:-.venv/bin/python}"

# Prerequisite: the mesh-derived cache arrays (edge_blen, edge_nvec, ...)
# must exist — stage 1 and all MPNN runs gate on them. Build once with:
#   cd data && python polydata.py mesh-features cache

echo "== STAGE 0: verification gate =="
"$PY" scripts/stage0_verify.py

echo "== STAGE 1: OLS ladders (all three targets) =="
"$PY" scripts/stage1_ols.py

echo "== STAGE 2: dissipation MPNN (delta on mean-field residual) =="
"$PY" -m poly.train --config configs/cubic/dissip_mpnn_h128l5.yaml --gpu "$GPU"

echo "== STAGE 3: energy MPNN + orientation ablation =="
"$PY" -m poly.train --config configs/cubic/energy_mpnn_h128l5.yaml --gpu "$GPU"
"$PY" -m poly.train --config configs/cubic/energy_mpnn_noorient.yaml --gpu "$GPU"

echo "== STAGE 3b: interface EdgeMPNN (delta on Kapitza mean-field residual) =="
"$PY" -m poly.train --config configs/cubic/interface_mpnn_h128l5.yaml --gpu "$GPU"

echo "== STAGE 4: symmetry — canonical features + parity trunks =="
"$PY" -m poly.train --config configs/cubic/energy_mpnn_canon_so2.yaml --gpu "$GPU"
"$PY" -m poly.train --config configs/cubic/energy_mpnn_canon_parity.yaml --gpu "$GPU"
"$PY" -m poly.train --config configs/cubic/dissip_mpnn_parity.yaml --gpu "$GPU"
"$PY" -m poly.train --config configs/cubic/interface_mpnn_parity.yaml --gpu "$GPU"

if [[ "$BENCHMARKS" == "--benchmarks" ]]; then
  echo "== STAGE 4b: symmetry benchmarks — lab-frame control + augmentation arms =="
  "$PY" -m poly.train --config configs/cubic/dissip_mpnn_labframe.yaml --gpu "$GPU"
  "$PY" -m poly.train --config configs/cubic/interface_mpnn_labframe.yaml --gpu "$GPU"
  "$PY" -m poly.train --config configs/cubic/energy_mpnn_augment.yaml --gpu "$GPU"
  "$PY" -m poly.train --config configs/cubic/dissip_mpnn_labframe_augment.yaml --gpu "$GPU"
  "$PY" -m poly.train --config configs/cubic/interface_mpnn_labframe_augment.yaml --gpu "$GPU"

  echo "== STAGE 4c: data-efficiency grids (3 targets x 3 arms x 5/15/50%) =="
  for cfg in configs/cubic/*_frac*.yaml; do
    "$PY" -m poly.train --config "$cfg" --gpu "$GPU"
  done
fi

# CPU only (index_add_ on CUDA is nondeterministic and that jitter would
# masquerade as equivariance error); rungs whose checkpoint is missing are
# skipped, so every checkpoint above must exist first (equivariance/README.md)
echo "== STAGE 5: O(2) equivariance audit =="
"$PY" equivariance/equiv_gates.py
"$PY" equivariance/equiv_rungs.py
"$PY" equivariance/equiv_sweep.py
"$PY" equivariance/equiv_plots.py

echo "== STAGE 6: report + gallery =="
"$PY" scripts/plot_test_graphs.py
"$PY" scripts/ladders_final.py
echo "results/cubic/RESULTS.md is assembled from results/cubic/*.json + wandb links"
