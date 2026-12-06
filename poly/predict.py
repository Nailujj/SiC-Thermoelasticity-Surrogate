#!/usr/bin/env python
"""Run a trained 3D model on chosen realizations under chosen load states.

For homogenization-style use: take the geometry and orientations of
realizations from the 3D cache, replace the load state (strain, temperature,
temperature gradient) by every row of a user table, and write the model's
per-grain (or per-interface) predictions in physical units, together with
the physical mean-field anchor the model corrects. Summing a column over a
realization gives the total energy [J] or dissipation [W] of the cell under
that load, from which apparent tensors follow.

    python -m poly.predict --ckpt checkpoints/3d/3d-energy-e3nnv3-l5.pt \\
        --realizations 12,57,3301 --loads loads.csv --gpu 0 --out preds/

`--loads` is a CSV with a header and the ten columns
    exx eyy ezz eyz exz exy T g1 g2 g3
(engineering strain components, temperature offset [K], gradient [K/m],
in the cache's convention). Without `--loads` every realization is
evaluated under its own stored load state, which reproduces `poly.evaluate`.
`--realizations` is a comma list of 0-based cache indices, or `@file` with
one index per line, or `test` for the held-out split.

Outputs (CSV, in --out):
    <run>_grains.csv  or  <run>_edges.csv   one row per grain / interface
    <run>_totals.csv                        one row per (realization, load)

Columns `*_model` are the model's prediction, `*_anchor` the OLS anchor
alone; the difference is what the network contributed. Units: energy in J,
dissip and edge_dissip in W (the log-space targets are exponentiated).
The feature standardization and the anchor are frozen on the training split
of the cache exactly as in training, so the cache the model was trained on
must be present (default: data/3D/cache).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

LOAD_COLS = ["exx", "eyy", "ezz", "eyz", "exz", "exy", "T", "g1", "g2", "g3"]
# training ranges of the 3D cache (data/3D/README.md); outside = extrapolation
TRAIN_RANGE = {"strain": 1e-4, "T": 50.0, "g": 1.0}
CHUNK_REALIZATIONS = 1500


def fit_anchor(c, target: str, fit_gmask: np.ndarray, fit_emask: np.ndarray):
    """The frozen mean-field anchor of `target`, refit on the training split
    exactly as poly.features.threed.delta_baseline_3d does (same features,
    same mask); returns (ols, feature_builder)."""
    from poly.features import StandardizedOLS
    from poly.features.threed import (Geometry3D, energy_features_meanfield_3d,
                                      interface_base_features_3d)

    if target == "dissip":
        def build(cc):
            inp = np.asarray(cc.inputs)
            return np.stack([np.log(np.asarray(cc.vol, dtype=np.float64)),
                             np.log((inp[:, 7:10] ** 2).sum(axis=1))[cc.rep_idx()]],
                            axis=1)
        ols = StandardizedOLS().fit(build(c), np.log(np.asarray(c.dissip)), fit_gmask)
    elif target == "edge_dissip":
        def build(cc):
            return interface_base_features_3d(cc, Geometry3D(cc))[0][:, :3]
        ols = StandardizedOLS().fit(build(c), np.log(np.asarray(c.edge_dissip)), fit_emask)
    else:
        def build(cc):
            return energy_features_meanfield_3d(cc)[0]
        ols = StandardizedOLS().fit(build(c), np.asarray(c.energy, dtype=np.float64),
                                    fit_gmask)
    return ols, build


def parse_realizations(spec: str, c) -> np.ndarray:
    from poly import data3d

    if spec == "test":
        _, _, test = data3d.make_split(c.Nr)
        return np.where(test)[0]
    if spec.startswith("@"):
        ids = np.loadtxt(spec[1:], dtype=np.int64, ndmin=1)
    else:
        ids = np.array([int(s) for s in spec.split(",") if s.strip()], dtype=np.int64)
    if ids.size == 0 or ids.min() < 0 or ids.max() >= c.Nr:
        raise SystemExit(f"--realizations must be indices in [0, {c.Nr})")
    return ids


def read_loads(path: str | None) -> np.ndarray | None:
    if path is None:
        return None
    import pandas as pd

    df = pd.read_csv(path)
    missing = [k for k in LOAD_COLS if k not in df.columns]
    if missing:
        raise SystemExit(f"{path}: missing load columns {missing}; need {LOAD_COLS}")
    loads = df[LOAD_COLS].to_numpy(dtype=np.float64)
    if not np.isfinite(loads).all():
        raise SystemExit(f"{path}: non-finite load values")
    return loads


def check_loads(loads: np.ndarray, target: str) -> None:
    eps, T, g = loads[:, :6], loads[:, 6], loads[:, 7:10]
    if target in ("dissip", "edge_dissip") and (np.linalg.norm(g, axis=1) == 0).any():
        raise SystemExit(f"target {target}: every load needs a non-zero gradient "
                         "(the anchor and the thermal features take log|g|)")
    warn = []
    if np.abs(eps).max() > TRAIN_RANGE["strain"]:
        warn.append(f"|strain component| up to {np.abs(eps).max():.2e} "
                    f"(training: {TRAIN_RANGE['strain']:.0e})")
    if np.abs(T).max() > TRAIN_RANGE["T"]:
        warn.append(f"|T| up to {np.abs(T).max():.1f} (training: {TRAIN_RANGE['T']:.0f})")
    if np.abs(g).max() > TRAIN_RANGE["g"]:
        warn.append(f"|gradient component| up to {np.abs(g).max():.2f} "
                    f"(training: {TRAIN_RANGE['g']:.0f})")
    for w in warn:
        print(f"WARNING: load outside the training range: {w}; "
              "the model extrapolates there", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--realizations", required=True,
                    help="comma list of cache indices, @file, or 'test'")
    ap.add_argument("--loads", default=None,
                    help=f"CSV with columns {' '.join(LOAD_COLS)}; default: the "
                         "realizations' own stored load states")
    ap.add_argument("--gpu", type=int, required=True, help="CUDA index; -1 = CPU")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--cache", default=None, help="3D cache dir (default data/3D/cache)")
    ap.add_argument("--batch-nodes", type=int, default=50_000)
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import pandas as pd
    import torch

    torch.set_num_threads(8)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    from equivariance.equiv_action3d import subset_cache_3d
    from poly import data3d
    from poly.evaluate import predict_test
    from poly.features.threed import build_e3nn_features_3d, build_graph_features_3d
    from poly.train import (CONFIG_DEFAULTS, apply_feature_stats, build_model_for,
                            is_e3nn_model, load_cache_for, prepare_graph_data)

    ckpt = torch.load(args.ckpt, map_location=device)
    targs = dict(CONFIG_DEFAULTS) | ckpt["args"]
    if targs["dataset"] != "3d":
        raise SystemExit("poly.predict supports the 3D dataset only")
    target, is_e3nn = targs["target"], is_e3nn_model(targs["model"])
    run = Path(args.ckpt).stem
    level = "edge" if target == "edge_dissip" else "node"

    full = load_cache_for("3d", args.cache)
    ids = parse_realizations(args.realizations, full)
    loads = read_loads(args.loads)
    if loads is not None:
        check_loads(loads, target)
    n_loads = 1 if loads is None else len(loads)

    # frozen training pipeline: feature stats, residual scale, e3nn layout,
    # and the anchor refit on the same split (checked against the pipeline)
    print("freezing the training pipeline on the full cache ...", flush=True)
    data = prepare_graph_data(full, target, targs["ablate_orientation"],
                              targs["ablate_boundary"], targs["canonical"],
                              targs["parity"], labframe=targs["labframe"],
                              dataset="3d", e3nn=is_e3nn)
    train, val, _ = data["splits"]
    fit_real = train | val
    anchor, anchor_features = fit_anchor(
        full, target, data3d.grain_mask(full, fit_real), fit_real[full.edge_rep_idx()])
    assert np.allclose(anchor.predict(anchor_features(full)), data["baseline"],
                       rtol=1e-8, atol=0), "anchor refit does not reproduce the pipeline"
    model = build_model_for(targs, data, torch).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    stats, resid_std = data["stats"], data["resid_std"]
    del data

    def predict_chunk(real_ids: np.ndarray, load_rows: np.ndarray | None):
        """Predictions for every (realization, load) pair of one chunk."""
        reps = 1 if load_rows is None else len(load_rows)
        c = subset_cache_3d(full, np.repeat(real_ids, reps))
        if load_rows is not None:
            c.inputs = np.tile(load_rows, (len(real_ids), 1))
        if is_e3nn:
            feats = build_e3nn_features_3d(c, target)
        else:
            feats = build_graph_features_3d(
                c, target, canonical=targs["canonical"], labframe=targs["labframe"],
                ablate_orientation=targs["ablate_orientation"])
        x = apply_feature_stats(feats, stats, odd_scaled=targs["parity"])
        base = anchor.predict(anchor_features(c))
        n = c.E if level == "edge" else c.G
        scale = (np.asarray(c.vol, dtype=np.float64) if target == "energy"
                 else np.ones(n))
        d = {"level": level, "edge_sign": feats["edge_sign"], "deg": feats["deg"],
             "target_z": np.zeros(n, dtype=np.float32),
             "loss_mask": np.ones(n, dtype=np.float32),
             "baseline": base, "scale": scale, "resid_std": resid_std,
             "splits": (np.zeros(c.Nr, bool), np.zeros(c.Nr, bool), np.ones(c.Nr, bool)),
             **x}
        pred = predict_test(model, c, d, device, torch, args.batch_nodes)
        rep = c.edge_rep_idx() if level == "edge" else c.rep_idx()
        return c, rep, pred, base

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    per_chunk = max(1, CHUNK_REALIZATIONS // n_loads)
    rows, totals = [], []
    for k in range(0, len(ids), per_chunk):
        chunk = ids[k:k + per_chunk]
        c, rep, pred, base = predict_chunk(chunk, loads)
        if target != "energy":           # log W -> W
            pred, base = np.exp(pred), np.exp(base)
        real = np.repeat(chunk, n_loads)[rep]
        load = np.tile(np.arange(n_loads), len(chunk))[rep]
        cols = {"realization": real, "load": load}
        if level == "edge":
            e = np.asarray(c.edges)
            cols.update({"grain_i": e[:, 0], "grain_j": e[:, 1]})
        else:
            cols["grain"] = np.concatenate([np.arange(n) for n in np.asarray(c.ngrains)])
        cols.update({f"{target}_model": pred, f"{target}_anchor": base})
        rows.append(pd.DataFrame(cols))
        nsyn = len(chunk) * n_loads
        tot = pd.DataFrame({
            "realization": np.repeat(chunk, n_loads),
            "load": np.tile(np.arange(n_loads), len(chunk)),
            "n_grains": np.asarray(c.ngrains),
            f"{target}_model": np.bincount(rep, weights=pred, minlength=nsyn),
            f"{target}_anchor": np.bincount(rep, weights=base, minlength=nsyn),
        })
        for j, name in enumerate(LOAD_COLS):
            tot[name] = np.asarray(c.inputs)[:, j]
        totals.append(tot)
        print(f"  {min(k + per_chunk, len(ids))}/{len(ids)} realizations", flush=True)

    rows = pd.concat(rows, ignore_index=True)
    totals = pd.concat(totals, ignore_index=True)
    f_rows = out / f"{run}_{'edges' if level == 'edge' else 'grains'}.csv"
    f_tot = out / f"{run}_totals.csv"
    rows.to_csv(f_rows, index=False, float_format="%.10g")
    totals.to_csv(f_tot, index=False, float_format="%.10g")
    print(f"{run}: {len(ids)} realizations x {n_loads} loads -> "
          f"{len(rows)} {'interfaces' if level == 'edge' else 'grains'}\n"
          f"  {f_rows}\n  {f_tot}")


if __name__ == "__main__":
    main()
