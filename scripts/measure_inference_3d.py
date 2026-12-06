#!/usr/bin/env python
"""Measure end-to-end inference time for every model row of the 3D ladders
— the 3D counterpart of scripts/measure_inference.py, same definition.

Inference = everything a deployment would run on unseen realizations:
feature construction, standardization, baseline application and (for the
network rows) the batched forward pass — measured on the full held-out 3D
test set (2,047 realizations). Model FITTING is setup, not inference, and
is excluded: OLS rows apply pre-standardized columns to a fixed coefficient
vector (the matmul cost is independent of the coefficient values), network
rows apply frozen artifacts (training-time feature stats, mean-field OLS
coefficients, resid_std).

Frozen artifacts: 3D has no frozen.pkl. As scripts/stage2_audit_3d.py
does, the frozen training pipeline is reproduced deterministically from the
untransformed full cache (poly.train.prepare_graph_data, once per feature
set, untimed) and the mean-field anchor OLS is refit with the identical
call of poly.features.threed.delta_baseline_3d (which returns only its
predictions). The refit is checked against the pipeline's own baseline.

Correctness gate (beyond the 2D script): every network row's timed
pipeline must reproduce the published held-out MSE of results/3d/eval_<run>.json
(relative tolerance --mse-tol; CUDA index_add_ jitter is ~1e-6). This
proves the timed path IS the deployment path.

Protocol: 1 warmup pass + --repeats timed passes per row, median reported
(min/max kept). OLS rows on CPU (8 threads), network rows on the given GPU
with torch.cuda.synchronize around the timed span, 50k-node batches (the
published eval's batching, all models incl. e3nn). Per-row output: total
seconds, ms per realization, µs per grain, µs per edge.

Row granularity: dissipation OLS rows 2-11 and interface rows 3-6 are
column slices of ONE shared feature builder (timed once); the distinct
pipelines are test-mean (row 0), the mean-field rows, and the base builder
(+squares for the floors). Energy rows are cumulative and timed
cumulatively. frac05/15/50 runs share their 100% arm's architecture and
feature set and are not timed.

Usage:
  python scripts/measure_inference_3d.py --gpu 7 [--repeats 5] [--cache DIR]

Writes results/3d/inference_times.json; prints a preview table. Does NOT
edit RESULTS.md.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "results" / "3d"
CKPT = ROOT / "checkpoints" / "3d"

# (ladder, display name, run name) — row order as results/3d/RESULTS.md
NETWORK_ROWS = [
    ("dissip", "MPNN h128/5L, lab frame", "3d-dissip-mpnn-h128-l5-labframe"),
    ("dissip", "MPNN h128/5L, lab frame, O(3)-augmented",
     "3d-dissip-mpnn-h128-l5-labframe-augment"),
    ("dissip", "MPNN h128/5L, invariant Gram frame", "3d-dissip-mpnn-h128-l5"),
    ("dissip", "e3nn v3 trunk", "3d-dissip-e3nnv3-l5"),
    ("energy", "MPNN h128/5L, lab frame", "3d-energy-mpnn-h128-l5"),
    ("energy", "MPNN h128/5L, canonical", "3d-energy-mpnn-h128-l5-canon"),
    ("energy", "MPNN h128/5L, lab frame, O(3)-augmented",
     "3d-energy-mpnn-h128-l5-augment"),
    ("energy", "MPNN h128/5L, augmented, orientation-ablated",
     "3d-energy-mpnn-h128-l5-noorient-augment"),
    ("energy", "MPNN h192/6L, lab frame", "3d-energy-mpnn-h192-l6"),
    ("energy", "MPNN h192/6L, canonical", "3d-energy-mpnn-h192-l6-canon"),
    ("energy", "MPNN h192/6L, lab frame, O(3)-augmented",
     "3d-energy-mpnn-h192-l6-augment"),
    ("energy", "e3nn v3 trunk", "3d-energy-e3nnv3-l5"),
    ("interface", "EdgeMPNN h128/5L, lab frame",
     "3d-edge_dissip-mpnn-h128-l5-labframe"),
    ("interface", "EdgeMPNN h128/5L, lab frame, O(3)-augmented",
     "3d-edge_dissip-mpnn-h128-l5-labframe-augment"),
    ("interface", "EdgeMPNN h128/5L, invariant Gram frame",
     "3d-edge_dissip-mpnn-h128-l5"),
    ("interface", "e3nn v3 trunk", "3d-edge_dissip-e3nnv3-l5"),
]


def timed(fn, repeats: int, sync=None):
    """1 warmup + `repeats` timed calls; returns (median, min, max) seconds."""
    fn()
    if sync:
        sync()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        if sync:
            sync()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), float(min(ts)), float(max(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--batch-nodes", type=int, default=50_000)
    ap.add_argument("--mse-tol", type=float, default=1e-3,
                    help="max |MSE_timed/MSE_published - 1| per network row")
    ap.add_argument("--out", default=str(RESULTS / "inference_times.json"))
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch

    torch.set_num_threads(8)

    from poly import data3d as dataio
    from poly.features import StandardizedOLS, interact, with_squares
    from poly.features.threed import (
        Geometry3D, _strain_channels_3d, dissip_geo_features_3d,
        energy_boundary_gfeats_3d, energy_features_meanfield_3d,
        energy_features_quadratic_3d, energy_geometric_gfeats_3d,
        energy_mis_base_3d, energy_orientation_cols_3d,
        interface_base_features_3d, interface_theory_col_3d,
        thermal_mis_cols_3d, thermal_orientation_aggregates_3d,
        thermal_orientation_cols_3d, build_graph_features_3d,
        build_e3nn_features_3d,
    )
    from poly.train import (apply_feature_stats, build_model_for, is_e3nn_model,
                            prepare_graph_data)
    from poly.evaluate import predict_test
    from equivariance.equiv_action3d import subset_cache_3d

    t_start = time.time()

    # ---- setup (untimed) ---------------------------------------------------
    full = dataio.load_cache_3d(args.cache) if args.cache else dataio.load_cache_3d()
    train, val, test = dataio.make_split(full.Nr)
    test_ids = np.where(test)[0]
    c = subset_cache_3d(full, test_ids)
    n_real, n_grain, n_edge = int(c.Nr), int(c.G), int(c.E)
    print(f"test subset: {n_real} realizations, {n_grain} grains, {n_edge} edges")
    gmask_full = dataio.grain_mask(full, test)
    emask_full = test[full.edge_rep_idx()]

    # mean-field anchor OLS, refit exactly as delta_baseline_3d (frozen
    # coefficients; the application is what gets timed)
    fit_real = train | val
    fit_gmask = dataio.grain_mask(full, fit_real)
    fit_emask = fit_real[full.edge_rep_idx()]

    def mf_dissip(cc):
        inp = np.asarray(cc.inputs)
        return np.stack([np.log(np.asarray(cc.vol, dtype=np.float64)),
                         np.log((inp[:, 7:10] ** 2).sum(axis=1))[cc.rep_idx()]],
                        axis=1)

    def mf_energy(cc):
        return energy_features_meanfield_3d(cc)[0]

    def mf_iface(cc):
        return interface_base_features_3d(cc, Geometry3D(cc))[0][:, :3]

    print("fitting frozen mean-field anchors ...", flush=True)
    anchors = {
        "dissip": StandardizedOLS().fit(
            mf_dissip(full), np.log(np.asarray(full.dissip)), fit_gmask),
        "energy": StandardizedOLS().fit(
            mf_energy(full), np.asarray(full.energy, dtype=np.float64), fit_gmask),
        "edge_dissip": StandardizedOLS().fit(
            mf_iface(full), np.log(np.asarray(full.edge_dissip)), fit_emask),
    }
    MF_BUILD = {"dissip": mf_dissip, "energy": mf_energy, "edge_dissip": mf_iface}

    def apply_ols(ols, X):
        Z = (np.asarray(X, dtype=np.float64) - ols.mean_) / ols.std_
        return Z @ ols.coef_[:-1] + ols.coef_[-1]

    # frozen training pipeline per feature set (stats, resid_std, layout)
    def fs_key(a):
        return (a["target"], a.get("canonical", False), a.get("labframe", False),
                a.get("ablate_orientation", False), is_e3nn_model(a["model"]))

    ckpts = {run: torch.load(CKPT / f"{run}.pt", map_location="cpu",
                             weights_only=False)
             for _, _, run in NETWORK_ROWS}
    frozen = {}
    for run, ck in ckpts.items():
        key = fs_key(ck["args"])
        if key in frozen:
            continue
        target, canonical, labframe, ablate, is_e3nn = key
        print(f"freezing pipeline {key} ...", flush=True)
        d = prepare_graph_data(full, target, ablate_orientation=ablate,
                               canonical=canonical, labframe=labframe,
                               dataset="3d", e3nn=is_e3nn)
        mask = emask_full if d["level"] == "edge" else gmask_full
        # the refit anchor must reproduce the pipeline's own baseline
        chk = apply_ols(anchors[target], MF_BUILD[target](c))
        assert np.allclose(chk, d["baseline"][mask], rtol=1e-8, atol=0), \
            f"anchor refit mismatch for {target}"
        frozen[key] = {"stats": d["stats"], "resid_std": d["resid_std"],
                       "layout": d["layout"], "level": d["level"],
                       "y_test": d["y"][mask], "scale_test": d["scale"][mask],
                       "node_in": d["node_x"].shape[1],
                       "edge_in": d["edge_f"].shape[1],
                       "glob_in": d["glob_x"].shape[1]}
        del d
    del full
    print(f"setup done [{time.time()-t_start:.0f}s]")

    rows = []

    def record(ladder, row, med, lo, hi, device, **extra):
        rows.append({
            "ladder": ladder, "row": row, "device": device,
            "total_s": med, "total_s_min": lo, "total_s_max": hi,
            "ms_per_realization": med * 1e3 / n_real,
            "us_per_grain": med * 1e6 / n_grain,
            "us_per_edge": med * 1e6 / n_edge,
            **extra,
        })
        print(f"  [{ladder:9s}] {row:52s} {med*1e3/n_real:9.3f} ms/real "
              f"({med:.2f} s total)", flush=True)

    # ---- OLS rows (CPU) ----------------------------------------------------
    # Standardization stats and coefficient vectors are fixed a priori: the
    # apply cost X@coef is independent of the values, so dummy coefficients
    # time exactly the deployment matmul without any fitting.
    def ols_apply(build):
        def run():
            X = np.asarray(build(), dtype=np.float64)
            mean, std = X.mean(axis=0), X.std(axis=0) + 1e-12
            coef = np.ones(X.shape[1] + 1)
            ((X - mean) / std) @ coef[:-1] + coef[-1]
        return run

    print("== OLS rows (CPU) ==")

    # dissipation: rows 2-11 are column slices of one 38-col builder
    def dissip_base():
        geo = Geometry3D(c)
        Xgeo = dissip_geo_features_3d(c, geo)[0]
        return np.concatenate([Xgeo[:, :5], thermal_orientation_cols_3d(c, geo)[0],
                               thermal_mis_cols_3d(c, geo)[0], Xgeo[:, 5:],
                               thermal_orientation_aggregates_3d(c, geo)[0]],
                              axis=1)

    def dissip_floor():
        X = dissip_base()
        return with_squares(X, [str(i) for i in range(X.shape[1])])[0]

    record("dissip", "0 predict test mean",
           *timed(lambda: np.full(n_grain, 0.0), args.repeats), "cpu")
    record("dissip", "1 mean-field OLS (k=2)",
           *timed(ols_apply(lambda: mf_dissip(c)), args.repeats), "cpu")
    record("dissip", "2-11 base features (shared builder, k≤38)",
           *timed(ols_apply(dissip_base), args.repeats), "cpu")
    record("dissip", "12 extended OLS floor (k=76)",
           *timed(ols_apply(dissip_floor), args.repeats), "cpu")

    # energy (cumulative)
    def e_load():
        ch = _strain_channels_3d(c)
        return np.stack([ch[n] for n in ("exx", "eyy", "ezz", "eyz", "exz",
                                         "exy", "T", "tr", "mag2")], axis=1)

    def e_channels():
        Xmf = energy_features_meanfield_3d(c)[0]
        return {"V": np.asarray(c.vol, dtype=np.float64),
                "V·T·tr": Xmf[:, 0], "V·|ε|²": Xmf[:, 1]}

    def e_cum(n_or, *parts):
        def build():
            out = [energy_features_quadratic_3d(c)[0]]
            if n_or:
                out.append(energy_orientation_cols_3d(c)[0][:, :n_or])
            if parts:
                ch = e_channels()
                geo = Geometry3D(c)
                for fn in parts:
                    G, names = fn(c, geo)
                    out.append(interact(G, names, ch)[0])
            return np.concatenate(out, axis=1)
        return build

    record("energy", "0 predict test mean",
           *timed(lambda: np.full(n_grain, 0.0), args.repeats), "cpu")
    record("energy", "1 size-only",
           *timed(ols_apply(lambda: np.asarray(c.vol, dtype=np.float64)[:, None]),
                  args.repeats), "cpu")
    record("energy", "2 loading-only", *timed(ols_apply(e_load), args.repeats), "cpu")
    record("energy", "3 mean-field",
           *timed(ols_apply(lambda: mf_energy(c)), args.repeats), "cpu")
    record("energy", "4 quadratic", *timed(ols_apply(e_cum(0)), args.repeats), "cpu")
    record("energy", "5 + V·u_voigt", *timed(ols_apply(e_cum(1)), args.repeats), "cpu")
    record("energy", "6 + orientation couplings",
           *timed(ols_apply(e_cum(None)), args.repeats), "cpu")
    record("energy", "7 + misorientation × loading",
           *timed(ols_apply(e_cum(None, energy_mis_base_3d)), args.repeats), "cpu")
    record("energy", "8 + geometry × loading",
           *timed(ols_apply(e_cum(None, energy_mis_base_3d,
                                  energy_geometric_gfeats_3d)), args.repeats), "cpu")
    record("energy", "9 OLS floor (+ bnd-area × loading, k=108)",
           *timed(ols_apply(e_cum(None, energy_mis_base_3d,
                                  energy_geometric_gfeats_3d,
                                  energy_boundary_gfeats_3d)), args.repeats), "cpu")

    # interface: rows 3-6 are column slices of one 16-col builder
    record("interface", "0 predict test mean",
           *timed(lambda: np.full(n_edge, 0.0), args.repeats), "cpu")
    record("interface", "1 theory-pinned",
           *timed(lambda: interface_theory_col_3d(c) + 0.0, args.repeats), "cpu")
    record("interface", "2 mean-field (k=3)",
           *timed(ols_apply(lambda: mf_iface(c)), args.repeats), "cpu")
    record("interface", "3-6 base features (shared builder, k≤16)",
           *timed(ols_apply(lambda: interface_base_features_3d(c, Geometry3D(c))[0]),
                  args.repeats), "cpu")
    record("interface", "7 OLS floor (k=32)",
           *timed(ols_apply(lambda: with_squares(
               *interface_base_features_3d(c, Geometry3D(c)))[0]), args.repeats), "cpu")

    # ---- network rows (GPU) ------------------------------------------------
    print("== network rows (GPU) ==")
    assert torch.cuda.is_available(), "CUDA unavailable after pinning"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)

    for ladder, display, run in NETWORK_ROWS:
        ck = ckpts[run]
        a = ck["args"]
        fz = frozen[fs_key(a)]
        target = a["target"]
        is_e3nn = is_e3nn_model(a["model"])
        # the shared constructor only reads the feature widths and the layout
        shapes = {"node_x": np.empty((0, fz["node_in"])), "edge_f": np.empty((0, fz["edge_in"])),
                  "glob_x": np.empty((0, fz["glob_in"])), "layout": fz["layout"],
                  "mirror_sign": None}
        model = build_model_for(a, shapes, torch)
        model.load_state_dict(ck["model"])
        model.to(device).eval()
        n_params = int(model.num_params())

        level = fz["level"]
        n_out = n_edge if level == "edge" else n_grain
        scale = fz["scale_test"]
        anchor = anchors[target]
        mf_build = MF_BUILD[target]
        last = {}

        def run_once(a=a, fz=fz, model=model, anchor=anchor, mf_build=mf_build,
                     level=level, n_out=n_out, scale=scale, is_e3nn=is_e3nn,
                     target=target, last=last):
            if is_e3nn:
                feats = build_e3nn_features_3d(c, target)
            else:
                feats = build_graph_features_3d(
                    c, target, canonical=a["canonical"], labframe=a["labframe"],
                    ablate_orientation=a["ablate_orientation"])
            x = apply_feature_stats(feats, fz["stats"], odd_scaled=False)
            baseline = apply_ols(anchor, mf_build(c))
            data = {
                "level": level, "edge_sign": feats["edge_sign"], "deg": feats["deg"],
                "target_z": np.zeros(n_out, dtype=np.float32),
                "loss_mask": np.ones(n_out, dtype=np.float32),
                "baseline": baseline, "scale": scale,
                "resid_std": fz["resid_std"],
                "splits": (np.zeros(c.Nr, bool), np.zeros(c.Nr, bool),
                           np.ones(c.Nr, bool)),
                **x,
            }
            last["pred"] = predict_test(model, c, data, device, torch,
                                        args.batch_nodes)

        med, lo, hi = timed(run_once, args.repeats, sync=torch.cuda.synchronize)

        # correctness gate: the timed pipeline reproduces the published MSE
        mse = float(np.mean((last["pred"] - fz["y_test"]) ** 2))
        with open(RESULTS / f"eval_{run}.json") as f:
            mse_pub = float(json.load(f)["mse"])
        rel = abs(mse / mse_pub - 1.0)
        status = "ok" if rel <= args.mse_tol else "MISMATCH"
        print(f"      gate: MSE {mse:.6g} vs published {mse_pub:.6g} "
              f"(rel {rel:.2e}) {status}", flush=True)
        assert rel <= args.mse_tol, f"{run}: timed pipeline MSE differs {rel:.2e}"

        record(ladder, f"{display} [{run}]", med, lo, hi, gpu_name,
               run=run, params=n_params, mse_timed=mse, mse_published=mse_pub,
               mse_rel_diff=rel)
        del model
        torch.cuda.empty_cache()

    # ---- write -------------------------------------------------------------
    out = {
        "meta": {
            "n_realizations": n_real, "n_grains": n_grain, "n_edges": n_edge,
            "repeats": args.repeats, "warmup": 1, "batch_nodes": args.batch_nodes,
            "gpu": gpu_name, "cpu_threads": 8,
            "definition": "end-to-end: feature build + standardization + "
                          "baseline + forward, held-out 3D test set; fitting "
                          "excluded (frozen artifacts reproduced from the "
                          "training pipeline); every network row gated "
                          "against its published eval MSE",
        },
        "rows": rows,
    }
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out} ({len(rows)} rows) [{time.time()-t_start:.0f}s]")


if __name__ == "__main__":
    main()
