#!/usr/bin/env python
"""Measure end-to-end inference time for every model row of the ladders.

Inference = everything a deployment would run on unseen realizations:
feature construction, standardization, baseline application and (for MPNN
rows) the batched forward pass — measured on the full held-out test set
(9,886 realizations). Model FITTING is setup, not inference, and is
excluded: OLS rows apply pre-standardized columns to a fixed coefficient
vector (the matmul cost is independent of the coefficient values), MPNN
rows apply the frozen artifacts of `equivariance/results/frozen.pkl`
(training-time stats, mean-field coefficients, resid_std) exactly as the
equivariance sweep does.

Protocol: 1 warmup pass + --repeats timed passes per row, median reported
(min/max kept). OLS rows run on CPU (as in stage1), MPNN rows on the given
GPU with torch.cuda.synchronize around the timed span. Per-row output:
total seconds, ms per realization, µs per grain, µs per edge.

Row granularity note: dissipation OLS rows 3-10 and interface rows 3-6 are
column slices of ONE shared feature builder; each row's timing includes the
full builder plus its slice (the code has no per-group builders), so their
timings are near-identical by construction. The distinct pipelines are:
test-mean (row 0), the mean-field rows, and the base builder (+squares for
the floors). Energy rows concatenate separable feature functions and are
timed cumulatively.

Usage:
  python scripts/measure_inference.py --gpu 2 [--repeats 5] [--cache PATH]

Writes results/cubic/inference_times.json; prints a preview table. Does NOT edit
RESULTS.md.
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

RESULTS = ROOT / "results" / "cubic"


# ---------------------------------------------------------------------------
# timing helper
# ---------------------------------------------------------------------------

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
    ap.add_argument("--out", default=str(RESULTS / "inference_times.json"))
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch

    torch.set_num_threads(8)

    from poly import data as dataio
    from poly.features import (
        DISSIP_GROUPS, INTERFACE_GROUPS, Geometry, dissip_base_features,
        dissip_features, energy_aniso_cols, energy_boundary_gfeats,
        energy_features_meanfield, energy_features_quadratic,
        energy_geometric_gfeats, energy_loading_cols, energy_mis_aggregates,
        interact, interface_base_features, interface_theory_col, with_squares,
    )
    from poly.models import build_model
    from poly.train import apply_feature_stats, build_graph_features
    from poly.evaluate import predict_test
    from equivariance.equiv_action import subset_cache
    from equivariance.equiv_rungs import (
        RUNGS, apply_ols, ckpt_path, load_frozen, mpnn_rungs, spec_key,
    )

    # ---- setup (untimed): the held-out test subset --------------------------
    c_full = dataio.load_cache(args.cache) if args.cache else dataio.load_cache()
    _, _, test = dataio.make_split(c_full.Nr)
    c = subset_cache(c_full, np.where(test)[0])
    del c_full
    n_real, n_grain, n_edge = int(c.Nr), int(c.G), int(c.E)
    print(f"test subset: {n_real} realizations, {n_grain} grains, {n_edge} edges")

    rows = []

    def record(ladder, row, med, lo, hi, device):
        rows.append({
            "ladder": ladder, "row": row, "device": device,
            "total_s": med, "total_s_min": lo, "total_s_max": hi,
            "ms_per_realization": med * 1e3 / n_real,
            "us_per_grain": med * 1e6 / n_grain,
            "us_per_edge": med * 1e6 / n_edge,
        })
        print(f"  [{ladder:9s}] {row:44s} {med*1e3/n_real:9.3f} ms/real "
              f"({med:.2f} s total)")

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
    geo = Geometry(c)  # untimed once for reuse-free builders below? NO —
    # Geometry is part of feature construction; every builder below
    # constructs its own inside the timed span.
    del geo

    # dissipation
    record("dissip", "0 predict test mean",
           *timed(lambda: np.full(n_grain, 0.0), args.repeats), "cpu")
    record("dissip", "1 mean-field OLS",
           *timed(ols_apply(lambda: dissip_features(c, 1)[0]), args.repeats), "cpu")
    record("dissip", "2 + log n_grains",
           *timed(ols_apply(lambda: dissip_features(c, 2)[0]), args.repeats), "cpu")
    # rows 3-9 are column slices of ONE builder — one distinct pipeline
    record("dissip", "3-9 base features (shared builder, k≤30)",
           *timed(ols_apply(lambda: dissip_base_features(c, Geometry(c))[0]),
                  args.repeats), "cpu")
    record("dissip", "10 extended OLS floor (k=60)",
           *timed(ols_apply(
               lambda: with_squares(*dissip_base_features(c, Geometry(c)))[0]),
               args.repeats), "cpu")

    # energy (cumulative separable feature functions)
    def e_load():
        ch = energy_loading_cols(c)
        return np.stack([ch["exx"], ch["exy"], ch["eyy"], ch["T"], ch["tr"],
                         ch["mag2"]], axis=1)

    def e_channels():
        Xmf = energy_features_meanfield(c)[0]
        return {"A": np.asarray(c.area, dtype=np.float64),
                "A·T·tr": Xmf[:, 0], "A·|ε|²": Xmf[:, 1]}

    def e_cum(*parts):
        def build():
            ch = e_channels()
            out = [energy_features_quadratic(c)[0], energy_aniso_cols(c)[0]]
            for fn in parts:
                G, names = fn(c, Geometry(c))
                out.append(interact(G, names, ch)[0])
            return np.concatenate(out, axis=1)
        return build

    record("energy", "0 predict test mean",
           *timed(lambda: np.full(n_grain, 0.0), args.repeats), "cpu")
    record("energy", "1 size only",
           *timed(ols_apply(lambda: np.asarray(c.area, dtype=np.float64)[:, None]),
                  args.repeats), "cpu")
    record("energy", "2 loading only",
           *timed(ols_apply(e_load), args.repeats), "cpu")
    record("energy", "3 mean-field",
           *timed(ols_apply(lambda: energy_features_meanfield(c)[0]),
                  args.repeats), "cpu")
    record("energy", "4 full quadratic",
           *timed(ols_apply(lambda: energy_features_quadratic(c)[0]),
                  args.repeats), "cpu")
    record("energy", "5 + cos4θ×dev",
           *timed(ols_apply(lambda: np.concatenate(
               [energy_features_quadratic(c)[0], energy_aniso_cols(c)[0]],
               axis=1)), args.repeats), "cpu")
    record("energy", "6 + geometry×loading",
           *timed(ols_apply(e_cum(energy_geometric_gfeats)), args.repeats), "cpu")
    record("energy", "7 + boundary×loading",
           *timed(ols_apply(e_cum(energy_geometric_gfeats,
                                  energy_boundary_gfeats)), args.repeats), "cpu")
    record("energy", "8 feature floor (k=88)",
           *timed(ols_apply(e_cum(energy_geometric_gfeats, energy_boundary_gfeats,
                                  energy_mis_aggregates)), args.repeats), "cpu")

    # interface
    record("interface", "0 predict test mean",
           *timed(lambda: np.full(n_edge, 0.0), args.repeats), "cpu")
    record("interface", "1 theory-pinned",
           *timed(lambda: interface_theory_col(c) + 0.0, args.repeats), "cpu")
    record("interface", "2 mean-field (k=3)",
           *timed(ols_apply(
               lambda: interface_base_features(c, Geometry(c))[0][:, :3]),
               args.repeats), "cpu")
    # rows 3-5 are column slices of ONE builder — one distinct pipeline
    record("interface", "3-5 base features (shared builder, k≤14)",
           *timed(ols_apply(
               lambda: interface_base_features(c, Geometry(c))[0]),
               args.repeats), "cpu")
    record("interface", "6 OLS floor (k=28)",
           *timed(ols_apply(
               lambda: with_squares(*interface_base_features(c, Geometry(c)))[0]),
               args.repeats), "cpu")

    # ---- MPNN rows (GPU) ---------------------------------------------------
    print("== MPNN rows (GPU) ==")
    device = torch.device("cuda:0")
    assert torch.cuda.is_available(), "CUDA unavailable after pinning"
    art = load_frozen()
    specs = mpnn_rungs()
    display = {key: disp for key, _l, _t, kind, _b, disp in RUNGS if kind == "mpnn"}
    ladder_of = {key: l for key, l, _t, kind, _b, disp in RUNGS if kind == "mpnn"}
    BASELINE = {"dissip": ("dissip_mf", lambda: dissip_features(c, 1)[0]),
                "energy": ("energy_mf", lambda: energy_features_meanfield(c)[0]),
                "edge_dissip": ("iface_mf",
                                lambda: interface_base_features(c, Geometry(c))[0][:, :3])}

    for key, sp in specs.items():
        fz = art["mpnn"][spec_key(sp["target"], sp["ablate_orientation"],
                                  sp["canonical"], sp["odd_scaled"],
                                  sp["labframe"])]
        model = build_model(
            sp["model"],
            node_in=len(fz["names"]["node"]), edge_in=len(fz["names"]["edge"]),
            glob_in=len(fz["names"]["glob"]),
            mirror_sign=fz["mirror_sign"] if sp["model"].startswith("parity") else None,
            hidden=sp["hidden"], layers=sp["layers"],
        )
        state = torch.load(ckpt_path(sp["ckpt"]), map_location="cpu",
                           weights_only=False)["model"]
        model.load_state_dict(state)
        model.to(device).eval()
        ols_key, xb_build = BASELINE[sp["target"]]
        level = fz["level"]
        n_out = n_edge if level == "edge" else n_grain
        scale = (np.asarray(c.area, dtype=np.float64)
                 if sp["target"] == "energy" else np.ones(n_out))

        def run(sp=sp, fz=fz, model=model, ols_key=ols_key, xb_build=xb_build,
                level=level, n_out=n_out, scale=scale):
            feats = build_graph_features(
                c, sp["target"], ablate_orientation=sp["ablate_orientation"],
                canonical=sp["canonical"], labframe=sp["labframe"])
            x = apply_feature_stats(feats, fz["stats"],
                                    odd_scaled=sp["odd_scaled"])
            baseline = apply_ols(art["ols"][ols_key], xb_build())
            data = {
                "level": level, "node_x": x["node_x"], "glob_x": x["glob_x"],
                "edge_f": x["edge_f"], "edge_sign": feats["edge_sign"],
                "deg": feats["deg"],
                "target_z": np.zeros(n_out, dtype=np.float32),
                "loss_mask": np.ones(n_out, dtype=np.float32),
                "baseline": baseline, "scale": scale,
                "resid_std": fz["resid_std"],
                "splits": (np.zeros(c.Nr, bool), np.zeros(c.Nr, bool),
                           np.ones(c.Nr, bool)),
            }
            predict_test(model, c, data, device, torch)

        med, lo, hi = timed(run, args.repeats, sync=torch.cuda.synchronize)
        record(ladder_of[key], f"{display[key]} [{sp['ckpt']}]", med, lo, hi,
               torch.cuda.get_device_name(0))
        del model
        torch.cuda.empty_cache()

    # ---- write -------------------------------------------------------------
    out = {
        "meta": {
            "n_realizations": n_real, "n_grains": n_grain, "n_edges": n_edge,
            "repeats": args.repeats, "warmup": 1,
            "gpu": torch.cuda.get_device_name(0), "cpu_threads": 8,
            "definition": "end-to-end: feature build + standardization + "
                          "baseline + forward, held-out test set; fitting "
                          "excluded (frozen artifacts)",
        },
        "rows": rows,
    }
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
