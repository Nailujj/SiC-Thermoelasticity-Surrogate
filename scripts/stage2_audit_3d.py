#!/usr/bin/env python
"""STAGE 2 equivariance audit for the 3D MPNN arms (3d_plan.md stage 2).

The true target is exactly constant along every O(3) orbit, so a model's
prediction change under a group element is pure model error. For each of
the 9 trained arms this measures, on an audit subset of test realizations:

  rot    = mean over K Haar SO(3) rotations of MSE(ŷ_Q − ŷ_id), ÷ test MSE
  mirror = MSE(ŷ_M − ŷ_id) under the audit reflection diag(1,1,−1), ÷ test MSE

— the 2D EQUIVARIANCE.md columns, O(3) form. Everything fitted is FROZEN:
feature standardization, delta baseline and resid_std come from the
training pipeline on the untransformed full cache and are only APPLIED to
transformed subsets (the delta-baseline features are O(3)-invariant, so
the subset baseline is indexed, not recomputed). CPU only: index_add_ on
CUDA is nondeterministic and its jitter would masquerade as equivariance
error.

Usage: python scripts/stage2_audit_3d.py [--n-real 300] [--n-rot 6]
Writes equivariance/results/audit3d.json.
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
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # determinism, see module docstring

from equivariance.equiv_action3d import (MIRROR, act_cache_3d,
                                         random_group_elements,
                                         subset_cache_3d)
from poly import data3d as dataio
from poly.evaluate import predict_test
from poly.features.threed import build_graph_features_3d
from poly.models import build_model
from poly.train import apply_feature_stats, prepare_graph_data

# arm -> (checkpoint run name, target, model kind, feature kwargs, eval json)
ARMS = {
    "dissip-inv":     ("3d-dissip-mpnn-h128-l5", "dissip", "mpnn", {}),
    "dissip-lab":     ("3d-dissip-mpnn-h128-l5-labframe", "dissip", "mpnn",
                       {"labframe": True}),
    "dissip-aug":     ("3d-dissip-mpnn-h128-l5-labframe-augment", "dissip",
                       "mpnn", {"labframe": True}),
    "energy-lab":     ("3d-energy-mpnn-h128-l5", "energy", "mpnn", {}),
    "energy-canon":   ("3d-energy-mpnn-h128-l5-canon", "energy", "mpnn",
                       {"canonical": True}),
    "energy-aug":     ("3d-energy-mpnn-h128-l5-augment", "energy", "mpnn", {}),
    "iface-inv":      ("3d-edge_dissip-mpnn-h128-l5", "edge_dissip",
                       "edge_mpnn", {}),
    "iface-lab":      ("3d-edge_dissip-mpnn-h128-l5-labframe", "edge_dissip",
                       "edge_mpnn", {"labframe": True}),
    "iface-aug":      ("3d-edge_dissip-mpnn-h128-l5-labframe-augment",
                       "edge_dissip", "edge_mpnn", {"labframe": True}),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(dataio.DEFAULT_CACHE))
    ap.add_argument("--n-real", type=int, default=300)
    ap.add_argument("--n-rot", type=int, default=6)
    args = ap.parse_args()

    import torch
    torch.set_num_threads(16)

    t0 = time.time()
    full = dataio.load_cache_3d(args.cache)

    # frozen training pipeline per FEATURE SET (augment arms share their lab
    # arm's set); stats/baseline/resid_std reproduce the training values
    # deterministically from the untransformed full cache
    fs_keys = {}
    for arm, (_, target, _, kw) in ARMS.items():
        fs_keys[arm] = (target, kw.get("canonical", False),
                        kw.get("labframe", False))
    frozen = {}
    for key in sorted(set(fs_keys.values())):
        target, canonical, labframe = key
        print(f"freezing pipeline: {key} ...", flush=True)
        frozen[key] = prepare_graph_data(full, target, canonical=canonical,
                                         labframe=labframe, dataset="3d")

    # audit subset + group elements (fixed seeds)
    _, _, test = frozen[next(iter(frozen))]["splits"]
    ids = np.sort(np.random.default_rng(7).choice(
        np.where(test)[0], size=args.n_real, replace=False))
    c0 = subset_cache_3d(full, ids)
    print(f"audit subset: {args.n_real} test realizations, {c0.G} grains, "
          f"{c0.E} edges  [{time.time()-t0:.0f}s]")
    rots = random_group_elements(np.random.default_rng(11), args.n_rot,
                                 mirrors=np.zeros(args.n_rot, dtype=bool))
    elements = [("id", np.eye(3))] + [(f"rot{k}", Q)
                                      for k, Q in enumerate(rots)]
    elements.append(("mirror", MIRROR))

    # subset masks into the full-cache arrays (realization-sorted, so the
    # subset order equals the masked order)
    gmask = np.isin(full.rep_idx(), ids)
    emask = np.isin(full.edge_rep_idx(), ids)

    out = {}
    for arm, (run, target, kind, kw) in ARMS.items():
        data = frozen[fs_keys[arm]]
        ck = torch.load(ROOT / "checkpoints" / "3d" / f"{run}.pt",
                        map_location="cpu")
        model = build_model(kind, node_in=data["node_x"].shape[1],
                            edge_in=data["edge_f"].shape[1],
                            glob_in=data["glob_x"].shape[1],
                            hidden=128, layers=5, mirror_sign=None)
        model.load_state_dict(ck["model"])
        with open(ROOT / "results" / "3d" / f"eval_{run}.json") as f:
            test_mse = json.load(f)["mse"]

        level = "edge" if target == "edge_dissip" else "node"
        n0 = c0.E if level == "edge" else c0.G
        base0 = data["baseline"][emask if level == "edge" else gmask]
        scale0 = data["scale"][emask if level == "edge" else gmask]

        preds = {}
        for name, Q in elements:
            cq = c0 if name == "id" else act_cache_3d(c0, Q)
            feats = build_graph_features_3d(cq, target, **kw)
            x = apply_feature_stats(feats, data["stats"], odd_scaled=False)
            audit = {
                "level": level, "edge_sign": feats["edge_sign"],
                "deg": feats["deg"],
                "target_z": np.zeros(n0, dtype=np.float32),
                "loss_mask": np.ones(n0, dtype=np.float32),
                "baseline": base0, "scale": scale0,
                "resid_std": data["resid_std"],
                "splits": (np.zeros(c0.Nr, bool), np.zeros(c0.Nr, bool),
                           np.ones(c0.Nr, bool)),
                **x,
            }
            preds[name] = predict_test(model, cq, audit, "cpu", torch)

        rot_dev = float(np.mean([
            np.mean((preds[f"rot{k}"] - preds["id"]) ** 2)
            for k in range(args.n_rot)]))
        mir_dev = float(np.mean((preds["mirror"] - preds["id"]) ** 2))
        out[arm] = {"run": run, "test_mse": test_mse,
                    "rot_dev": rot_dev, "mirror_dev": mir_dev,
                    "rot_over_mse": rot_dev / test_mse,
                    "mirror_over_mse": mir_dev / test_mse}
        print(f"{arm:14s} rot/MSE {rot_dev/test_mse:11.3e}   "
              f"mirror/MSE {mir_dev/test_mse:11.3e}   [{time.time()-t0:.0f}s]",
              flush=True)

    meta = {"n_real": args.n_real, "n_rot": args.n_rot,
            "n_grains": int(c0.G), "n_edges": int(c0.E),
            "seeds": {"subset": 7, "rotations": 11},
            "date": "2026-09-24"}
    dst = ROOT / "equivariance" / "results" / "audit3d.json"
    with open(dst, "w") as f:
        json.dump({"meta": meta, "arms": out}, f, indent=2)
    print(f"\nwrote {dst}  [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
