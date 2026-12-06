#!/usr/bin/env python
"""STAGE 3 — interface error-vs-alignment structure (3d_plan.md stage 3).

Reproduces the cubic analysis behind "FINDINGS: interface screening",
corollary 3: bin the held-out |ln-residual| of the interface models by
alignment decile |n̂·ĝ| and test the log-projection amplification law
(cubic: error ≈ 0.024/|n̂·ĝ|, a 6.4× monotone increase toward
gradient-parallel boundaries, with the OLS floor showing the same gradient
stronger). Controls as in cubic: median interface area per decile
(alignment ⊥ size), signed median residual (not regression-to-the-mean),
nfacet correlation (not mesh resolution).

CPU, seconds. Writes results/3d/alignment_analysis.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from poly import data3d as dataio

RESULTS = ROOT / "results" / "3d"
MODELS = {
    "ols_floor": "preds_interface_floor_+squares.npy",
    "edgempnn_invariant": "preds_3d-edge_dissip-mpnn-h128-l5.npy",
    "edgempnn_lab": "preds_3d-edge_dissip-mpnn-h128-l5-labframe.npy",
}


def main():
    c = dataio.load_cache_3d()
    train, val, test = dataio.make_split(c.Nr)
    emask = test[c.edge_rep_idx()]

    g = np.asarray(c.inputs)[:, 7:10]
    ghat = g / np.linalg.norm(g, axis=1, keepdims=True)
    ng = np.abs((np.asarray(c.nvec, dtype=np.float64)
                 * ghat[c.edge_rep_idx()]).sum(axis=1))[emask]
    area = np.asarray(c.iface_area, dtype=np.float64)[emask]
    nfacet = np.asarray(c.nfacet, dtype=np.float64)[emask]
    y_test = np.log(np.asarray(c.edge_dissip))[emask]

    edges = np.quantile(ng, np.linspace(0, 1, 11))
    dec = np.clip(np.searchsorted(edges, ng, side="right") - 1, 0, 9)

    out = {"deciles_ng_median": [float(np.median(ng[dec == d]))
                                 for d in range(10)],
           "deciles_area_median": [float(np.median(area[dec == d]))
                                   for d in range(10)],
           "models": {}}
    print("decile median |n̂·ĝ|:",
          np.round(out["deciles_ng_median"], 4).tolist())
    print("decile median area (control, m²):",
          [f"{a:.2e}" for a in out["deciles_area_median"]])

    for name, fn in MODELS.items():
        arr = np.load(RESULTS / fn)
        yt, yp = arr[:, 0], arr[:, 1]
        assert len(yt) == emask.sum(), (name, len(yt), int(emask.sum()))
        assert np.allclose(yt, y_test), name  # same ordering as the cache
        res = yt - yp
        med = np.array([np.median(np.abs(res[dec == d])) for d in range(10)])
        signed = np.array([np.median(res[dec == d]) for d in range(10)])
        prod = med * np.array(out["deciles_ng_median"])
        r_nfacet = float(np.corrcoef(np.abs(res), 1.0 / nfacet)[0, 1])
        out["models"][name] = {
            "median_abs_res_by_decile": med.tolist(),
            "signed_median_by_decile": signed.tolist(),
            "product_res_times_ng": prod.tolist(),
            "ratio_parallel_over_perp": float(med[0] / med[-1]),
            "corr_absres_inv_nfacet": r_nfacet,
        }
        print(f"\n{name}: |res| decile 0 (parallel) -> 9 (perp):")
        print(" ", np.round(med, 4).tolist())
        print(f"  ratio {med[0]/med[-1]:.2f}x | product/|n̂·ĝ| "
              f"(deciles 3-9): {np.round(prod[3:], 4).tolist()}")
        print(f"  signed medians max |.|: {np.abs(signed).max():.4f} | "
              f"corr(|res|, 1/nfacet) = {r_nfacet:+.3f}")

    with open(RESULTS / "alignment_analysis.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {RESULTS / 'alignment_analysis.json'}")


if __name__ == "__main__":
    main()
