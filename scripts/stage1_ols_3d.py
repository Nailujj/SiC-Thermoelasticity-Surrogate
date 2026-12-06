#!/usr/bin/env python
"""STAGE 1 (3D) — OLS ladders for the 3D campaign (3d_plan.md).

Cumulative rungs per target, legacy cubic anchors verbatim first
(dimension-substituted: V for A, interface area for boundary length):

Dissipation (log space): mean-field (logV, log|g|²) → +size/context →
+orientation (log k_gg, (c·ĝ)²) → +misorientation → +alignment/perim/flux →
+nbr size → +centroid-dist → +boundary geometry → +2-hop → +orientation
aggregates → floor (+squares).
Energy (raw J): size → loading → mean-field → quadratic → +V·u_voigt →
+orientation couplings → +misorientation×loading → +geometry×loading →
+bnd-area×loading = floor.
Interface (per-edge, log space): theory-pinned Kapitza → free mean-field →
+endpoint size → +orientation (k_nn, contrast) → +misorientation →
+endpoint context → floor (+squares).

Every row gets the the protocol (README) metric set; floors get the full
diagnostic block. No paired-Δ blocks: the 3D microstructures are NOT paired
with any 2D campaign (new seeds — see 3d_plan.md, comparability contract).

Pre-registered expectations this script resolves (3d_plan.md stage 1):
orientation OLS-reachable on the absolute energy target (screening sign
+0.32); boundary geometry at least as dominant as 2D; Kapitza screening
factors vs cubic 0.42/0.141; thermal orientation NOT null.

Pure CPU / numpy. Usage:
  python scripts/stage1_ols_3d.py [--cache PATH] [--no-wandb] [--only TARGET]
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

from poly import data3d as dataio
from poly.diagnostics import (
    edge_vs_random_corr,
    linegraph_vs_random_corr,
    save_preds,
    scatter_plot,
)
from poly.features import StandardizedOLS, interact, with_squares
from poly.features.hexagonal import K_A, K_C
from poly.features.threed import (
    INTERFACE_GROUPS_3D,
    Geometry3D,
    dissip_geo_features_3d,
    energy_boundary_gfeats_3d,
    energy_features_meanfield_3d,
    energy_features_quadratic_3d,
    energy_geometric_gfeats_3d,
    energy_mis_base_3d,
    energy_orientation_cols_3d,
    interface_base_features_3d,
    interface_theory_col_3d,
    thermal_mis_cols_3d,
    thermal_orientation_aggregates_3d,
    thermal_orientation_cols_3d,
    _strain_channels_3d,
)
from poly.metrics import full_metrics, realization_means

RESULTS = ROOT / "results" / "3d"
WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "sic-polycrystal-surrogate")
KAPITZA_C = 2.5e8  # W/(m²·K); same value in the 3D generator's interface
                   # lines (data/3D/summit_driver.py:550) as in 2D


def fit_eval(X, y, fit_mask, test_mask, test_sizes):
    ols = StandardizedOLS().fit(X, y, fit_mask)
    pred = ols.predict(X, test_mask)
    m = full_metrics(y[test_mask], pred, test_sizes)
    return ols, pred, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(dataio.DEFAULT_CACHE))
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--only", choices=["dissip", "energy", "interface"],
                    help="run a single ladder; rows merge into the existing "
                         "stage1_ladders.json")
    args = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    c = dataio.load_cache_3d(args.cache)
    fails = dataio.verify_cache_3d(c) + dataio.verify_mesh_features_3d(c)
    if fails:
        print("CACHE GATE FAILED:")
        for f in fails:
            print("  -", f)
        sys.exit(2)
    train, val, test = dataio.make_split(c.Nr)
    fit_mask = dataio.grain_mask(c, train | val)
    test_mask = dataio.grain_mask(c, test)
    test_sizes = dataio.subset_sizes(c, test)
    print(f"split: {int((train | val).sum())} non-test / {int(test.sum())} test "
          f"realizations ({int(fit_mask.sum())} / {int(test_mask.sum())} grains)")

    print("building shared geometry ...")
    geo = Geometry3D(c)
    print(f"  done [{time.time()-t0:.0f}s]")

    ladder_rows: dict[str, list] = {}

    def wandb_init(target):
        if args.no_wandb:
            return None
        import wandb
        return wandb.init(
            project=WANDB_PROJECT,
            name=f"3d-{target}-ols-ladder",
            config={"stage": 1, "dataset": "3d", "target": target,
                    "protocol": "the protocol (README)", "plan": "3d_plan.md stage 1"},
        )

    def wandb_table(wb, rows, extra_cols=()):
        if wb is None:
            return
        import wandb
        cols = ["row", "k", "r2_pooled", "r2_within", "mse", "mae", *extra_cols]
        tbl = wandb.Table(
            columns=cols,
            data=[(n, k, m["r2_pooled"], m["r2_within"], m["mse"], m["mae"],
                   *[m.get(e, float("nan")) for e in extra_cols])
                  for n, k, m in rows],
        )
        wb.log({"ladder": tbl})

    # ================= DISSIPATION =================
    if args.only in (None, "dissip"):
        wb = wandb_init("dissip")
        y = np.log(np.asarray(c.dissip))
        y_test = y[test_mask]
        ladder_rows["dissip"] = []

        Xgeo, geo_names = dissip_geo_features_3d(c, geo)   # 29 c-free cols
        Xor, or_names = thermal_orientation_cols_3d(c, geo)
        Xmis, mis_names = thermal_mis_cols_3d(c, geo)
        Xagg, agg_names = thermal_orientation_aggregates_3d(c, geo)
        Xbase = np.concatenate([
            Xgeo[:, :5],        # mean-field (2) + size/context (3)
            Xor, Xmis,          # orientation (2) + misorientation (4)
            Xgeo[:, 5:],        # c-free block: alignment .. 2-hop (24)
            Xagg,               # orientation aggregates (3)
        ], axis=1)
        names = (geo_names[:5] + or_names + mis_names + geo_names[5:] + agg_names)
        assert Xbase.shape[1] == len(names) == 38
        groups = [("mean-field", 2), ("+size/context", 5), ("+orientation", 7),
                  ("+misorientation", 11), ("+alignment", 13),
                  ("+perim/flux", 15), ("+nbr size", 20),
                  ("+centroid-dist", 23), ("+bnd geometry", 32),
                  ("+2hop", 35), ("+orient aggregates", 38)]

        m0 = full_metrics(y_test, np.full_like(y_test, y_test.mean()), test_sizes)
        ladder_rows["dissip"].append(("0 test-mean", 0, m0))
        for gname, k in groups:
            ols, pred, m = fit_eval(Xbase[:, :k], y, fit_mask, test_mask, test_sizes)
            ladder_rows["dissip"].append((gname, k, m))
            print(f"  {gname:18s} k={k:2d}  R2={m['r2_pooled']:.4f} "
                  f"within={m['r2_within']:.4f} MSE={m['mse']:.4f} MAE={m['mae']:.4f}")
            if gname == "+orientation":
                named = dict(zip(names[:k], np.round(ols.coef_[:-1], 5)))
                print(f"    coefs: { {n: named[n] for n in or_names} }")

        Xsq, _ = with_squares(Xbase, names)
        _, pred, m_floor = fit_eval(Xsq, y, fit_mask, test_mask, test_sizes)
        ladder_rows["dissip"].append(("floor +squares", Xsq.shape[1], m_floor))
        print(f"  {'floor +squares':18s} k={Xsq.shape[1]:2d}  "
              f"R2={m_floor['r2_pooled']:.4f} within={m_floor['r2_within']:.4f} "
              f"MSE={m_floor['mse']:.4f} MAE={m_floor['mae']:.4f}")
        resid = y_test - pred
        evr = edge_vs_random_corr(c, resid, test)
        print(f"    diag[dissip_floor]: adjacent={evr['corr_adjacent']:+.3f} "
              f"random={evr['corr_random']:+.3f}")
        png = scatter_plot(y_test, pred, "3D dissip floor (held-out)",
                           RESULTS / "scatter_dissip_floor.png")
        save_preds(y_test, pred, RESULTS / "preds_dissip_floor.npy")
        m_floor["corr_adjacent"], m_floor["corr_random"] = (
            evr["corr_adjacent"], evr["corr_random"])
        if wb is not None:
            import wandb
            wb.log({"diag/dissip_floor/corr_adjacent": evr["corr_adjacent"],
                    "diag/dissip_floor/corr_random": evr["corr_random"],
                    "scatter/dissip_floor": wandb.Image(str(png))})
            wandb_table(wb, ladder_rows["dissip"])
            wb.summary.update({"floor_mse": m_floor["mse"],
                               "floor_r2_within": m_floor["r2_within"]})
            wb.finish()
        del Xsq, Xbase, Xgeo

    # ================= ENERGY =================
    if args.only in (None, "energy"):
        wb = wandb_init("energy")
        ye = np.asarray(c.energy, dtype=np.float64)
        ye_test = ye[test_mask]
        vol = np.asarray(c.vol, dtype=np.float64)
        vol_test = vol[test_mask]
        ladder_rows["energy"] = []

        def energy_record(tag, k, pred, diag=False):
            m = full_metrics(ye_test, pred, test_sizes)
            md = full_metrics(ye_test / vol_test, pred / vol_test, test_sizes)
            scale = realization_means(np.abs(ye_test), test_sizes)
            rel = realization_means(np.abs(ye_test - pred), test_sizes) / scale
            m["rel_err_median"] = float(np.median(rel))
            m["density_r2_within"] = md["r2_within"]
            ladder_rows["energy"].append((tag, k, m))
            print(f"  {tag:24s} k={k:3d}  R2={m['r2_pooled']:.4f} "
                  f"within={m['r2_within']:.4f} MSE={m['mse']:.4e} "
                  f"MAE={m['mae']:.3e} densW={md['r2_within']:.4f} "
                  f"rel={m['rel_err_median']:.4f}")
            if diag:
                resid_d = ye_test / vol_test - pred / vol_test
                evr = edge_vs_random_corr(c, resid_d, test)
                print(f"    diag[energy_{tag}]: adjacent={evr['corr_adjacent']:+.3f} "
                      f"random={evr['corr_random']:+.3f}")
                m["corr_adjacent"], m["corr_random"] = (
                    evr["corr_adjacent"], evr["corr_random"])
                png = scatter_plot(ye_test / vol_test, pred / vol_test,
                                   f"3D energy {tag} (held-out, density)",
                                   RESULTS / f"scatter_energy_{tag.replace(' ', '_')}.png")
                save_preds(ye_test, pred,
                           RESULTS / f"preds_energy_{tag.replace(' ', '_')}.npy")
                if wb is not None:
                    import wandb
                    wb.log({f"diag/{tag}/corr_adjacent": evr["corr_adjacent"],
                            f"diag/{tag}/corr_random": evr["corr_random"],
                            f"scatter/energy_{tag}": wandb.Image(str(png))})
            return pred, m

        def energy_row(tag, X, diag=False):
            _, pred, _ = fit_eval(X, ye, fit_mask, test_mask, test_sizes)
            return energy_record(tag, X.shape[1], pred, diag)

        ch = _strain_channels_3d(c)
        energy_record("0 test-mean", 0, np.full_like(ye_test, ye_test.mean()))
        energy_row("size-only", vol[:, None])
        energy_row("loading-only", np.stack(
            [ch[n] for n in ("exx", "eyy", "ezz", "eyz", "exz", "exy",
                             "T", "tr", "mag2")], axis=1))
        Xmf, _ = energy_features_meanfield_3d(c)
        energy_row("mean-field", Xmf, diag=True)
        Xq, _ = energy_features_quadratic_3d(c)
        energy_row("quadratic", Xq)

        Xor, or_names = energy_orientation_cols_3d(c)
        energy_row("+voigt", np.concatenate([Xq, Xor[:, :1]], axis=1))
        energy_row("+orient-couplings", np.concatenate([Xq, Xor], axis=1))

        channels = {"V": vol, "V·T·tr": Xmf[:, 0], "V·|ε|²": Xmf[:, 1]}
        Mm, m_names = energy_mis_base_3d(c, geo)
        Xmi, _ = interact(Mm, m_names, channels)
        energy_row("+misorientation", np.concatenate([Xq, Xor, Xmi], axis=1))

        Gg, g_names = energy_geometric_gfeats_3d(c, geo)
        Xgi, _ = interact(Gg, g_names, channels)
        energy_row("+geometry×loading", np.concatenate([Xq, Xor, Xmi, Xgi], axis=1))
        Gb, gb_names = energy_boundary_gfeats_3d(c, geo)
        Xbi, _ = interact(Gb, gb_names, channels)
        Xfloor = np.concatenate([Xq, Xor, Xmi, Xgi, Xbi], axis=1)
        pred, mfl = energy_row("floor +bnd-area", Xfloor, diag=True)

        if wb is not None:
            wandb_table(wb, ladder_rows["energy"],
                        ("density_r2_within", "rel_err_median"))
            wb.summary.update({"floor_r2_within": mfl["r2_within"],
                               "floor_mse": mfl["mse"],
                               "floor_density_r2_within": mfl["density_r2_within"],
                               "floor_rel_err_median": mfl["rel_err_median"]})
            wb.finish()
        del Xfloor, Xgi, Xbi, Xmi

    # ================= INTERFACE (per-edge target) =================
    if args.only in (None, "interface"):
        wb = wandb_init("edge_dissip")
        De = np.asarray(c.edge_dissip)
        n_zero = int((De <= 0).sum())
        assert n_zero == 0, f"expected 0 zero interface values, found {n_zero}"
        fit_emask = (train | val)[c.edge_rep_idx()]
        test_emask = test[c.edge_rep_idx()]
        yi = np.log(De)
        yi_test = yi[test_emask]
        etest_sizes = np.asarray(c.nedges)[test].astype(np.int64)
        ladder_rows["interface"] = []

        def iface_record(tag, k, pred, diag=False):
            m = full_metrics(yi_test, pred, etest_sizes)
            m["exp_rmse_typical_factor"] = float(np.exp(np.sqrt(m["mse"])))
            ladder_rows["interface"].append((tag, k, m))
            print(f"  {tag:18s} k={k:2d}  R2={m['r2_pooled']:.4f} "
                  f"within={m['r2_within']:.4f} MSE={m['mse']:.4f} "
                  f"MAE={m['mae']:.4f} exp(RMSE)={m['exp_rmse_typical_factor']:.3f}")
            if diag:
                resid = yi_test - pred
                evr = linegraph_vs_random_corr(c, resid, test)
                m["corr_adjacent"], m["corr_random"] = (
                    evr["corr_adjacent"], evr["corr_random"])
                print(f"    diag[interface_{tag}]: adjacent={evr['corr_adjacent']:+.3f} "
                      f"random={evr['corr_random']:+.3f}")
                png = scatter_plot(yi_test, pred, f"3D interface {tag} (held-out)",
                                   RESULTS / f"scatter_interface_{tag.replace(' ', '_')}.png")
                save_preds(yi_test, pred,
                           RESULTS / f"preds_interface_{tag.replace(' ', '_')}.npy")
                if wb is not None:
                    import wandb
                    wb.log({f"diag/{tag}/corr_adjacent": evr["corr_adjacent"],
                            f"diag/{tag}/corr_random": evr["corr_random"],
                            f"scatter/interface_{tag}": wandb.Image(str(png))})
            return pred, m

        iface_record("0 test-mean", 0, np.full_like(yi_test, yi_test.mean()))
        # theory-pinned: slopes forced to 1, only the offset fitted.
        # Reference conductivity for the screening factor = Haar-average
        # along any fixed direction, k̄ = k_a + (k_c−k_a)/3 = (2k_a+k_c)/3.
        theory = interface_theory_col_3d(c)
        offset = float(np.mean(yi[fit_emask] - theory[fit_emask]))
        kbar = (2 * K_A + K_C) / 3
        ref = float(np.log(0.5 * kbar**2 / KAPITZA_C))
        _, m = iface_record("theory-pinned", 1, theory[test_emask] + offset)
        print(f"    fitted offset {offset:+.4f} vs ln(½k̄²/C) = {ref:+.4f} "
              f"(screening factor {np.exp(offset - ref):.3f}; k̄ = {kbar:.0f})")
        m["offset"], m["screening_factor"] = offset, float(np.exp(offset - ref))

        Xi, inames = interface_base_features_3d(c, geo)
        for gname, k in INTERFACE_GROUPS_3D:
            ols = StandardizedOLS().fit(Xi[:, :k], yi, fit_emask)
            pred = ols.predict(Xi[:, :k], test_emask)
            iface_record(gname, k, pred)
            if gname == "+misorientation":
                named = dict(zip(inames[:k], np.round(ols.coef_[:-1], 5)))
                sel = ("log knn_i+log knn_j", "|Δ(c.n̂)²|", "cc2", "dis")
                print(f"    coefs: { {n: named[n] for n in sel} }")
        Xsq, _ = with_squares(Xi, inames)
        ols = StandardizedOLS().fit(Xsq, yi, fit_emask)
        pred = ols.predict(Xsq, test_emask)
        _, mifl = iface_record("floor +squares", Xsq.shape[1], pred, diag=True)
        if wb is not None:
            wandb_table(wb, ladder_rows["interface"], ("exp_rmse_typical_factor",))
            wb.summary.update({"floor_mse": mifl["mse"],
                               "floor_r2_within": mifl["r2_within"],
                               "floor_exp_rmse": mifl["exp_rmse_typical_factor"]})
            wb.finish()
        del Xsq, Xi

    # persist ladder tables (merge under --only)
    out_path = RESULTS / "stage1_ladders.json"
    tables = {}
    if args.only and out_path.exists():
        tables = json.load(open(out_path))
    tables.update({
        t: [{"row": n, "k": k, **m} for n, k, m in rows]
        for t, rows in ladder_rows.items() if rows
    })
    with open(out_path, "w") as f:
        json.dump(tables, f, indent=2)
    print(f"\n3D STAGE 1 DONE [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
