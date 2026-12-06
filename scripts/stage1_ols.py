#!/usr/bin/env python
"""STAGE 1 — OLS ladders for both targets.

Dissipation (log space): row-3 set → group-by-group extension (alignment,
perimeter/flux proxies, neighbour size, centroid distances, boundary
geometry, 2-hop) → 60-feature floor (+squares). Energy (raw J): size only →
loading only → mean-field → full quadratic → +cos4θ interaction → +geometry
×loading → +boundary×loading → floor +edge-misorientation aggregates.
Interface (per-edge, log space; the Kapitza mean-field law (poly/features/extended.py)): theory-pinned Kapitza
mean-field → free slopes → endpoint size → misorientation (null test) →
endpoint context → 28-feature floor (+squares).

Every ladder row gets the the protocol (README) metric set; the floors (and key reference rows) get the
full diagnostic block: edge-vs-random residual correlation, between/within
decomposition, scatter PNG, saved (actual, predicted) .npy. One wandb run
per target ladder (online, project sic-polycrystal-surrogate).

Pure CPU / numpy. Usage:
  python scripts/stage1_ols.py [--cache PATH] [--no-wandb]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from poly import data as dataio
from poly.features import (
    StandardizedOLS,
    energy_features_meanfield,
    energy_features_quadratic,
)
from poly.diagnostics import (
    edge_vs_random_corr,
    linegraph_vs_random_corr,
    save_preds,
    scatter_plot,
)
from poly.features import (
    DISSIP_GROUPS,
    INTERFACE_GROUPS,
    Geometry,
    dissip_base_features,
    energy_aniso_cols,
    energy_boundary_gfeats,
    energy_geometric_gfeats,
    energy_loading_cols,
    energy_mis_aggregates,
    interact,
    interface_base_features,
    interface_theory_col,
    with_squares,
)
from poly.metrics import full_metrics, realization_means

RESULTS = ROOT / "results" / "cubic"
WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "sic-polycrystal-surrogate")


def fit_eval(X, y, fit_mask, test_mask, test_sizes):
    ols = StandardizedOLS().fit(X, y, fit_mask)
    pred = ols.predict(X, test_mask)
    m = full_metrics(y[test_mask], pred, test_sizes)
    return ols, pred, m


def run_diagnostics(c, tag, y_test, pred, test_real_mask, wb=None):
    resid = y_test - pred
    evr = edge_vs_random_corr(c, resid, test_real_mask)
    png = scatter_plot(
        y_test, pred, f"{tag} (held-out)", RESULTS / f"scatter_{tag}.png"
    )
    save_preds(y_test, pred, RESULTS / f"preds_{tag}.npy")
    print(
        f"    diag[{tag}]: adjacent={evr['corr_adjacent']:+.3f} "
        f"random={evr['corr_random']:+.3f}"
    )
    if wb is not None:
        import wandb

        wb.log(
            {
                f"diag/{tag}/corr_adjacent": evr["corr_adjacent"],
                f"diag/{tag}/corr_random": evr["corr_random"],
                f"scatter/{tag}": wandb.Image(str(png)),
            }
        )
    return evr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(dataio.DEFAULT_CACHE))
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--only", choices=["dissip", "energy", "interface"],
                    help="run a single ladder; its rows are merged into the "
                         "existing stage1_ladders.json instead of replacing it")
    args = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    t0 = time.time()
    c = dataio.load_cache(args.cache)
    train, val, test = dataio.make_split(c.Nr)
    fit_mask = dataio.grain_mask(c, train | val)
    test_mask = dataio.grain_mask(c, test)
    test_sizes = dataio.subset_sizes(c, test)

    mf_fails = dataio.verify_mesh_features(c)
    if mf_fails:
        print("MESH-FEATURE GATE FAILED:")
        for f in mf_fails:
            print("  -", f)
        sys.exit(2)

    print("building shared geometry ...")
    geo = Geometry(c)
    print(f"  done [{time.time()-t0:.0f}s]")

    ladder_rows = {"dissip": [], "energy": []}

    # ================= DISSIPATION =================
    if args.only in (None, "dissip"):
        wb = None
        if not args.no_wandb:
            import wandb

            wb = wandb.init(
                project=WANDB_PROJECT,
                name="dissip-ols-ladder",
                config={"stage": 1, "target": "dissip", "protocol": "the protocol (README)"},
            )
        y = np.log(np.asarray(c.dissip))
        y_test = y[test_mask]

        Xbase, base_names = dissip_base_features(c, geo)
        print(f"dissip base features: {len(base_names)}")

        # row 0
        m0 = full_metrics(y_test, np.full_like(y_test, y_test.mean()), test_sizes)
        ladder_rows["dissip"].append(("0 test-mean", 0, m0))

        for gname, k in DISSIP_GROUPS:
            _, pred, m = fit_eval(Xbase[:, :k], y, fit_mask, test_mask, test_sizes)
            ladder_rows["dissip"].append((gname, k, m))
            print(f"  {gname:16s} k={k:2d}  R2={m['r2_pooled']:.4f} within={m['r2_within']:.4f} MSE={m['mse']:.4f} MAE={m['mae']:.4f}")

        # squares of the full base set = the 60-feature floor
        Xsq, _ = with_squares(Xbase, base_names)
        _, pred, m = fit_eval(Xsq, y, fit_mask, test_mask, test_sizes)
        m_floor = m
        ladder_rows["dissip"].append(("floor +squares", Xsq.shape[1], m))
        print(f"  {'floor +squares':16s} k={Xsq.shape[1]:2d}  R2={m['r2_pooled']:.4f} within={m['r2_within']:.4f} MSE={m['mse']:.4f} MAE={m['mae']:.4f}")
        run_diagnostics(c, "dissip_floor", y_test, pred, test, wb)
        del Xsq

        if wb is not None:
            import wandb

            tbl = wandb.Table(
                columns=["row", "k", "r2_pooled", "r2_within", "mse", "mae"],
                data=[
                    (n, k, m["r2_pooled"], m["r2_within"], m["mse"], m["mae"])
                    for n, k, m in ladder_rows["dissip"]
                ],
            )
            wb.log({"ladder": tbl})
            wb.summary.update(
                {"floor_mse": m_floor["mse"], "floor_r2_within": m_floor["r2_within"]}
            )
            wb.finish()

    # ================= ENERGY =================
    if args.only in (None, "energy"):
        wb = None
        if not args.no_wandb:
            import wandb

            wb = wandb.init(
                project=WANDB_PROJECT,
                name="energy-ols-ladder",
                config={"stage": 1, "target": "energy", "protocol": "the protocol (README)"},
            )
        ye = np.asarray(c.energy, dtype=np.float64)
        ye_test = ye[test_mask]
        area_test = np.asarray(c.area, dtype=np.float64)[test_mask]

        def energy_record(tag, k, pred, diag=False):
            m = full_metrics(ye_test, pred, test_sizes)
            # secondary view: energy density
            md = full_metrics(ye_test / area_test, pred / area_test, test_sizes)
            # relative error vs per-realization energy scale
            scale = realization_means(np.abs(ye_test), test_sizes)
            rel = realization_means(np.abs(ye_test - pred), test_sizes) / scale
            m["rel_err_median"] = float(np.median(rel))
            m["density_r2_within"] = md["r2_within"]
            ladder_rows["energy"].append((tag, k, m))
            print(
                f"  {tag:24s} k={k:3d}  R2={m['r2_pooled']:.4f} within={m['r2_within']:.4f} "
                f"MSE={m['mse']:.4e} MAE={m['mae']:.3e} densW={md['r2_within']:.4f} rel={m['rel_err_median']:.4f}"
            )
            if diag:
                # established energy diagnostic is on DENSITY residuals (the protocol (README))
                run_diagnostics(
                    c, f"energy_{tag.replace(' ', '_')}", ye_test / area_test,
                    pred / area_test, test, wb,
                )
            return pred, m

        def energy_row(tag, X, diag=False):
            _, pred, _ = fit_eval(X, ye, fit_mask, test_mask, test_sizes)
            return energy_record(tag, X.shape[1], pred, diag)

        area = np.asarray(c.area, dtype=np.float64)
        ch = energy_loading_cols(c)

        # row 0: predict the test mean
        energy_record("0 test-mean", 0, np.full_like(ye_test, ye_test.mean()))
        # size only / loading only
        energy_row("size-only", area[:, None])
        Xload = np.stack([ch["exx"], ch["exy"], ch["eyy"], ch["T"], ch["tr"], ch["mag2"]], axis=1)
        energy_row("loading-only", Xload)

        Xmf, _ = energy_features_meanfield(c)
        energy_row("mean-field", Xmf, diag=True)  # ref diag: +0.212 vs +0.033 (density)
        Xq, _ = energy_features_quadratic(c)
        energy_row("quadratic", Xq)

        Xan, _ = energy_aniso_cols(c)
        energy_row("+cos4θ×dev", np.concatenate([Xq, Xan], axis=1))

        Gg, g_names = energy_geometric_gfeats(c, geo)
        channels = {"A": area, "A·T·tr": Xmf[:, 0], "A·|ε|²": Xmf[:, 1]}
        Xgi, _ = interact(Gg, g_names, channels)
        energy_row("+geometry×loading", np.concatenate([Xq, Xan, Xgi], axis=1))

        Gb, gb_names = energy_boundary_gfeats(c, geo)
        Xbi, _ = interact(Gb, gb_names, channels)
        energy_row("+bnd-len×loading", np.concatenate([Xq, Xan, Xgi, Xbi], axis=1))

        Mm, m_names = energy_mis_aggregates(c, geo)
        Xmi, _ = interact(Mm, m_names, channels)
        Xfloor = np.concatenate([Xq, Xan, Xgi, Xbi, Xmi], axis=1)
        _, mfl = energy_row("floor +edge-mis", Xfloor, diag=True)

        if wb is not None:
            import wandb

            tbl = wandb.Table(
                columns=["row", "k", "r2_pooled", "r2_within", "mse", "mae",
                         "density_r2_within", "rel_err_median"],
                data=[
                    (n, k, m["r2_pooled"], m["r2_within"], m["mse"], m["mae"],
                     m.get("density_r2_within", float("nan")),
                     m.get("rel_err_median", float("nan")))
                    for n, k, m in ladder_rows["energy"]
                ],
            )
            wb.log({"ladder": tbl})
            wb.summary.update(
                {"floor_r2_within": mfl["r2_within"], "floor_mse": mfl["mse"],
                 "floor_density_r2_within": mfl["density_r2_within"],
                 "floor_rel_err_median": mfl["rel_err_median"]}
            )
            wb.finish()

    # ================= INTERFACE (per-edge target) =================
    if args.only in (None, "interface"):
        wb = None
        if not args.no_wandb:
            import wandb

            wb = wandb.init(
                project=WANDB_PROJECT,
                name="interface-ols-ladder",
                config={"stage": 1, "target": "edge_dissip",
                        "protocol": "the protocol (README)", "physics": "the Kapitza mean-field law (poly/features/extended.py)"},
            )
        De = np.asarray(c.edge_dissip)
        pos = De > 0
        n_zero = int((~pos).sum())
        assert n_zero == 4, f"expected 4 zero interface values, found {n_zero}"
        fit_emask = (train | val)[c.edge_rep_idx()] & pos
        test_emask = test[c.edge_rep_idx()] & pos
        assert int((test[c.edge_rep_idx()] & ~pos).sum()) == 0, "zero edges in test"
        ye = np.log(np.where(pos, De, 1.0))
        ye_test = ye[test_emask]
        etest_sizes = np.asarray(c.nedges)[test].astype(np.int64)

        def iface_record(tag, k, pred, diag=False):
            m = full_metrics(ye_test, pred, etest_sizes)
            m["exp_rmse_typical_factor"] = float(np.exp(np.sqrt(m["mse"])))
            ladder_rows["interface"].append((tag, k, m))
            print(f"  {tag:18s} k={k:2d}  R2={m['r2_pooled']:.4f} within={m['r2_within']:.4f} "
                  f"MSE={m['mse']:.4f} MAE={m['mae']:.4f} exp(RMSE)={m['exp_rmse_typical_factor']:.3f}")
            if diag:
                resid = ye_test - pred
                evr = linegraph_vs_random_corr(c, resid, test)
                png = scatter_plot(ye_test, pred, f"interface_{tag} (held-out)",
                                   RESULTS / f"scatter_interface_{tag.replace(' ', '_')}.png")
                save_preds(ye_test, pred, RESULTS / f"preds_interface_{tag.replace(' ', '_')}.npy")
                m["corr_adjacent"], m["corr_random"] = evr["corr_adjacent"], evr["corr_random"]
                print(f"    diag[interface_{tag}]: line-graph adjacent={evr['corr_adjacent']:+.3f} "
                      f"random={evr['corr_random']:+.3f}")
                if wb is not None:
                    import wandb
                    wb.log({f"diag/{tag}/corr_adjacent": evr["corr_adjacent"],
                            f"diag/{tag}/corr_random": evr["corr_random"],
                            f"scatter/interface_{tag}": wandb.Image(str(png))})
            return m

        ladder_rows["interface"] = []
        # row 0: predict the test mean
        iface_record("0 test-mean", 0, np.full_like(ye_test, ye_test.mean()))
        # row 1: theory-pinned — slopes forced to 1, only the offset is fitted
        theory = interface_theory_col(c)
        offset = float(np.mean(ye[fit_emask] - theory[fit_emask]))
        iface_record("theory-pinned", 1, theory[test_emask] + offset)
        print(f"    fitted offset {offset:+.4f} vs ln(½κ²/C) = {np.log(0.5*320**2/2.5e8):+.4f} "
              f"(screening factor {np.exp(offset - np.log(0.5*320**2/2.5e8)):.3f}; the Kapitza mean-field law (poly/features/extended.py))")
        # rows 2-5: cumulative free-slope groups
        Xi, iface_names = interface_base_features(c, geo)
        for gname, k in INTERFACE_GROUPS:
            ols = StandardizedOLS().fit(Xi[:, :k], ye, fit_emask)
            pred = ols.predict(Xi[:, :k], test_emask)
            iface_record(gname, k, pred)
            if gname == "+misorientation":
                named = dict(zip(iface_names[:k], np.round(ols.coef_[:-1], 5)))
                print(f"    coefs: { {n: named[n] for n in ('cos4dθ', 'fold(dθ)')} }")
        # floor: + squares
        Xsq, _ = with_squares(Xi, iface_names)
        ols = StandardizedOLS().fit(Xsq, ye, fit_emask)
        pred = ols.predict(Xsq, test_emask)
        mifl = iface_record("floor +squares", Xsq.shape[1], pred, diag=True)
        del Xsq, Xi

        if wb is not None:
            import wandb

            tbl = wandb.Table(
                columns=["row", "k", "r2_pooled", "r2_within", "mse", "mae", "exp_rmse"],
                data=[(n, k, m["r2_pooled"], m["r2_within"], m["mse"], m["mae"],
                       m.get("exp_rmse_typical_factor"))
                      for n, k, m in ladder_rows["interface"]],
            )
            wb.log({"ladder": tbl})
            wb.summary.update(
                {"floor_mse": mifl["mse"], "floor_r2_within": mifl["r2_within"],
                 "floor_exp_rmse": mifl["exp_rmse_typical_factor"]}
            )
            wb.finish()

    # persist ladder tables for Stage 4 (merge under --only: untouched
    # ladders keep their existing rows)
    import json

    out_path = RESULTS / "stage1_ladders.json"
    tables = {}
    if args.only and out_path.exists():
        tables = json.load(open(out_path))
    tables.update(
        {
            t: [
                {"row": n, "k": k, **{kk: vv for kk, vv in m.items()}}
                for n, k, m in rows
            ]
            for t, rows in ladder_rows.items()
            if rows
        }
    )
    with open(out_path, "w") as f:
        json.dump(tables, f, indent=2)
    print(f"\nSTAGE 1 DONE [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
