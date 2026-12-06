#!/usr/bin/env python
"""STAGE 0 — verification.

Runs, in order:
  1. Cache verification gate (poly/data.py::verify_cache) — aborts on any failure.
  2. Split counts (the protocol (README)): 39,532 train / 9,886 test realizations,
     6,107,965 / 1,525,201 grains — checked against the fixed protocol.
  3. Dissipation ladder rows 0–3 (results/cubic/RESULTS.md) — must match reference to ~3 decimals.
  4. Energy mean-field + full-quadratic OLS + thermal-expansion slope check.

Exits nonzero if the gate fails or any guard-rail number is far off.
Pure CPU / numpy — no GPU, no wandb.

Usage: python scripts/stage0_verify.py [--cache PATH]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from poly import data as dataio
from poly.features import (
    StandardizedOLS,
    dissip_features,
    energy_features_meanfield,
    energy_features_quadratic,
    thermal_expansion_slope_check,
)
from poly.metrics import fmt_metrics, full_metrics

# Reference numbers (results/cubic/RESULTS.md ref rows): (r2_pooled, r2_within, mse, mae or None)
REF_DISSIP = {
    0: (0.0, 0.0, 2.4333, None),
    1: (0.9143, 0.7587, 0.2085, None),
    2: (0.9180, 0.7630, 0.1996, None),
    3: (0.9295, 0.7969, 0.1715, 0.3061),
}
REF_ENERGY = {
    "mean-field": (0.9953, 0.9836, 1.4244e-19, None),
    "quadratic": (0.9957, 0.9839, 1.3189e-19, None),
}
REF_ENERGY_GATED = True
REF_SLOPE = 1.0103  # (C11+2·C12)·α normalisation
# interface ladder rows 1-2 (results/cubic/RESULTS.md); offset vs ln(½κ²/C)
# is the parameter-free Kapitza check (the Kapitza mean-field law (poly/features/extended.py))
REF_INTERFACE = {
    "theory-pinned": (0.6245, 0.5251, 2.0096, None),
    "mean-field": (0.6741, 0.5926, 1.7440, None),
}
REF_IFACE_OFFSET = -10.4544
TOL_R2 = 5e-3
TOL_MSE_REL = 0.02  # 2% relative on MSE


def compare(tag: str, m: dict, ref: tuple, failures: list[str], gate: bool = True):
    r2, wr2, mse, mae = ref
    print(f"  {tag}: {fmt_metrics(m)}")
    print(
        f"    ref: R2={r2:.4f} withinR2={wr2:.4f} MSE={mse:.4g}"
        + (f" MAE={mae:.4f}" if mae is not None else "")
    )
    ok = (
        abs(m["r2_pooled"] - r2) < TOL_R2
        and abs(m["r2_within"] - wr2) < TOL_R2
        and abs(m["mse"] - mse) / mse < TOL_MSE_REL
        and (mae is None or abs(m["mae"] - mae) < 5e-3)
    )
    if not gate:
        print(f"    -> {'MATCH' if ok else 'MISMATCH'} (report-only, golden re-pin pending)")
        return
    print(f"    -> {'MATCH' if ok else 'MISMATCH'}")
    if not ok:
        failures.append(tag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(dataio.DEFAULT_CACHE))
    args = ap.parse_args()

    failures: list[str] = []
    t0 = time.time()

    print("== 1. Cache gate (poly.data.verify_cache) ==")
    c = dataio.load_cache(args.cache)
    gate = dataio.verify_cache(c)
    if gate:
        for msg in gate:
            print(f"  FAIL: {msg}")
        print("Cache gate failed — STOPPING (poly.data.verify_cache).")
        sys.exit(2)
    print(f"  all checks passed (Nr={c.Nr}, G={c.G}, E={c.E})  [{time.time()-t0:.0f}s]")
    mf = dataio.verify_mesh_features(c)
    if mf:
        print("  NOTE: mesh-derived arrays not available "
              "(stage 1+ requires them; build with polydata.py mesh-features):")
        for msg in mf:
            print(f"    - {msg}")
    else:
        print("  mesh-derived arrays present (verify_mesh_features passed)")

    print("== 2. Split (the protocol (README)) ==")
    train, val, test = dataio.make_split(c.Nr)
    ng = np.asarray(c.ngrains, dtype=np.int64)
    n_trainval, n_test = int((train | val).sum()), int(test.sum())
    g_trainval, g_test = int(ng[train | val].sum()), int(ng[test].sum())
    print(
        f"  realizations: train+val={n_trainval} (val={int(val.sum())}) test={n_test}"
    )
    print(f"  grains: train+val={g_trainval} test={g_test}")
    if (n_trainval, n_test) != (39_532, 9_886) or (g_trainval, g_test) != (
        6_107_965,
        1_525_201,
    ):
        print("  MISMATCH vs the protocol (README) — STOPPING.")
        sys.exit(2)
    print("  -> MATCH")

    fit_mask = dataio.grain_mask(c, train | val)  # OLS uses all non-test
    test_mask = dataio.grain_mask(c, test)
    test_sizes = dataio.subset_sizes(c, test)

    print("== 3. Dissipation ladder rows 0-3 (log space) ==")
    y = np.log(np.asarray(c.dissip))
    y_test = y[test_mask]
    # row 0: predict test mean
    m0 = full_metrics(y_test, np.full_like(y_test, y_test.mean()), test_sizes)
    compare("row0 test-mean", m0, REF_DISSIP[0], failures)
    for row in (1, 2, 3):
        X, names = dissip_features(c, row)
        ols = StandardizedOLS().fit(X, y, fit_mask)
        pred = ols.predict(X, test_mask)
        m = full_metrics(y_test, pred, test_sizes)
        compare(f"row{row} [{', '.join(names)}]", m, REF_DISSIP[row], failures)
        print(f"    coefs: {dict(zip(names, np.round(ols.coef_[:-1], 4)))}")

    print("== 4. Energy baselines (raw J) ==")
    ye = np.asarray(c.energy, dtype=np.float64)
    ye_test = ye[test_mask]
    for tag, builder in (
        ("mean-field", energy_features_meanfield),
        ("quadratic", energy_features_quadratic),
    ):
        X, names = builder(c)
        ols = StandardizedOLS().fit(X, ye, fit_mask)
        pred = ols.predict(X, test_mask)
        m = full_metrics(ye_test, pred, test_sizes)
        compare(f"energy {tag}", m, REF_ENERGY[tag], failures, gate=REF_ENERGY_GATED)

    ratio = thermal_expansion_slope_check(c, fit_mask)
    print(f"  thermal-expansion slope ratio: {ratio:.4f} (ref ≈ {REF_SLOPE})")
    if abs(ratio - REF_SLOPE) > 0.02:
        failures.append("slope-check")

    print("== 5. Interface baselines (per-edge, log space) ==")
    from poly.features import Geometry, interface_base_features, interface_theory_col

    De = np.asarray(c.edge_dissip)
    pos = De > 0
    if int((~pos).sum()) != 4:
        print(f"  FAIL: expected 4 zero interface values, found {int((~pos).sum())}")
        sys.exit(2)
    yi = np.log(np.where(pos, De, 1.0))
    fit_e = (train | val)[c.edge_rep_idx()] & pos
    test_e = test[c.edge_rep_idx()] & pos
    esizes = np.asarray(c.nedges)[test].astype(np.int64)
    theory = interface_theory_col(c)
    offset = float(np.mean(yi[fit_e] - theory[fit_e]))
    m = full_metrics(yi[test_e], theory[test_e] + offset, esizes)
    compare("interface theory-pinned", m, REF_INTERFACE["theory-pinned"], failures)
    print(f"    offset {offset:+.4f} (ref {REF_IFACE_OFFSET}; ln(½κ²/C) = {np.log(0.5*320**2/2.5e8):+.4f})")
    if abs(offset - REF_IFACE_OFFSET) > 0.02:
        failures.append("interface-offset")
    Xi = interface_base_features(c, Geometry(c))[0][:, :3]
    ols = StandardizedOLS().fit(Xi, yi, fit_e)
    m = full_metrics(yi[test_e], ols.predict(Xi, test_e), esizes)
    compare("interface mean-field", m, REF_INTERFACE["mean-field"], failures)

    dt = time.time() - t0
    if failures:
        print(f"\nSTAGE 0 FAILED ({len(failures)} mismatches: {failures}) [{dt:.0f}s]")
        sys.exit(1)
    print(f"\nSTAGE 0 PASSED — foundation verified. [{dt:.0f}s]")


if __name__ == "__main__":
    main()
