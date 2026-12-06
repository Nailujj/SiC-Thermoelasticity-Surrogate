#!/usr/bin/env python
"""Microstructure gallery: true vs MPNN-predicted fields on held-out test
realizations, drawn on the EXACT solver geometry (grain polygons and
boundary segments read from the FEM meshes — the same readers as
plot_mesh.py) with the adjacency graph overlaid.

For each selected test realization one figure with three rows:
  row 1 — bulk dissipation, log10 D [W/m]:      true | predicted | error
  row 2 — interface dissipation, log10 D_ij:    true | predicted | error
           drawn ON the exact grain-boundary polylines, line width ∝
           shared-boundary length b_ij — the Kapitza flux cross-section is
           literally the stroke width
  row 3 — raw integrated energy [pJ]:           true | predicted | error
Global loading (ε, T, g) and per-realization metrics in the suptitle.

Color rules: sequential single-hue scales for all field panels (Blues for
bulk log-dissipation, Greens for interface log-dissipation, Purples for raw
energy; true and predicted share one scale per row); error panels are
diverging RdBu_r with a white midpoint at 0 (sign = over-/under-prediction).

Realizations are picked deterministically (5% / 50% / 99% grain-count
quantiles of the test set). Usage:
  python scripts/plot_test_graphs.py [--cache PATH] [--meshes PATH] [--no-wandb]
Writes results/cubic/gallery_r<ID>.png and logs them to one wandb run.
"""

from __future__ import annotations

import argparse
import gzip
import os
import shutil
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA_DIR = ROOT / "data"
MESHGEN = DATA_DIR / "meshgen"
sys.path.insert(0, str(MESHGEN))
# meshgen's convert_msh_to_yaml shells out to bare "python3"; make sure that
# resolves to this interpreter (which has PyYAML).
os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ["PATH"]

import mesh_analysis  # noqa: E402
import summit_driver  # noqa: E402

from poly import data as dataio  # noqa: E402

RESULTS = ROOT / "results" / "cubic"


def load_mesh_geometry(meshes_dir: Path, r: int):
    """Exact geometry of realization r, in µm:
    tri_xy (T,3,2) element triangles, tri_mat (T,) 0-based grain of each,
    bounds (S,2,2) every grain-/domain-boundary segment (white overlay),
    iface {(i,j) 0-based, i<j: (S_ij,2,2)} the interface polyline per pair."""
    msh_gz = meshes_dir / f"{r // 1000:03d}" / f"r{r:06d}.msh.gz"
    if not msh_gz.exists():
        sys.exit(f"mesh not found: {msh_gz}")
    with tempfile.TemporaryDirectory() as td:
        msh = Path(td) / "poly.msh"
        with gzip.open(msh_gz, "rb") as fin, open(msh, "wb") as fout:
            shutil.copyfileobj(fin, fout)
        yaml_mesh = Path(td) / "poly.mesh.yaml"
        summit_driver.convert_msh_to_yaml(MESHGEN / "mesh_converters.py", msh, yaml_mesh)
        _, nodes, elems, n_regions = mesh_analysis.read_polycrystal_mesh(yaml_mesh)

    tris, mats = elems[:, :3], elems[:, 3]
    tri_xy = nodes[tris - 1] * 1e6
    tri_mat = mats - 1

    # classify element edges by owning grains (same walk as the mesh-features
    # build in data/polydata.py, which validated pairs == edges.csv)
    owners: dict[tuple[int, int], list] = {}
    for n1, n2, n3, mat in elems:
        for a, b in ((n1, n2), (n2, n3), (n1, n3)):
            key = (a, b) if a < b else (b, a)
            rec = owners.get(key)
            if rec is None:
                owners[key] = [mat, 0, 1]
            else:
                if rec[0] != mat and rec[1] == 0:
                    rec[1] = mat
                rec[2] += 1

    bounds = []
    iface: dict[tuple[int, int], list] = {}
    for (a, b), (m1, m2, cnt) in owners.items():
        seg = np.stack([nodes[a - 1], nodes[b - 1]]) * 1e6
        if m2:  # interface between two grains
            bounds.append(seg)
            i, j = sorted((m1 - 1, m2 - 1))
            iface.setdefault((i, j), []).append(seg)
        elif cnt == 1:  # domain boundary
            bounds.append(seg)
    iface = {k: np.stack(v) for k, v in iface.items()}
    return tri_xy, tri_mat, np.stack(bounds), iface, n_regions


def realization_slice_in_test(c, test_mask, r):
    """Index range of realization r inside the flat test-grain ordering."""
    test_ids = np.where(test_mask)[0]
    ng = np.asarray(c.ngrains, dtype=np.int64)
    pos = np.searchsorted(test_ids, r)
    assert test_ids[pos] == r, f"realization {r} not in test set"
    start = int(ng[test_ids[:pos]].sum())
    return start, start + int(ng[r])


def realization_edge_slice_in_test(c, test_mask, r):
    """Index range of realization r inside the flat test-EDGE ordering."""
    test_ids = np.where(test_mask)[0]
    ne = np.asarray(c.nedges, dtype=np.int64)
    pos = np.searchsorted(test_ids, r)
    assert test_ids[pos] == r, f"realization {r} not in test set"
    start = int(ne[test_ids[:pos]].sum())
    return start, start + int(ne[r])


def _frame(ax, title, lo, hi):
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_title(title, fontsize=9)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def panel(ax, tri_xy, tri_vals, bounds, edges_xy, cmap, norm, title, lo, hi):
    """Exact grain fill (element triangles carry their grain's value) with
    white grain boundaries and the adjacency graph overlaid."""
    # edgecolors="face" closes the antialiasing seams between triangles
    pc = PolyCollection(tri_xy, array=tri_vals, cmap=cmap, norm=norm,
                        edgecolors="face", linewidths=0.3)
    ax.add_collection(pc)
    ax.add_collection(LineCollection(bounds, colors="white", linewidths=0.5))
    ax.add_collection(LineCollection(edges_xy, colors="0.25", linewidths=0.35,
                                     alpha=0.35))
    _frame(ax, title, lo, hi)
    return pc


def edge_panel(ax, tri_xy, segs, vals, widths, cmap, norm, title, lo, hi):
    """Neutral cells with the exact boundary polylines carrying the field:
    color = value, stroke width ∝ shared-boundary length."""
    pc = PolyCollection(tri_xy, facecolors="0.95", edgecolors="face",
                        linewidths=0.3)
    ax.add_collection(pc)
    lc = LineCollection(segs, array=np.asarray(vals), cmap=cmap, norm=norm,
                        linewidths=widths, capstyle="round")
    ax.add_collection(lc)
    _frame(ax, title, lo, hi)
    return lc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(dataio.DEFAULT_CACHE))
    ap.add_argument("--meshes", type=Path, default=DATA_DIR / "meshes" / "meshes",
                    help="mesh shard root (default: the dataset symlink)")
    ap.add_argument("--no-wandb", action="store_true")
    args = ap.parse_args()

    c = dataio.load_cache(args.cache)
    _, _, test = dataio.make_split(c.Nr)
    ng = np.asarray(c.ngrains)
    test_ids = np.where(test)[0]

    # pick small / median / large test realizations (deterministic)
    order = np.argsort(ng[test_ids])
    picks = [test_ids[order[int(len(order) * q)]] for q in (0.08, 0.6, 0.89)]

    pd = np.load(RESULTS / "preds_dissip-mpnn-h128-l5.npy")     # log D
    pe = np.load(RESULTS / "preds_energy-mpnn-h128-l5.npy")     # raw J
    pi = np.load(RESULTS / "preds_interface-mpnn-h128-l5.npy")  # log D_ij

    xy = np.asarray(c.xy)
    inputs = np.asarray(c.inputs)
    node_off = np.asarray(c.node_offsets)
    edge_off = np.asarray(c.edge_offsets)
    edges = np.asarray(c.edges)
    blen = np.asarray(c.blen)
    extent = float(c.manifest["domain_extent_m"])

    out_paths = []
    for r in picks:
        n0, n1 = node_off[r], node_off[r + 1]
        t0, t1 = realization_slice_in_test(c, test, r)
        te0, te1 = realization_edge_slice_in_test(c, test, r)
        pts = xy[n0:n1] * 1e6  # µm
        lo, hi = 0.0, extent * 1e6
        tri_xy, tri_mat, bounds, iface, n_regions = load_mesh_geometry(args.meshes, r)
        assert n_regions == n1 - n0, f"r{r}: mesh grains != cache grains"
        e = edges[edge_off[r]: edge_off[r + 1]]
        edges_xy = np.stack([pts[e[:, 0]], pts[e[:, 1]]], axis=1)

        # dissipation in log10 for readability
        d_true = pd[t0:t1, 0] / np.log(10)
        d_pred = pd[t0:t1, 1] / np.log(10)

        # interface dissipation per edge (log10), on the exact boundary
        # polylines; every cache edge has one (adjacency IS the mesh)
        i_true = pi[te0:te1, 0] / np.log(10)
        i_pred = pi[te0:te1, 1] / np.log(10)
        b = blen[edge_off[r]: edge_off[r + 1]]
        w_edge = 0.8 + 2.8 * b / b.max()
        segs, seg_edge = [], []
        for k, (a_, b_) in enumerate(e):
            s = iface[(int(min(a_, b_)), int(max(a_, b_)))]
            segs.extend(s)
            seg_edge.extend([k] * len(s))
        seg_edge = np.asarray(seg_edge)

        # raw integrated energy per grain, in pJ for readable ticks
        E_true = pe[t0:t1, 0] * 1e12
        E_pred = pe[t0:t1, 1] * 1e12

        exx, exy, eyy, T, g1, g2 = inputs[r]
        fig, axes = plt.subplots(3, 3, figsize=(12, 12.8), dpi=150,
                                 layout="constrained")

        dn = matplotlib.colors.Normalize(d_true.min(), d_true.max())
        de = d_pred - d_true
        dev = float(np.abs(de).max())
        den = matplotlib.colors.TwoSlopeNorm(0.0, -dev, dev)
        p1 = panel(axes[0, 0], tri_xy, d_true[tri_mat], bounds, edges_xy,
                   "Blues", dn, "dissipation — true", lo, hi)
        panel(axes[0, 1], tri_xy, d_pred[tri_mat], bounds, edges_xy,
              "Blues", dn, "dissipation — MPNN", lo, hi)
        p2 = panel(axes[0, 2], tri_xy, de[tri_mat], bounds, edges_xy,
                   "RdBu_r", den, "error (pred − true)", lo, hi)
        fig.colorbar(p1, ax=list(axes[0, :2]), location="bottom", shrink=0.5,
                     aspect=40, pad=0.03, label="log₁₀ D [W/m]")
        fig.colorbar(p2, ax=axes[0, 2], location="bottom", shrink=0.9,
                     aspect=25, pad=0.03, label="Δlog₁₀ D")

        # row 2: interface dissipation ON the exact grain boundaries
        # (true+pred share one scale; stroke width ∝ boundary length b_ij)
        bothi = np.concatenate([i_true, i_pred])
        inorm = matplotlib.colors.Normalize(bothi.min(), bothi.max())
        ie = i_pred - i_true
        iev = float(np.abs(ie).max())
        ien = matplotlib.colors.TwoSlopeNorm(0.0, -iev, iev)
        p3 = edge_panel(axes[1, 0], tri_xy, segs, i_true[seg_edge],
                        w_edge[seg_edge], "Greens", inorm,
                        "interface dissipation — true (width ∝ b)", lo, hi)
        edge_panel(axes[1, 1], tri_xy, segs, i_pred[seg_edge],
                   w_edge[seg_edge], "Greens", inorm,
                   "interface dissipation — EdgeMPNN", lo, hi)
        p4 = edge_panel(axes[1, 2], tri_xy, segs, ie[seg_edge],
                        w_edge[seg_edge], "RdBu_r", ien,
                        "error (pred − true)", lo, hi)
        fig.colorbar(p3, ax=list(axes[1, :2]), location="bottom", shrink=0.5,
                     aspect=40, pad=0.03, label="log₁₀ D_ij [W/m]")
        fig.colorbar(p4, ax=axes[1, 2], location="bottom", shrink=0.9,
                     aspect=25, pad=0.03, label="Δlog₁₀ D_ij")

        # row 3: raw integrated energy per grain (extensive — note that big
        # cells carry more energy simply by area)
        bothE = np.concatenate([E_true, E_pred])
        En = matplotlib.colors.Normalize(bothE.min(), bothE.max())
        Ee = E_pred - E_true
        Eev = float(np.abs(Ee).max())
        Een = matplotlib.colors.TwoSlopeNorm(0.0, -Eev, Eev)
        p5 = panel(axes[2, 0], tri_xy, E_true[tri_mat], bounds, edges_xy,
                   "Purples", En, "energy — true", lo, hi)
        panel(axes[2, 1], tri_xy, E_pred[tri_mat], bounds, edges_xy,
              "Purples", En, "energy — MPNN", lo, hi)
        p6 = panel(axes[2, 2], tri_xy, Ee[tri_mat], bounds, edges_xy,
                   "RdBu_r", Een, "error (pred − true)", lo, hi)
        fig.colorbar(p5, ax=list(axes[2, :2]), location="bottom", shrink=0.5,
                     aspect=40, pad=0.03, label="E [pJ]")
        fig.colorbar(p6, ax=axes[2, 2], location="bottom", shrink=0.9,
                     aspect=25, pad=0.03, label="ΔE [pJ]")

        d_mae = float(np.abs(pd[t0:t1, 1] - pd[t0:t1, 0]).mean())
        i_mae = float(np.abs(pi[te0:te1, 1] - pi[te0:te1, 0]).mean())
        e_rel = float(np.abs(pe[t0:t1, 1] - pe[t0:t1, 0]).mean()
                      / np.abs(pe[t0:t1, 0]).mean())
        fig.suptitle(
            f"test realization {r}  ({ng[r]} grains, domain {hi:.1f} µm)\n"
            f"ε = ({exx:+.2e}, {exy:+.2e}, {eyy:+.2e}),  T = {T:.1f} K,  "
            f"g = ({g1:+.2e}, {g2:+.2e}) K/m\n"
            f"dissip MAE(ln) {d_mae:.3f}   |   interface MAE(ln) {i_mae:.3f}"
            f"   |   energy mean rel. err {e_rel:.3f}",
            fontsize=10,
        )
        out = RESULTS / f"gallery_r{r}.png"
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        out_paths.append(out)
        print(f"wrote {out}")

    if not args.no_wandb:
        import wandb

        run = wandb.init(
            project=os.environ.get("WANDB_PROJECT", "sic-polycrystal-surrogate"),
            name="microstructure-gallery",
            config={"realizations": [int(r) for r in picks]},
        )
        for p in out_paths:
            run.log({f"gallery/{p.stem}": wandb.Image(str(p))})
        run.finish()


if __name__ == "__main__":
    main()
