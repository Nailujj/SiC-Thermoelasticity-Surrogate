"""Results galleries: one held-out specimen per dataset, the three targets as
rows and true / predicted / error as columns. Predictions are those of the
exactly symmetric model of each dataset: the parity GNN in 2D, the
equivariant GNN in 3D.

2D: realization 9361 (the specimen of Fig. 1), exact FEM mesh.
3D: realization 8803 (225 grains, test set), exact grain polyhedra; the
    interface row pulls the grains apart so the boundaries are visible. The
    interior is covered by the parity plots and the interactive supplement.

Run from the repo root:  .venv/bin/python paper/fig_gallery.py
Writes paper/figs/fig_gallery2d.{pdf,png} and paper/figs/fig_gallery3d.{pdf,png}
(both in the supplement; the main-text interface figure is fig_results_interface.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from figstyle import *  # noqa: E402,F401
import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

import fig_overview as fo  # noqa: E402
import plot_sample_3d as p3  # noqa: E402
from poly import data as dataio  # noqa: E402
from poly import data3d  # noqa: E402

R2D, R3D = 9361, 8803
RES2, RES3 = ROOT / "results" / "cubic", ROOT / "results" / "3d"
RUNS2 = {"dissip": "dissip-mpnn-h128-l5-parity", "interface": "interface-mpnn-h128-l5-parity",
         "energy": "energy-mpnn-h128-l5-canon-parity"}   # the parity GNN
RUNS3 = {"dissip": "3d-dissip-e3nnv3-l5", "interface": "3d-edge_dissip-e3nnv3-l5",
         "energy": "3d-energy-e3nnv3-l5"}   # the equivariant GNN
SKIN = "#f3f1ec"
FIELD = plt.get_cmap("viridis")
ERR = LinearSegmentedColormap.from_list("err", ["#2e6db4", "#f7f6f2", "#c0392b"])
ROW_LABEL = {"dissip": r"$\log_{10}\Phi_i$", "interface": r"$\log_{10}\Pi_{ij}$",
             "energy": r"$\Psi_i/|\Omega_i|$  [J/m$^3$]"}
LOG10 = 1.0 / np.log(10.0)


def slices(c, r):
    """Node and edge index ranges of realization r in the flat test ordering."""
    _, _, test = dataio.make_split(c.Nr)
    ids = np.flatnonzero(test)
    pos = int(np.searchsorted(ids, r))
    assert ids[pos] == r, f"realization {r} is not in the test set"
    ng, ne = np.asarray(c.ngrains, dtype=np.int64), np.asarray(c.nedges, dtype=np.int64)
    n0 = int(ng[ids[:pos]].sum())
    e0 = int(ne[ids[:pos]].sum())
    return (n0, n0 + int(ng[r])), (e0, e0 + int(ne[r]))


def fields(c, res, runs, r, size):
    """(true, pred) per target, in display units: log10 for the thermal targets,
    energy density for the energy."""
    (n0, n1), (e0, e1) = slices(c, r)
    out = {}
    for t, run in runs.items():
        a = np.load(res / f"preds_{run}.npy")
        a = a[e0:e1] if t == "interface" else a[n0:n1]
        y, yh = a[:, 0], a[:, 1]
        if t == "energy":
            y, yh = y / size, yh / size
        else:
            y, yh = y * LOG10, yh * LOG10
        out[t] = (y, yh)
    return out


def norms(y, yh):
    lo, hi = np.percentile(np.r_[y, yh], [2, 98])
    e = yh - y
    lim = float(np.percentile(np.abs(e), 98))
    return Normalize(lo, hi), TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)


def cbar(fig, rect, cmap, norm, label):
    cax = fig.add_axes(rect)
    cb = plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                      orientation="horizontal")
    cb.ax.tick_params(labelsize=6.3, length=2, pad=1.5, colors=INK2)
    cb.outline.set_visible(False)
    cb.locator = matplotlib.ticker.MaxNLocator(4)
    cb.update_ticks()
    cax.set_title(label, fontsize=6.6, color=INK2, pad=2)


def gradient_arrow(ax, g, L=10.0):
    """Direction of the applied temperature gradient, top-right corner."""
    d = np.asarray(g, float)
    d = d / np.linalg.norm(d)
    c = np.array([0.84 * L, 0.84 * L])
    ax.add_patch(Circle(c, 0.105 * L, fc=(1, 1, 1, 0.88), ec="none", zorder=15))
    fo.arrow(ax, c - 0.07 * L * d, c + 0.07 * L * d, color=INK, lw=0.9, ms=7, zorder=16)
    perp = np.array([-d[1], d[0]])
    lab = c + 0.055 * L * perp
    ax.text(lab[0], lab[1], r"$\mathbf{g}$", ha="center", va="center", fontsize=7.5,
            color=INK, zorder=17)


# ---------------------------------------------------------------- 2D
def gallery2d(targets=TARGETS, name="fig_gallery2d"):
    """Rows = targets (three rows by default; a single-row variant is supported)."""
    sp = fo.Spec2D()
    c = dataio.load_cache()
    F = fields(c, RES2, RUNS2, R2D, sp.area)
    g = np.asarray(c.inputs[R2D])[4:6]
    W = 7.2
    pw = 0.27
    xs = [0.07, 0.37, 0.67]
    if len(targets) == 3:
        H = 8.0
        ys = [0.715, 0.385, 0.055]
    else:
        H = 2.8
        ys = [0.17]
    ph = pw * W / H
    fig = plt.figure(figsize=(W, H))
    for row, t in enumerate(targets):
        y, yh = F[t]
        nf, ne = norms(y, yh)
        for col, (vals, nm, cmap) in enumerate([(y, nf, FIELD), (yh, nf, FIELD), (yh - y, ne, ERR)]):
            ax = fig.add_axes([xs[col], ys[row], pw, ph])
            if t == "interface":
                cols = cmap(nm(vals))
                segs, segcols = [], []
                for k, (a, b) in enumerate(sp.edges):
                    poly = sp.iface[(min(a, b), max(a, b))]
                    segs.extend(list(poly))
                    segcols.extend([cols[k]] * len(poly))
                skin = np.tile(matplotlib.colors.to_rgba(SKIN), (len(sp.tri_xy), 1))
                ax.add_collection(PolyCollection(sp.tri_xy, facecolors=skin, edgecolors=skin, lw=0.15))
                ax.add_collection(LineCollection(segs, colors=segcols, lw=1.3))
            else:
                face = cmap(nm(vals))[sp.tri_mat]
                sp.fill(ax, face, bound_lw=0.3)
            sp.frame(ax)
            if t != "energy":
                gradient_arrow(ax, g, sp.L)
            if row == 0:
                ax.set_title(["FEM", "surrogate", "error (surrogate − FEM)"][col], pad=4)
        fig.text(0.012, ys[row] + ph / 2, ROW_LABEL[t], rotation=90, ha="left", va="center",
                 fontsize=8.5)
        cbar(fig, [xs[0] + 0.03, ys[row] - 0.03 * 8.0 / H, pw * 1.9, 0.011 * 8.0 / H], FIELD, nf, "")
        cbar(fig, [xs[2] + 0.03, ys[row] - 0.03 * 8.0 / H, pw - 0.06, 0.011 * 8.0 / H], ERR, ne, "")
    for ext in ("pdf", "png"):
        fig.savefig(HERE / "figs" / f"{name}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- 3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402


def gallery3d():
    c = data3d.load_cache_3d()
    s = p3.load_sample(R3D)
    tri, owner, centroid = p3.grain_facets(s)
    partner = p3.facet_partner(tri, owner)
    L = p3.DOMAIN * 1e6
    tri = tri * 1e6
    cent = centroid[owner] * 1e6
    F = fields(c, RES3, RUNS3, R3D, s["volumes"])
    # facet -> edge index for the interface target
    ng = s["ngrains"]
    edges = np.sort(np.asarray(s["edges"]), axis=1)
    code = edges[:, 0].astype(np.int64) * ng + edges[:, 1]
    order = np.argsort(code)
    iface = partner >= 0
    lo = np.minimum(owner[iface], partner[iface]).astype(np.int64)
    hi = np.maximum(owner[iface], partner[iface])
    pos = np.searchsorted(code[order], lo * ng + hi)
    fidx = np.full(len(owner), -1, np.int64)
    at = np.flatnonzero(iface)
    ok = pos < len(order)
    hit = np.zeros(len(at), bool)
    hit[ok] = code[order][pos[ok]] == (lo * ng + hi)[ok]
    fidx[at[hit]] = order[pos[hit]]

    W, H = 7.2, 8.0
    fig = plt.figure(figsize=(W, H))
    pw = 0.27
    ph = pw * W / H
    xs = [0.07, 0.37, 0.67]
    ys = [0.715, 0.385, 0.055]
    for col, t in enumerate(["FEM", "surrogate", "error (surrogate − FEM)"]):
        fig.text(xs[col] + pw / 2, ys[0] + ph + 0.012, t, ha="center", va="bottom", fontsize=8.5)
    for row, t in enumerate(TARGETS):
        y, yh = F[t]
        nf, ne = norms(y, yh)
        for col, (vals, nm, cmap) in enumerate([(y, nf, FIELD), (yh, nf, FIELD), (yh - y, ne, ERR)]):
            ax = fig.add_axes([xs[col] - 0.02, ys[row] - 0.02, pw + 0.04, ph + 0.04], projection="3d")
            if t == "interface":
                cols = np.tile(matplotlib.colors.to_rgba(SKIN), (len(owner), 1))
                m = fidx >= 0
                cols[m] = cmap(nm(vals[fidx[m]]))
                tt = cent[:, None, :] + 0.80 * (tri - cent[:, None, :])
                poly = Poly3DCollection(tt, facecolors=cols, edgecolors="none")
            else:
                cols = cmap(nm(vals))[owner]
                poly = Poly3DCollection(tri, facecolors=cols, edgecolors=(1, 1, 1, 0.18),
                                        linewidths=0.08)
            poly.set_rasterized(True)
            ax.add_collection3d(poly)
            fo.cube_outline(ax, L, lw=0.3)
            fo.setup_3d(ax, L, zoom=1.05)
        fig.text(0.012, ys[row] + ph / 2, ROW_LABEL[t], rotation=90, ha="left", va="center",
                 fontsize=8.5)
        cbar(fig, [xs[0] + 0.03, ys[row] - 0.03, pw * 1.9, 0.011], FIELD, nf, "")
        cbar(fig, [xs[2] + 0.03, ys[row] - 0.03, pw - 0.06, 0.011], ERR, ne, "")
    for ext in ("pdf", "png"):
        fig.savefig(HERE / "figs" / f"fig_gallery3d.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    gallery2d()
    gallery3d()
    print("done")
