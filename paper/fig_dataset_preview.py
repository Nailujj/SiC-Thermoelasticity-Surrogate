"""Dataset preview (Zenodo record and README): the finite-element fields of one
sample per dataset. Rows: 2D sample 9361, 3D sample 8803 (the gallery specimens).
Columns: grain dissipation, boundary dissipation, grain elastic energy.

Run from the repo root:  .venv/bin/python paper/fig_dataset_preview.py
Writes paper/figs/fig_dataset_preview.png.
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "scripts"), str(ROOT)]
import numpy as np, matplotlib
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import fig_gallery as g
from fig_gallery import fo, p3, dataio, data3d, FIELD, SKIN, LOG10, cbar, R2D, R3D

def fem_fields(c, r, size, escale=1e12):
    n0, n1 = int(c.node_offsets[r]), int(c.node_offsets[r + 1])
    e0, e1 = int(c.edge_offsets[r]), int(c.edge_offsets[r + 1])
    return {"dissip": np.log10(np.asarray(c.dissip[n0:n1])),
            "interface": np.log10(np.asarray(c.edge_dissip[e0:e1])),
            "energy": np.asarray(c.energy[n0:n1]) * escale}

TARGETS = ["dissip", "interface", "energy"]
COL = {"dissip": r"Grain dissipation $\log_{10}\Phi_i$",
       "interface": r"Boundary dissipation $\log_{10}\Pi_{ij}$",
       "energy": r"Grain elastic energy $\Psi_i$"}
W, H = 7.2, 5.4
fig = plt.figure(figsize=(W, H))
pw = 0.27; ph = pw * W / H
xs = [0.05, 0.37, 0.69]; ys = [0.55, 0.07]

# --- 2D
sp = fo.Spec2D(); c2 = dataio.load_cache()
F2 = fem_fields(c2, R2D, sp.area)
for col, t in enumerate(TARGETS):
    vals = F2[t]; nm = Normalize(*np.percentile(vals, [2, 98]))
    ax = fig.add_axes([xs[col], ys[0], pw, ph])
    if t == "interface":
        cols = FIELD(nm(vals)); segs, segcols = [], []
        for k, (a, b) in enumerate(sp.edges):
            poly = sp.iface[(min(a, b), max(a, b))]; segs.extend(list(poly)); segcols.extend([cols[k]] * len(poly))
        skin = np.tile(matplotlib.colors.to_rgba(SKIN), (len(sp.tri_xy), 1))
        ax.add_collection(PolyCollection(sp.tri_xy, facecolors=skin, edgecolors=skin, lw=0.15))
        ax.add_collection(LineCollection(segs, colors=segcols, lw=1.3))
    else:
        sp.fill(ax, FIELD(nm(vals))[sp.tri_mat], bound_lw=0.3)
    sp.frame(ax); ax.set_title(COL[t], fontsize=8, pad=4)
    cbar(fig, [xs[col] + 0.02, ys[0] - 0.035, pw - 0.04, 0.012], FIELD, nm, "pJ" if t == "energy" else "")
fig.text(0.012, ys[0] + ph / 2, f"2D cubic SiC\nSample {R2D}, {int(c2.ngrains[R2D])} grains", rotation=90, ha="left", va="center", fontsize=7.5)

# --- 3D
c3 = data3d.load_cache_3d(); s = p3.load_sample(R3D)
tri, owner, centroid = p3.grain_facets(s); partner = p3.facet_partner(tri, owner)
L = p3.DOMAIN * 1e6; tri = tri * 1e6; cent = centroid[owner] * 1e6
F3 = fem_fields(c3, R3D, s["volumes"], escale=1e15)
ng = s["ngrains"]; edges = np.sort(np.asarray(s["edges"]), axis=1)
code = edges[:, 0].astype(np.int64) * ng + edges[:, 1]; order = np.argsort(code)
iface = partner >= 0; lo = np.minimum(owner[iface], partner[iface]).astype(np.int64); hi = np.maximum(owner[iface], partner[iface])
pos = np.searchsorted(code[order], lo * ng + hi); fidx = np.full(len(owner), -1, np.int64); at = np.flatnonzero(iface)
ok = pos < len(order); hit = np.zeros(len(at), bool); hit[ok] = code[order][pos[ok]] == (lo * ng + hi)[ok]; fidx[at[hit]] = order[pos[hit]]
for col, t in enumerate(TARGETS):
    vals = F3[t]; nm = Normalize(*np.percentile(vals, [2, 98]))
    ax = fig.add_axes([xs[col] - 0.02, ys[1] - 0.02, pw + 0.04, ph + 0.04], projection="3d")
    if t == "interface":
        cols = np.tile(matplotlib.colors.to_rgba(SKIN), (len(owner), 1)); m = fidx >= 0; cols[m] = FIELD(nm(vals[fidx[m]]))
        poly = Poly3DCollection(cent[:, None, :] + 0.80 * (tri - cent[:, None, :]), facecolors=cols, edgecolors="none")
    else:
        poly = Poly3DCollection(tri, facecolors=FIELD(nm(vals))[owner], edgecolors=(1, 1, 1, 0.18), linewidths=0.08)
    poly.set_rasterized(True); ax.add_collection3d(poly); fo.cube_outline(ax, L, lw=0.3); fo.setup_3d(ax, L, zoom=1.05)
    cbar(fig, [xs[col] + 0.02, ys[1] - 0.035, pw - 0.04, 0.012], FIELD, nm, "fJ" if t == "energy" else "")
fig.text(0.012, ys[1] + ph / 2, f"3D hexagonal SiC\nSample {R3D}, {int(c3.ngrains[R3D])} grains", rotation=90, ha="left", va="center", fontsize=7.5)
out = HERE / "figs" / "fig_dataset_preview.png"
fig.savefig(out, dpi=200, facecolor="white"); print(out)
