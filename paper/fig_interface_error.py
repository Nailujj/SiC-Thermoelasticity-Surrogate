"""Supplement figure: where the Kapitza surrogate errs.

(a) One held-out 2D specimen (realization 9361, the specimen of Fig. 1):
    FEM, parity-GNN prediction and their difference, boundaries coloured by
    log10 Pi_ij; the arrow marks the applied temperature gradient g.
(b) All held-out boundaries of both datasets: median absolute error of the
    exactly symmetric model (2D parity GNN, 3D equivariant GNN) against the
    angle between the boundary normal and g, with the interquartile band.
    90 degrees = boundary parallel to g = vanishing normal flux.

Run from the repo root:  .venv/bin/python paper/fig_interface_error.py
Writes paper/figs/fig_interface_error.{pdf,png}.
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

import fig_gallery as G  # noqa: E402
import fig_overview as fo  # noqa: E402
from poly import data as dataio  # noqa: E402
from poly import data3d  # noqa: E402

PREDS = {"2d": (G.RES2 / f"preds_{G.RUNS2['interface']}.npy", dataio, 2, "parity"),
         "3d": (G.RES3 / f"preds_{G.RUNS3['interface']}.npy", data3d, 3, "e3nn")}
NBINS = 12


def error_vs_angle(c, preds, mod, dim):
    """Quartiles of |log10 error| per bin of the angle between boundary normal and g,
    over all held-out boundaries."""
    _, _, test = mod.make_split(c.Nr)
    ids = np.flatnonzero(test)
    eo = np.asarray(c.edge_offsets)
    nv, inp = np.asarray(c.nvec), np.asarray(c.inputs)
    g = inp[:, -dim:]
    ghat = g / np.linalg.norm(g, axis=1, keepdims=True)
    a = np.load(preds)
    err = np.abs(a[:, 1] - a[:, 0]) * G.LOG10
    cos = np.concatenate([np.abs(nv[eo[r]:eo[r + 1]] @ ghat[r]) for r in ids])
    assert len(cos) == len(err)
    deg = np.degrees(np.arccos(np.clip(cos, 0.0, 1.0)))
    edges = np.linspace(0.0, 90.0, NBINS + 1)
    mid = 0.5 * (edges[1:] + edges[:-1])
    q = np.array([np.percentile(err[(deg >= lo) & (deg < hi)], [25, 50, 75])
                  for lo, hi in zip(edges[:-1], edges[1:])])
    return mid, q


def main():
    sp = fo.Spec2D()
    c2 = dataio.load_cache()
    c3 = data3d.load_cache_3d()
    y, yh = G.fields(c2, G.RES2, G.RUNS2, G.R2D, sp.area)["interface"]
    g = np.asarray(c2.inputs[G.R2D])[4:6]
    nf, ne = G.norms(y, yh)
    curves = {k: error_vs_angle(c2 if k == "2d" else c3, p, mod, dim)
              for k, (p, mod, dim, _) in PREDS.items()}

    W, H = 7.2, 2.55
    fig = plt.figure(figsize=(W, H))
    pw = 0.215
    ph = pw * W / H
    y0 = 0.19
    xs = [0.035, 0.265, 0.495]
    # ---- (a) fields
    for col, (vals, nm, cmap, title) in enumerate([
            (y, nf, G.FIELD, "FEM"), (yh, nf, G.FIELD, "Surrogate"),
            (yh - y, ne, G.ERR, "Error (surrogate − FEM)")]):
        ax = fig.add_axes([xs[col], y0, pw, ph])
        ax.grid(False)
        cols = cmap(nm(vals))
        segs, segcols = [], []
        for k, (a, b) in enumerate(sp.edges):
            poly = sp.iface[(min(a, b), max(a, b))]
            segs.extend(list(poly))
            segcols.extend([cols[k]] * len(poly))
        skin = np.tile(matplotlib.colors.to_rgba(G.SKIN), (len(sp.tri_xy), 1))
        ax.add_collection(PolyCollection(sp.tri_xy, facecolors=skin, edgecolors=skin, lw=0.15))
        ax.add_collection(LineCollection(segs, colors=segcols, lw=1.1))
        sp.frame(ax)
        G.gradient_arrow(ax, g, sp.L)
        ax.set_title(title, pad=4)
    fig.text(0.008, y0 + ph / 2, r"$\log_{10}\Pi_{ij}$", rotation=90, ha="left", va="center",
             fontsize=8.5)
    G.cbar(fig, [xs[0] + 0.03, y0 - 0.085, pw * 1.85, 0.03], G.FIELD, nf, "")
    G.cbar(fig, [xs[2] + 0.025, y0 - 0.085, pw - 0.05, 0.03], G.ERR, ne, "")
    # ---- (b) error against alignment
    ax = fig.add_axes([0.79, y0, 0.20, ph])
    for k, (_, _, _, arm) in PREDS.items():
        mid, q = curves[k]
        ax.fill_between(mid, q[:, 0], q[:, 2], color=ARM[arm], alpha=0.18, lw=0)
        ax.plot(mid, q[:, 1], color=ARM[arm], lw=1.2,
                label=f"{ARM_LABEL[arm]} ({k.upper()})")
    ax.set_xlabel(r"$\angle(\mathbf{n}_{ij},\mathbf{g})$ [°]", labelpad=1)
    ax.set_ylabel(r"$|\Delta\log_{10}\Pi_{ij}|$", labelpad=1)
    ax.set_xticks([0, 30, 60, 90])
    ax.set_xlim(0, 90)
    ax.set_ylim(0, 0.15)
    ax.set_yticks([0, 0.05, 0.10, 0.15])
    ax.tick_params(labelsize=7, length=2, pad=1.5)
    ax.legend(loc="upper left", fontsize=7, handlelength=1.2, borderaxespad=0.2)
    ax.set_title("All held-out boundaries", pad=4)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    for lab, x in (("(a)", xs[0]), ("(b)", 0.79 - 0.065)):
        fig.text(x, y0 + ph + 0.035, lab, ha="left", va="bottom", fontsize=9, fontweight="bold")
    for ext in ("pdf", "png"):
        fig.savefig(HERE / "figs" / f"fig_interface_error.{ext}", dpi=300, facecolor="white")


if __name__ == "__main__":
    main()
    print("done")
