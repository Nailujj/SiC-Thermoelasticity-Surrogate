"""Invariant frame on one real grain boundary of the 3D specimen.

Left:  laboratory frame -- the c-axis c_i of grain i read off against the
       fixed basis x, y, z (orthogonal projections = Cartesian components).
Middle/right: invariant frame -- the same c_i read off against the reference
       directions F_ij, {g, u_ij, n_ij} for the thermal targets and
       {u_ij, n_ij, u_ij x n_ij} for the elastic energy (orthogonal
       projections = the contractions that enter the features).
Rotating specimen and loading changes the left numbers and none of the right.

Grain pair: the pair of fig_overview (realization 16), geometry from
fig_frames3d.Pair3D. Rendering as in fig_overview (coloured polyhedra with the
facet mesh) plus flat Lambert shading; the boundary facets are green like n.

Run from the repo root:  .venv/bin/python paper/fig_invframe3d.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figstyle  # noqa: F401,E402  paper rcParams (STIX, sizes)
import matplotlib.pyplot as plt  # noqa: E402
import fig_frames3d as f3  # noqa: E402  grain-pair geometry + arrow colours

INK = "black"
C_G, C_U, C_N, C_C = f3.C_G, f3.C_U, f3.C_N, f3.C_C
C_LAB = "#4d4d4d"                                   # laboratory axes (lines)
C_IF = matplotlib.colors.to_rgb("#2a9f70")          # boundary facets, hue of n
C_X = "#9a6b1f"                                     # u x n

EL, AZ = 25.0, -80.0                                # c_i oblique, u and n side on
VIEW = np.array([np.cos(np.deg2rad(EL)) * np.cos(np.deg2rad(AZ)),
                 np.cos(np.deg2rad(EL)) * np.sin(np.deg2rad(AZ)), np.sin(np.deg2rad(EL))])
LIGHT = np.array([0.4, -0.55, 0.73]); LIGHT /= np.linalg.norm(LIGHT)


class Scene:
    def __init__(self):
        p = f3.Pair3D()
        up = np.array([0, 0, 1.0]) - VIEW[2] * VIEW
        if p.c_i @ up < 0:                          # c is an axis: draw it pointing up
            p.c_i = -p.c_i
        self.p = p
        self.c0 = p.centre
        self.L = np.linalg.norm(p.cj - p.ci)

    def T(self, x):
        return x - self.c0

    # ---------------------------------------------------------------- grains
    @staticmethod
    def shade(tri, rgb, alpha):
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-12)[:, None]
        k = 0.35 + 0.65 * np.abs(nrm @ LIGHT)
        cols = np.ones((len(tri), 4))
        cols[:, :3] = np.asarray(rgb)[:3] * (0.55 + 0.45 * k)[:, None]
        cols[:, 3] = alpha
        return cols

    def grains(self, ax):
        p = self.p
        order = sorted([(p.tri_i, p.col_i, p.ci), (p.tri_j, p.col_j, p.cj)],
                       key=lambda t: t[2] @ VIEW)   # farther grain first, opaque
        z = 1
        for k, (tri, col, _) in enumerate(order):
            alpha = 1.0 if k == 0 else 0.45
            tt = self.T(tri)
            poly = Poly3DCollection(tt, facecolors=self.shade(tt, col, alpha),
                                    edgecolors=(1, 1, 1, 0.45 * alpha),
                                    linewidths=0.15, zorder=z)
            poly.set_rasterized(True)
            ax.add_collection3d(poly)
            z += 1
            if k == 0:
                tij = self.T(p.tri_ij)
                pij = Poly3DCollection(tij, facecolors=self.shade(tij, C_IF, 1.0),
                                       edgecolors=(1, 1, 1, 0.35), linewidths=0.1, zorder=z)
                pij.set_rasterized(True)
                ax.add_collection3d(pij)
                z += 1

    # ------------------------------------------------------------ primitives
    def vec(self, ax, a, v, color, lw=1.4, z=20, ratio=0.12):
        ax.quiver(*a, *v, color=color, lw=lw, arrow_length_ratio=ratio, zorder=z)

    def seg(self, ax, a, b, color, lw=0.8, ls="-", z=15):
        ax.plot(*np.c_[a, b], color=color, lw=lw, ls=ls, zorder=z)

    def txt(self, ax, pnt, s, color, fs=8.5, ha="center", va="center"):
        ax.text(*pnt, s, color=color, fontsize=fs, ha=ha, va=va, zorder=40)

    def projections(self, ax, dirs, cols, ends, origins=None, label_color=None, aux=None):
        """Reference directions (arrows from `origins`, default centroid i) and
        the orthogonal projection of c_i onto the line through centroid i
        parallel to each: a dashed drop from the tip of c_i and a dot."""
        p, L = self.p, self.L
        Pi = self.T(p.ci)
        cvec = 0.9 * L * p.c_i
        tip = Pi + cvec
        origins = [None] * len(dirs) if origins is None else origins
        aux = [""] * len(dirs) if aux is None else aux
        for d, col, end, o, al in zip(dirs, cols, ends, origins, aux):
            d = d / np.linalg.norm(d)
            at_i = o is None or np.allclose(o, Pi)
            if o is None:                           # plain basis line through centroid i
                self.seg(ax, Pi - 0.85 * L * d, Pi + 1.3 * L * d, col, lw=0.7, z=16)
                self.txt(ax, Pi + 1.45 * L * d, end, label_color or col, 9)
            else:                                   # arrow at its geometric place
                self.vec(ax, o, (0.95 if at_i else 0.7) * L * d, col, lw=1.3, z=22)
                if at_i:
                    self.seg(ax, Pi - 0.85 * L * d, Pi + 1.3 * L * d, col, lw=0.55, z=16)
                else:                               # auxiliary parallel through centroid i
                    self.seg(ax, Pi - 0.85 * L * d, Pi + 0.9 * L * d, col, lw=0.6,
                             ls=(0, (4, 2.5)), z=16)
                    self.txt(ax, Pi - 1.25 * L * d, al, col, 7.5)
            foot = Pi + (cvec @ d) * d
            self.seg(ax, tip, foot, col, lw=0.8, ls=(0, (2.2, 1.6)), z=18)
            ax.scatter(*foot, s=13, color=col, zorder=30, depthshade=False,
                       edgecolors="white", linewidths=0.4)

    # ---------------------------------------------------------------- panels
    def base(self, ax):
        p, L = self.p, self.L
        half = 1.45 * L
        Pi, Pj = self.T(p.ci), self.T(p.cj)
        ax.computed_zorder = False
        self.grains(ax)
        ax.scatter(*np.c_[Pi, Pj], s=14, color=INK, depthshade=False, zorder=35)
        perp = np.cross(VIEW, p.u); perp /= np.linalg.norm(perp)
        self.txt(ax, Pi - 0.28 * L * perp, "$i$", INK, 9)
        self.txt(ax, Pj - 0.28 * L * perp, "$j$", INK, 9)
        cvec = 0.9 * L * p.c_i
        self.vec(ax, Pi, cvec, C_C, lw=1.8, z=25, ratio=0.1)
        self.txt(ax, Pi + 1.12 * cvec, r"$\mathbf{c}_i$", C_C, 10)
        ax.set_xlim(-half, half); ax.set_ylim(-half, half); ax.set_zlim(-half, half)
        ax.set_box_aspect((1, 1, 1), zoom=1.2)
        ax.view_init(elev=EL, azim=AZ)
        ax.set_axis_off(); ax.patch.set_visible(False)

    def lab(self, ax):
        self.base(ax)
        self.projections(ax, list(np.eye(3)), [C_LAB] * 3, ["$x$", "$y$", "$z$"],
                         label_color=INK)

    def inv(self, ax, mode="thermal"):
        p, L = self.p, self.L
        self.base(ax)
        Pi, m = self.T(p.ci), self.T(p.m)

        def perp(v):
            w = np.cross(VIEW, v); return w / np.linalg.norm(w)
        if mode == "thermal":
            self.projections(ax, [p.g, p.u, p.n], [C_G, C_U, C_N], ["", "", ""],
                             origins=[Pi, Pi, m], aux=["", "", r"$\parallel\hat{\mathbf{n}}_{ij}$"])
            self.txt(ax, Pi + 1.0 * L * p.g - 0.3 * L * perp(p.g), r"$\hat{\mathbf{g}}$", C_G, 9.5)
        else:
            x = np.cross(p.u, p.n); x /= np.linalg.norm(x)
            self.projections(ax, [x, p.u, p.n], [C_X, C_U, C_N], ["", "", ""],
                             origins=[m, Pi, m],
                             aux=[r"$\parallel\hat{\mathbf{u}}_{ij}\!\times\!\hat{\mathbf{n}}_{ij}$", "",
                                  r"$\parallel\hat{\mathbf{n}}_{ij}$"])
            self.txt(ax, m + 0.85 * L * x + 0.05 * L * perp(x),
                     r"$\hat{\mathbf{u}}_{ij}\!\times\!\hat{\mathbf{n}}_{ij}$", C_X, 9)
        if mode == "thermal":
            pu = Pi + 0.45 * L * p.u - 0.32 * L * perp(p.u)
        else:
            pu = Pi + 0.30 * L * p.u - 0.30 * L * perp(p.u)
        self.txt(ax, pu, r"$\hat{\mathbf{u}}_{ij}$", C_U, 9.5)
        self.txt(ax, m + 0.75 * L * p.n + 0.32 * L * perp(p.n), r"$\hat{\mathbf{n}}_{ij}$", C_N, 9.5)


def render(sc, elastic):
    """Two panels (lab | thermal) or three (lab | thermal | elastic)."""
    W = 7.2
    if elastic:
        H, pw, xs, y_top, y_leg, dx = 2.7, 0.31, (0.0, 0.385, 0.695), 0.78, (0.07,), 0.005
        panels = (
            (sc.lab, "Laboratory frame",
             r"fixed basis $x,y,z$",
             r"under a rotation: all components change",
             r"dots: components $c_{i,x},\ c_{i,y},\ c_{i,z}$"),
            (lambda ax: sc.inv(ax, "thermal"), "Invariant frame, thermal targets",
             r"$\mathcal{F}_{ij}=\{\hat{\mathbf{g}},\hat{\mathbf{u}}_{ij},\hat{\mathbf{n}}_{ij}\}$",
             r"under a rotation: nothing changes",
             r"dots: $\mathbf{c}_i\!\cdot\!\hat{\mathbf{g}},\ \mathbf{c}_i\!\cdot\!\hat{\mathbf{u}}_{ij},\ "
             r"\mathbf{c}_i\!\cdot\!\hat{\mathbf{n}}_{ij}$"),
            (lambda ax: sc.inv(ax, "elastic"), "Invariant frame, elastic energy",
             r"$\mathcal{F}_{ij}=\{\hat{\mathbf{u}}_{ij},\hat{\mathbf{n}}_{ij},"
             r"\hat{\mathbf{u}}_{ij}\!\times\!\hat{\mathbf{n}}_{ij}\}$",
             r"under a rotation: nothing changes",
             r"dots: $\mathbf{c}_i\!\cdot\!\hat{\mathbf{u}}_{ij},\ \mathbf{c}_i\!\cdot\!\hat{\mathbf{n}}_{ij},\ "
             r"\mathbf{c}_i\!\cdot\!(\hat{\mathbf{u}}_{ij}\!\times\!\hat{\mathbf{n}}_{ij})$"),
        )
    else:
        H, pw, xs, y_top, y_leg, dx = 3.4, 0.44, (0.03, 0.53), 0.86, (0.075, 0.03), 0.01
        panels = (
            (sc.lab, r"Laboratory frame: components of $\mathbf{c}_i$ in the fixed basis $x,y,z$",
             r"specimen and loading rotated by $\mathbf{R}$:",
             r"$x,y,z$ stay, every component changes",
             r"dots: orthogonal projections of $\mathbf{c}_i$ onto $x,y,z$,",
             r"i.e. its components $c_{i,x},\ c_{i,y},\ c_{i,z}$"),
            (lambda ax: sc.inv(ax, "thermal"), r"Invariant frame: contractions of $\mathbf{c}_i$ with "
             r"$\mathcal{F}_{ij}=\{\hat{\mathbf{g}},\hat{\mathbf{u}}_{ij},\hat{\mathbf{n}}_{ij}\}$",
             r"specimen and loading rotated by $\mathbf{R}$:",
             r"$\mathcal{F}_{ij}$ turns with it, nothing changes",
             r"dots: orthogonal projections of $\mathbf{c}_i$ onto "
             r"$\hat{\mathbf{g}},\hat{\mathbf{u}}_{ij},\hat{\mathbf{n}}_{ij}$,",
             r"i.e. the contractions $\mathbf{c}_i\!\cdot\!\hat{\mathbf{g}},\ "
             r"\mathbf{c}_i\!\cdot\!\hat{\mathbf{u}}_{ij},\ \mathbf{c}_i\!\cdot\!\hat{\mathbf{n}}_{ij}$"),
        )
    fig = plt.figure(figsize=(W, H))
    ph = pw * W / H
    y0 = y_top - ph
    for x, (draw, title, l1, l2, *legend) in zip(xs, panels):
        ax = fig.add_axes([x, y0, pw, ph], projection="3d")
        draw(ax)
        kw = dict(ha="left", va="baseline", color=INK)
        fig.text(x + dx, 0.945, title, fontsize=8.5, **kw)
        fig.text(x + dx, 0.88, l1, fontsize=8, **kw)
        fig.text(x + dx, 0.83, l2, fontsize=8, **kw)
        for y, line in zip(y_leg, legend):
            fig.text(x + dx, y, line, fontsize=8, **kw)
    xa = (xs[0] + pw + xs[1]) / 2
    fig.text(xa, 0.47, r"$\mathcal{I}$", ha="center", va="bottom", fontsize=12, color=INK)
    fig.patches.append(FancyArrowPatch((xa - 0.025, 0.45), (xa + 0.025, 0.45),
                                       transform=fig.transFigure, arrowstyle="-|>",
                                       mutation_scale=10, color=INK, lw=1.0))
    return fig


def main():
    sc = Scene()
    for name, elastic in (("fig_invframe3d", False), ("fig_invframe3d_elastic", True)):
        fig = render(sc, elastic)
        for ext in ("pdf", "png"):
            fig.savefig(HERE / "figs" / f"{name}.{ext}", dpi=400, facecolor="white")
        plt.close(fig)
    print(f"grain pair ({sc.p.i}, {sc.p.j}), view el={EL:g} az={AZ:g}")


if __name__ == "__main__":
    main()
