"""Fig. 2 of the paper: laboratory frame vs invariant frame, on real data.

One grain boundary ij of the 2D specimen, shown in the laboratory frame, after
rotating the whole specimen, and after rotating and mirroring it. The numbers
under each panel are computed from the drawn quantities: the laboratory
components change with the transformation, the scalar products with the
reference directions do not, and the pseudoscalar u x g changes sign under the
mirror only.

Run from the repo root:  .venv/bin/python paper/fig_frames.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import fig_overview as fo  # noqa: E402  (2D loader)
from poly import data as dataio  # noqa: E402

# ---- style: serif text and maths (STIX), regular weight, muted palette
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 8.0, "text.color": "#2b2b2b",
})
INK, INK2, MUTED = "#2b2b2b", "#6b6b6b", "#b3b1ab"
C_G = "#c0392b"            # gradient direction
C_U = "#2e6db4"            # centroid direction u
C_N = "#2a8f6a"            # boundary normal n
BOUNDARY = "#ffffff"
BAND = "#f3f1ec"           # background band for the invariant row


def arrow(ax, p, q, color, lw=1.0, ms=8, z=7):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms,
                                 color=color, lw=lw, shrinkA=0, shrinkB=0,
                                 zorder=z, joinstyle="miter"))


def rot2(deg):
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def soft(cmap_name, strength=0.55):
    """A colormap blended toward white, for a quiet microstructure."""
    base = plt.get_cmap(cmap_name)(np.linspace(0, 1, 256))
    base[:, :3] = 1 - strength * (1 - base[:, :3])
    return matplotlib.colors.ListedColormap(base)


class Pair2D:
    """A grain i, its neighbour j and their boundary, with the loading."""

    def __init__(self):
        self.d = d = fo.Spec2D()
        c = dataio.load_cache()
        inp = np.asarray(c.inputs[fo.R2D])
        self.g = inp[4:6] / np.linalg.norm(inp[4:6])
        xy = d.xy
        region = (xy[:, 0] > 0.3 * d.L) & (xy[:, 0] < 0.7 * d.L) \
            & (xy[:, 1] > 0.3 * d.L) & (xy[:, 1] < 0.7 * d.L)
        i = int(np.flatnonzero(region)[np.argmax(d.area[region])])
        Eg = d.edges
        inc = np.flatnonzero((Eg[:, 0] == i) | (Eg[:, 1] == i))
        blen = np.array([np.linalg.norm(d.iface[(min(a, b), max(a, b))][:, 1]
                                        - d.iface[(min(a, b), max(a, b))][:, 0],
                                        axis=1).sum() for a, b in Eg[inc]])
        k = inc[np.argmax(blen)]
        j = int(Eg[k, 1] if Eg[k, 0] == i else Eg[k, 0])
        self.i, self.j = i, j
        self.seg = d.iface[(min(i, j), max(i, j))]
        self.ci, self.cj = xy[i], xy[j]
        self.u = (self.cj - self.ci) / np.linalg.norm(self.cj - self.ci)
        t = self.seg[0, 1] - self.seg[0, 0]
        n = np.array([-t[1], t[0]]) / np.linalg.norm(t)
        self.n = n if np.dot(n, self.u) > 0 else -n          # i -> j
        self.m = self.seg.mean(axis=(0, 1))
        self.centre = (self.ci + self.m) / 2
        self.colors = soft("twilight")(Normalize(0, np.pi / 2)(np.mod(d.theta, np.pi / 2)))

    def draw(self, ax, A, half=2.1):
        d = self.d
        c = self.centre
        T = lambda p: (p - c) @ A.T + c            # noqa: E731
        face = self.colors[d.tri_mat]
        ax.add_collection(PolyCollection(T(d.tri_xy), facecolors=face, edgecolors=face,
                                         lw=0.15, antialiased=True))
        ax.add_collection(LineCollection(T(d.bounds), colors=BOUNDARY, lw=0.5))
        ax.add_collection(LineCollection(T(self.seg), colors=INK, lw=1.4, zorder=5,
                                         capstyle="round"))
        ci, cj, m = T(self.ci), T(self.cj), T(self.m)
        u, n, g = A @ self.u, A @ self.n, A @ self.g
        ax.scatter(*np.c_[ci, cj], s=9, color=INK, zorder=6, lw=0)
        ax.text(*(ci + 0.17 * np.array([-1.0, 0.6])), "$i$", fontsize=8.5, zorder=8,
                ha="center", va="center")
        ax.text(*(cj + 0.17 * np.array([1.0, 0.6])), "$j$", fontsize=8.5, zorder=8,
                ha="center", va="center")
        arrow(ax, ci, ci + 0.9 * u, C_U)
        ax.text(*(ci + 1.08 * u), r"$\hat{\mathbf{u}}$", color=C_U, fontsize=9,
                ha="center", va="center", zorder=8)
        arrow(ax, m, m + 0.65 * n, C_N)
        ax.text(*(m + 0.84 * n), r"$\hat{\mathbf{n}}$", color=C_N, fontsize=9,
                ha="center", va="center", zorder=8)
        og = c + np.array([-half + 0.75, half - 0.75])
        arrow(ax, og - 0.45 * g, og + 0.45 * g, C_G, lw=1.1)
        ax.text(*(og + 0.66 * g), r"$\hat{\mathbf{g}}$", color=C_G, fontsize=9,
                ha="center", va="center", zorder=8)
        # laboratory axes, fixed in the corner
        o = c + np.array([half - 0.95, -half + 0.25])
        arrow(ax, o, o + [0.55, 0], INK2, lw=0.6, ms=5)
        arrow(ax, o, o + [0, 0.55], INK2, lw=0.6, ms=5)
        ax.text(*(o + [0.68, 0.0]), "$x$", va="center", color=INK2, fontsize=7.5)
        ax.text(*(o + [0.0, 0.70]), "$y$", ha="center", color=INK2, fontsize=7.5)
        ax.set_xlim(c[0] - half, c[0] + half)
        ax.set_ylim(c[1] - half, c[1] + half)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.add_patch(Rectangle((c[0] - half, c[1] - half), 2 * half, 2 * half,
                               fill=False, ec=MUTED, lw=0.5, zorder=9))

    def values(self, A):
        u, n, g = A @ self.u, A @ self.n, A @ self.g
        f = lambda v: f"{v:+.2f}".replace("-", "−")      # noqa: E731
        lab = [(r"$\hat{\mathbf{u}}$", f"({f(u[0])}, {f(u[1])})"),
               (r"$\hat{\mathbf{n}}$", f"({f(n[0])}, {f(n[1])})"),
               (r"$\hat{\mathbf{g}}$", f"({f(g[0])}, {f(g[1])})")]
        inv = [(r"$\hat{\mathbf{u}}\cdot\hat{\mathbf{g}}$", f(u @ g)),
               (r"$\hat{\mathbf{n}}\cdot\hat{\mathbf{g}}$", f(n @ g)),
               (r"$\hat{\mathbf{u}}\times\hat{\mathbf{g}}$", f(u[0] * g[1] - u[1] * g[0]))]
        return lab, inv


def main():
    p2 = Pair2D()
    W, H = 7.2, 3.35
    fig = plt.figure(figsize=(W, H))
    pw = 0.25
    ph = pw * W / H
    xs = [0.105, 0.395, 0.685]
    ytop = 0.93
    y0 = ytop - ph
    maps = [np.eye(2), rot2(50), rot2(50) @ np.diag([-1.0, 1.0])]
    titles = ["laboratory frame", "specimen rotated by 50°",
              "specimen rotated and mirrored"]

    # background band for the invariant row, across all panels
    yb_lab, yb_inv = y0 - 0.07, y0 - 0.25
    fig.patches.append(Rectangle((0.0, yb_inv - 0.09), 1.0, 0.125,
                                 transform=fig.transFigure, fc=BAND, ec="none",
                                 zorder=0))
    fig.text(0.012, yb_lab + 0.01, "laboratory\ncomponents", fontsize=7.5, color=INK2,
             va="top", linespacing=1.15)
    fig.text(0.012, yb_inv + 0.01, "invariant\nframe", fontsize=7.5, color=INK2,
             va="top", linespacing=1.15)

    for x, A, t in zip(xs, maps, titles):
        ax = fig.add_axes([x, y0, pw, ph])
        p2.draw(ax, A)
        fig.text(x + pw / 2, ytop + 0.02, t, ha="center", va="bottom", fontsize=8.5,
                 color=INK)
        lab, inv = p2.values(A)
        for k, (sym, val) in enumerate(lab):
            fig.text(x + 0.01, yb_lab - 0.04 * k, sym, fontsize=8, va="top",
                     color=INK)
            fig.text(x + 0.045, yb_lab - 0.04 * k, val, fontsize=7.8, va="top",
                     color=INK)
        for k, (sym, val) in enumerate(inv):
            fig.text(x + 0.01 + 0.085 * k, yb_inv, sym, fontsize=8, va="top",
                     color=INK)
            fig.text(x + 0.01 + 0.085 * k, yb_inv - 0.045, val, fontsize=7.8,
                     va="top", color=INK)

    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"fig_frames.{ext}", dpi=300, facecolor="white")
    print(f"2D pair ({p2.i}, {p2.j})")


if __name__ == "__main__":
    main()
