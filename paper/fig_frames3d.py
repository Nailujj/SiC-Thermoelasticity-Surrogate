"""Grain pair of the 3D specimen (realization 16) shared by fig_overview and
fig_invframe3d: grain i (largest interior grain), its neighbour j across an
oblique boundary, the interface facets, centroid direction u, boundary normal
n, gradient direction g and the c-axes. Geometry and colours only, no figure.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import fig_frames as ff  # noqa: E402  (style, rot helpers)
import fig_overview as fo  # noqa: E402  (3D loader)

INK, INK2, MUTED = ff.INK, ff.INK2, ff.MUTED
C_G, C_U, C_N = ff.C_G, ff.C_U, ff.C_N
C_C = "#7b5ea7"            # crystal c-axes
BAND = ff.BAND


def rot3(axis, deg):
    axis = np.asarray(axis, float)
    axis /= np.linalg.norm(axis)
    a = np.deg2rad(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


EL, AZ = 22, -58
VIEW = np.array([np.cos(np.deg2rad(EL)) * np.cos(np.deg2rad(AZ)),
                 np.cos(np.deg2rad(EL)) * np.sin(np.deg2rad(AZ)), np.sin(np.deg2rad(EL))])


LIGHT = np.array([0.3, -0.7, 0.65])
LIGHT /= np.linalg.norm(LIGHT)
HALO = []


def shaded(tri, rgb, alpha=1.0, lo=0.62):
    """Flat Lambert shading per facet, so the polyhedra read without mesh lines."""
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-12)[:, None]
    k = lo + (1 - lo) * np.abs(nrm @ LIGHT)
    cols = np.ones((len(tri), 4))
    cols[:, :3] = 1 - (1 - np.asarray(rgb)[:3]) * (0.55 + 0.45 * k)[:, None] * 1.0
    cols[:, :3] *= (0.75 + 0.25 * k)[:, None]
    cols[:, 3] = alpha
    return cols


def label(ax, p, txt, color, fs=9, ha="center", va="center"):
    ax.text(*p, txt, color=color, fontsize=fs, ha=ha, va=va, zorder=30,
            path_effects=HALO)


class Pair3D:
    def __init__(self, d=None):
        d = fo.Spec3D() if d is None else d
        self.d = d
        pos, E, vol, area = d.pos, d.E, d.vol, d.iface_area
        inner = np.all((pos > 3.0) & (pos < 7.0), axis=1)
        i = int(np.flatnonzero(inner)[np.argmax(vol[inner])])
        inc = np.flatnonzero((E[:, 0] == i) | (E[:, 1] == i))
        other = np.where(E[inc, 0] == i, E[inc, 1], E[inc, 0])
        uu = pos[other] - pos[i]
        uu /= np.linalg.norm(uu, axis=1)[:, None]
        side = 1.0 - (uu @ VIEW) ** 2                    # pair seen side by side
        # interface normal per candidate, to prefer an oblique boundary (u·n ~ 0.8)
        own, par, tri = d.owner, d.partner, d.tri
        tilt = np.zeros(len(other))
        for q, jj in enumerate(other):
            f = (own == i) & (par == jj)
            nrm = np.cross(tri[f, 1] - tri[f, 0], tri[f, 2] - tri[f, 0]).sum(0)
            nn = nrm / np.linalg.norm(nrm)
            tilt[q] = np.exp(-((abs(nn @ uu[q]) - 0.8) / 0.12) ** 2)
        score = (area[inc] / area[inc].max()) * (vol[other] / vol[other].max()) * side * tilt
        j = int(other[np.argmax(score)])
        self.i, self.j = i, j
        self.ci, self.cj = pos[i], pos[j]
        self.u = (self.cj - self.ci) / np.linalg.norm(self.cj - self.ci)
        # interface facets, normal oriented from i to j
        own, par, tri = d.owner, d.partner, d.tri
        f_ij = (own == i) & (par == j)
        self.tri_ij = tri[f_ij]
        nrm = np.cross(self.tri_ij[:, 1] - self.tri_ij[:, 0], self.tri_ij[:, 2] - self.tri_ij[:, 0])
        n = (nrm * np.linalg.norm(nrm, axis=1)[:, None]).sum(0)
        n /= np.linalg.norm(n)
        self.n = n if np.dot(n, self.u) > 0 else -n
        self.m = self.tri_ij.mean(axis=(0, 1))
        self.tri_i = tri[(own == i) & ~f_ij]
        self.tri_j = tri[own == j]
        nb = set(E[inc].ravel().tolist()) | set(E[(E[:, 0] == j) | (E[:, 1] == j)].ravel().tolist())
        nb -= {i, j}
        self.tri_nb = tri[np.isin(own, list(nb)) & (par != i) & (par != j)]
        self.g = d.s["gradient"] / np.linalg.norm(d.s["gradient"])
        self.c_i, self.c_j = d.caxis[i], d.caxis[j]
        self.centre = (self.ci + self.m) / 2
        self.col_i = matplotlib.colors.to_rgba("#b9a6d9")
        self.col_j = matplotlib.colors.to_rgba("#a9c4d6")
