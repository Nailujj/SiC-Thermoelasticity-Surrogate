"""Fig. 1 of the paper: two tracks, same steps, drawn from real data.

Row 1  3D hexagonal SiC (realization 16):  polycrystal -> grain graph -> targets
Row 2  2D cubic SiC (realization 9361):     polycrystal -> grain graph -> targets
Band   model: mean-field estimate + learned correction, and the four ways the
       crystal orientation enters (lab frame, augmentation, invariant frame,
       exactly equivariant network), all drawn on the grain pair of fig_frames3d.

Run from the repo root:  .venv/bin/python paper/fig_overview.py
Writes paper/fig_overview.{pdf,png}.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from mpl_toolkits.mplot3d.art3d import (Line3DCollection,  # noqa: E402
                                        Poly3DCollection)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import plot_sample_3d as p3  # noqa: E402  (3D facets + cache loader)
import plot_test_graphs as p2  # noqa: E402  (2D exact mesh geometry)
from poly import data as dataio  # noqa: E402

R3D = 16            # 3D realization with cached facets (398 grains)
R2D = 9361          # 2D held-out realization (298 grains)
MESHES = ROOT / "data" / "meshes" / "meshes"
ELEV, AZIM = 22, -58

INK, INK2, MUTED = "black", "#6b6b6b", "#b3b1ab"   # INK2/MUTED: lines only, never text
GRAPH = "#2e6db4"          # graph: nodes, edges
FRAME = "#c0392b"          # the marked grain pair
GREY = "#e9e7e2"           # greyed grains behind a graph
SKIN = "#f3f1ec"           # domain skin in the interface view
BAND = "#f3f1ec"


def soft(cmap_name, strength=0.55):
    """A colormap blended toward white, for a quiet microstructure."""
    base = plt.get_cmap(cmap_name)(np.linspace(0, 1, 256))
    base[:, :3] = 1 - strength * (1 - base[:, :3])
    return matplotlib.colors.ListedColormap(base)


FIELD_CMAP = soft("viridis", 0.85)
ORIENT3D = matplotlib.colors.ListedColormap(
    soft("Purples", 0.8)(np.linspace(0.18, 1.0, 256)))
ORIENT2D = soft("twilight", 0.55)

FS = 1.175                  # global text scale (all font sizes below are in pt × FS)


def pt(x):
    return x * FS


plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                     "font.size": pt(8.0), "axes.linewidth": 0.5, "text.color": INK,
                     "lines.solid_capstyle": "round"})


def arrow(ax, p, q, color=INK2, lw=0.7, ms=6, **kw):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms,
                                 color=color, lw=lw, shrinkA=0, shrinkB=0, **kw))


def trim(cmap_name, lo=0.25, hi=0.95):
    base = plt.get_cmap(cmap_name)
    return LinearSegmentedColormap.from_list(
        cmap_name + "_trim", base(np.linspace(lo, hi, 256)))


def cube_outline(ax, L, lw=0.3):
    corners = np.array([[x, y, z] for x in (0, L) for y in (0, L) for z in (0, L)])
    for a in range(8):
        for b in range(a + 1, 8):
            if np.sum(corners[a] != corners[b]) == 1:
                ax.plot(*zip(corners[a], corners[b]), color=MUTED, lw=lw, alpha=0.7)


def setup_3d(ax, L, zoom=1.0):
    ax.set_xlim(0, L)
    ax.set_ylim(0, L)
    ax.set_zlim(0, L)
    ax.set_box_aspect((1, 1, 1), zoom=zoom)
    ax.view_init(elev=ELEV, azim=AZIM)
    ax.set_axis_off()
    ax.patch.set_visible(False)      # 3D axes overlap; no white backgrounds


def small_cbar(fig, rect, cmap, norm, ticks, labels, title=None):
    cax = fig.add_axes(rect)
    cb = plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                      orientation="horizontal", ticks=ticks)
    cb.ax.set_xticklabels(labels)
    cb.ax.tick_params(length=0, pad=1, labelsize=pt(7.2), colors=INK)
    cb.outline.set_visible(False)
    if title:
        cax.set_title(title, fontsize=pt(7.5), color=INK, pad=1.5)


# ---------------------------------------------------------------- 3D data
class Spec3D:
    def __init__(self):
        self.s = s = p3.load_sample(R3D)
        tri, owner, centroid = p3.grain_facets(s)
        self.partner = p3.facet_partner(tri, owner)       # on the raw facets
        self.L = p3.DOMAIN * 1e6
        self.tri, self.owner = tri * 1e6, owner
        self.cent = centroid[owner] * 1e6
        self.pos = s["positions"] * 1e6
        self.E = np.asarray(s["edges"])
        self.vol = s["volumes"]
        self.iface_area = s["iface_area"]
        self.caxis = s["caxis"]

    def faces(self, ax, colors, shrink=1.0, mesh_lines=True):
        tri = self.cent[:, None, :] + shrink * (self.tri - self.cent[:, None, :])
        poly = Poly3DCollection(tri, facecolors=colors,
                                edgecolors=(1, 1, 1, 0.18) if mesh_lines else "none",
                                linewidths=0.08 if mesh_lines else 0.0)
        poly.set_rasterized(True)
        ax.add_collection3d(poly)

    def polycrystal(self, ax):
        cmap = ORIENT3D
        vals = np.abs(self.caxis[:, 2])
        self.faces(ax, cmap(Normalize(0, 1)(vals))[self.owner])
        cube_outline(ax, self.L)
        setup_3d(ax, self.L)
        return cmap

    def graph(self, ax):
        E, pos, vol, a = self.E, self.pos, self.vol, self.iface_area
        lw = 0.12 + 0.6 * np.sqrt(a / a.max())
        ax.add_collection3d(Line3DCollection(pos[E], colors=GRAPH, lw=lw, alpha=0.40))
        ax.scatter(*pos.T, s=1.5 + 11 * vol / vol.max(), color=GRAPH, lw=0, alpha=0.9,
                   depthshade=True)
        # one grain (left) and one separate boundary (right) marked, front-top
        # where they stay visible; the two are not adjacent so the pointers
        # cannot be confused
        L = self.L
        front = (pos[:, 1] < 0.4 * L) & (pos[:, 2] > 0.75 * L)
        nreg = front & (pos[:, 0] > 0.25 * L) & (pos[:, 0] < 0.45 * L)
        i = int(np.flatnonzero(nreg)[np.argmax(vol[nreg])])
        ereg = front & (pos[:, 0] > 0.55 * L) & (pos[:, 0] < 0.8 * L)
        both = ereg[E[:, 0]] & ereg[E[:, 1]] & (E[:, 0] != i) & (E[:, 1] != i)
        elen = np.linalg.norm(pos[E[:, 0]] - pos[E[:, 1]], axis=1)
        k = int(np.flatnonzero(both)[np.argmax(elen[both])])
        ax.computed_zorder = False          # draw order = add order: marks on top
        ax.add_collection3d(Line3DCollection(pos[[E[k]]], colors=FRAME, lw=2.6, zorder=10))
        ax.scatter(*pos[[i]].T, s=26, color=FRAME, ec="white", lw=0.5, depthshade=False,
                   zorder=11)
        cube_outline(ax, self.L)
        setup_3d(ax, self.L)
        from mpl_toolkits.mplot3d import proj3d
        node = proj3d.proj_transform(*pos[i], ax.get_proj())[:2]
        edge = proj3d.proj_transform(*pos[E[k]].mean(0), ax.get_proj())[:2]
        return ax, np.array(node), np.array(edge)

    def targets(self, axes):
        cmap = FIELD_CMAP
        s = self.s
        for ax, val in zip(axes[:2], [s["energies"] / s["volumes"],
                                      np.log10(s["dissipation"])]):
            lo, hi = np.percentile(val, [2, 98])
            self.faces(ax, cmap(Normalize(lo, hi)(val))[self.owner])
            cube_outline(ax, self.L, lw=0.25)
            setup_3d(ax, self.L, zoom=1.05)
        # interface target: grains pulled apart so the boundaries show
        val, _, _, norm = p3.facet_field(s, self.owner, self.partner, "interface")
        cols = cmap(norm(val))
        cols[np.isnan(val)] = matplotlib.colors.to_rgba(SKIN)
        self.faces(axes[2], cols, shrink=0.80, mesh_lines=False)
        cube_outline(axes[2], self.L, lw=0.25)
        setup_3d(axes[2], self.L, zoom=1.05)


# ---------------------------------------------------------------- 2D data
class Spec2D:
    def __init__(self):
        tri_xy, tri_mat, bounds, iface, nreg = p2.load_mesh_geometry(MESHES, R2D)
        c = dataio.load_cache()
        s, e = int(c.node_offsets[R2D]), int(c.node_offsets[R2D + 1])
        es, ee = int(c.edge_offsets[R2D]), int(c.edge_offsets[R2D + 1])
        self.tri_xy, self.tri_mat, self.bounds, self.iface = tri_xy, tri_mat, bounds, iface
        self.xy = np.asarray(c.xy[s:e]) * 1e6
        self.theta = np.asarray(c.theta[s:e])
        self.area = np.asarray(c.area[s:e])
        self.energy = np.asarray(c.energy[s:e])
        self.dissip = np.asarray(c.dissip[s:e])
        self.edges = np.asarray(c.edges[es:ee])
        self.edge_dissip = np.asarray(c.edge_dissip[es:ee])
        self.L = 10.0

    def frame(self, ax):
        ax.add_patch(Rectangle((0, 0), self.L, self.L, fill=False, ec=MUTED, lw=0.4,
                               zorder=10))
        ax.set_xlim(0, self.L)
        ax.set_ylim(0, self.L)
        ax.set_aspect("equal")
        ax.axis("off")

    def fill(self, ax, face, bound_lw=0.3):
        ax.add_collection(PolyCollection(self.tri_xy, facecolors=face, edgecolors=face,
                                         lw=0.15))
        ax.add_collection(LineCollection(self.bounds, colors="white", lw=bound_lw))

    def polycrystal(self, ax):
        cm = ORIENT2D
        cols = cm(Normalize(0, np.pi / 2)(np.mod(self.theta, np.pi / 2)))
        self.fill(ax, cols[self.tri_mat])
        self.frame(ax)

    def graph(self, ax):
        grey = np.tile(matplotlib.colors.to_rgba(GREY), (len(self.tri_xy), 1))
        self.fill(ax, grey, bound_lw=0.35)
        xy, E = self.xy, self.edges
        ax.add_collection(LineCollection(xy[E], colors=GRAPH, lw=0.45, alpha=0.85,
                                         zorder=4))
        ax.scatter(*xy.T, s=2.5 + 9 * self.area / self.area.max(), color=GRAPH, lw=0,
                   zorder=5)
        # one grain (left) and one separate boundary (right) marked, near the
        # bottom edge where the pointers from below stay short
        L = self.L
        low = (xy[:, 1] > 0.05 * L) & (xy[:, 1] < 0.3 * L)
        nreg = low & (xy[:, 0] > 0.25 * L) & (xy[:, 0] < 0.45 * L)
        i = int(np.flatnonzero(nreg)[np.argmax(self.area[nreg])])
        blen = np.array([np.linalg.norm(self.iface[(min(a, b), max(a, b))][:, 1]
                                        - self.iface[(min(a, b), max(a, b))][:, 0],
                                        axis=1).sum() for a, b in E])
        ereg = low & (xy[:, 0] > 0.55 * L) & (xy[:, 0] < 0.8 * L)
        both = ereg[E[:, 0]] & ereg[E[:, 1]] & (E[:, 0] != i) & (E[:, 1] != i)
        elen = np.linalg.norm(xy[E[:, 0]] - xy[E[:, 1]], axis=1)
        k = int(np.flatnonzero(both)[np.argmax(elen[both])])
        ax.plot(*xy[E[k]].T, color=FRAME, lw=2.4, zorder=6, solid_capstyle="butt")
        ax.scatter(*xy[[i]].T, s=22, color=FRAME, ec="white", lw=0.5, zorder=7)
        self.frame(ax)
        return ax, xy[i], xy[E[k]].mean(0)

    def targets(self, axes):
        cmap = FIELD_CMAP
        for ax, val in zip(axes[:2], [self.energy / self.area, np.log10(self.dissip)]):
            lo, hi = np.percentile(val, [2, 98])
            self.fill(ax, cmap(Normalize(lo, hi)(val))[self.tri_mat], bound_lw=0.25)
            self.frame(ax)
        ax = axes[2]
        val = np.log10(self.edge_dissip)
        lo, hi = np.percentile(val, [2, 98])
        cols = cmap(Normalize(lo, hi)(val))
        segs, segcols = [], []
        for k, (a, b) in enumerate(self.edges):
            poly = self.iface[(min(a, b), max(a, b))]
            segs.extend(list(poly))
            segcols.extend([cols[k]] * len(poly))
        skin = np.tile(matplotlib.colors.to_rgba(SKIN), (len(self.tri_xy), 1))
        ax.add_collection(PolyCollection(self.tri_xy, facecolors=skin, edgecolors=skin,
                                         lw=0.15))
        ax.add_collection(LineCollection(segs, colors=segcols, lw=1.1))
        self.frame(ax)


# ---------------------------------------------------------------- model band
def model_stack(ax):
    """Mean-field estimate + learned correction, as a vertical stack."""
    def box(y, h, title, sub=None, ec=INK2, fc="white"):
        ax.add_patch(FancyBboxPatch((0.0, y), 1.0, h,
                                    boxstyle="round,pad=0,rounding_size=0.03",
                                    fc=fc, ec=ec, lw=0.6, mutation_aspect=0.25))
        if sub is None:
            ax.text(0.5, y + h / 2, title, ha="center", va="center", fontsize=pt(6.8))
        else:
            ax.text(0.5, y + h * 0.66, title, ha="center", va="center", fontsize=pt(6.8))
            ax.text(0.5, y + h * 0.28, sub, ha="center", va="center", fontsize=pt(6.3),
                    color=INK)

    box(0.86, 0.14, "Grain graph + features")
    arrow(ax, (0.5, 0.86), (0.5, 0.79), lw=0.6, ms=5)
    box(0.60, 0.18, "Mean-field", "Estimate")
    ax.text(0.5, 0.545, "+", ha="center", va="center", fontsize=pt(10))
    box(0.31, 0.18, "Network", "Learned correction", ec=GRAPH, fc="#e9f0f8")
    arrow(ax, (0.5, 0.31), (0.5, 0.24), lw=0.6, ms=5)
    box(0.04, 0.19, "Prediction", r"$\Psi_i,\ \Phi_i$ per grain, $\Pi_{ij}$ per boundary")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")


# ---------------------------------------------------------------- symmetry band
def draw_pair(ax, p, Q, arrows=("u", "n", "g"), caxes=True, triad=False, labels=True,
              fs=pt(6.5), half=2.1, zoom=1.4, triad_color=INK2, triad_len=0.9, alpha_j=0.55,
              triad_at="right", frame_triad=False, g_len=1.0, g_head=0.14):
    """The grain pair of fig_frames3d under the map Q, with selectable decorations."""
    import fig_frames3d as f3
    c = p.centre
    T = lambda q: (q - c) @ Q.T                     # noqa: E731  (centred)
    ax.computed_zorder = False
    ci, cj, m = T(p.ci), T(p.cj), T(p.m)
    grains = [(p.tri_i, p.col_i, ci), (p.tri_j, p.col_j, cj)]
    grains.sort(key=lambda t: t[2] @ f3.VIEW)       # farther grain first
    z = 1
    for k, (tri, col, _) in enumerate(grains):
        a = 1.0 if k == 0 else alpha_j
        poly = Poly3DCollection(T(tri), facecolors=(*col[:3], a),
                                edgecolors=(1, 1, 1, 0.45 * a), linewidths=0.12, zorder=z)
        poly.set_rasterized(True)
        ax.add_collection3d(poly)
        z += 1
        if k == 0:
            pij = Poly3DCollection(T(p.tri_ij), facecolors=(0.2, 0.2, 0.2, 1.0),
                                   edgecolors=(0.35, 0.35, 0.35, 0.6), linewidths=0.1,
                                   zorder=z)
            pij.set_rasterized(True)
            ax.add_collection3d(pij)
            z += 1
    u, n, g = Q @ p.u, Q @ p.n, Q @ p.g
    c_i, c_j = Q @ p.c_i, Q @ p.c_j
    L = np.linalg.norm(cj - ci)

    def q(o, v, color, lw=1.1, head=0.14):
        ax.quiver(*o, *v, color=color, lw=lw, arrow_length_ratio=head, zorder=20)

    pu = np.cross(f3.VIEW, u)
    pu /= np.linalg.norm(pu)
    ax.scatter(*np.c_[ci, cj], s=8, color=INK, depthshade=False, zorder=21)
    if "u" in arrows:
        q(ci, 0.97 * L * u, f3.C_U)
        if labels:
            f3.label(ax, ci + 0.5 * L * u - 0.38 * pu, r"$\hat{\mathbf{u}}$", f3.C_U, fs=fs)
    if "n" in arrows:
        q(m, 0.85 * L * n, f3.C_N)
        if labels:
            f3.label(ax, m + 1.05 * L * n, r"$\hat{\mathbf{n}}$", f3.C_N, fs=fs)
    if "g" in arrows:
        og = np.array([-half + 1.1, -half + 0.6, half - 0.8])
        q(og - 0.5 * g_len * g, g_len * g, f3.C_G, lw=1.2, head=g_head)
        if labels:
            f3.label(ax, og + 0.9 * g, r"$\hat{\mathbf{g}}$", f3.C_G, fs=fs)
    if caxes:
        for pt, cc in ((ci, c_i), (cj, c_j)):
            ax.plot(*np.c_[pt - 0.55 * cc, pt + 0.55 * cc], color=f3.C_C, lw=1.2, zorder=22)
    if frame_triad:
        # the invariant frame: a triad that is built from the pair itself and
        # therefore turns with it
        n_perp = n - (n @ u) * u                      # orthogonalized, as a frame is
        n_perp /= np.linalg.norm(n_perp)
        for v, col, lab in ((u, f3.C_U, r"$\hat{\mathbf{u}}$"), (n_perp, f3.C_N, r"$\hat{\mathbf{n}}$"),
                            (np.cross(u, n_perp), INK2, r"$\hat{\mathbf{u}}\times\hat{\mathbf{n}}$")):
            q(m, triad_len * v, col, lw=1.3)
            if labels:
                f3.label(ax, m + 1.3 * triad_len * v, lab, col, fs=fs)
    if triad:
        o = np.array([half - 0.3, -half + 0.6, -half + 0.6]) if triad_at == "right" \
            else np.array([-half + 0.5, -half + 0.3, -half + 0.4])
        for v, lab in zip(np.eye(3) * triad_len, ("$x$", "$y$", "$z$")):
            q(o, v, triad_color, lw=0.7)
            if labels:
                ax.text(*(o + 1.3 * v), lab, color=triad_color, fontsize=fs, zorder=30)
    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.set_zlim(-half, half)
    ax.set_box_aspect((1, 1, 1), zoom=zoom)
    ax.view_init(elev=f3.EL, azim=f3.AZ)
    ax.set_axis_off()
    ax.patch.set_visible(False)


def symmetry_band(fig, bg, ax_at, d3, x0, dx, pw, yp, ph, W, H):
    """Four panels on one grain pair: lab frame, augmentation, invariant frame,
    exactly equivariant network (commuting square)."""
    import fig_frames3d as f3
    p = f3.Pair3D(d3)
    I3 = np.eye(3)
    Qr = f3.rot3(f3.VIEW, 50)
    Qm = Qr @ np.diag([1.0, 1.0, -1.0])
    titles = ["Lab frame", "Augmentation", "Invariant frame", "Exactly equivariant"]
    for k, t in enumerate(titles):
        x = x0 + k * dx
        bg.add_patch(FancyBboxPatch((x, yp - 0.012), pw, ph + 0.052,
                                    boxstyle="round,pad=0,rounding_size=0.01",
                                    fc="white", ec=MUTED, lw=0.5, mutation_aspect=W / H))
        fig.text(x + pw / 2, yp + ph + 0.024, t, ha="center", va="center", fontsize=pt(7.8))

    # every panel shows the same pair twice, as given (top) and rotated (bottom),
    # so the panels differ only in what the network sees
    w, h = pw * 0.46, ph * 0.46
    y_top, y_bot = yp + 0.02 + (ph - 0.02 - h), yp + 0.02
    cap_y = yp - 0.003

    def caption(x, txt):
        fig.text(x + pw / 2, cap_y, txt, ha="center", va="bottom", fontsize=pt(6.0), color=INK)

    def stack(x, Qs, ww=w, hh=h, **kw):
        for Q, b in zip(Qs, (y_top + h - hh, y_bot)):
            draw_pair(ax_at(x, b, ww, hh, projection="3d"), p, Q, half=2.4, zoom=1.5,
                      alpha_j=0.85, g_len=1.7, g_head=0.35, **kw)

    # 1 lab frame: components in the fixed x, y, z; they change under rotation
    x = x0
    wb, hb = pw * 0.64, ph * 0.5
    stack(x + (pw - wb) / 2, [I3, Qr], ww=wb, hh=hb, arrows=("u", "g"), labels=False,
          triad=True, triad_color=INK, triad_len=1.3, triad_at="left")
    caption(x, "inputs change")
    # 2 augmentation: rotated and mirrored copies are added to the training set
    x = x0 + dx
    wa, ha = pw / 2.15, ph / 2.6
    for k, (Q, name) in enumerate([(I3, "original"), (Qr, "rotated"), (Qm, "mirrored")]):
        l = x + [0.0, pw - wa, 0.0][k]
        b = yp + [ph - ha, (ph - ha) / 2 + 0.018, 0.042][k]
        draw_pair(ax_at(l, b, wa, ha, projection="3d"), p, Q, arrows=("g",), labels=False,
                  triad=True, triad_len=1.3, half=2.4, zoom=1.5, alpha_j=0.85,
                  g_len=1.7, g_head=0.35)
        if k == 0:      # label to the right, the space below is taken by the mirrored copy
            fig.text(l + wa + 0.004, b + ha / 2, name, ha="left", va="center",
                     fontsize=pt(6.2), color=INK)
        else:
            fig.text(l + wa / 2, b - 0.001, name, ha="center", va="top", fontsize=pt(6.2),
                     color=INK)
    caption(x, "rotated copies in training")
    # 3 invariant frame: the axes are built from the pair and turn with it
    x = x0 + 2 * dx
    stack(x + (pw - wb) / 2, [I3, Qr], ww=wb, hh=hb, arrows=("g",), labels=False,
          frame_triad=True, triad_len=2.0)
    caption(x, "inputs unchanged")
    # 4 exactly equivariant: raw components in, hidden features that rotate with
    #   the specimen, one output
    x = x0 + 3 * dx
    bx, bw = x + w + 0.012, 0.034
    stack(x + 0.01, [I3, Qr], arrows=("u", "g"), labels=False, triad=True, triad_color=INK,
          triad_len=1.3, triad_at="left")
    bg.add_patch(FancyBboxPatch((bx, yp + 0.01), bw, ph - 0.02,
                                boxstyle="round,pad=0,rounding_size=0.006",
                                fc="#e9f0f8", ec=GRAPH, lw=0.6, mutation_aspect=W / H))
    for k, b in enumerate((y_top, y_bot)):
        yc = b + h / 2
        for p0, p1 in (((x + w, yc), (bx, yc)), ((bx + bw, yc), (bx + bw + 0.012, yc))):
            fig.patches.append(FancyArrowPatch(p0, p1, transform=fig.transFigure,
                                               arrowstyle="-|>", mutation_scale=5,
                                               color=INK2, lw=0.6, zorder=3))
        fig.text(bx + bw + 0.015, yc, r"$\Pi_{ij}$", ha="left", va="center", fontsize=pt(7.5))
        # hidden feature: a vector that the rotated input rotates along (in-image
        # rotation, since Qr turns about the viewing axis)
        ang = np.deg2rad(70 + (0 if k == 0 else 50))
        cxy = np.array([bx + bw / 2, yc + (0.012 if k == 0 else -0.012)])
        r = np.array([0.013, 0.013 * W / H])
        d = np.array([np.cos(ang), np.sin(ang)]) * r
        fig.patches.append(FancyArrowPatch(cxy - d, cxy + d, transform=fig.transFigure,
                                           arrowstyle="-|>", mutation_scale=5,
                                           color=GRAPH, lw=1.0, zorder=4))
    fig.text(bx + bw / 2, yp + ph / 2, "network", rotation=90, ha="center", va="center",
             fontsize=pt(5.8))
    fig.text(bx + bw + 0.028, yp + ph / 2, "=", ha="center", va="center", fontsize=pt(9))
    caption(x, "features rotate, output same")


# ---------------------------------------------------------------- layout
def main():
    d3, d2 = Spec3D(), Spec2D()
    W, H = 7.2, 7.2
    YB = 0.305                              # top of the model band
    S = (1 - YB) / 0.71                     # top half: the 0.29..1.0 layout, rescaled
    ty = lambda y: YB + (y - 0.29) * S      # noqa: E731
    th = lambda h: h * S                    # noqa: E731
    fig = plt.figure(figsize=(W, H))

    def ax_at(l, b, w, h, **kw):
        return fig.add_axes([l, b, w, h], **kw)

    bg = ax_at(0, 0, 1, 1)                  # background layer, drawn before the 3D axes
    bg.set_xlim(0, 1)
    bg.set_ylim(0, 1)
    bg.axis("off")

    cx = [0.185, 0.455]                 # column centres: polycrystal, graph
    tx = [0.615, 0.745, 0.875]          # target column lefts
    tw = 0.125

    # column headers
    for x, t in [(cx[0], "Polycrystal"), (cx[1], "Grain graph"), (0.775, "Targets")]:
        fig.text(x, ty(0.975), t, ha="center", fontsize=pt(9.5))
    for x in (0.32, 0.59):
        fig.patches.append(FancyArrowPatch((x - 0.008, ty(0.979)), (x + 0.008, ty(0.979)),
                                           transform=fig.transFigure, arrowstyle="-|>",
                                           mutation_scale=9, color=MUTED, lw=0.7))

    # ---- lane 1: 2D
    y2, h2 = ty(0.715), th(0.225)
    w2 = h2 * H / W
    fig.text(0.012, y2 + h2 / 2, "2D cubic SiC", rotation=90, ha="center",
             va="center", fontsize=pt(9))
    d2.polycrystal(ax_at(cx[0] - w2 / 2, y2, w2, h2))
    g2 = d2.graph(ax_at(cx[1] - w2 / 2, y2, w2, h2))
    tw2 = 0.105
    th2 = tw2 * W / H
    d2.targets([ax_at(x + (tw - tw2) / 2, y2 + (h2 - th2) / 2, tw2, th2) for x in tx])
    for x, sym in zip(tx, [r"$\Psi_i$", r"$\Phi_i$", r"$\Pi_{ij}$"]):
        fig.text(x + tw / 2, y2 + h2 - th(0.025), sym, ha="center", va="bottom",
                 fontsize=pt(8.5))

    # ---- between the lanes: colour bars, target names, homogenization
    small_cbar(fig, [cx[0] - 0.045, ty(0.675), 0.09, th(0.011)], ORIENT2D, Normalize(0, 90),
               [0, 45, 90], [r"$0^\circ$", r"$45^\circ$", r"$90^\circ$"],
               title=r"Orientation $\theta$ (mod $90^\circ$)")
    cmap3 = ORIENT3D
    small_cbar(fig, [cx[0] - 0.045, ty(0.615), 0.09, th(0.011)], cmap3, Normalize(0, 1),
               [0, 1], [r"$\perp z$", r"$\parallel z$"],
               title=r"$c$-axis inclination $|c_z|$")
    words = ["Elastic\nenergy\nper grain", "Thermal\ndissipation\nper grain",
             "Kapitza\ndissipation\nper boundary"]
    for x, word in zip(tx, words):
        fig.text(x + tw / 2, ty(0.712), word, ha="center", va="top", fontsize=pt(7.5),
                 color=INK, linespacing=1.15)
    small_cbar(fig, [0.715, ty(0.630), 0.17, th(0.011)], FIELD_CMAP, Normalize(0, 1),
               [0, 1], ["Low", "High"])
    fig.text(0.78, ty(0.603),
             r"$\sum_i\;\Psi_i \to \mathbb{C}^\mathrm{eff}\qquad"
             r"\sum_i\;\Phi_i+\sum_{ij}\;\Pi_{ij} \to \mathbb{K}^\mathrm{eff}$",
             ha="center", va="top", fontsize=pt(8), color=INK)

    # ---- lane 2: 3D
    y1, h1 = ty(0.315), th(0.28)
    w3 = h1 * H / W
    fig.text(0.012, y1 + h1 / 2, "3D hexagonal SiC", rotation=90, ha="center",
             va="center", fontsize=pt(9))
    d3.polycrystal(ax_at(cx[0] - w3 / 2, y1, w3, h1, projection="3d"))
    g3 = d3.graph(ax_at(cx[1] - w3 / 2, y1, w3, h1, projection="3d"))
    th3 = tw * W / H
    d3.targets([ax_at(x, y1 + (h1 - th3) / 2, tw, th3, projection="3d") for x in tx])

    # ---- between the lanes, graph column: the targets live on nodes and edges
    def fig_xy(ax, pt):
        return fig.transFigure.inverted().transform(ax.transData.transform(pt))

    yl = ty(0.648)
    labels = [(r"$\Psi_i,\ \Phi_i$ per grain", cx[1] - 0.078, 0),
              (r"$\Pi_{ij}$ per boundary", cx[1] + 0.078, 1)]
    for txt, xl, k in labels:
        fig.text(xl, yl, txt, ha="center", va="center", fontsize=pt(8.5))
        for (ax, *pts), dy in ((g2, th(0.014)), (g3, -th(0.014))):
            tgt = fig_xy(ax, pts[k])
            fig.add_artist(plt.Line2D([xl, tgt[0]], [yl + dy, tgt[1]],
                                      color=INK2, lw=0.45, alpha=0.9))

    # ---- band: model and where symmetry enters
    fig.add_artist(plt.Line2D([0.012, 0.988], [YB, YB], color=MUTED, lw=0.5))
    fig.text(0.012, YB - 0.018, "Model", fontsize=pt(9.5), va="top")
    model_stack(ax_at(0.025, 0.03, 0.23, YB - 0.082))
    fig.text(0.27, YB - 0.018, "Where symmetry enters", fontsize=pt(9.5), va="top")
    symmetry_band(fig, bg, ax_at, d3, x0=0.27, dx=0.183, pw=0.17,
                  yp=0.03 + 0.012, ph=YB - 0.058 - 0.064, W=W, H=H)

    for ext in ("pdf", "png"):
        fig.savefig(HERE / "figs" / f"fig_overview.{ext}", dpi=300, facecolor="white")
    print(f"3D: {len(d3.pos)} grains, {len(d3.E)} boundaries; "
          f"2D: {len(d2.xy)} grains, {len(d2.edges)} boundaries")


if __name__ == "__main__":
    main()
