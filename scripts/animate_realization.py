#!/usr/bin/env python
"""Animated story of one realization: microstructure -> loading -> results.

Four phases, then a seamless loop back to the start:
  1. the microstructure fades in; crystal orientation is encoded as
     texture, not color: each grain carries parallel hatch lines along one
     crystal axis, rotated by its theta. Cubic caveat: the crystal is
     pi/2-periodic about [001] but a single line family is pi-periodic, so
     grains with perpendicular hatching are physically equivalent (the
     on-figure caption says so). Color stays reserved for the result
     fields.
  2. the loading ramps up: the mesh deforms under the applied strain
     (displacements amplified to be visible) while a panel left of the
     image counts the loading values up and a compass there shows the
     temperature-gradient direction
  3. grain fills crossfade to the resulting energy density (Reds)
  4. then to log10 dissipation (Blues); finally the load releases and the
     fills return to neutral so the loop closes.

The mesh is the solver's actual triangulation (same readers as
plot_mesh.py); per-grain fields come from the cache in material order.

Usage:
  python scripts/animate_realization.py 2068
  python scripts/animate_realization.py 2068 --fps 15 --dpi 100 --save out.gif
Writes results/cubic/anim_r<ID>.gif unless --save is given (mp4 if ffmpeg exists
and the save path ends in .mp4).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import Normalize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import plot_mesh  # noqa: E402  (reuses the mesh loading pipeline)

from poly import data as dataio  # noqa: E402

RESULTS = ROOT / "results" / "cubic"

# storyboard (seconds): phase start times and the crossfade length
T_GRAINS_IN = 1.6    # microstructure fade-in complete
T_LOAD = 2.2         # loading ramp starts
T_LOADED = 5.2       # loading ramp complete
T_ENERGY = 6.0       # orientation -> energy crossfade starts
T_DISSIP = 9.2       # energy -> dissipation crossfade starts
T_RELEASE = 12.4     # dissipation -> orientation + unload starts
T_END = 14.4         # loop point
XFADE = 1.0          # crossfade duration


def smoothstep(x: np.ndarray | float) -> np.ndarray | float:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def ramp(t: float, t0: float, dt: float) -> float:
    """0 before t0, smooth rise over dt, 1 after."""
    return float(smoothstep((t - t0) / dt))


def boundary_segment_indices(elems: np.ndarray) -> np.ndarray:
    """(S, 2) node index pairs of edges owned by two grains or the domain
    boundary (same rule as plot_mesh.grain_boundary_segments, but returning
    indices so the segments can follow the deforming nodes)."""
    owner: dict[tuple[int, int], set[int]] = {}
    for n1, n2, n3, mat in elems:
        for a, b in ((n1, n2), (n2, n3), (n1, n3)):
            owner.setdefault((min(a, b), max(a, b)), set()).add(mat)
    return np.array([e for e, mats in owner.items() if len(mats) != 1]) - 1


def orientation_hatch_segments(nodes_um: np.ndarray, tris: np.ndarray,
                               mats: np.ndarray, theta: np.ndarray,
                               spacing: float) -> np.ndarray:
    """Parallel hatch lines per grain along one crystal axis, rotated by
    the grain's orientation. A single line family is pi-periodic while the
    cubic crystal is pi/2-periodic about [001], so grains hatched at right
    angles to each other are physically equivalent. Lines are clipped per
    (convex) triangle; one global line grid per grain keeps them continuous
    across the grain's triangles. Returns (S, 2, 2) segment endpoints."""
    segs = []
    P = nodes_um[tris - 1]  # (E, 3, 2)
    for g in range(len(theta)):
        tri_pts = P[mats - 1 == g]
        ct, st = np.cos(theta[g]), np.sin(theta[g])
        R = np.array([[ct, -st], [st, ct]])
        loc = tri_pts @ R  # triangle corners in the crystal frame
        for dim in (1,):  # lines run along the crystal x-axis
            other = 1 - dim
            for tri in loc:
                d = tri[:, dim]
                for o in np.arange(np.ceil(d.min() / spacing),
                                   np.floor(d.max() / spacing) + 1) * spacing:
                    pts = []
                    for i in range(3):
                        a, b = tri[i], tri[(i + 1) % 3]
                        da, db = a[dim] - o, b[dim] - o
                        if da == db:
                            continue
                        t = da / (da - db)
                        if 0.0 <= t <= 1.0:
                            pts.append(a + t * (b - a))
                    if len(pts) < 2:
                        continue
                    pts = np.asarray(pts)
                    i0, i1 = pts[:, other].argmin(), pts[:, other].argmax()
                    if i0 != i1:
                        segs.append(np.stack([pts[i0], pts[i1]]) @ R.T)
    return np.asarray(segs)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("realization", type=int, help="realization index (0-based)")
    ap.add_argument("--meshes", type=Path, default=plot_mesh.DATA_DIR / "meshes" / "meshes")
    ap.add_argument("--cache", type=Path, default=plot_mesh.DATA_DIR / "cache")
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--dpi", type=int, default=90)
    ap.add_argument("--amp", type=float, default=None,
                    help="displacement amplification (default: sized so the "
                         "largest displacement is 4%% of the domain)")
    ap.add_argument("--save", type=Path, default=None,
                    help="output path (default: results/cubic/anim_r<ID>.gif)")
    args = ap.parse_args()
    idx = args.realization

    c = dataio.load_cache(args.cache)
    if not 0 <= idx < c.Nr:
        sys.exit(f"realization {idx} out of range [0, {c.Nr})")
    o0, o1 = int(c.node_offsets[idx]), int(c.node_offsets[idx + 1])

    nodes, elems, n_regions = plot_mesh.load_mesh(args.meshes, idx)
    if n_regions != o1 - o0:
        sys.exit(f"mesh has {n_regions} grains but cache row has {o1 - o0}")
    tris, mats = elems[:, :3], elems[:, 3]
    seg_idx = boundary_segment_indices(elems)
    ext = float(c.manifest["domain_extent_m"]) * 1e6  # μm

    # loading and the (amplified) affine deformation x -> x + s*amp*E@x
    exx, exy, eyy, T, g1, g2 = (float(v) for v in c.inputs[idx])
    E = np.array([[exx, exy], [exy, eyy]])
    disp = nodes @ E.T  # m, at full load
    amp = args.amp or 0.1 * ext / (np.linalg.norm(disp * 1e6, axis=1).max())

    def coords(s: float) -> np.ndarray:
        """Node coordinates in μm at load fraction s."""
        return (nodes + s * amp * disp) * 1e6

    # per-element RGBA for the result fields (colors follow plot_mesh.py);
    # orientation is texture, so the resting fill is a neutral gray
    theta = np.asarray(c.theta[o0:o1])
    wdens = np.asarray(c.energy[o0:o1]) / np.asarray(c.area[o0:o1])
    logd = np.log10(np.asarray(c.dissip[o0:o1]))
    norm_e = Normalize(wdens.min(), wdens.max())
    norm_d = Normalize(logd.min(), logd.max())
    col_e = plt.get_cmap("Reds")(norm_e(wdens))[mats - 1]
    col_d = plt.get_cmap("Blues")(norm_d(logd))[mats - 1]
    base = np.tile(matplotlib.colors.to_rgba("#f2f4f7"), (len(mats), 1))
    white = np.ones_like(base)

    # orientation texture: one line family per grain, ~6 lines across a
    # typical grain
    spacing = 0.16 * np.sqrt(ext * ext / n_regions)
    hsegs0 = orientation_hatch_segments(nodes * 1e6, tris, mats, theta, spacing)

    fig = plt.figure(figsize=(11.0, 7.4), dpi=args.dpi)
    ax = fig.add_axes([0.305, 0.085, 0.555, 0.82])
    pad = 0.06 * ext
    ax.set_xlim(-pad, ext + pad)
    ax.set_ylim(-pad, ext + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("x [μm]")
    ax.set_ylabel("y [μm]")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    xy0 = coords(0.0)
    # stroke each triangle in its own fill color: hides the triangulation
    # while closing the antialiasing seams between adjacent fills
    pc = PolyCollection(xy0[tris - 1], facecolors=white, edgecolors=white,
                        linewidths=0.3, zorder=1)
    ax.add_collection(pc)
    hatch = LineCollection(hsegs0, colors="#1f2933", linewidths=0.45,
                           alpha=0.0, zorder=2)
    ax.add_collection(hatch)
    gb = LineCollection(xy0[seg_idx], colors="#1f2933", linewidths=0.9,
                        zorder=3)
    ax.add_collection(gb)

    # one colorbar axes per result field, visibility switched with the phases
    cbars = {}
    for key, cmap, norm, label, z in (
        ("e", "Reds", norm_e, "energy density [J/m²]", 2),
        ("d", "Blues", norm_d, "log10 dissipation [W/m]", 1),
    ):
        cax = fig.add_axes([0.895, 0.12, 0.022, 0.72], zorder=z)
        cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax)
        cb.set_label(label)
        cbars[key] = cax
        cax.set_visible(False)

    # ---- loading panel left of the image: values counting up + a compass
    # showing the temperature-gradient direction
    info = fig.add_axes([0.02, 0.085, 0.24, 0.82])
    info.axis("off")
    info.set_xlim(0, 1)
    info.set_ylim(0, 1)
    ink = "#1f2933"
    info.text(0.06, 0.96, "applied loading", fontsize=12.5, color=ink,
              weight="bold")
    info.text(0.06, 0.905, "strain ε", fontsize=10, color="#616e7c")
    rows = {}
    y = 0.86
    for key in ("exx", "exy", "eyy"):
        rows[key] = info.text(0.10, y, "", fontsize=10.5, family="monospace",
                              color=ink)
        y -= 0.048
    info.text(0.06, 0.665, "temperature", fontsize=10, color="#616e7c")
    rows["T"] = info.text(0.10, 0.62, "", fontsize=10.5, family="monospace",
                          color=ink)
    info.text(0.06, 0.525, "temperature gradient", fontsize=10,
              color="#616e7c")
    rows["g"] = info.text(0.10, 0.48, "", fontsize=10.5, family="monospace",
                          color=ink)

    gnorm = np.hypot(g1, g2)
    u = np.array([g1, g2]) / gnorm if gnorm else np.array([1.0, 0.0])
    figw, figh = fig.get_size_inches()
    cw = 0.13
    comp = fig.add_axes([0.075, 0.135, cw, cw * figw / figh])
    comp.set_xlim(-1.3, 1.3)
    comp.set_ylim(-1.3, 1.3)
    comp.set_aspect("equal")
    comp.axis("off")
    comp.add_patch(plt.Circle((0, 0), 1.0, fill=False, ec="#9aa5b1", lw=1.2))
    for wx, wy, lab in ((1.15, 0, "x"), (0, 1.15, "y")):
        comp.text(wx, wy, lab, fontsize=8.5, ha="center", va="center",
                  color="#9aa5b1")
    garrow = comp.annotate("", xy=(0, 0), xytext=(0, 0),
                           arrowprops=dict(arrowstyle="-|>", lw=2.2,
                                           color=ink, shrinkA=0, shrinkB=0))
    info.text(0.06, 0.075, "∇T direction", fontsize=10, color="#616e7c")
    fig.text(0.02, 0.025,
             "grain hatching = crystal lattice direction "
             "(cubic: perpendicular hatchings are equivalent)",
             fontsize=8.5, color="#616e7c")

    title = ax.set_title("", fontsize=11, pad=12)
    fig.suptitle(f"Realization {idx} — {n_regions} grains, "
                 f"{len(tris)} triangles   (displacements ×{amp:.0f})",
                 fontsize=10.5, y=0.975)

    captions = {
        "grains": "microstructure — hatching shows crystal orientation",
        "load": "applying load  ε, T, ∇T",
        "energy": "result — energy density per grain",
        "dissip": "result — dissipation per grain",
        "release": "releasing load",
    }

    def update(frame: int):
        t = frame / args.fps

        fade_in = ramp(t, 0.0, T_GRAINS_IN)               # white -> orientation
        s = ramp(t, T_LOAD, T_LOADED - T_LOAD)            # load fraction
        we = ramp(t, T_ENERGY, XFADE)                     # orientation -> energy
        wd = ramp(t, T_DISSIP, XFADE)                     # energy -> dissipation
        back = ramp(t, T_RELEASE, T_END - T_RELEASE)      # -> start state
        s *= 1.0 - back

        col = white + fade_in * (base - white)
        col = col + we * (col_e - col)
        col = col + wd * (col_d - col)
        col = col + back * (base - col)

        xy = coords(s)
        pc.set_verts(xy[tris - 1])
        pc.set_facecolors(col)
        pc.set_edgecolors(col)
        gb.set_segments(xy[seg_idx])
        M = np.eye(2) + s * amp * E
        hatch.set_segments(hsegs0 @ M.T)
        hatch.set_alpha(0.4 * fade_in * (1.0 - back))

        a = s if gnorm and s > 0.02 else 0.0
        garrow.xy = tuple(0.92 * s * u)
        garrow.arrow_patch.set_alpha(a)

        show = None if (we < 0.5 or back > 0.5) else ("e" if wd < 0.5 else "d")
        for k, cax in cbars.items():
            cax.set_visible(k == show)

        if back > 0:
            phase = "release"
        elif wd > 0:
            phase = "dissip"
        elif we > 0:
            phase = "energy"
        elif s > 0:
            phase = "load"
        else:
            phase = "grains"
        title.set_text(captions[phase])
        rows["exx"].set_text(f"ε_xx {s * exx:+.2e}")
        rows["exy"].set_text(f"ε_xy {s * exy:+.2e}")
        rows["eyy"].set_text(f"ε_yy {s * eyy:+.2e}")
        rows["T"].set_text(f"T  {s * T:+7.1f} K")
        rows["g"].set_text(f"∇T ({s * g1:+.2f}, {s * g2:+.2f}) K/m")
        return ()

    n_frames = int(T_END * args.fps)
    anim = animation.FuncAnimation(fig, update, frames=n_frames)

    out = args.save or RESULTS / f"anim_r{idx}.gif"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".mp4":
        writer = animation.FFMpegWriter(fps=args.fps)
    else:
        writer = animation.PillowWriter(fps=args.fps)
    anim.save(out, writer=writer)
    print(out)


if __name__ == "__main__":
    main()
