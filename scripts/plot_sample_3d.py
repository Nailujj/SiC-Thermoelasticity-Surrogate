#!/usr/bin/env python
"""Render one realization of the 3D polycrystal dataset (data/3D/cache).

Two views of the same sample:

  default   the grain GRAPH — one node per grain at its volume-weighted
            centroid inside the 10 μm cube, sized by grain volume, edges
            weighted by the real shared interface area (`iface_area`, from the
            mesh-features pass; hairlines if that has not been run).
  --faces   the grain GEOMETRY — the actual Voronoi polyhedra. The dataset
            ships no meshes, so this replays Neper+Gmsh for this one
            realization (1–10 s, bit-exact per the development notes) and caches
            the facets under results/3d/_mesh/. `--shrink` separates the
            grains, `--clip` cuts an octant away to expose the interior.

Reads the cache (poly.data3d), not the raw CSVs: it is verified element-wise
against them and resolves the region→material permutation once.

Color rules follow plot_mesh.py: sequential single-hue per field — Blues for
log10 dissipation, Reds for energy. Fields that take both signs (free energy
with thermal expansion can) switch to a red/blue diverging map with a neutral
gray midpoint so the sign is readable. `orientation` colors each grain by the
inclination of its rotated c-axis, |cos β| ∈ [0, 1]: for transversely isotropic
6H-SiC the constitutive response depends only on where the c-axis points, and
β and π−β are the same crystal, so the scale is not cyclic. `grain` is an
identity coloring (fixed-seed shuffled hues, no scale).

Node values are reordered from solver-region order into material order via
region_to_material.csv, so a node's color and its centroid/orientation are the
same grain.

Usage:
  python scripts/plot_sample_3d.py 0
  python scripts/plot_sample_3d.py 0 --color-by dissipation --edges interface
  python scripts/plot_sample_3d.py 0 --faces --clip --color-by grain
  python scripts/plot_sample_3d.py 16 --faces --color-by orientation --shrink 0.85
  python scripts/plot_sample_3d.py 16 --faces --color-by interface --shrink 0.8
Writes results/3d/sample_r<INDEX>_<graph|faces>_<FIELD>.png unless --save.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Line3DCollection

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "3D" / "cache"
RESULTS = ROOT / "results" / "3d"

# Domain edge length (m) — summit_driver default --size 1e-5,1e-5,1e-5.
DOMAIN = 1e-5

# Combined area of all grain markers (pt²), held fixed across grain counts.
TOTAL_MARKER_AREA = 18000.0

INK = "#1f2328"
MUTED = "#6b7280"
FAINT = "#d4d7dc"

# Diverging map for signed fields: two hues, neutral gray midpoint (never a
# hue at the middle, never a rainbow).
DIVERGING = LinearSegmentedColormap.from_list(
    "red_gray_blue", ["#2166ac", "#7f8a95", "#b2182b"]
)


# ------------------------------------------------------------
# Loading
# ------------------------------------------------------------

def load_sample(index):
    """Load realization `index` from the 3D cache (all fields material order)."""
    sys.path.insert(0, str(ROOT))
    from poly.data3d import load_cache_3d

    c = load_cache_3d(CACHE)
    if not 0 <= index < c.Nr:
        raise IndexError(f"realization {index} outside 0..{c.Nr - 1}")
    s, e = int(c.node_offsets[index]), int(c.node_offsets[index + 1])
    es, ee = int(c.edge_offsets[index]), int(c.edge_offsets[index + 1])
    inp = np.asarray(c.inputs[index])

    def edge_opt(name):
        arr = getattr(c, name)
        return None if arr is None else np.asarray(arr[es:ee])

    def node_opt(name):
        arr = getattr(c, name)
        return None if arr is None else np.asarray(arr[s:e])

    return {
        "index": index,
        "seed": int(c.seed[index]),
        "ngrains": int(c.ngrains[index]),
        "strain": inp[:6],
        "T": float(inp[6]),
        "gradient": inp[7:10],
        "volumes": np.asarray(c.vol[s:e]),
        "positions": np.asarray(c.xyz[s:e]),
        "caxis": np.asarray(c.caxis[s:e]),
        "edges": np.asarray(c.edges[es:ee]),
        "energies": np.asarray(c.energy[s:e]),
        "dissipation": np.asarray(c.dissip[s:e]),
        "interface_dissipation": np.asarray(c.edge_dissip[es:ee]),
        "iface_area": edge_opt("iface_area"),
        "surf": node_opt("surf"),
        "bnd_area": node_opt("bnd_area"),
    }


# ------------------------------------------------------------
# Derived quantities
# ------------------------------------------------------------

# The c-axis comes from the cache, which uses the solver convention c = Rᵀẑ.
# An earlier version of this script computed c = Rẑ itself — the naive one.
# The 3D alignment gate settles it: transpose correlates the Voigt prediction
# with the measured energy density at +0.32, naive at +0.03
# (the development notes, "3D c-axis convention").


FIELDS = {
    "energy": ("Free energy per grain  [J]", "Reds"),
    "energy_density": ("Free energy density  [J/m³]", "Reds"),
    "dissipation": ("log₁₀ dissipation per grain  [W]", "Blues"),
    "dissipation_density": ("log₁₀ dissipation density  [W/m³]", "Blues"),
    "volume": ("Grain volume  [μm³]", "Greens"),
    "orientation": ("c-axis inclination  |cos β|", "Purples"),
    "surf": ("Grain surface area  [μm²]", "Oranges"),
    "bnd_frac": ("Domain-face contact  bnd_area / surf", "Oranges"),
    "grain": (None, None),
}

# Per-FACET fields. Separate from FIELDS because these are edge-level targets
# painted on the grain-grain faces, not per-grain values spread over a grain's
# whole hull — they need `facet_partner`, so they only exist in the --faces and
# HTML views. Greys, not the thermal Blues: the same convention plot_sample()
# uses for `--edges interface` (a different quantity on a different scale).
FACET_FIELDS = {
    "interface": ("log₁₀ Kapitza dissipation per interface  [W]", "Greys"),
}


def grain_field(sample, name):
    """Return (values, label, cmap, norm) for the chosen per-grain field."""
    vol = sample["volumes"]
    if name == "energy":
        values = sample["energies"]
    elif name == "energy_density":
        values = sample["energies"] / vol
    elif name == "dissipation":
        values = np.log10(sample["dissipation"])
    elif name == "dissipation_density":
        values = np.log10(sample["dissipation"] / vol)
    elif name == "volume":
        values = vol * 1e18  # m³ → μm³
    elif name == "orientation":
        values = np.abs(sample["caxis"][:, 2])
    elif name == "surf":
        _require_mesh(sample, "surf")
        values = sample["surf"] * 1e12              # m² → μm²
    elif name == "bnd_frac":
        _require_mesh(sample, "bnd_area")
        values = sample["bnd_area"] / sample["surf"]
    else:
        raise ValueError(name)

    label, cmap_name = FIELDS[name]
    signed = values.min() < 0 < values.max()
    if signed:
        cmap = DIVERGING
        lim = np.abs(values).max()
        norm = Normalize(-lim, lim)
    else:
        # Trim the pale end: the lightest steps vanish against the surface.
        cmap = _trim(cmap_name)
        norm = Normalize(values.min(), values.max())
    return values, label, cmap, norm


def _require_mesh(sample, key):
    if sample.get(key) is None:
        raise SystemExit(
            f"'{key}' needs the mesh-derived arrays — run:\n"
            f"  python3 data/3D/polydata3d.py mesh-features cache --neper ... "
            f"--mesh-converter ...")


def edge_widths(sample, lo=0.35, hi=3.2):
    """Line width per edge ∝ √(shared interface area), i.e. its linear size.

    Falls back to a constant hairline when the mesh features are absent — in
    that case an edge means adjacency and nothing more.
    """
    a = sample["iface_area"]
    if a is None:
        return 0.6
    r = np.sqrt(a / a.max())
    return lo + (hi - lo) * r


def _trim(cmap_name, lo=0.25, hi=0.95):
    """Drop the palest steps of a sequential map — they vanish on white."""
    base = plt.get_cmap(cmap_name)
    return LinearSegmentedColormap.from_list(
        f"{cmap_name}_trim", base(np.linspace(lo, hi, 256))
    )


def grain_colors(ngrains, seed=0):
    """Identity coloring — hues only separate neighbours, they carry no scale."""
    rng = np.random.default_rng(seed)
    hues = plt.get_cmap("tab20")(np.arange(ngrains) % 20)
    return hues[rng.permutation(ngrains)]


# ------------------------------------------------------------
# Plot
# ------------------------------------------------------------

def draw_domain(ax, size_um):
    """Faint wireframe of the RVE cube, for depth reference."""
    corners = np.array(list(itertools.product([0, size_um], repeat=3)))
    segs = [
        (a, b)
        for i, a in enumerate(corners)
        for b in corners[i + 1:]
        if np.count_nonzero(a != b) == 1
    ]
    ax.add_collection3d(Line3DCollection(segs, colors=FAINT, linewidths=1.0))


def plot_sample(sample, color_by="energy", edge_mode="plain", show_caxis=False,
                label_grains=False, elev=22, azim=-58):
    pos = sample["positions"] * 1e6  # m → μm
    vol = sample["volumes"]
    size_um = DOMAIN * 1e6

    subtitle = (f"seed {sample['seed']}   ·   node size ∝ grain volume   ·   "
                + ("edge width ∝ √(shared interface area)"
                   if sample["iface_area"] is not None
                   else "edges = shared grain boundaries (no mesh features)"))
    fig = plt.figure(figsize=(9.0, 8.6))
    ax = fig.add_axes((0.01, 0.075, 0.86, 0.825), projection="3d")
    ax.set_box_aspect((1, 1, 1), zoom=1.12)
    draw_domain(ax, size_um)

    # Two scales can share the frame (grains + interfaces), so give each its
    # own bar and never its own hue twice.
    node_bar = color_by != "grain"
    edge_bar = edge_mode == "interface"
    if node_bar and edge_bar:
        node_rect, edge_rect = (0.905, 0.46, 0.018, 0.38), (0.905, 0.13, 0.018, 0.22)
    else:
        node_rect = edge_rect = (0.905, 0.28, 0.018, 0.42)

    def colorbar(mappable, rect, label):
        cb = fig.colorbar(mappable, cax=fig.add_axes(rect))
        cb.set_label(label, color=INK, fontsize=9)
        cb.ax.tick_params(labelsize=8, colors=MUTED)
        cb.outline.set_visible(False)

    # --- adjacency edges (drawn first, so grains sit on top) ---
    edges = sample["edges"]
    segs = pos[edges]
    if edge_mode == "interface":
        # Greys, not the thermal Blues: an interface value is a different
        # quantity on a different scale than the per-grain one.
        d = np.log10(sample["interface_dissipation"])
        norm_e = Normalize(d.min(), d.max())
        cmap_e = _trim("Greys", lo=0.30, hi=0.90)
        ax.add_collection3d(
            Line3DCollection(segs, colors=cmap_e(norm_e(d)),
                             linewidths=edge_widths(sample), alpha=0.8)
        )
        colorbar(plt.cm.ScalarMappable(norm=norm_e, cmap=cmap_e), edge_rect,
                 "log₁₀ Kapitza dissipation per interface  [W]")
    elif edge_mode == "plain":
        ax.add_collection3d(
            Line3DCollection(segs, colors="#9aa0a6",
                             linewidths=edge_widths(sample), alpha=0.35)
        )

    # --- grains: projected area ∝ V^(2/3), i.e. a sphere of that volume ---
    # Normalized so the total marker area is the same at 10 grains and at 300 —
    # scaling off vol.max() alone turns a dense realization into one blob.
    v23 = vol ** (2.0 / 3.0)
    sizes = TOTAL_MARKER_AREA * v23 / v23.sum() + 8.0
    if color_by == "grain":
        ax.scatter(*pos.T, s=sizes, c=grain_colors(sample["ngrains"]),
                   depthshade=False, edgecolors="white", linewidths=0.6)
    else:
        values, label, cmap, norm = grain_field(sample, color_by)
        sc = ax.scatter(*pos.T, s=sizes, c=values, cmap=cmap, norm=norm,
                        depthshade=False, edgecolors="white", linewidths=0.6)
        colorbar(sc, node_rect, label)

    # --- optional c-axis quiver (the only orientation dof the physics sees) ---
    if show_caxis:
        c = sample["caxis"]
        # Half-length tracks the marker radius, so the bars stay readable at
        # any grain count.
        v13 = vol ** (1.0 / 3.0)
        arrow = 2.5 * size_um * v13 / v13.sum()
        ax.quiver(*pos.T, *(c * arrow[:, None]).T, color=INK, linewidths=0.9,
                  arrow_length_ratio=0.0, alpha=0.85)
        ax.quiver(*pos.T, *(-c * arrow[:, None]).T, color=INK, linewidths=0.9,
                  arrow_length_ratio=0.0, alpha=0.85)

    _finish(fig, ax, sample, size_um, subtitle, elev, azim,
            pos=pos if label_grains else None)
    return fig


def _finish(fig, ax, sample, size_um, subtitle, elev, azim, pos=None):
    """Recessive axes, title, loading footer — shared by both renderers."""
    # --- axes: recessive ---
    ax.set_box_aspect((1, 1, 1))
    for axis, setter in ((ax.xaxis, ax.set_xlabel), (ax.yaxis, ax.set_ylabel),
                         (ax.zaxis, ax.set_zlabel)):
        axis.set_pane_color((1, 1, 1, 0))
        axis._axinfo["grid"].update(color=FAINT, linewidth=0.5)
        # filled grains otherwise sit inside a heavy black wire box
        axis._axinfo["axisline"].update(color=FAINT, linewidth=0.8)
        axis._axinfo["tick"].update(color=FAINT)
        axis.line.set_color(FAINT)      # mpl>=3.8 draws this one, not axisline
    ax.set_xlim(0, size_um), ax.set_ylim(0, size_um), ax.set_zlim(0, size_um)
    ax.set_xticks([0, 5, 10]), ax.set_yticks([0, 5, 10]), ax.set_zticks([0, 5, 10])
    ax.set_xlabel("x  [μm]", fontsize=9, color=MUTED)
    ax.set_ylabel("y  [μm]", fontsize=9, color=MUTED)
    ax.set_zlabel("z  [μm]", fontsize=9, color=MUTED)
    ax.tick_params(labelsize=8, colors=MUTED)
    ax.view_init(elev=elev, azim=azim)

    if pos is not None:
        # Material index — the column this grain occupies in the CSVs. Drawn as
        # 2D annotations on the projected positions: an mpl3d Text3D shares one
        # depth with the whole scatter collection and disappears behind it.
        halo = [path_effects.withStroke(linewidth=1.8, foreground="white")]
        for i, p in enumerate(pos):
            x2, y2, _ = proj3d.proj_transform(*p, ax.get_proj())
            ax.annotate(str(i), (x2, y2), xycoords="data", ha="center",
                        va="center", fontsize=7, color=INK, zorder=10,
                        path_effects=halo)

    e = sample["strain"]
    g = sample["gradient"]
    fig.text(
        0.5, 0.955,
        f"3D polycrystal, realization {sample['index']} — "
        f"{sample['ngrains']} grains, {sample['edges'].shape[0]} adjacencies",
        ha="center", fontsize=14, color=INK,
    )
    fig.text(
        0.5, 0.919,
        subtitle,
        ha="center", fontsize=9, color=MUTED,
    )
    fig.text(
        0.5, 0.043,
        "ε (Voigt) = [" + ", ".join(f"{v:+.2e}" for v in e) + "]",
        ha="center", fontsize=8.5, color=MUTED, family="monospace",
    )
    fig.text(
        0.5, 0.015,
        f"T = {sample['T']:+.2f} K   ·   "
        "∇θ = [" + ", ".join(f"{v:+.3f}" for v in g) + "] K/m",
        ha="center", fontsize=8.5, color=MUTED, family="monospace",
    )


# ------------------------------------------------------------
# Grain geometry — regenerated on demand
# ------------------------------------------------------------

TOOLS = Path("/data/NFS/potato/juschmid/psaap-iv/tools")
NEPER = TOOLS / "local" / "bin" / "neper"
GMSH = TOOLS / "gmsh-4.15.2-Linux64" / "bin" / "gmsh"
CONVERTER = ROOT / "data" / "meshgen" / "mesh_converters.py"
MESH_CACHE = RESULTS / "_mesh"


def grain_facets(sample, neper=NEPER, gmsh=GMSH, converter=CONVERTER,
                 refresh=False):
    """Exterior triangles of every grain, from a freshly regenerated mesh.

    The dataset ships no meshes, so this replays Neper+Gmsh for this one
    realization (seconds; bit-exact per the development notes) and keeps the
    result in results/3d/_mesh/ so re-renders are instant. Returns
    (tri (F,3,3) [m], owner (F,) grain index, centroid (G,3) [m]).

    A facet is exterior when it bounds two different grains, or the domain —
    the same classification polydata3d.measure_mesh_3d uses to measure areas.
    """
    import os
    import subprocess
    import tempfile

    MESH_CACHE.mkdir(parents=True, exist_ok=True)
    npz = MESH_CACHE / f"r{sample['index']:05d}.npz"
    if npz.exists() and not refresh:
        d = np.load(npz)
        return d["tri"], d["owner"], d["centroid"]

    d3 = ROOT / "data" / "3D"
    sys.path.insert(0, str(d3))
    # neper needs its own libs; keep the caller from having to set this
    lib = os.pathsep.join([str(TOOLS / "local" / "lib"),
                           str(TOOLS / "local" / "lib64")])
    os.environ["LD_LIBRARY_PATH"] = lib + os.pathsep + os.environ.get(
        "LD_LIBRARY_PATH", "")
    import mesh_analysis
    import summit_driver as sd

    ng, seed = sample["ngrains"], sample["seed"]
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        try:
            tess = sd.generate_tessellation(
                str(neper), td, ng, seed,
                sd.build_domain_string("cube", "1e-5,1e-5,1e-5"), "voronoi")
            geo = sd.regularize_and_export_geo(str(neper), td, tess, 0.5, True)
            _, clmax = sd.auto_element_size(ng, "cube", "1e-5,1e-5,1e-5", 0.55)
            msh = td / "poly_reg.msh"
            sd.run_gmsh(str(gmsh), geo, msh, rcl=1.0,
                        clmin=clmax / sd.CLMIN_DIVISOR, clmax=clmax)
            yaml_mesh = td / "poly.mesh.yaml"
            sd.convert_msh_to_yaml(Path(converter), msh, yaml_mesh)
        except (FileNotFoundError, subprocess.CalledProcessError) as exc:
            raise SystemExit(
                f"could not regenerate the mesh ({exc}).\n"
                f"--faces needs neper and gmsh; pass --neper/--gmsh if they are "
                f"not at {TOOLS}") from exc
        _, nodes, elems, _ = mesh_analysis.read_polycrystal_mesh(yaml_mesh)

    tets, mat = elems[:, :4] - 1, elems[:, 4] - 1
    F = np.stack([tets[:, [1, 2, 3]], tets[:, [0, 2, 3]],
                  tets[:, [0, 1, 3]], tets[:, [0, 1, 2]]], axis=1).reshape(-1, 3)
    own = np.repeat(mat, 4)
    key = np.sort(F, axis=1)
    order = np.lexsort((key[:, 2], key[:, 1], key[:, 0]))
    k, ow, Fo = key[order], own[order], F[order]
    new = np.ones(len(k), bool)
    new[1:] = np.any(k[1:] != k[:-1], axis=1)
    start = np.flatnonzero(new)
    cnt = np.diff(np.append(start, len(k)))
    bnd = start[cnt == 1]                       # domain face
    i0 = start[cnt == 2]
    cross = ow[i0] != ow[i0 + 1]                # grain-grain face, both sides
    faces = np.concatenate([Fo[bnd], Fo[i0[cross]], Fo[(i0 + 1)[cross]]])
    owner = np.concatenate([ow[bnd], ow[i0[cross]], ow[(i0 + 1)[cross]]])

    centroid = np.zeros((ng, 3))
    for g in range(ng):
        centroid[g] = nodes[tets[mat == g]].reshape(-1, 3).mean(0)

    tri = nodes[faces]
    np.savez_compressed(npz, tri=tri, owner=owner, centroid=centroid)
    return tri, owner, centroid


def facet_partner(tri, owner):
    """Grain on the OTHER side of every facet; −1 on the domain skin.

    `grain_facets` emits both sides of a grain-grain face as two triangles that
    index the same three mesh nodes, so their coordinates agree bit for bit and
    grouping identical vertex triples recovers the grain pair — no re-meshing,
    no extra npz key. Checked on r16: 2240 pairs, exactly the 2240 edges the
    cache lists for that realization, and 5228 unmatched facets = the skin.

    Must be called on the RAW facets: `plot_faces`-style shrinking moves the two
    sides toward different centroids and the match is gone.
    """
    keys = np.lexsort((tri[:, :, 2], tri[:, :, 1], tri[:, :, 0]), axis=1)
    v = np.take_along_axis(tri, keys[:, :, None], axis=1).reshape(len(tri), 9)
    order = np.lexsort(v.T[::-1])
    k = v[order]
    new = np.ones(len(k), bool)
    new[1:] = np.any(k[1:] != k[:-1], axis=1)
    start = np.flatnonzero(new)
    both = start[np.diff(np.append(start, len(k))) == 2]
    a, b = order[both], order[both + 1]
    partner = np.full(len(tri), -1, np.int32)
    partner[a], partner[b] = owner[b], owner[a]
    return partner


def facet_field(sample, owner, partner, name="interface"):
    """Return (values, label, cmap, norm) for a FACET_FIELDS entry.

    One value per facet, NaN on the domain skin (and rendered as FAINT via the
    colormap's "bad" color). The color range is clipped to the 2–98th percentile
    of the realization's interface values: the target spans ~7 decades on r16
    but the middle half sits inside 1.3 of them, so the full range paints almost
    every interface the same shade. The `--edges interface` graph view keeps the
    full min/max, hence the "(2-98 %)" in this label — the two scales differ on
    purpose and must not be read against each other.
    """
    if name != "interface":
        raise ValueError(name)

    d = np.log10(sample["interface_dissipation"])
    ng = sample["ngrains"]
    edges = np.sort(np.asarray(sample["edges"]), axis=1)
    code = edges[:, 0].astype(np.int64) * ng + edges[:, 1]
    order = np.argsort(code)

    iface = partner >= 0
    lo = np.minimum(owner[iface], partner[iface]).astype(np.int64)
    hi = np.maximum(owner[iface], partner[iface])
    pos = np.searchsorted(code[order], lo * ng + hi)

    values = np.full(len(owner), np.nan)
    at = np.flatnonzero(iface)
    ok = pos < len(order)
    hit = np.zeros(len(at), bool)
    hit[ok] = code[order][pos[ok]] == (lo * ng + hi)[ok]
    values[at[hit]] = d[order[pos[hit]]]

    label, cmap_name = FACET_FIELDS[name]
    cmap = _trim(cmap_name, lo=0.30, hi=0.90).with_extremes(bad=FAINT)
    return values, f"{label}  (2-98 %)", cmap, Normalize(*np.percentile(d, [2, 98]))


def plot_faces(sample, color_by="grain", shrink=1.0, clip=None,
               elev=22, azim=-58, show_mesh=True, **kw):
    """Draw the actual grain polyhedra of one realization."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    tri, owner, centroid = grain_facets(sample, **kw)
    # before any shrink: facet_partner needs the raw, unmoved vertices
    partner = facet_partner(tri, owner) if color_by in FACET_FIELDS else None
    size_um = DOMAIN * 1e6
    tri = tri * 1e6
    cent = centroid[owner] * 1e6
    # shrink each grain toward its own centroid so the polyhedra separate
    tri = cent[:, None, :] + shrink * (tri - cent[:, None, :])

    keep = np.ones(len(owner), bool)
    n_cut = 0
    if clip is not None:
        # drop the grains whose centroid sits beyond `clip` (a fraction of the
        # domain) on ALL THREE axes — a corner bite. Higher clip = smaller bite.
        cm = centroid / DOMAIN
        cut = (cm[:, 0] > clip) & (cm[:, 1] > clip) & (cm[:, 2] > clip)
        n_cut = int(cut.sum())
        keep = ~cut[owner]

    fig = plt.figure(figsize=(9.0, 8.6))
    ax = fig.add_axes((0.01, 0.075, 0.86, 0.825), projection="3d")
    ax.set_box_aspect((1, 1, 1), zoom=1.12)

    if color_by == "grain":
        colors = grain_colors(sample["ngrains"])[owner]
    else:
        if color_by in FACET_FIELDS:
            values, label, cmap, norm = facet_field(sample, owner, partner,
                                                    color_by)
            colors = cmap(norm(values))       # already one row per facet
        else:
            values, label, cmap, norm = grain_field(sample, color_by)
            colors = cmap(norm(values))[owner]
        cax = fig.add_axes((0.905, 0.28, 0.018, 0.42))
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
        cb.set_label(label, color=INK, fontsize=9)
        cb.ax.tick_params(labelsize=8, colors=MUTED)
        cb.outline.set_visible(False)

    ax.add_collection3d(Poly3DCollection(
        tri[keep], facecolors=colors[keep],
        edgecolors=(1, 1, 1, 0.25) if show_mesh else "none",
        linewidths=0.15 if show_mesh else 0.0))

    bits = [f"seed {sample['seed']}", f"{len(tri)} boundary facets"]
    if shrink < 1.0:
        bits.append(f"grains shrunk to {shrink:g} (cosmetic — no real gaps)")
    if clip is not None:
        bits.append(f"corner cut at {clip:g}   ({n_cut}/{sample['ngrains']} "
                    f"grains removed)")
    _finish(fig, ax, sample, size_um, "   ·   ".join(bits), elev, azim)
    return fig


# ------------------------------------------------------------
# CLI
# ------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("index", type=int, help="realization index (row in the CSVs)")
    p.add_argument("--color-by", default="energy",
                   choices=list(FIELDS) + list(FACET_FIELDS),
                   help="per-grain field coloring the nodes (default: energy); "
                        "'interface' paints the per-interface Kapitza target on "
                        "the grain-grain faces and needs --faces")
    p.add_argument("--edges", dest="edge_mode", default="plain",
                   choices=["plain", "interface", "none"],
                   help="adjacency edges: faint, colored by Kapitza dissipation, or off")
    p.add_argument("--faces", action="store_true",
                   help="draw the real grain polyhedra (regenerates the mesh) "
                        "instead of the graph")
    p.add_argument("--shrink", type=float, default=1.0,
                   help="--faces: shrink each grain toward its centroid to make "
                        "individual polyhedra visible. PURELY COSMETIC — the real "
                        "tessellation is space-filling (grain volumes sum to the "
                        "cube volume to 4e-16). Default 1.0 = no gaps")
    p.add_argument("--clip", nargs="?", type=float, const=0.5, default=None,
                   metavar="FRAC",
                   help="--faces: DROP the grains whose centroid lies beyond FRAC "
                        "of the domain on all three axes, biting a corner out to "
                        "expose the interior. Lower FRAC = bigger bite "
                        "(0.5 removes ~15%% of the grains, 0.3 ~40%%). "
                        "Bare --clip means 0.5")
    p.add_argument("--no-mesh-lines", action="store_true",
                   help="--faces: hide the triangulation")
    p.add_argument("--neper", default=None, help="--faces: path to neper")
    p.add_argument("--gmsh", default=None, help="--faces: path to gmsh")
    p.add_argument("--refresh-mesh", action="store_true",
                   help="--faces: re-run the mesh instead of reusing the cached one")
    p.add_argument("--caxis", action="store_true",
                   help="draw each grain's rotated crystal c-axis")
    p.add_argument("--labels", action="store_true", help="label grains by index")
    p.add_argument("--elev", type=float, default=22.0, help="camera elevation (deg)")
    p.add_argument("--azim", type=float, default=-58.0, help="camera azimuth (deg)")
    p.add_argument("--save", type=Path, default=None, help="output path")
    args = p.parse_args()

    if args.color_by in FACET_FIELDS and not args.faces:
        p.error(f"--color-by {args.color_by} is a per-facet field — it needs "
                f"--faces (the graph view has --edges interface instead)")

    sample = load_sample(args.index)
    print(f"realization {args.index}: {sample['ngrains']} grains, "
          f"{len(sample['edges'])} edges, seed {sample['seed']}")
    print(f"  volume    [μm³]: {sample['volumes'].min()*1e18:.3f} … "
          f"{sample['volumes'].max()*1e18:.3f}  (Σ = {sample['volumes'].sum()*1e18:.1f})")
    print(f"  energy      [J]: {sample['energies'].min():.3e} … {sample['energies'].max():.3e}")
    print(f"  dissipation [W]: {sample['dissipation'].min():.3e} … "
          f"{sample['dissipation'].max():.3e}")

    if args.faces:
        tools = {}
        if args.neper:
            tools["neper"] = args.neper
        if args.gmsh:
            tools["gmsh"] = args.gmsh
        fig = plot_faces(sample, color_by=args.color_by, shrink=args.shrink,
                         clip=args.clip, elev=args.elev, azim=args.azim,
                         show_mesh=not args.no_mesh_lines,
                         refresh=args.refresh_mesh, **tools)
    else:
        fig = plot_sample(sample, color_by=args.color_by, edge_mode=args.edge_mode,
                          show_caxis=args.caxis, label_grains=args.labels,
                          elev=args.elev, azim=args.azim)

    out = args.save
    if out is None:
        RESULTS.mkdir(parents=True, exist_ok=True)
        kind = "faces" if args.faces else "graph"
        out = RESULTS / f"sample_r{args.index}_{kind}_{args.color_by}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
