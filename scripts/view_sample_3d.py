#!/usr/bin/env python
"""Interactive 3D viewer for one realization — writes a self-contained HTML file.

Rotate, zoom and cut the cube open in a browser. Built for a headless box: the
machine that holds this dataset has no DISPLAY, so a native GUI (matplotlib's
Qt/Tk backends, PyVista) would show nothing over SSH. An HTML file opens in
VSCode's Simple Browser, or locally after scp.

    python scripts/view_sample_3d.py 0
    python scripts/view_sample_3d.py 16 --color-by orientation
    python scripts/view_sample_3d.py 16 --color-by interface --shrink 0.8

Controls in the page:
  drag            rotate     ·  scroll  zoom  ·  double-click  reset
  "cut" slider    take a corner bite out of the cube, grain by grain
  field buttons   (top left)  recolor by energy, dissipation, interface, …
  solid / gaps    (top right) close or open the gaps between the grains

The `interface` button paints the per-interface Kapitza target on the
grain-grain faces (the domain skin stays neutral gray — it has no interface
value). A space-filling tessellation shows NONE of those faces from outside:
the cube's whole exterior is domain skin, so on "solid" the interface field is
a uniformly gray box. That is what the gap toggle is for — "gaps" separates the
grains so their shared faces become visible, while the field buttons keep
coloring independently. The two controls and the cut slider compose freely.

The static renderer is scripts/plot_sample_3d.py; geometry comes from the same
`grain_facets()`, so both views show the same regenerated mesh.

HTML size scales with the mesh: ~4 MB at 55 grains, ~30 MB at 400. Pass
--max-facets to subsample for a lighter page.

--compare builds the model-comparison page instead (test realizations only):
three synchronized panels — true | model | error (pred − true) — that rotate
and zoom together. A control bar switches the target (dissipation / energy
density / interface Kapitza), cuts the corner open, toggles the cosmetic
grain gaps, and clicking a grain (or an interface face) turns everything
else translucent gray in all three panels — an interior selection stays
visible through its neighbours; clicking it again, or Reset, restores the
view. The "graph" toggle (ON by default) overlays the GNN's computation
graph on the middle panel — a node at every grain centroid, one tube per
graph edge (= interface) — and turns that panel's polycrystal translucent
so the graph reads through the solid cube. The cut slider cuts the graph
with the grains: a node leaves with its grain, an edge as soon as either
endpoint grain is gone. The "loading" toggle draws the realization's loading as a glyph at
the cube center: ε principal axes (length ∝ |λ|, red arrows point outward
= tension, blue inward = compression) and the ∇θ direction in violet; T
has no direction and stays in the title.
Scale conventions match scripts' static gallery: true and model share one
sequential scale per target (interface clipped to the 2–98th percentile — the
target spans ~7 decades), the error panel is diverging red/blue with white=0.
Models per target are the campaign's best arms (RUNS3D).

    python scripts/view_sample_3d.py 8803 --compare
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from plot_sample_3d import (DOMAIN, FACET_FIELDS, FIELDS,  # noqa: E402
                            grain_colors, grain_facets, grain_field,
                            facet_field, facet_partner, load_sample)

RESULTS = ROOT / "results" / "3d"
N_SHELLS = 12          # slider steps; each grain belongs to exactly one shell

# Lighting per field, and it is a correctness setting, not a cosmetic one.
# plotly shades every facet by its NORMAL. For a per-interface field that is
# the same variable the physics runs on — the Kapitza law is driven by
# (n̂·ĝ)², r = +0.65 on r16 — so shading and signal share both the visual
# channel (brightness) and the underlying quantity, and the two cannot be told
# apart. Facet fields therefore render unlit: color == value, full stop. Depth
# still reads from the gaps, the perspective and the cut slider. Per-grain
# fields keep plotly's defaults, where a hue survives the shading.
LIT = dict(ambient=0.8, diffuse=0.8, specular=0.05)     # plotly defaults
UNLIT = dict(ambient=1.0, diffuse=0.0, specular=0.0)


def _shells(centroid, n_shells=N_SHELLS):
    """Assign each grain a cut order.

    A corner cut at `f` removes grain g exactly when f < min(cx,cy,cz)/L, so
    that minimum IS the grain's cut threshold. Binning it gives nested shells:
    slider step k shows every grain with threshold above the k-th quantile, and
    each facet is stored in exactly one trace instead of once per slider step.
    """
    t = (centroid / DOMAIN).min(axis=1)
    edges = np.quantile(t, np.linspace(0, 1, n_shells + 1))
    edges[0] -= 1e-9
    return np.clip(np.searchsorted(edges, t, side="left") - 1, 0, n_shells - 1), edges


def build_figure(sample, color_by="grain", max_facets=None, n_shells=N_SHELLS,
                 shrink=1.0, skin=True):
    import plotly.graph_objects as go

    tri, owner, centroid = grain_facets(sample)
    # before any subsampling or shrinking — facet_partner matches raw vertices
    partner = facet_partner(tri, owner)
    if not skin:
        # drop the cube's outer surface: it carries no interface value and it is
        # the only thing between the camera and the grain-grain faces
        inner = partner >= 0
        tri, owner, partner = tri[inner], owner[inner], partner[inner]

    if max_facets and len(tri) > max_facets:
        rng = np.random.default_rng(0)
        pick = rng.choice(len(tri), max_facets, replace=False)
        tri, owner, partner = tri[pick], owner[pick], partner[pick]

    tri = tri * 1e6                                    # m → μm

    # Two geometries, switched by the gap toggle. "gaps" pulls each grain onto
    # its own centroid so the polyhedra separate and the interfaces show from
    # outside — PURELY COSMETIC, the tessellation is space-filling and a
    # space-filling cube shows NO interface from outside at all, which is the
    # whole reason the toggle exists.
    geom = {"solid": tri}
    if shrink != 1.0:
        cent = centroid[owner] * 1e6
        geom["gaps"] = cent[:, None, :] + shrink * (tri - cent[:, None, :])
    # a facet field on a solid cube is a uniformly gray box, so start it open
    start = "gaps" if "gaps" in geom and color_by in FACET_FIELDS else "solid"

    shell, _ = _shells(centroid, n_shells)
    fshell = shell[owner]

    # every scalar field, precomputed — the buttons only restyle
    fields = {}
    for name in FIELDS:
        if name == "grain":
            continue
        try:
            values, label, cmap, norm = grain_field(sample, name)
        except SystemExit:
            continue                                   # needs mesh features
        fields[name] = (values, label, norm)

    # Per-facet fields ride the vertexcolor path, not intensity: the domain skin
    # has no interface value and must stay neutral, which one colorscale over a
    # single intensity array cannot express.
    facet_rgb = {}
    for name in FACET_FIELDS:
        values, _, cmap, norm = facet_field(sample, owner, partner, name)
        facet_rgb[name] = (cmap(norm(values))[:, :3] * 255).astype(np.uint8)

    ident = grain_colors(sample["ngrains"])

    def colorscale(cmap_name):
        from plot_sample_3d import _trim
        cm = _trim(cmap_name)
        return [[i / 16, "rgb({},{},{})".format(*(int(255 * v) for v in cm(i / 16)[:3]))]
                for i in range(17)]

    def xyz(name, m, as_button=False):
        """Per-trace vertex coordinates for one geometry state.

        The two call sites need DIFFERENT encodings, and getting it wrong is
        expensive enough to be worth the branch:

        traces  plotly>=6 ships trace arrays as base64 typed arrays, so the
                cost is the dtype width; float32 it is, and decimals are free.
        buttons `updatemenus[].buttons[].args` is layout, never base64 — it is
                written as a JSON list of numbers, where the cost is the length
                of each repr instead. Rounding to 1e-3 μm (1 nm, ~300x below
                the mesh element size and below one screen pixel at any usable
                zoom) takes that list to ~0.35x. The toggle carries a full set
                per state, so this is the difference between +15 MB and +6 MB.
        """
        v = geom[name][m].reshape(-1, 3)
        if as_button:
            return [np.round(v[:, a].astype(np.float64), 3) for a in range(3)]
        return [v[:, a].astype(np.float32) for a in range(3)]

    traces, masks = [], []
    for k in range(n_shells):
        m = fshell == k
        if not m.any():
            continue
        masks.append(m)
        vx, vy, vz = xyz(start, m)
        g = np.repeat(owner[m], 3)
        v = geom[start][m].reshape(-1, 3)              # 3 vertices per facet
        common = dict(x=vx, y=vy, z=vz,
                      i=np.arange(0, len(v), 3), j=np.arange(1, len(v), 3),
                      k=np.arange(2, len(v), 3),
                      flatshading=True, showscale=False,
                      lighting=UNLIT if color_by in facet_rgb else LIT,
                      name=f"shell{k}", meta=k,
                      # Hover carries the grain index only, and is never
                      # restyled. Baking the field value in would go stale the
                      # moment a field button is pressed, and repeating it per
                      # field is what blew the page up to 14 MB.
                      customdata=g.astype(np.int32),
                      hovertemplate="grain %{customdata}<extra></extra>")
        if color_by == "grain":
            traces.append(go.Mesh3d(
                vertexcolor=(ident[g][:, :3] * 255).astype(np.uint8), **common))
        elif color_by in facet_rgb:
            traces.append(go.Mesh3d(
                vertexcolor=np.repeat(facet_rgb[color_by][m], 3, axis=0), **common))
        else:
            values, label, norm = fields[color_by]
            traces.append(go.Mesh3d(
                intensity=values[g].astype(np.float32),
                cmin=norm.vmin, cmax=norm.vmax,
                colorscale=colorscale(FIELDS[color_by][1]), **common))

    fig = go.Figure(traces)

    # --- cut slider: show shells 0..k ---------------------------------------
    # Shell 0 holds the grains furthest from the +++ corner, shell n−1 the ones
    # at it. Showing 0..k therefore eats the cube from that corner inward, and
    # the label is the share of grains still on screen.
    steps = []
    n_g = sample["ngrains"]
    for k in range(n_shells):
        vis = [int(t.meta) <= k for t in fig.data]
        kept = int((shell <= k).sum())
        steps.append(dict(method="restyle", args=[{"visible": vis}],
                          label=f"{kept}/{n_g}"))
    sliders = [dict(active=n_shells - 1,
                    currentvalue={"prefix": "grains shown: "},
                    pad={"t": 40}, steps=steps)]

    # --- field buttons -------------------------------------------------------
    buttons = []
    masks_per_trace = masks
    owners_per_trace = [np.repeat(owner[m], 3) for m in masks_per_trace]

    # the interface buttons sit next to the per-grain dissipation ones: same
    # physics, different level of the graph
    names = list(fields)
    cut = names.index("dissipation_density") + 1 \
        if "dissipation_density" in names else len(names)
    ordered = ([("node", n) for n in names[:cut]]
               + [("facet", n) for n in facet_rgb]
               + [("node", n) for n in names[cut:]])

    # scalars in a restyle apply to every trace, so the lighting switch is free
    def light(spec):
        return {f"lighting.{k}": v for k, v in spec.items()}

    for kind, name in ordered:
        if kind == "facet":
            buttons.append(dict(
                label=name, method="restyle",
                args=[{"vertexcolor": [np.repeat(facet_rgb[name][m], 3, axis=0)
                                       for m in masks_per_trace],
                       "intensity": [None] * len(fig.data),
                       **light(UNLIT)}]))
            continue
        values, label, norm = fields[name]
        buttons.append(dict(
            label=name, method="restyle",
            args=[{"intensity": [values[g].astype(np.float32)
                                 for g in owners_per_trace],
                   "cmin": norm.vmin, "cmax": norm.vmax,
                   "colorscale": [colorscale(FIELDS[name][1])] * len(fig.data),
                   "vertexcolor": [None] * len(fig.data),
                   **light(LIT)}]))
    buttons.append(dict(
        label="grain", method="restyle",
        args=[{"vertexcolor": [(ident[g][:, :3] * 255).astype(np.uint8)
                               for g in owners_per_trace],
               "intensity": [None] * len(fig.data),
               **light(LIT)}]))

    # --- gap toggle: same colors, geometry open or closed --------------------
    # Only the coordinates are restyled, so it composes with the field buttons
    # and the cut slider instead of fighting them.
    menus = [dict(buttons=buttons, direction="right", x=0, y=1.08,
                  xanchor="left", showactive=True, type="buttons")]
    if "gaps" in geom:
        gap_buttons = []
        for name, label in (("solid", "solid"), ("gaps", f"gaps {shrink:g}")):
            cols = [xyz(name, m, as_button=True) for m in masks_per_trace]
            gap_buttons.append(dict(
                label=label, method="restyle",
                args=[{"x": [c[0] for c in cols],
                       "y": [c[1] for c in cols],
                       "z": [c[2] for c in cols]}]))
        menus.append(dict(buttons=gap_buttons, direction="right", x=1, y=1.08,
                          xanchor="right", showactive=True, type="buttons",
                          active=0 if start == "solid" else 1))

    e, g_ = sample["strain"], sample["gradient"]
    note = []
    if "gaps" in geom:
        note.append(f"the 'gaps {shrink:g}' view is COSMETIC — the real "
                    f"tessellation is space-filling and shows no interface "
                    f"from outside")
    if not skin:
        note.append("domain skin hidden")
    fig.update_layout(
        title=dict(text=(
            f"3D polycrystal — realization {sample['index']}, "
            f"{sample['ngrains']} grains, seed {sample['seed']}<br>"
            f"<sub>ε = [{', '.join(f'{v:+.2e}' for v in e)}]   "
            f"T = {sample['T']:+.2f} K   "
            f"∇θ = [{', '.join(f'{v:+.3f}' for v in g_)}] K/m"
            + (f"<br>{'   ·   '.join(note)}" if note else "")
            + "</sub>"), x=0.5),
        scene=dict(xaxis_title="x [μm]", yaxis_title="y [μm]", zaxis_title="z [μm]",
                   aspectmode="cube",
                   xaxis=dict(range=[0, DOMAIN * 1e6]),
                   yaxis=dict(range=[0, DOMAIN * 1e6]),
                   zaxis=dict(range=[0, DOMAIN * 1e6])),
        sliders=sliders,
        updatemenus=menus,
        margin=dict(l=0, r=0, t=110, b=0), height=820,
    )
    return fig


def build_interface_figure(sample, n_bins=10, max_facets=None):
    """Interface-only view: the grain-grain faces alone, with a threshold slider.

    The grain bodies are what make a per-interface field hard to see — every
    face is walled in by the two grains that share it, and no amount of
    shrinking helps, because the gap you would read is a void between two
    surfaces and is occluded by exactly those surfaces (measured: the gap-width
    encoding is unreadable both from outside and on a cut). Dropping the bodies
    and keeping only the faces above a threshold removes the occlusion instead
    of fighting it, and the slider itself becomes the magnitude channel: drag
    it up and watch which interfaces survive.

    Two sides of an interface carry the same value, so only one is kept — half
    the facets of the solid view, and no field buttons, which is what takes the
    page from ~33 MB to a couple.
    """
    import plotly.graph_objects as go

    tri, owner, centroid = grain_facets(sample)
    partner = facet_partner(tri, owner)
    one = partner > owner              # one side per interface; drops the skin
    tri, owner, partner = tri[one], owner[one], partner[one]
    if max_facets and len(tri) > max_facets:
        pick = np.random.default_rng(0).choice(len(tri), max_facets, replace=False)
        tri, owner, partner = tri[pick], owner[pick], partner[pick]

    values, label, cmap, norm = facet_field(sample, owner, partner)
    rgb = (cmap(norm(values))[:, :3] * 255).astype(np.uint8)
    tri = tri * 1e6

    cuts = np.nanpercentile(values, np.linspace(0, 100, n_bins + 1))
    cuts[0] -= 1e-9
    b = np.clip(np.searchsorted(cuts, values, side="left") - 1, 0, n_bins - 1)
    pair = np.sort(np.stack([owner, partner], 1), axis=1)
    n_iface = len(np.unique(pair, axis=0))

    # open on the top bin. At step 0 all 2240 faces are on and the view is the
    # same occluded mass the solid one gives — that IS the point of the
    # threshold, so start where it reads and let the user drag left for context.
    start_bin = n_bins - 1
    traces = []
    for k in range(n_bins):
        m = b == k
        if not m.any():
            continue
        v = tri[m].reshape(-1, 3)
        traces.append(go.Mesh3d(
            x=v[:, 0].astype(np.float32), y=v[:, 1].astype(np.float32),
            z=v[:, 2].astype(np.float32),
            i=np.arange(0, len(v), 3), j=np.arange(1, len(v), 3),
            k=np.arange(2, len(v), 3),
            vertexcolor=np.repeat(rgb[m], 3, axis=0),
            flatshading=True, showscale=False, lighting=UNLIT,
            visible=k >= start_bin,
            name=f"bin{k}", meta=k,
            customdata=np.repeat(np.round(values[m], 2), 3).astype(np.float32),
            hovertemplate="log₁₀ W = %{customdata:.2f}<extra></extra>"))
    fig = go.Figure(traces)

    steps = []
    for k in range(n_bins):
        kept = len(np.unique(pair[b >= k], axis=0))
        steps.append(dict(method="restyle",
                          args=[{"visible": [int(t.meta) >= k for t in fig.data]}],
                          label=f"{kept}/{n_iface}"))
    g_ = sample["gradient"]
    fig.update_layout(
        title=dict(text=(
            f"3D polycrystal — realization {sample['index']}, INTERFACES only<br>"
            f"<sub>{label}   ·   "
            f"∇θ = [{', '.join(f'{v:+.3f}' for v in g_)}] K/m   ·   "
            f"grain bodies hidden; the slider keeps the hottest interfaces"
            f"</sub>"), x=0.5),
        scene=dict(xaxis_title="x [μm]", yaxis_title="y [μm]", zaxis_title="z [μm]",
                   aspectmode="cube",
                   xaxis=dict(range=[0, DOMAIN * 1e6]),
                   yaxis=dict(range=[0, DOMAIN * 1e6]),
                   zaxis=dict(range=[0, DOMAIN * 1e6])),
        sliders=[dict(active=start_bin,
                      currentvalue={"prefix": "interfaces shown: "},
                      pad={"t": 40}, steps=steps)],
        margin=dict(l=0, r=0, t=110, b=0), height=820,
    )
    return fig


# ------------------------------------------------------------
# --compare: true | model | error, three synchronized scenes
# ------------------------------------------------------------

# Best arm per target (results/3d/RESULTS.md ladders): dissipation and
# interface run the invariant-Gram-frame MPNNs, energy the h192 augment arm.
RUNS3D = {
    "dissip": ("3d-dissip-mpnn-h128-l5", "MPNN (Gram frame)"),
    "energy": ("3d-energy-mpnn-h192-l6-augment", "MPNN (h192, augment)"),
    "edge_dissip": ("3d-edge_dissip-mpnn-h128-l5", "EdgeMPNN (Gram frame)"),
}

GRAY = "rgba(190,195,201,0.15)"   # de-selected grains/faces: gray AND
                                  # translucent, so an interior selection
                                  # stays visible through its neighbours


def facet_edge_index(sample, owner, partner):
    """Edge index (into the realization's edge list) per facet; -1 on skin.

    Same vertex-matching logic as plot_sample_3d.facet_field, generalized to
    return the index so ANY per-edge array can be painted on the faces.
    """
    ng = sample["ngrains"]
    edges = np.sort(np.asarray(sample["edges"]), axis=1)
    code = edges[:, 0].astype(np.int64) * ng + edges[:, 1]
    order = np.argsort(code)

    iface = partner >= 0
    lo = np.minimum(owner[iface], partner[iface]).astype(np.int64)
    hi = np.maximum(owner[iface], partner[iface])
    pos = np.searchsorted(code[order], lo * ng + hi)

    idx = np.full(len(owner), -1, np.int64)
    at = np.flatnonzero(iface)
    ok = pos < len(order)
    hit = np.zeros(len(at), bool)
    hit[ok] = code[order][pos[ok]] == (lo * ng + hi)[ok]
    idx[at[hit]] = order[pos[hit]]
    return idx


def load_test_preds(sample):
    """[true, pred] per target for one TEST realization, display units.

    Slices the flat test-ordered preds files (poly/evaluate.py) by the
    realization's position in the test split, then verifies element-wise that
    the 'true' column equals the cache fields — the guarantee that every color
    lands on the right grain/face.
    """
    from poly import data3d

    c = data3d.load_cache_3d()
    _, _, test = data3d.make_split(c.Nr)
    r = sample["index"]
    if not test[r]:
        raise SystemExit(
            f"realization {r} is not in the test split — model predictions "
            f"exist only for held-out realizations (poly/evaluate.py)")
    ids = np.where(test)[0]
    pos = int(np.searchsorted(ids, r))
    ng = np.asarray(c.ngrains, dtype=np.int64)
    ne = np.asarray(c.nedges, dtype=np.int64)
    n0 = int(ng[ids[:pos]].sum())
    e0 = int(ne[ids[:pos]].sum())

    def grab(target, s, n):
        run, model = RUNS3D[target]
        f = RESULTS / f"preds_{run}.npy"
        if not f.exists():
            raise SystemExit(f"{f} missing — run the {run} evaluation first")
        return np.load(f)[s:s + n], model

    pd_, m_d = grab("dissip", n0, int(ng[r]))
    pe_, m_e = grab("energy", n0, int(ng[r]))
    pi_, m_i = grab("edge_dissip", e0, int(ne[r]))

    assert np.allclose(pd_[:, 0], np.log(sample["dissipation"])), \
        "dissip preds misaligned with cache"
    assert np.allclose(pe_[:, 0], sample["energies"]), \
        "energy preds misaligned with cache"
    assert np.allclose(pi_[:, 0], np.log(sample["interface_dissipation"])), \
        "edge_dissip preds misaligned with cache"

    vol = sample["volumes"]
    ln10 = np.log(10)
    e_rel = float(np.abs(pe_[:, 1] - pe_[:, 0]).mean() / np.abs(pe_[:, 0]).mean())
    return {
        # energy as DENSITY: raw J is volume-dominated (within-R² 0.9996) and
        # its error map would be blank — density is where the model is tested
        "dissip": dict(true=pd_[:, 0] / ln10, pred=pd_[:, 1] / ln10, model=m_d,
                       label="log10 D [W]", elabel="dlog10 D", kind="G",
                       cmap="Blues", pclip=None,
                       btn="grain dissipation",
                       desc=("per-GRAIN dissipated thermal power D [W] under "
                             "the applied (ε, T, ∇θ) loading, one value per "
                             "grain, plotted as log₁₀ D"),
                       status=f"MAE(log10) {np.abs(pd_[:,1]-pd_[:,0]).mean()/ln10:.4f}"),
        "energy": dict(true=pe_[:, 0] / vol, pred=pe_[:, 1] / vol, model=m_e,
                       label="u [J/m3]", elabel="du [J/m3]", kind="G",
                       cmap="Reds", pclip=None,
                       btn="grain energy density",
                       desc=("per-GRAIN stored elastic strain energy (signed "
                             "J, can be negative), plotted as density "
                             "u = E/V [J/m³]"),
                       status=f"mean rel. err {e_rel:.4f} (raw J)"),
        "interface": dict(true=pi_[:, 0] / ln10, pred=pi_[:, 1] / ln10, model=m_i,
                          label="log10 D_ij [W] (2-98%)", elabel="dlog10 D_ij",
                          kind="I", cmap="Greys", pclip=(2, 98),
                          btn="interface dissipation",
                          desc=("per-INTERFACE Kapitza (thermal boundary) "
                                "dissipation D_ij [W], one value per "
                                "grain–grain face, plotted as log₁₀ D_ij, "
                                "color clipped to the 2–98th percentile"),
                          status=f"MAE(log10) {np.abs(pi_[:,1]-pi_[:,0]).mean()/ln10:.4f}"),
    }


def _b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def build_compare_figure(sample, preds, n_shells=N_SHELLS, shrink=0.8):
    """Figure + JS payload for the three-panel comparison page."""
    import plotly.graph_objects as go
    from matplotlib.colors import Normalize

    from plot_sample_3d import _trim

    tri, owner, centroid = grain_facets(sample)
    partner = facet_partner(tri, owner)
    eidx = facet_edge_index(sample, owner, partner)
    shell, _ = _shells(centroid, n_shells)
    tri = tri * 1e6

    one = partner > owner                 # one side per interface, skin dropped
    triI, eI = tri[one], eidx[one]
    pairI = np.stack([owner[one], partner[one]], axis=1)
    shellG = shell[owner]
    # an interface face survives the cut while EITHER grain does — cutting a
    # grain away exposes its neighbours' faces instead of deleting them
    shellI = np.minimum(shell[owner[one]], shell[partner[one]])

    def stops(cmap, k=16):
        return [[i / k, "rgb({},{},{})".format(
            *(int(255 * v) for v in cmap(i / k)[:3]))] for i in range(k + 1)]

    # --- per-target colors (uint8 RGB per face) + colorbar meta -------------
    targets, colors = {}, {}
    for name, t in preds.items():
        both = np.concatenate([t["true"], t["pred"]])
        if both.min() < 0 < both.max():
            import matplotlib.pyplot as plt
            cmap, lim = plt.get_cmap("RdBu_r"), float(np.abs(both).max())
            norm = Normalize(-lim, lim)
        elif t["pclip"]:
            cmap = _trim(t["cmap"], lo=0.30, hi=0.90)
            norm = Normalize(*np.percentile(both, t["pclip"]))
        else:
            cmap = _trim(t["cmap"])
            norm = Normalize(both.min(), both.max())
        err = t["pred"] - t["true"]
        elim = float(np.abs(err).max())
        import matplotlib.pyplot as plt
        ecmap, enorm = plt.get_cmap("RdBu_r"), Normalize(-elim, elim)

        if t["kind"] == "G":
            per_face = [t["true"][owner], t["pred"][owner], err[owner]]
        else:
            per_face = [t["true"][eI], t["pred"][eI], err[eI]]
        cols = []
        for ci, v in enumerate(per_face):
            cm, nm = (ecmap, enorm) if ci == 2 else (cmap, norm)
            rgb = (np.asarray(cm(nm(v)))[:, :3] * 255).astype(np.uint8)
            sh = shellG if t["kind"] == "G" else shellI
            cols.append({str(k): _b64(rgb[sh == k]) for k in range(n_shells)
                         if (sh == k).any()})
        colors[name] = cols
        targets[name] = dict(
            kind=t["kind"], model=t["model"], status=t["status"],
            btn=t["btn"], desc=t["desc"],
            label=t["label"], cs=stops(cmap),
            cmin=float(norm.vmin), cmax=float(norm.vmax),
            elabel=t["elabel"], ecs=stops(ecmap),
            ecmin=float(enorm.vmin), ecmax=float(enorm.vmax))

    # --- traces: per column (scene) x kind x shell ---------------------------
    LIM = DOMAIN * 1e6
    camera = dict(eye=dict(x=1.05, y=-1.65, z=0.80))
    start = "energy"
    init_rgb = {}        # shell -> (F,3) uint8, start target, per column
    traces, registry = [], []

    def rgbs(col, k):
        raw = np.frombuffer(base64.b64decode(colors[start][col][str(k)]),
                            dtype=np.uint8).reshape(-1, 3)
        return ["rgb({},{},{})".format(*c) for c in raw]

    ids_payload = {"G": {}, "I": {}}
    coords_payload = {}
    for col in range(3):
        sc = ["scene", "scene2", "scene3"][col]
        for k in range(n_shells):
            m = shellG == k
            if not m.any():
                continue
            v = tri[m].reshape(-1, 3)
            if col == 0:
                ids_payload["G"][str(k)] = _b64(owner[m].astype(np.uint16))
                coords_payload[str(k)] = _b64(v.astype(np.float32))
            traces.append(go.Mesh3d(
                x=v[:, 0].astype(np.float32), y=v[:, 1].astype(np.float32),
                z=v[:, 2].astype(np.float32),
                i=np.arange(0, len(v), 3, dtype=np.int32),
                j=np.arange(1, len(v), 3, dtype=np.int32),
                k=np.arange(2, len(v), 3, dtype=np.int32),
                facecolor=rgbs(col, k), flatshading=True, scene=sc,
                lighting=LIT, showscale=False, name=f"G{k}",
                customdata=np.repeat(owner[m], 3).astype(np.int32),
                hovertemplate="grain %{customdata}<extra></extra>"))
            registry.append(dict(kind="G", shell=k, col=col))
        for k in range(n_shells):
            m = shellI == k
            if not m.any():
                continue
            v = triI[m].reshape(-1, 3)
            if col == 0:
                ids_payload["I"][str(k)] = _b64(eI[m].astype(np.int32))
            cd = np.repeat(np.column_stack([eI[m], pairI[m]]), 3, axis=0)
            traces.append(go.Mesh3d(
                x=v[:, 0].astype(np.float32), y=v[:, 1].astype(np.float32),
                z=v[:, 2].astype(np.float32),
                i=np.arange(0, len(v), 3, dtype=np.int32),
                j=np.arange(1, len(v), 3, dtype=np.int32),
                k=np.arange(2, len(v), 3, dtype=np.int32),
                color="#999", flatshading=True, scene=sc, visible=False,
                lighting=UNLIT, showscale=False, name=f"I{k}",
                customdata=cd.astype(np.int32),
                hovertemplate=("interface %{customdata[0]} "
                               "(grains %{customdata[1]}-%{customdata[2]})"
                               "<extra></extra>")))
            registry.append(dict(kind="I", shell=k, col=col))

    # invisible 1-point scatters carry the two colorbars (Mesh3d+facecolor
    # has none); restyled on target switch
    def bar(x, meta_cs, cmin, cmax, label):
        return go.Scatter3d(
            x=[LIM / 2], y=[LIM / 2], z=[LIM / 2], mode="markers", scene="scene",
            marker=dict(size=0.001, opacity=0, color=[cmin], cmin=cmin,
                        cmax=cmax, colorscale=meta_cs, showscale=True,
                        colorbar=dict(x=x, len=0.72, thickness=12,
                                      title=dict(text=label, side="right",
                                                 font=dict(size=11)),
                                      tickfont=dict(size=9))),
            hoverinfo="skip", showlegend=False)

    t0 = targets[start]
    bar_main = len(registry)
    traces.append(bar(0.645, t0["cs"], t0["cmin"], t0["cmax"], t0["label"]))
    registry.append(dict(kind="bar", shell=-1, col=-1))
    bar_err = len(registry)
    traces.append(bar(0.995, t0["ecs"], t0["ecmin"], t0["ecmax"], t0["elabel"]))
    registry.append(dict(kind="bar", shell=-1, col=-1))

    # --- loading glyph (toggled): strain principal axes + thermal gradient --
    # ε principal axes through the cube center, half-length ∝ |λ_i|; arrows
    # point OUTWARD under tension (red), INWARD under compression (blue).
    # ∇θ is the violet arrow. T has no direction — it stays in the title.
    exx, eyy, ezz, eyz, exz, exy = (float(v) for v in sample["strain"])
    Et = np.array([[exx, exy, exz], [exy, eyy, eyz], [exz, eyz, ezz]])
    lam, vec = np.linalg.eigh(Et)
    ctr = np.full(3, LIM / 2)

    # The glyph is built out of Mesh3d triangles (prism shafts + pyramid
    # tips), NOT scatter3d lines + go.Cone: any non-mesh trace in these scenes
    # dropped the gl3d renderer into its dithered-transparency pass and the
    # grain surfaces turned to speckle.
    def _basis(d):
        a = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
        u = np.cross(d, a)
        u /= np.linalg.norm(u)
        return u, np.cross(d, u)

    def _tube(p0, p1, r, n=8):
        d = p1 - p0
        d = d / np.linalg.norm(d)
        u, w = _basis(d)
        th = np.linspace(0, 2 * np.pi, n, endpoint=False)
        ring = (np.outer(np.cos(th), u) + np.outer(np.sin(th), w)) * r
        a, b_ = p0 + ring, p1 + ring
        tris = []
        for i in range(n):
            j = (i + 1) % n
            tris += [[a[i], a[j], b_[i]], [a[j], b_[j], b_[i]]]
        return np.array(tris)

    def _tip(base, d, length, r, n=12):
        apex = base + d * length
        u, w = _basis(d)
        th = np.linspace(0, 2 * np.pi, n, endpoint=False)
        ring = base + (np.outer(np.cos(th), u) + np.outer(np.sin(th), w)) * r
        tris = [[ring[i], ring[(i + 1) % n], apex] for i in range(n)]
        tris += [[ring[i], base, ring[(i + 1) % n]] for i in range(n)]
        return np.array(tris)

    R_SHAFT, R_TIP, L_TIP = 0.012 * LIM, 0.032 * LIM, 0.07 * LIM

    def exit_t(d):
        """Distance from the cube center to the surface along ±d (symmetric)."""
        with np.errstate(divide="ignore"):
            return float(np.min(np.where(np.abs(d) > 1e-12,
                                         (LIM / 2) / np.abs(d), np.inf)))

    def load_traces(sc):
        # Each axis runs THROUGH the solid cube and sticks out on both sides —
        # the protruding stub length encodes |λ| (the interior part only shows
        # on a cut/translucent view). Tension tips point away from the cube,
        # compression tips push toward it.
        groups = {True: ([], "#b2182b", "tension"),
                  False: ([], "#2166ac", "compression")}
        lmax = max(np.abs(lam).max(), 1e-30)
        for i in range(3):
            d = vec[:, i]
            reach = exit_t(d) + (0.04 + 0.10 * abs(lam[i]) / lmax) * LIM
            tris = [_tube(ctr - reach * d, ctr + reach * d, R_SHAFT)]
            for end, outward in ((ctr + reach * d, d), (ctr - reach * d, -d)):
                td = outward if lam[i] > 0 else -outward
                base = end if lam[i] > 0 else end + outward * L_TIP
                tris.append(_tip(base, td, L_TIP, R_TIP))
            groups[lam[i] > 0][0].append(
                (np.concatenate(tris), f"ε principal {lam[i]:+.2e}"))
        parts = []
        for _, (items, color, label) in groups.items():
            for tris, txt in items:
                parts.append((tris, color, f"{txt} ({label})"))
        gv = np.asarray(sample["gradient"], dtype=float)
        gn = np.linalg.norm(gv)
        if gn > 0:
            gh = gv / gn
            reach = exit_t(gh) + 0.14 * LIM
            tris = np.concatenate([
                _tube(ctr - reach * gh, ctr + reach * gh, R_SHAFT),
                _tip(ctr + reach * gh, gh, L_TIP, R_TIP)])
            parts.append((tris, "#6a3d9a", f"∇θ  |g| = {gn:.3f} K/m"))
        out = []
        for tris, color, txt in parts:
            v = tris.reshape(-1, 3)
            out.append(go.Mesh3d(
                x=v[:, 0], y=v[:, 1], z=v[:, 2],
                i=np.arange(0, len(v), 3, dtype=np.int32),
                j=np.arange(1, len(v), 3, dtype=np.int32),
                k=np.arange(2, len(v), 3, dtype=np.int32),
                color=color, flatshading=True, scene=sc, visible=False,
                lighting=LIT, showscale=False, text=txt,
                hovertemplate="%{text}<extra></extra>"))
        return out

    for col, sc in enumerate(["scene", "scene2", "scene3"]):
        for tr in load_traces(sc):
            traces.append(tr)
            registry.append(dict(kind="L", shell=-1, col=col))

    # --- grain graph overlay, middle panel only -----------------------------
    # The model column shows what the GNN actually computes on: a node at
    # every grain centroid, one tube per graph edge (= interface). Mesh3d
    # prisms/icosahedra for the same renderer reason as the loading glyph.
    # The graph follows the cut: a node leaves with its grain, and an edge
    # leaves as soon as EITHER endpoint grain is cut away (max of the two
    # shells) — no tubes dangling into the void. The "graph" toggle turns the
    # model panel's polycrystal translucent (JS side) so the graph also reads
    # through the uncut solid.
    centers = centroid * 1e6
    R_EDGE, R_NODE = 0.004 * LIM, 0.013 * LIM

    def _ico(r):
        phi = (1 + 5 ** 0.5) / 2
        v = np.array([[-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
                      [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
                      [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1]],
                     dtype=float)
        v *= r / np.linalg.norm(v[0])
        f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
                      [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
                      [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
                      [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
        return v[f]

    def graph_mesh(v, color, **kw):
        return go.Mesh3d(
            x=v[:, 0].astype(np.float32), y=v[:, 1].astype(np.float32),
            z=v[:, 2].astype(np.float32),
            i=np.arange(0, len(v), 3, dtype=np.int32),
            j=np.arange(1, len(v), 3, dtype=np.int32),
            k=np.arange(2, len(v), 3, dtype=np.int32),
            color=color, flatshading=True, scene="scene2",
            lighting=LIT, showscale=False, **kw)

    edge_pairs = np.asarray(sample["edges"], dtype=np.int64)
    shellE = np.maximum(shell[edge_pairs[:, 0]], shell[edge_pairs[:, 1]])
    ico = _ico(R_NODE)
    for k in range(n_shells):
        me = shellE == k
        if me.any():
            ev = np.concatenate([_tube(centers[a], centers[b], R_EDGE, n=6)
                                 for a, b in edge_pairs[me]]).reshape(-1, 3)
            edge_cd = np.repeat(edge_pairs[me], len(ev) // int(me.sum()),
                                axis=0)
            traces.append(graph_mesh(
                ev, "#55606c", name=f"graph-edges{k}",
                customdata=edge_cd.astype(np.int32),
                hovertemplate=("edge %{customdata[0]}–"
                               "%{customdata[1]}<extra></extra>")))
            registry.append(dict(kind="N", shell=k, col=1))
        mn = shell == k
        if mn.any():
            nv = (centers[mn][:, None, None, :] + ico[None]).reshape(-1, 3)
            node_cd = np.repeat(np.flatnonzero(mn).astype(np.int32),
                                len(ico) * 3)
            traces.append(graph_mesh(
                nv, "#1f2328", name=f"graph-nodes{k}",
                customdata=node_cd,
                hovertemplate="node (grain) %{customdata}<extra></extra>"))
            registry.append(dict(kind="N", shell=k, col=1))

    fig = go.Figure(traces)

    # Padded ranges: the loading glyph sticks out of the cube, and gl3d
    # dithers EVERY mesh in a scene once any geometry crosses the axis
    # bounds — the whole surface turned to speckle until the glyph fit inside.
    # Max glyph extent: 0.04+0.10 shaft + 0.07 tip = 0.21·L < 0.25·L pad.
    PAD = 0.25 * LIM
    axis = dict(range=[-PAD, LIM + PAD], title=dict(text=""),
                showticklabels=False)
    scene = dict(aspectmode="cube", camera=camera,
                 xaxis=dict(axis), yaxis=dict(axis), zaxis=dict(axis))
    e, g_ = sample["strain"], sample["gradient"]
    ann = [dict(x=xc, y=0.97, xref="paper", yref="paper", showarrow=False,
                font=dict(size=13), text=txt)
           for xc, txt in ((0.15, "true"), (0.485, targets[start]["model"]),
                           (0.825, "error (pred − true)"))]
    fig.update_layout(
        title=dict(text=(
            f"3D polycrystal — held-out test realization {sample['index']}, "
            f"{sample['ngrains']} grains, {len(sample['edges'])} interfaces<br>"
            f"<sub>ε = [{', '.join(f'{v:+.2e}' for v in e)}]   "
            f"T = {sample['T']:+.2f} K   "
            f"∇θ = [{', '.join(f'{v:+.3f}' for v in g_)}] K/m</sub>"),
            x=0.5, font=dict(size=15)),
        scene={**scene, "domain": dict(x=[0.0, 0.30], y=[0, 0.92])},
        scene2={**scene, "domain": dict(x=[0.335, 0.635], y=[0, 0.92])},
        scene3={**scene, "domain": dict(x=[0.675, 0.975], y=[0, 0.92])},
        annotations=ann,
        margin=dict(l=0, r=0, t=90, b=10), height=640,
    )

    kept_g = [int((shell <= k).sum()) for k in range(n_shells)]
    edge_shell = np.full(len(sample["edges"]), n_shells, np.int64)
    edge_shell[eI] = shellI
    kept_i = [int((edge_shell <= k).sum()) for k in range(n_shells)]

    payload = dict(
        nShells=n_shells, shrink=shrink, gray=GRAY, start=start,
        centroids=(centroid * 1e6).tolist(),
        traces=registry, barMain=bar_main, barErr=bar_err,
        ids=ids_payload, coords=coords_payload, colors=colors, targets=targets,
        keptG=kept_g, keptI=kept_i,
        nG=int(sample["ngrains"]), nI=int(len(sample["edges"])),
    )
    return fig, payload


COMPARE_JS = r"""
var gd = document.getElementById('{plot_id}');
var D = __DATA__;
function bytes(b){var s=atob(b),a=new Uint8Array(s.length);
  for(var i=0;i<s.length;i++)a[i]=s.charCodeAt(i);return a;}
var _c={};
function rgbOf(t,c,k){var key=t+'|'+c+'|'+k;
  if(!_c[key])_c[key]=bytes(D.colors[t][c][k]);return _c[key];}
var _ids={};
function idsOf(kind,k){var key=kind+'|'+k;
  if(!_ids[key]){var raw=bytes(D.ids[kind][k]);
    _ids[key]=kind==='G'?new Uint16Array(raw.buffer):new Int32Array(raw.buffer);}
  return _ids[key];}
var _xyz={};
function solidOf(k){if(!_xyz[k])_xyz[k]=new Float32Array(bytes(D.coords[k]).buffer);
  return _xyz[k];}

var state={t:D.start,cut:D.nShells-1,gaps:false,sel:null,load:false,
           graph:true};

function faceColors(t,col,kind,k){
  var rgb=rgbOf(t,col,k),ids=idsOf(kind,k),n=ids.length,out=new Array(n);
  for(var f=0;f<n;f++){
    out[f]=(state.sel!==null&&ids[f]!==state.sel)?D.gray:
      'rgb('+rgb[3*f]+','+rgb[3*f+1]+','+rgb[3*f+2]+')';}
  return out;}

function render(){
  var t=D.targets[state.t];
  var vis=[],vidx=[],fc=[],fidx=[],op=[],oidx=[];
  D.traces.forEach(function(tr,i){
    if(tr.kind==='bar')return;
    if(tr.kind==='L'){vis.push(state.load);vidx.push(i);return;}
    if(tr.kind==='N'){
      vis.push(state.graph&&tr.shell<=state.cut);vidx.push(i);return;}
    vis.push(tr.kind===t.kind&&tr.shell<=state.cut);vidx.push(i);
    if(tr.kind===t.kind){
      fc.push(faceColors(state.t,tr.col,tr.kind,tr.shell));fidx.push(i);}
    // graph on: the model panel's polycrystal goes translucent so the
    // graph inside it reads; the other two panels stay opaque
    op.push(tr.col===1&&state.graph?0.3:1);oidx.push(i);
  });
  Plotly.restyle(gd,{visible:vis},vidx);
  Plotly.restyle(gd,{facecolor:fc},fidx);
  Plotly.restyle(gd,{opacity:op},oidx);
  Plotly.restyle(gd,{'marker.colorscale':[t.cs],'marker.cmin':t.cmin,
    'marker.cmax':t.cmax,'marker.colorbar.title.text':t.label},[D.barMain]);
  Plotly.restyle(gd,{'marker.colorscale':[t.ecs],'marker.cmin':t.ecmin,
    'marker.cmax':t.ecmax,'marker.colorbar.title.text':t.elabel},[D.barErr]);
  Plotly.relayout(gd,{'annotations[1].text':t.model});
  var kept=t.kind==='G'?D.keptG[state.cut]+'/'+D.nG+' grains'
                       :D.keptI[state.cut]+'/'+D.nI+' interfaces';
  cutLab.textContent=kept;
  var sel=state.sel===null?'':
    '   ·   selected '+(t.kind==='G'?'grain ':'interface ')+state.sel;
  status.textContent=t.model+'   ·   '+t.status+sel;
  desc.textContent='predicting: '+t.desc;
  Object.keys(btns).forEach(function(n){
    btns[n].style.fontWeight=n===state.t?'bold':'normal';
    btns[n].style.background=n===state.t?'#e8edf4':'#fff';});
}

function applyGaps(){
  var s=state.gaps?D.shrink:1.0,upd={x:[],y:[],z:[]},idx=[];
  D.traces.forEach(function(tr,i){
    if(tr.kind!=='G')return;
    var v=solidOf(tr.shell),ids=idsOf('G',tr.shell),n=ids.length;
    var X=new Float32Array(3*n),Y=new Float32Array(3*n),Z=new Float32Array(3*n);
    for(var f=0;f<n;f++){var cen=D.centroids[ids[f]];
      for(var w=0;w<3;w++){var p=9*f+3*w,q=3*f+w;
        X[q]=cen[0]+s*(v[p]-cen[0]);
        Y[q]=cen[1]+s*(v[p+1]-cen[1]);
        Z[q]=cen[2]+s*(v[p+2]-cen[2]);}}
    upd.x.push(X);upd.y.push(Y);upd.z.push(Z);idx.push(i);});
  Plotly.restyle(gd,upd,idx);
}

// --- camera sync: whichever scene moves drives the other two -------------
// A user interaction reports exactly ONE scene camera; our own programmatic
// relayout echoes TWO and is skipped by that count.
var SCENES=['scene','scene2','scene3'];
function camKey(e){
  var keys=Object.keys(e).filter(function(k){
    return /^scene\d*\.camera$/.test(k);});
  return keys.length===1?keys[0]:null;
}
// plain copy — the event's camera is plotly's live object and feeding it
// back into relayout blows the stack on deep merge
function camCopy(c){
  function v(p){return p?{x:p.x,y:p.y,z:p.z}:undefined;}
  return {eye:v(c.eye),center:v(c.center),up:v(c.up)};
}

// During the drag: ONE rAF-throttled direct setViewport on the other two
// scenes — plotly's own fast path for camera-only changes. No Plotly.relayout
// here: a full relayout per mousemove is what made the rotation stutter, and
// its event echo re-entered this handler.
var raf=null,liveCam=null,liveSrc=null;
gd.on('plotly_relayouting',function(e){
  var k=camKey(e);if(!k)return;
  liveSrc=k.split('.')[0];liveCam=camCopy(e[k]);
  if(raf)return;
  raf=requestAnimationFrame(function(){
    raf=null;
    SCENES.forEach(function(s){
      if(s===liveSrc)return;
      var sc=gd._fullLayout[s],i=sc&&sc._scene;
      if(!(i&&i.setViewport))return;
      // merge INTO the existing camera: replacing it wholesale drops
      // camera.projection and setViewport dies on projection.type
      sc.camera.eye=liveCam.eye;
      sc.camera.center=liveCam.center;
      sc.camera.up=liveCam.up;
      i.setViewport(sc);
    });
  });
});

// Drag end (and double-click reset): one authoritative relayout so
// _fullLayout and the toImage snapshot agree with what is on screen.
var applying=false,pending=null;
gd.on('plotly_relayout',function(e){
  var k=camKey(e);if(!k)return;
  var src=k.split('.')[0],cam=camCopy(e[k]);
  var u={};SCENES.forEach(function(s){if(s!==src)u[s+'.camera']=cam;});
  if(applying){pending=u;return;}
  applying=true;
  Plotly.relayout(gd,u).then(function done(){
    if(pending){var p=pending;pending=null;Plotly.relayout(gd,p).then(done);}
    else applying=false;});
});

// --- click selection: gray out everything but the picked grain/face ------
// The render is DEFERRED (setTimeout): plotly's gl3d click arrives on an
// already-deep call stack, and a synchronous restyle+redraw on top of it
// overflows it. The timestamp guard swallows the duplicate click events one
// physical click can emit.
//
// gl3d also fires plotly_click on the mouseup that ENDS a rotation drag —
// with a stale pick, which used to select nothing and gray out the whole
// cube. The dragDist guard tells the two apart: a real click barely moves.
var dragDist=0,downXY=null,clickCand=null;
function applyCand(){
  if(clickCand===null)return;
  var id=clickCand;clickCand=null;
  if(dragDist>5)return;                         // that was a rotation
  var now=Date.now();
  if(id===lastSel.id&&now-lastSel.at<500)return;
  lastSel={id:id,at:now};
  state.sel=(state.sel===id)?null:id;
  setTimeout(render,0);
}
function onDown(e){downXY=[e.clientX,e.clientY];dragDist=0;}
function onMove(e){
  if(downXY)dragDist=Math.max(dragDist,
    Math.hypot(e.clientX-downXY[0],e.clientY-downXY[1]));}
function onUp(){downXY=null;applyCand();}
// mouse AND pointer flavors: which family actually fires depends on the
// browser/input stack, and missing the down event disarms the guard
['mousedown','pointerdown'].forEach(function(n){
  gd.addEventListener(n,onDown,true);});
['mousemove','pointermove'].forEach(function(n){
  gd.addEventListener(n,onMove,true);});
['mouseup','pointerup'].forEach(function(n){
  gd.addEventListener(n,onUp,true);});

var lastSel={id:null,at:0};
// gl3d can emit the click at mouseDOWN time (before a drag even starts), so
// the handler only RECORDS the candidate; applyCand() decides on mouseup,
// when the drag distance is known. If the event arrives after mouseup
// (downXY already null), it is applied immediately.
gd.on('plotly_click',function(ev){
  try{
    var p=ev.points&&ev.points[0];if(!p)return;
    var tr=D.traces[p.curveNumber],t=D.targets[state.t];
    if(!tr||tr.kind!==t.kind)return;
    // multi-column customdata arrives as an array OR an array-like object
    var cd=p.customdata,id=(cd!==null&&typeof cd==='object')?cd[0]:cd;
    if(typeof id!=='number'||!isFinite(id))return;  // stale/empty pick
    clickCand=id;
    if(downXY===null)applyCand();
  }catch(err){console.error('select failed:',err&&err.stack||err);}
});
window._cmp={state:state,render:render,D:D};

// --- control bar ----------------------------------------------------------
var bar=document.createElement('div');
bar.style.cssText='font:13px/1.4 system-ui,sans-serif;margin:4px 14px 8px;'+
  'display:flex;gap:16px;align-items:center;flex-wrap:wrap;color:#1f2328';
function mk(tag,txt){var el=document.createElement(tag);
  if(txt!==undefined)el.textContent=txt;bar.appendChild(el);return el;}
var btns={};
Object.keys(D.targets).forEach(function(n){
  var b=mk('button',D.targets[n].btn||n);
  b.style.cssText='padding:3px 10px;border:1px solid #c7ced6;'+
    'border-radius:4px;background:#fff;cursor:pointer';
  b.onclick=function(){if(state.t!==n){state.t=n;state.sel=null;render();}};
  btns[n]=b;});
mk('span','cut:').style.color='#6b7280';
var cut=mk('input');cut.type='range';cut.min=0;cut.max=D.nShells-1;
cut.value=D.nShells-1;cut.style.width='140px';
var cutLab=mk('span','');cutLab.style.color='#6b7280';
cut.oninput=function(){state.cut=+cut.value;render();};
var gapLab=mk('label','');
var gap=document.createElement('input');gap.type='checkbox';
gapLab.appendChild(gap);
gapLab.appendChild(document.createTextNode(' gaps '+D.shrink+' (cosmetic)'));
gap.onchange=function(){state.gaps=gap.checked;applyGaps();};
var graphLab=mk('label','');
var graph=document.createElement('input');graph.type='checkbox';
graph.checked=true;
graphLab.appendChild(graph);
graphLab.appendChild(document.createTextNode(
  ' graph (nodes+edges, model panel translucent)'));
graph.onchange=function(){state.graph=graph.checked;render();};
var loadLab=mk('label','');
var load=document.createElement('input');load.type='checkbox';
loadLab.appendChild(load);
loadLab.appendChild(document.createTextNode(
  ' loading (ε axes: red=tension, blue=compression; violet=∇θ)'));
load.onchange=function(){state.load=load.checked;render();};
var reset=mk('button','reset selection');
reset.style.cssText='padding:3px 10px;border:1px solid #c7ced6;'+
  'border-radius:4px;background:#fff;cursor:pointer';
reset.onclick=function(){state.sel=null;render();};
var status=mk('span','');status.style.color='#6b7280';
gd.parentNode.insertBefore(bar,gd);
// one line saying what the current target actually IS, physically
var desc=document.createElement('div');
desc.style.cssText='font:12px/1.4 system-ui,sans-serif;'+
  'margin:0 14px 6px;color:#6b7280';
gd.parentNode.insertBefore(desc,gd);
render();
"""


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("index", type=int)
    p.add_argument("--color-by", default="grain",
                   choices=list(FIELDS) + list(FACET_FIELDS))
    p.add_argument("--max-facets", type=int, default=None,
                   help="subsample the mesh for a lighter page")
    p.add_argument("--shells", type=int, default=N_SHELLS,
                   help="slider resolution (default 12)")
    p.add_argument("--shrink", type=float, default=0.8, metavar="FACTOR",
                   help="how far the 'gaps' half of the toggle pulls each grain "
                        "onto its centroid (default 0.8). PURELY COSMETIC — the "
                        "tessellation is space-filling. Pass 1.0 to drop the "
                        "toggle and ship a single, lighter geometry")
    p.add_argument("--no-skin", action="store_true",
                   help="drop the cube's outer surface, leaving only the "
                        "grain-grain faces. Use it INSTEAD of --shrink, not "
                        "with it: shrunk grains are closed shells, and taking "
                        "their skin off lets you look into the hollow")
    p.add_argument("--interfaces", action="store_true",
                   help="interface-only view: grain bodies dropped, one side "
                        "per grain-grain face, threshold slider over the "
                        "Kapitza value. The readable way to see this target")
    p.add_argument("--compare", action="store_true",
                   help="three synchronized panels true | model | error for a "
                        "TEST realization, with target switching and click-to-"
                        "highlight (ignores --color-by/--no-skin/--interfaces/"
                        "--max-facets)")
    p.add_argument("--save", type=Path, default=None)
    args = p.parse_args()

    sample = load_sample(args.index)
    print(f"realization {args.index}: {sample['ngrains']} grains", flush=True)
    post_script = None
    if args.compare:
        preds = load_test_preds(sample)
        print("alignment check passed: true columns == cache fields")
        fig, payload = build_compare_figure(sample, preds,
                                            n_shells=args.shells,
                                            shrink=args.shrink)
        post_script = COMPARE_JS.replace("__DATA__", json.dumps(payload))
    elif args.interfaces:
        fig = build_interface_figure(sample, max_facets=args.max_facets)
    else:
        fig = build_figure(sample, color_by=args.color_by,
                           max_facets=args.max_facets, n_shells=args.shells,
                           shrink=args.shrink, skin=not args.no_skin)

    if args.compare:
        tag = "_compare"
    elif args.interfaces:
        tag = "_interfaces"
    else:
        tag = ("_solid" if args.shrink == 1.0 else "") + ("_open" if args.no_skin else "")
    out = args.save or RESULTS / f"view_r{args.index}{tag}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    # compare pages embed plotly.js (+~4 MB): they must render where no CDN
    # is reachable (VSCode previews with blocked external scripts, offline)
    fig.write_html(out, include_plotlyjs=True if args.compare else "cdn",
                   full_html=True, post_script=post_script)
    print(f"wrote {out}  ({out.stat().st_size / 1e6:.1f} MB)")
    print("open it in VSCode: right-click the file → Open Preview, "
          "or 'Simple Browser: Show'")


if __name__ == "__main__":
    main()
