#!/usr/bin/env python
"""Render one regenerated FEM mesh from data/meshes.

Draws the actual triangulation of a realization (element edges faint, grain
boundaries in dark ink) with grains filled by a chosen per-grain field.

Color rules follow plot_test_graphs.py: sequential single-hue scales per
field — Blues for log10 dissipation [W/m], Reds for energy density [J/m²].
Crystal orientation is periodic — cubic symmetry about [001] makes θ and
θ+π/2 physically identical — so it is drawn as θ mod π/2 on the cyclic
`twilight` map (ends meet in the same color). `grain` is an identity map coloring
(fixed-seed shuffled hues, no scale — color only separates neighbours);
`none` shows the bare mesh.

The mesh is read from the gzipped .msh artifact and converted through the
same meshgen pipeline that validated it against the dataset
(data/meshgen), so what is drawn is exactly the solver's
mesh. Per-grain fields come from the cache (material order, which matches
the mesh material IDs).

Usage:
  python scripts/plot_mesh.py 5
  python scripts/plot_mesh.py 5 --color-by dissipation --save out.png
  python scripts/plot_mesh.py 446 --color-by grain --no-elements
Writes results/cubic/mesh_r<ID>.png unless --save is given.
"""

from __future__ import annotations

import argparse
import gzip
import os
import shutil
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA_DIR = ROOT / "data"
MESHGEN = DATA_DIR / "meshgen"
sys.path.insert(0, str(MESHGEN))
# meshgen's convert_msh_to_yaml shells out to bare "python3"; make sure that
# resolves to this interpreter (which has PyYAML).
os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ["PATH"]

import mesh_analysis  # noqa: E402
import summit_driver  # noqa: E402

from poly import data as dataio  # noqa: E402

RESULTS = ROOT / "results" / "cubic"

FIELDS = {
    "orientation": dict(cmap="twilight", label="crystal orientation θ mod π/2 [rad]"),
    "energy": dict(cmap="Reds", label="energy density [J/m²]"),
    "dissipation": dict(cmap="Blues", label="log10 dissipation [W/m]"),
}


def load_mesh(meshes_dir: Path, idx: int):
    """Nodes, elements and grain count of realization `idx`, via the meshgen
    readers (identical to the pipeline that validated the artifacts)."""
    msh_gz = meshes_dir / f"{idx // 1000:03d}" / f"r{idx:06d}.msh.gz"
    if not msh_gz.exists():
        sys.exit(f"mesh not found: {msh_gz}")
    with tempfile.TemporaryDirectory() as td:
        msh = Path(td) / "poly.msh"
        with gzip.open(msh_gz, "rb") as fin, open(msh, "wb") as fout:
            shutil.copyfileobj(fin, fout)
        yaml_mesh = Path(td) / "poly.mesh.yaml"
        summit_driver.convert_msh_to_yaml(MESHGEN / "mesh_converters.py", msh, yaml_mesh)
        _, nodes, elems, n_regions = mesh_analysis.read_polycrystal_mesh(yaml_mesh)
    return nodes, elems, n_regions


def grain_boundary_segments(nodes: np.ndarray, elems: np.ndarray) -> np.ndarray:
    """Element edges owned by two grains (or one grain + domain boundary)."""
    owner: dict[tuple[int, int], set[int]] = {}
    for n1, n2, n3, mat in elems:
        for a, b in ((n1, n2), (n2, n3), (n1, n3)):
            owner.setdefault((min(a, b), max(a, b)), set()).add(mat)
    segs = [e for e, mats in owner.items() if len(mats) != 1]
    return np.array([[nodes[a - 1], nodes[b - 1]] for a, b in segs])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("realization", type=int, help="realization index (0-based)")
    ap.add_argument("--color-by", default="orientation",
                    choices=[*FIELDS, "grain", "none"])
    ap.add_argument("--meshes", type=Path, default=DATA_DIR / "meshes" / "meshes",
                    help="mesh shard root (default: the dataset symlink)")
    ap.add_argument("--cache", type=Path, default=DATA_DIR / "cache")
    ap.add_argument("--no-elements", action="store_true",
                    help="hide element edges (grain boundaries only)")
    ap.add_argument("--save", type=Path, default=None,
                    help="output path (default: results/cubic/mesh_r<ID>.png)")
    args = ap.parse_args()
    idx = args.realization

    c = dataio.load_cache(args.cache)
    if not 0 <= idx < c.Nr:
        sys.exit(f"realization {idx} out of range [0, {c.Nr})")
    o0, o1 = int(c.node_offsets[idx]), int(c.node_offsets[idx + 1])

    nodes, elems, n_regions = load_mesh(args.meshes, idx)
    if n_regions != o1 - o0:
        sys.exit(f"mesh has {n_regions} grains but cache row has {o1 - o0}")
    tris, mats = elems[:, :3], elems[:, 3]
    xy = nodes[tris - 1] * 1e6  # m -> μm
    gb = grain_boundary_segments(nodes, elems) * 1e6

    per_grain = {
        "orientation": np.mod(np.asarray(c.theta[o0:o1]), np.pi / 2),
        "energy": np.asarray(c.energy[o0:o1]) / np.asarray(c.area[o0:o1]),
        "dissipation": np.log10(np.asarray(c.dissip[o0:o1])),
    }

    fig, ax = plt.subplots(figsize=(8.6, 7.6), dpi=170)
    elem_edges = dict(edgecolors="#9aa5b1", linewidths=0.18)
    if args.no_elements:
        elem_edges = dict(edgecolors="none")

    if args.color_by == "none":
        pc = PolyCollection(xy, facecolors="#f2f4f7", **elem_edges)
        ax.add_collection(pc)
    elif args.color_by == "grain":
        hues = plt.get_cmap("tab20")(np.arange(20) % 20 / 19)
        order = np.random.default_rng(0).permutation(n_regions)
        pc = PolyCollection(xy, facecolors=hues[order[mats - 1] % 20], alpha=0.65,
                            **elem_edges)
        ax.add_collection(pc)
    else:
        spec = FIELDS[args.color_by]
        vals = per_grain[args.color_by][mats - 1]
        pc = PolyCollection(xy, array=vals, cmap=spec["cmap"], **elem_edges)
        ax.add_collection(pc)
        cb = fig.colorbar(pc, ax=ax, shrink=0.85, pad=0.02)
        cb.set_label(spec["label"])
        if args.color_by == "orientation":
            pc.set_clim(0, np.pi / 2)
            cb.set_ticks([0, np.pi / 8, np.pi / 4, 3 * np.pi / 8, np.pi / 2])
            cb.set_ticklabels(["0", "π/8", "π/4", "3π/8", "π/2"])

    ax.add_collection(LineCollection(gb, colors="#1f2933", linewidths=0.9))
    ext = c.manifest["domain_extent_m"] * 1e6
    ax.set_xlim(0, ext)
    ax.set_ylim(0, ext)
    ax.set_aspect("equal")
    ax.set_xlabel("x [μm]")
    ax.set_ylabel("y [μm]")
    exx, exy, eyy, T, g1, g2 = c.inputs[idx]
    ax.set_title(
        f"Realization {idx} — {n_regions} grains, {len(nodes)} nodes, "
        f"{len(tris)} triangles\n"
        f"ε=({exx:.1e}, {exy:.1e}, {eyy:.1e})  T={T:.1f} K  "
        f"g=({g1:.2f}, {g2:.2f}) K/m",
        fontsize=10.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()

    out = args.save or RESULTS / f"mesh_r{idx}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
