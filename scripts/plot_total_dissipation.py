#!/usr/bin/env python
"""Total-dissipation showcase: ONE panel per realization with the complete
physical dissipation field — grain interiors filled by bulk log10 D (Blues)
and grain boundaries stroked by interface log10 D_ij (Greens, width ∝
shared-boundary length b_ij). Truth only, no predictions: the figure's job
is to show that half the dissipation lives in the walls (FINDINGS:
interface dissipation is half the physics).

Exact solver geometry (same mesh readers as the gallery). Default picks are
the gallery realizations. Usage:
  python scripts/plot_total_dissipation.py [--cache PATH] [--meshes PATH]
                                           [--ids 2068 ...] [--no-wandb]
Writes results/cubic/total_dissip_r<ID>.png.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from plot_test_graphs import load_mesh_geometry  # noqa: E402
from poly import data as dataio  # noqa: E402

DATA_DIR = ROOT / "data"
RESULTS = ROOT / "results" / "cubic"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(dataio.DEFAULT_CACHE))
    ap.add_argument("--meshes", type=Path, default=DATA_DIR / "meshes" / "meshes")
    ap.add_argument("--ids", type=int, nargs="+", default=None,
                    help="realization ids (default: the gallery picks)")
    ap.add_argument("--no-wandb", action="store_true")
    args = ap.parse_args()

    c = dataio.load_cache(args.cache)
    ng = np.asarray(c.ngrains)
    if args.ids is None:
        _, _, test = dataio.make_split(c.Nr)
        test_ids = np.where(test)[0]
        order = np.argsort(ng[test_ids])
        picks = [test_ids[order[int(len(order) * q)]] for q in (0.05, 0.5, 0.99)]
    else:
        picks = args.ids

    node_off = np.asarray(c.node_offsets)
    edge_off = np.asarray(c.edge_offsets)
    edges = np.asarray(c.edges)
    blen = np.asarray(c.blen)
    dissip = np.asarray(c.dissip)
    edissip = np.asarray(c.edge_dissip)
    inputs = np.asarray(c.inputs)
    extent = float(c.manifest["domain_extent_m"])

    out_paths = []
    for r in picks:
        n0, n1 = node_off[r], node_off[r + 1]
        e0, e1 = edge_off[r], edge_off[r + 1]
        lo, hi = 0.0, extent * 1e6
        tri_xy, tri_mat, bounds, iface, n_regions = load_mesh_geometry(args.meshes, r)
        assert n_regions == n1 - n0

        d_bulk = np.log10(dissip[n0:n1])
        De = edissip[e0:e1]
        d_ifc = np.log10(np.where(De > 0, De, np.nan))
        b = blen[e0:e1]
        w_edge = 1.0 + 3.0 * b / b.max()

        e = edges[e0:e1]
        segs, seg_edge = [], []
        for k, (a_, b_) in enumerate(e):
            s = iface[(int(min(a_, b_)), int(max(a_, b_)))]
            segs.extend(s)
            seg_edge.extend([k] * len(s))
        seg_edge = np.asarray(seg_edge)

        fig = plt.figure(figsize=(8.4, 9.4), dpi=170)
        ax = fig.add_axes([0.04, 0.13, 0.92, 0.78])
        bn = matplotlib.colors.Normalize(d_bulk.min(), d_bulk.max())
        pc = PolyCollection(tri_xy, array=d_bulk[tri_mat], cmap="Blues", norm=bn,
                            edgecolors="face", linewidths=0.3)
        ax.add_collection(pc)
        vals = d_ifc[seg_edge]
        inorm = matplotlib.colors.Normalize(np.nanmin(d_ifc), np.nanmax(d_ifc))
        lc = LineCollection(segs, array=vals, cmap="Greens", norm=inorm,
                            linewidths=w_edge[seg_edge], capstyle="round")
        ax.add_collection(lc)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

        _, _, _, T, g1, g2 = inputs[r]
        frac = float(De.sum() / (De.sum() + dissip[n0:n1].sum()))
        ax.set_title(
            f"total dissipation — realization {r}  ({ng[r]} grains)\n"
            f"grains: bulk ½κ|∇θ|²   walls: Kapitza ½C[[θ]]² (width ∝ b)   "
            f"interfaces carry {100*frac:.0f}% of the total\n"
            f"g = ({g1:+.2f}, {g2:+.2f}) K/m",
            fontsize=10,
        )
        cax_b = fig.add_axes([0.08, 0.055, 0.38, 0.018])
        cax_i = fig.add_axes([0.56, 0.055, 0.38, 0.018])
        fig.colorbar(pc, cax=cax_b, orientation="horizontal",
                     label="bulk  log₁₀ D [W/m]")
        fig.colorbar(lc, cax=cax_i, orientation="horizontal",
                     label="interface  log₁₀ D_ij [W/m]")

        out = RESULTS / f"total_dissip_r{r}.png"
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        out_paths.append(out)
        print(f"wrote {out}")

    if not args.no_wandb:
        import wandb

        run = wandb.init(
            project=os.environ.get("WANDB_PROJECT", "sic-polycrystal-surrogate"),
            name="total-dissipation-showcase",
            config={"realizations": [int(r) for r in picks]},
        )
        for p in out_paths:
            run.log({f"showcase/{p.stem}": wandb.Image(str(p))})
        run.finish()


if __name__ == "__main__":
    main()
