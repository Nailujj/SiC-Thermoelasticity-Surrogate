"""Results Fig. A: the ladders. From the mean-field estimate over the linear
floor to the network arms, per target and dataset.

y axis: unexplained within-realization variance, 1 - R²_within (log scale),
so that the steps near R² = 1 remain visible. Energy uses the density R².

Run from the repo root:  .venv/bin/python paper/fig_results_ladder.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from figstyle import *  # noqa: E402,F401
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

D = json.load(open(HERE / "results_numbers.json"))
ROWS = [("cubic", "2D cubic SiC"), ("threed", "3D hexagonal SiC")]


def r2(entry, target):
    if target == "energy":
        return entry.get("dens_within_r2", entry.get("density_r2_within"))
    return entry["within_r2"]


def stages(ds, target):
    """(label, key, value) in ladder order."""
    L = D[ds][target]["ladder"]
    A = D[ds][target]["arms"]
    mf = next(e for e in L if e["name"].startswith("mean-field"))
    floor = L[-1]
    out = [("mean-field", "baseline", r2(mf, target)), ("linear floor", "baseline", r2(floor, target))]
    inv_key = "canonical" if target == "energy" else "invariant"
    short = {"lab": "lab frame", "augment": "lab + augm.", "invariant": "invariant frame",
             "parity": "parity GNN", "e3nn": "equiv. GNN"}
    arms = [("lab", "lab"), ("augment", "augment"), (inv_key, "invariant")]
    arms += [("parity", "parity")] if ds == "cubic" else [("e3nn", "e3nn")]
    for k, col in arms:
        out.append((short[col], col, r2(A[k], target)))
    return out


def main():
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.2), sharey="row")
    fig.subplots_adjust(left=0.115, right=0.99, top=0.93, bottom=0.14, wspace=0.12, hspace=0.6)
    for r, (ds, dsname) in enumerate(ROWS):
        for c, t in enumerate(TARGETS):
            ax = axes[r, c]
            st = stages(ds, t)
            x = np.arange(len(st))
            y = np.array([1 - v for _, _, v in st])
            y = np.maximum(y, 1e-4)
            ax.plot(x, y, color=MUTED, lw=0.6, zorder=1)
            for xi, (lab, col, v), yi in zip(x, st, y):
                ax.scatter(xi, yi, s=26, color=ARM[col], zorder=3, lw=0)
                txt = "0" if v <= 0 else (f"{v:.3f}" if v < 0.995 else f"{v:.4f}")
                off = (0, 5) if yi < 0.9 else (0, -11)
                ax.annotate(txt, (xi, yi), xytext=off, textcoords="offset points",
                            ha="center", va="bottom", fontsize=6.3, color=INK)
            ax.set_yscale("log")
            ax.set_ylim(1e-4, 1.5)
            ax.set_xticks(x)
            ax.set_xticklabels([s[0] for s in st], rotation=30, ha="right", fontsize=6.8)
            ax.set_xlim(-0.5, 5.5)
            ax.grid(True, axis="both")
            ax.tick_params(axis="x", length=0)
            if r == 0:
                ax.set_title(TARGET_LABEL[t], loc="left", pad=6)
            if c == 0:
                ax.set_ylabel(r"$1 - R^2_{\mathrm{within}}$")
                fig.text(0.012, ax.get_position().y0 + ax.get_position().height / 2, dsname,
                         fontsize=8.5, rotation=90, ha="left", va="center")
    for ext in ("pdf", "png"):
        fig.savefig(HERE / "figs" / f"fig_results_ladder.{ext}", dpi=300, facecolor="white")


if __name__ == "__main__":
    main()
