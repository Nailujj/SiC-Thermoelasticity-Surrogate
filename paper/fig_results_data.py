"""Results Fig. C: data efficiency. Held-out within-R² against the fraction of
training realizations, per target and dataset, one line per arm.

Three input representations per dataset (lab, lab + augmentation, invariant
frame) plus the exactly symmetric model of each dataset (2D parity GNN, 3D
equivariant GNN), all at all four fractions. Energy uses the
density R². y axis: 1 - R² on a log scale, as in the ladder figure.

Run from the repo root:  .venv/bin/python paper/fig_results_data.py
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
FRACS = ["5", "15", "50", "100"]


def r2(e, target):
    return e["dens_within_r2"] if target == "energy" else e["within_r2"]


def main():
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.0), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.115, right=0.99, top=0.92, bottom=0.2, wspace=0.1, hspace=0.3)
    for r, (ds, dsname) in enumerate(ROWS):
        for c, t in enumerate(TARGETS):
            ax = axes[r, c]
            F = D[ds][t]["frac"]
            for key, series in F.items():
                if series is None:
                    continue
                col = "invariant" if key == "canonical" else key
                have = [f for f in FRACS if series.get(f) is not None]
                x = np.array([int(f) for f in have])
                y = np.array([1 - r2(series[f], t) for f in have])
                y = np.maximum(y, 1e-4)
                ax.plot(x, y, color=ARM[col], lw=1.1, marker="o",
                        ms=3.5, mec="white", mew=0.5, label=ARM_LABEL[col])
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks([5, 15, 50, 100])
            ax.set_xticklabels(["5", "15", "50", "100"])
            ax.set_xlim(4, 125)
            ax.set_ylim(1e-4, 1.5)
            ax.grid(True, axis="both")
            ax.tick_params(axis="x", which="minor", bottom=False)
            if r == 0:
                ax.set_title(TARGET_LABEL[t], loc="left", pad=5)
            if r == 1:
                ax.set_xlabel("training realizations [%]")
            if c == 0:
                ax.set_ylabel(r"$1 - R^2_{\mathrm{within}}$")
                fig.text(0.012, ax.get_position().y0 + ax.get_position().height / 2, dsname,
                         fontsize=8.5, rotation=90, ha="left", va="center")
    handles = [plt.Line2D([], [], color=ARM[k], lw=1.1, marker="o", ms=3.5, mec="white", mew=0.5)
               for k in ("lab", "augment", "invariant", "parity", "e3nn")]
    names = ([ARM_LABEL[k] for k in ("lab", "augment", "invariant")]
             + [ARM_LABEL["parity"] + " (2D)", ARM_LABEL["e3nn"] + " (3D)"])
    fig.legend(handles, names, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.0),
               handlelength=1.8, columnspacing=1.2)
    for ext in ("pdf", "png"):
        fig.savefig(HERE / "figs" / f"fig_results_data.{ext}", dpi=300, facecolor="white")


if __name__ == "__main__":
    main()
