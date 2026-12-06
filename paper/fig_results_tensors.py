"""Results Fig. E: effective tensor errors. Mean relative Frobenius error of
the surrogate-predicted effective stiffness C and conductivity K against the
finite-element reference, per strategy and dataset. Values are not annotated;
they are in results/tensors/mean_relative_frobenius.csv.

Same strategy axis as the ladder figure. C and K are two coloured series;
the strategies are distinguished by marker shape.

Input: results/tensors/mean_relative_frobenius.csv (from scripts/evaluate_tensors.py)
Run from the repo root:  .venv/bin/python paper/fig_results_tensors.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from figstyle import *  # noqa: E402,F401
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

D = pd.read_csv(HERE.parent / "results" / "tensors" / "mean_relative_frobenius.csv").set_index("case_id")

# strategy order per dataset: (label, colour key, case id for C, case id for K)
ROWS = {
    "2D": ("(a) 2D cubic SiC", [
        ("lab frame", "lab", "energy-mpnn-h128-l5", "cubic-conductivity-mpnn-h128-l5-labframe"),
        ("lab + augm.", "augment", "energy-mpnn-h128-l5-augment", "cubic-conductivity-mpnn-h128-l5-labframe-augment"),
        ("invariant frame", "invariant", "energy-mpnn-h128-l5-canon-so2", "cubic-conductivity-mpnn-h128-l5-invariant"),
        ("parity GNN", "parity", "energy-mpnn-h128-l5-canon-parity", "cubic-conductivity-mpnn-h128-l5-parity"),
    ]),
    "3D": ("(b) 3D hexagonal SiC", [
        ("lab frame", "lab", "3d-energy-mpnn-h128-l5", "3d-conductivity-mpnn-h128-l5-labframe"),
        ("lab + augm.", "augment", "3d-energy-mpnn-h128-l5-augment", "3d-conductivity-mpnn-h128-l5-labframe-augment"),
        ("invariant frame", "invariant", "3d-energy-mpnn-h128-l5-canon", "3d-conductivity-mpnn-h128-l5-invariant"),
        ("equiv. GNN", "e3nn", "3d-energy-e3nnv3-l5", "3d-conductivity-e3nnv3-l5"),
    ]),
}
SERIES = [("C", r"$\mathbb{C}^{\mathrm{eff}}$ stiffness", "#2e6db4", 2),
          ("K", r"$\mathbb{K}^{\mathrm{eff}}$ conductivity", "#c0392b", 3)]
MARKER = {"lab": "o", "augment": "s", "invariant": "^", "parity": "D", "e3nn": "D"}


def main():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.99, top=0.91, bottom=0.3, wspace=0.08)
    for ax, (ds, (title, rows)) in zip(axes, ROWS.items()):
        x = np.arange(len(rows))
        for sym, _, color, col in SERIES:
            y = np.array([D.loc[r[col], "mean_error_pct"] for r in rows])
            ax.plot(x, y, "-", color=color, lw=1.2, zorder=1)
            for xi, yi, r in zip(x, y, rows):
                ax.scatter(xi, yi, s=30, marker=MARKER[r[1]], color=color, zorder=3,
                           edgecolor="white", lw=0.5)
        ax.set_ylim(0, 1.5)
        ax.set_xlim(-0.5, len(rows) - 0.5)
        ax.set_xticks(x)
        ax.set_xticklabels([r[0] for r in rows], rotation=30, ha="right", fontsize=6.8)
        ax.tick_params(axis="x", length=0)
        ax.set_title(title, loc="left", pad=6)
    axes[0].set_ylabel("mean relative Frobenius error [%]")
    handles = [Line2D([], [], color=c, lw=1.2, label=lab) for _, lab, c, _ in SERIES]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.54, 0.01), handlelength=2.2)
    for ext in ("pdf", "png"):
        fig.savefig(HERE / "figs" / f"fig_results_tensors.{ext}", dpi=300, facecolor="white")


if __name__ == "__main__":
    main()
