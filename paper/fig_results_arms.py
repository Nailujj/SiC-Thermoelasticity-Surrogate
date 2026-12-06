"""Results Fig. B: the four ways to give the network the crystal orientation.

Top row: test MSE of every arm relative to the laboratory-frame arm (= 1),
per target, 2D and 3D side by side.
Bottom row: the equivariance audit, prediction change under rotation (filled)
and under a reflection (open) divided by the arm's own test MSE; exact models
sit at zero. Note the different audit protocols of the two datasets
(Section 2.4.2); values are comparable within a dataset only.

Run from the repo root:  .venv/bin/python paper/fig_results_arms.py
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
DS = [("cubic", "2D"), ("threed", "3D")]


def arms(ds, target):
    A = D[ds][target]["arms"]
    inv = "canonical" if target == "energy" else "invariant"
    keys = [("lab", "lab"), ("augment", "augment"), (inv, "invariant")]
    keys += [("parity", "parity")] if ds == "cubic" else [("e3nn", "e3nn")]
    return [(col, A[k]) for k, col in keys]


def num(v):
    if v is None:
        return np.nan
    if isinstance(v, str):
        return 0.0 if v.startswith("<") or "e-" in v else float(v)
    return float(v)


def main():
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.0), sharex="col",
                             gridspec_kw={"height_ratios": [1.5, 1]})
    fig.subplots_adjust(left=0.09, right=0.99, top=0.9, bottom=0.17, wspace=0.18, hspace=0.12)
    w = 0.19
    for c, t in enumerate(TARGETS):
        ax, ax2 = axes[0, c], axes[1, c]
        ticks, labels = [], []
        for g, (ds, dsname) in enumerate(DS):
            A = arms(ds, t)
            key = "density_mse" if t == "energy" else "mse"   # the energy panel is the density
            mse_lab = A[0][1][key]
            x0 = g * 1.0
            for k, (col, e) in enumerate(A):
                x = x0 + (k - 1.5) * w
                r = e[key] / mse_lab
                cap = 1.3
                if 1.3 < r < 1.4:
                    cap = 1.42
                if r > cap:                          # off-scale bar: truncate and label
                    ax.bar(x, cap, width=w * 0.92, color=ARM[col], lw=0)
                    ax.plot([x - w * 0.55, x + w * 0.55], [cap - 0.06, cap - 0.02], color="white",
                            lw=1.6, solid_capstyle="butt", zorder=4)
                    ax.text(x, cap + 0.03, f"{r:.1f}", ha="center", va="bottom", fontsize=6.0,
                            color=INK2)
                else:
                    ax.bar(x, r, width=w * 0.92, color=ARM[col], lw=0)
                    ax.text(x, r + 0.03, f"{r:.2f}", ha="center", va="bottom", fontsize=6.0,
                            color=INK2)
                rot, mir = num(e.get("equiv_rot")), num(e.get("equiv_mir"))
                ax2.scatter(x, rot, s=20, color=ARM[col], lw=0, zorder=3)
                if not np.isnan(mir):
                    ax2.scatter(x, mir, s=22, facecolor="white", edgecolor=ARM[col], lw=0.8,
                                zorder=3)
            ticks.append(x0)
            labels.append(dsname)
        ax.set_title(TARGET_LABEL[t], loc="left", pad=5)
        ax.set_ylim(0, 1.5)
        ax.set_yticks([0, 0.5, 1.0])
        ax.axhline(1.0, color=MUTED, lw=0.5, ls=(0, (3, 2)), zorder=0)
        ax.tick_params(axis="x", length=0)
        ax.grid(True, axis="y")
        ax.grid(False, axis="x")
        ax2.set_yscale("symlog", linthresh=0.01)
        ax2.set_ylim(-0.003, 30)
        ax2.set_yticks([0, 0.01, 0.1, 1, 10])
        ax2.set_yticklabels(["0", "0.01", "0.1", "1", "10"])
        ax2.axhline(0, color=MUTED, lw=0.5, zorder=0)
        ax2.set_xticks(ticks)
        ax2.set_xticklabels(labels)
        ax2.tick_params(axis="x", length=0)
        ax2.grid(True, axis="y")
        ax2.grid(False, axis="x")
        ax.set_xlim(-0.5, 1.5)
        if c == 0:
            ax.set_ylabel("test MSE / lab-frame MSE")
            ax2.set_ylabel("prediction change\n/ test MSE", linespacing=1.1)
    # legend
    handles = [plt.Rectangle((0, 0), 1, 1, color=ARM[k], lw=0) for k in ("lab", "augment", "invariant", "parity", "e3nn")]
    names = [ARM_LABEL[k] for k in ("lab", "augment", "invariant", "parity", "e3nn")]
    handles += [plt.Line2D([], [], marker="o", color=INK2, lw=0, ms=4.5),
                plt.Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor=INK2, lw=0, ms=4.8)]
    names += ["rotation", "reflection"]
    fig.legend(handles, names, loc="lower center", ncol=7, bbox_to_anchor=(0.5, 0.0),
               handlelength=1.2, columnspacing=1.2)
    for ext in ("pdf", "png"):
        fig.savefig(HERE / "figs" / f"fig_results_arms.{ext}", dpi=300, facecolor="white")


if __name__ == "__main__":
    main()
