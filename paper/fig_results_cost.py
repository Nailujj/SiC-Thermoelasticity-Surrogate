"""Results Fig. D: wall time for the whole physics problem per realization
against the number of grains, finite-element solve against the surrogates.

FEM: assembly + linear solve of the thermal and the mechanical problem,
summed, median of 5 trials per grain count, one CPU thread. Surrogates: sum
of the three models (Phi, Pi, Psi) of one arm, median of 20 forward calls on
random graphs with the datasets' mean degree; CPU = one thread of the same
node as FEM, GPU = NVIDIA RTX A5000. Only the exact model is drawn (parity
GNN in 2D, equivariant GNN in 3D); the lab / invariant frame numbers are in
results/timing/README.md. Grains 10-10 000 for the surrogates; FEM was
measured to 750 grains. Each panel has its own y
axis. Markers are the measured grain counts. Dotted lines: power-law fit
t = a N^k to the last three points of each series (FEM 250-750 grains,
surrogates 2000-10 000), extrapolated to the panel edge, with the exponent k
printed at the line end.

Inputs: results/timing/{surrogate_cpu_times,surrogate_gpu_times}.json,
        results/timing/fem_solve_times_{2d,3d}.csv
Run from the repo root:  .venv/bin/python paper/fig_results_cost.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from figstyle import *  # noqa: E402,F401
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TIMING = HERE.parent / "results" / "timing"
CPU = pd.DataFrame(json.load(open(TIMING / "surrogate_cpu_times.json"))["points"])
GPU = pd.DataFrame(json.load(open(TIMING / "surrogate_gpu_times.json"))["points"])
PANELS = [("2d", "(a) 2D cubic SiC", "parity"), ("3d", "(b) 3D hexagonal SiC", "e3nn")]
ARMS = [("Exact model", None, None)]  # parity GNN (2D) / equivariant GNN (3D)
XMAX = 12000
NFIT = 3  # points per power-law fit
MARK = {"FEM": "s", "CPU": "o", "GPU": "^"}


def powerfit(series, nfit=NFIT):
    """Log-log least squares on the last `nfit` points -> (k, a, N0)."""
    n = np.asarray(series.index, float)[-nfit:]
    t = np.asarray(series.values, float)[-nfit:]
    k, loga = np.polyfit(np.log(n), np.log(t), 1)
    return k, np.exp(loga), n[0]


def draw(ax, series, color, ls, label, marker, lw=1.2):
    k, a, n0 = powerfit(series)
    ax.plot(series.index, series.values, ls, color=color, lw=lw, marker=marker, ms=3.0,
            mfc="white" if marker == "^" else color, mew=0.8, label=label)
    x = np.array([n0, XMAX])
    ax.plot(x, a * x**k, ":", color=color, lw=0.9, zorder=0)
    ax.annotate(f"$N^{{{k:.2f}}}$", (XMAX, a * XMAX**k), xytext=(-4, -6), textcoords="offset points",
                ha="right", va="top", fontsize=7, color=color, zorder=5,
                bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9))
    return k


def total(df, ds, arm):
    s = df[(df.dataset == ds) & (df.arm == arm) & (df.grains <= 10000)]
    return s.groupby("grains").t_med_ms.sum() / 1e3


def fem_total(ds):
    f = pd.read_csv(TIMING / f"fem_solve_times_{ds}.csv")
    return f.groupby("grain_count")[["mech_solve", "thermal_solve"]].median().sum(axis=1)


def main():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    fig.subplots_adjust(left=0.085, right=0.99, top=0.91, bottom=0.3, wspace=0.22)
    for ax, (ds, name, exact) in zip(axes, PANELS):
        fem = fem_total(ds)
        draw(ax, fem, "black", "-", "FEM", MARK["FEM"], lw=1.6)
        for arm, key, lab in ARMS:
            key = key or exact
            lab = lab or ARM_LABEL[key]
            c, g = total(CPU, ds, arm), total(GPU, ds, arm)
            draw(ax, c, ARM[key], "-", f"{lab}, CPU", MARK["CPU"])
            draw(ax, g, ARM[key], "--", f"{lab}, GPU", MARK["GPU"])
        ax.plot([], [], ":", color="#6e6e6e", lw=0.9, label=f"Power-law fit, last {NFIT} points")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(9, XMAX)
        ax.set_xlabel("Grains per sample $N$")
        ax.set_title(name, loc="left", pad=4)
    for ax in axes:
        ax.set_ylabel("Wall time per sample [s]")
    handles = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    order = ["FEM", f"Power-law fit, last {NFIT} points",
             f"{ARM_LABEL['parity']}, CPU", f"{ARM_LABEL['parity']}, GPU",
             f"{ARM_LABEL['e3nn']}, CPU", f"{ARM_LABEL['e3nn']}, GPU"]
    fig.legend([handles[k] for k in order], order, loc="lower center", ncol=3,
               bbox_to_anchor=(0.54, 0.0), handlelength=2.4)
    for ext in ("pdf", "png"):
        fig.savefig(HERE / "figs" / f"fig_results_cost.{ext}", dpi=300, facecolor="white")


if __name__ == "__main__":
    main()
