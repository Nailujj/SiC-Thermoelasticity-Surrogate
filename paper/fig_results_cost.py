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
axis. Grey dashed line: t proportional to N through the 100-grain FEM value.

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


def total(df, ds, arm):
    s = df[(df.dataset == ds) & (df.arm == arm) & (df.grains <= 10000)]
    return s.groupby("grains").t_med_ms.sum() / 1e3


def fem_total(ds):
    f = pd.read_csv(TIMING / f"fem_solve_times_{ds}.csv")
    return f.groupby("grain_count")[["mech_solve", "thermal_solve"]].median().sum(axis=1)


def main():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    fig.subplots_adjust(left=0.085, right=0.99, top=0.91, bottom=0.3, wspace=0.22)
    guide = np.array([9.0, XMAX])
    for ax, (ds, name, exact) in zip(axes, PANELS):
        fem = fem_total(ds)
        ax.plot(fem.index, fem.values, "-", color="black", lw=1.6, label="FEM")
        for arm, key, lab in ARMS:
            key = key or exact
            lab = lab or ARM_LABEL[key]
            c, g = total(CPU, ds, arm), total(GPU, ds, arm)
            ax.plot(c.index, c.values, "-", color=ARM[key], lw=1.2, label=f"{lab}, CPU")
            ax.plot(g.index, g.values, "--", color=ARM[key], lw=1.2, label=f"{lab}, GPU")
        ax.plot(guide, fem[100] * guide / 100, "--", color="#6e6e6e", lw=0.9, dashes=(3, 2), zorder=0,
                label=r"$t \propto N$ guide")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(9, XMAX)
        ax.set_xlabel("grains per realization $N$")
        ax.set_title(name, loc="left", pad=4)
    for ax in axes:
        ax.set_ylabel("wall time per realization [s]")
    handles = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    order = ["FEM", r"$t \propto N$ guide",
             f"{ARM_LABEL['parity']}, CPU", f"{ARM_LABEL['parity']}, GPU",
             f"{ARM_LABEL['e3nn']}, CPU", f"{ARM_LABEL['e3nn']}, GPU"]
    fig.legend([handles[k] for k in order], order, loc="lower center", ncol=3,
               bbox_to_anchor=(0.54, 0.0), handlelength=2.4)
    for ext in ("pdf", "png"):
        fig.savefig(HERE / "figs" / f"fig_results_cost.{ext}", dpi=300, facecolor="white")


if __name__ == "__main__":
    main()
