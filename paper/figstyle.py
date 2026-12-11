"""Shared style for the paper figures (STIX serif, black text and axes, light grid).

Import at the top of every fig_*.py:  from figstyle import *
"""
import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 8.0, "axes.titlesize": 8.5, "axes.labelsize": 8.0,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.edgecolor": "black", "xtick.color": "black", "ytick.color": "black",
    "axes.labelcolor": "black", "text.color": "black",
    "axes.grid": True, "axes.axisbelow": True,
    "grid.color": "#c8c8c8", "grid.linewidth": 0.5,
    "legend.frameon": False, "lines.solid_capstyle": "round",
})

INK, INK2, MUTED = "black", "black", "#b3b1ab"
BAND = "#f3f1ec"

# one colour per input representation / model arm, fixed across all figures
ARM = {
    "baseline":  "#8f8d87",   # mean-field / OLS floor
    "lab":       "#c0392b",   # laboratory frame
    "augment":   "#e39b4a",   # laboratory frame + augmentation
    "invariant": "#2e6db4",   # invariant frame (canonical for energy)
    "parity":    "#7b5ea7",   # parity-graded (2D, exact O(2))
    "e3nn":      "#2a8f6a",   # equivariant network (3D)
}
ARM_LABEL = {
    "baseline": "mean-field",
    "lab": "Lab frame",
    "augment": "Lab frame + augmentation",
    "invariant": "Invariant frame",
    "parity": "Parity GNN",
    "e3nn": "Equivariant GNN",
}
TARGET_LABEL = {
    "dissip": r"$\Phi_i$  Thermal dissipation",
    "energy": r"$\Psi_i/|\Omega_i|$  Elastic energy density",
    "interface": r"$\Pi_{ij}$  Kapitza dissipation",
}
TARGETS = ["dissip", "interface", "energy"]      # the two dissipations side by side
