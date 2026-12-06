"""Stage 7: the figures. Reads only results/sweep.json + sweep_arrays.npz.

    python equivariance/equiv_plots.py

One colour per ladder, held across every figure. Palette slots 1-3 of the
validated categorical set (blue / orange / aqua), which is the documented
all-pairs-safe subset in both light and dark. Aqua sits below 3:1 on the
light surface, so every series is also direct-labelled or legended -- identity
is never carried by colour alone.

Every error axis is log with the float-noise floor drawn in, because most of
these numbers ARE the floor and a genuine zero must not look like a small
number.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIG = HERE / "figures"

# palette (reference categorical slots 1-3, light mode)
LADDER_COLOR = {"dissip": "#2a78d6", "energy": "#eb6834", "interface": "#1baf7a"}
LADDER_LABEL = {"dissip": "Dissipation", "energy": "Energy", "interface": "Interface"}
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#b8b7b2"
FLOOR = 1e-24          # float64 noise floor for the error plots
EPS_PLOT = 1e-32       # so exact zeros stay on a log axis

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "font.size": 9,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 10,
    "axes.grid": True, "grid.color": "#e8e7e3", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 150,
})


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return ax


def _floorline(ax, y=FLOOR, label="float64 noise floor"):
    ax.axhline(y, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(0.995, y, label, transform=ax.get_yaxis_transform(),
            ha="right", va="bottom", fontsize=7, color=INK2)


def load():
    d = json.loads((RES / "sweep.json").read_text())
    arr = np.load(RES / "sweep_arrays.npz")
    gates = json.loads((RES / "gates.json").read_text())
    return d["meta"], d["rungs"], arr, gates


# ---------------------------------------------------------------------------
# 1. EE(alpha): the headline
# ---------------------------------------------------------------------------

def fig_ee_sweep(meta, rungs):
    """Deviation is normalised by each rung's OWN test MSE -- the three
    ladders live in different units (log W/m, J, log W/m) and an absolute
    axis would compare metres with seconds."""
    ang = np.array(meta["angles_deg"])[meta["rot_indices"]]

    def curve(key):
        r = rungs[key]
        d = np.array(r["rms_dev_per_element"])[meta["rot_indices"]] ** 2
        return np.maximum(d / r["mse_test"], EPS_PLOT)

    live = [k for k, r in rungs.items() if r["ee_over_mse_so2"] > 1e-6]
    flat = [k for k in rungs if k not in live]

    fig, (top, bot) = plt.subplots(
        2, 1, figsize=(8.6, 6.2), sharex=True,
        gridspec_kw={"height_ratios": [2.1, 1.0], "hspace": 0.12})

    for key in live:
        r = rungs[key]
        top.plot(ang, curve(key), color=LADDER_COLOR[r["ladder"]],
                 lw=2.4 if key == "energy_mpnn" else 1.4,
                 ls="-" if r["kind"] == "mpnn" else (0, (5, 2)),
                 alpha=1.0 if key == "energy_mpnn" else 0.8,
                 label=f"{LADDER_LABEL[r['ladder']]} — {r['display']}")
    top.axhline(1.0, color=INK, lw=1, ls="--")
    top.text(3, 1.15, "the rung's own test MSE", fontsize=7.5, color=INK)
    top.set_yscale("log")
    top.set_ylim(1e-6, 30)
    top.legend(fontsize=7.5, loc="lower left", ncol=2)
    top.set_ylabel("squared prediction shift\n÷ the rung's own test MSE")
    n_flat, r_e = len(flat), rungs["energy_mpnn"]["ee_over_mse_so2"]
    top.set_title("Rotating the whole realization must not move the prediction.\n"
                  f"{n_flat} of {len(rungs)} rungs never move; the energy MPNN "
                  f"moves by {100*r_e:.0f}% of its own test MSE.", loc="left")
    _style(top)

    for key in flat:
        r = rungs[key]
        bot.plot(ang, curve(key), color=LADDER_COLOR[r["ladder"]], lw=1.2, alpha=0.85)
    bot.set_yscale("log")
    bot.set_ylim(1e-32, 1e-22)
    bot.set_yticks([1e-30, 1e-26, 1e-22])
    bot.axhspan(1e-32, 1e-22, color="#f1f0ec", zorder=0)
    bot.text(3, 3e-23, "float-precision zero — exactly invariant by construction",
             fontsize=7.5, color=INK2, va="top")
    handles = [plt.Line2D([], [], color=LADDER_COLOR[l], lw=2) for l in LADDER_COLOR]
    bot.legend(handles, list(LADDER_LABEL.values()), fontsize=7.5,
               loc="lower right", ncol=3)
    bot.set_ylabel("same axis,\nzoomed to the floor")
    bot.set_xlabel("rotation angle α  [degrees]")
    _style(bot)

    for ax in (top, bot):
        for a in (90, 180, 270):
            ax.axvline(a, color=MUTED, lw=0.8, ls=":", zorder=1)
    bot.set_xlim(0, 345)
    bot.set_xticks(np.arange(0, 346, 45))
    bot.text(92, 2e-31, "dotted: 90°/180°/270°, the D4 angles — the only "
             "rotations that also preserve the loading distribution",
             fontsize=7, color=INK2, va="bottom")
    fig.savefig(FIG / "01_ee_sweep.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Orbit fan
# ---------------------------------------------------------------------------

def fig_orbit_fan(meta, rungs, arr):
    keys = ["dissip_mpnn", "energy_mpnn", "iface_mpnn"]
    ang = np.array(meta["angles_deg"])[meta["rot_indices"]]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, key in zip(axes, keys):
        r = rungs[key]
        T = arr[f"{key}__traces"][:, :14]          # (n_rot, n_traces)
        truth = arr[f"{key}__trace_truth"][:14]
        col = LADDER_COLOR[r["ladder"]]
        # centre each trace on its own truth so they share one panel
        for k in range(T.shape[1]):
            ax.plot(ang, T[:, k] - truth[k], color=col, lw=1.1, alpha=0.75)
        ax.axhline(0.0, color=INK, lw=1.0, zorder=4)
        ax.set_title(f"{LADDER_LABEL[r['ladder']]} — {r['display']}", loc="left")
        ax.set_xlabel("rotation angle α  [degrees]")
        ax.set_xlim(0, 345)
        ax.set_xticks(np.arange(0, 346, 90))
        _style(ax)
    axes[0].set_ylabel("prediction − truth")
    fig.suptitle("The truth is constant along every orbit (black line). "
                 "A symmetric model draws flat traces.", x=0.01, ha="left", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "02_orbit_fan.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Feature parity map
# ---------------------------------------------------------------------------

def fig_parity_map(gates):
    par = gates["stage1_parity"]
    order = [("dissip", "Dissipation & Interface  (shared θ-free thermal set)"),
             ("energy", "Energy")]
    # two independent rows: rotation behaviour, then mirror parity
    C_SAFE, C_ODD, C_MOVE = "#e8e7e3", "#eda100", "#eb6834"
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.6),
                             gridspec_kw={"width_ratios": [14, 22]})
    for ax, (target, title) in zip(axes, order):
        rep = par[target]
        names, rot, mir = [], [], []
        for block in ("node", "glob", "edge"):
            for n, v in rep[block].items():
                names.append(f"{block[0]}:{n}")
                rot.append(C_MOVE if v["rot_verdict"] == "moves" else C_SAFE)
                mir.append(C_ODD if v["mirror_parity"] == "odd" else C_SAFE)
        x = np.arange(len(names))
        ax.bar(x, 1, bottom=1.1, color=rot, width=0.86,
               edgecolor=SURFACE, linewidth=1.5)
        ax.bar(x, 1, bottom=0.0, color=mir, width=0.86,
               edgecolor=SURFACE, linewidth=1.5)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=90, fontsize=7)
        ax.set_yticks([0.5, 1.6])
        ax.set_yticklabels(["mirror", "rotation"], fontsize=8)
        ax.set_ylim(0, 2.1)
        ax.grid(False)
        ax.set_title(title, loc="left", fontsize=9.5)
        for s in ax.spines.values():
            s.set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (C_SAFE, C_ODD, C_MOVE)]
    fig.legend(handles,
               ["unchanged by the group element",
                "mirror-odd (a pseudoscalar): rotation-safe, reflection-sensitive",
                "rotates: the network has to learn to neutralise it"],
               fontsize=8, loc="lower center", bbox_to_anchor=(0.5, -0.30), ncol=1)
    fig.suptitle("What each model actually sees under the group.\n"
                 "Every moving column obeys its exact transformation law to "
                 "~1e-15 — nothing is broken; the energy set is simply written "
                 "in the lab frame.", x=0.01, ha="left", y=1.13, fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "03_feature_parity.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Error budget
# ---------------------------------------------------------------------------

def fig_error_budget(meta, rungs):
    keys = list(rungs)
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    y = np.arange(len(keys))[::-1]
    for yi, key in zip(y, keys):
        r = rungs[key]
        frac = min(r["ee_over_mse_so2"], 1.0)
        col = LADDER_COLOR[r["ladder"]]
        ax.barh(yi, 1.0, color="#e8e7e3", height=0.62)
        ax.barh(yi, frac, color=col, height=0.62)
        v = r["ee_over_mse_so2"]
        lab = ("< 0.001%" if v < 1e-5 else
               f"{100*v:.3f}%" if v < 1e-3 else f"{100*v:.1f}%")
        if v > 1.0:
            lab = f"{100*v:.0f}%  (exceeds its own MSE)"
        ax.text(1.02, yi, lab, va="center", fontsize=8, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{LADDER_LABEL[rungs[k]['ladder']]}  ·  {rungs[k]['display']}"
                        for k in keys], fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("SO(2) equivariance error as a share of the model's own test MSE")
    ax.set_title("How much of each model's error budget is symmetry noise.",
                 loc="left")
    ax.grid(axis="y", visible=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "04_error_budget.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Angular spectrum
# ---------------------------------------------------------------------------

def fig_spectrum(meta, rungs):
    # Two series only, and separated by texture as well as tone: both are the
    # energy ladder, so colour must stay the ladder's own hue.
    pair = [("energy_mpnn", "MPNN h128/5L", None, 1.0),
            ("energy_noorient", "MPNN, orientation ablated", "///", 0.45)]
    pair = [p for p in pair if rungs[p[0]]["ee_over_mse_so2"] > 1e-6]
    if not pair:
        return
    nk = min(9, min(len(rungs[k]["harmonic_power"]) for k, *_ in pair))
    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    w = 0.8 / len(pair)
    for i, (key, lab, hatch, al) in enumerate(pair):
        p = np.array(rungs[key]["harmonic_power"])[:nk]
        p = np.maximum(p / max(p.sum(), 1e-300), 1e-6)
        ax.bar(np.arange(nk) + (i - (len(pair) - 1) / 2) * w, p, width=w * 0.88,
               color=LADDER_COLOR["energy"], alpha=al, hatch=hatch,
               edgecolor=SURFACE, linewidth=1.0, label=f"Energy — {lab}")
    for k, note in ((2, "k=2\nstrain &\ndirection"), (4, "k=4\ncrystal\norientation")):
        if k < nk:
            ax.axvspan(k - 0.5, k + 0.5, color="#f1f0ec", zorder=0)
            ax.text(k, 1.3e-6, note, ha="center", va="bottom", fontsize=7.5,
                    color=INK2)
    ax.set_yscale("log")
    ax.set_ylim(8e-7, 3.0)
    ax.set_xticks(np.arange(nk))
    ax.set_xlabel("harmonic order k   (prediction varies as cos kα)")
    ax.set_ylabel("share of the orbit variance")
    ax.set_title("Which channel leaks.  Rank-2 objects (the strain tensor, edge\n"
                 "directions) turn at 2α; the crystal's four-fold orientation "
                 "turns at 4α.", loc="left")
    ax.legend(fontsize=8, loc="upper left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "05_angular_spectrum.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Where the breaking lives
# ---------------------------------------------------------------------------

def fig_spatial(meta, rungs, arr):
    key = "energy_mpnn"
    ee = np.maximum(arr[f"{key}__ee_per_item"], 0.0)
    resid = np.abs(arr[f"{key}__resid_per_item"])
    truth = np.abs(arr[f"{key}__truth_per_item"])
    ng = arr["ngrains"]
    off = np.concatenate([[0], np.cumsum(ng)])

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2))
    ax = axes[0]
    ax.scatter(resid, np.sqrt(ee), s=4, alpha=0.12,
               color=LADDER_COLOR["energy"], edgecolors="none", rasterized=True)
    lim = [np.percentile(resid, 0.5), np.percentile(resid, 99.9)]
    ax.plot(lim, lim, color=INK, lw=1.2, ls="--", zorder=5)
    ax.text(lim[1], lim[1], "equal  ", fontsize=7.5, color=INK, ha="right",
            va="bottom")
    above = float(np.mean(np.sqrt(ee) > resid))
    ax.text(0.03, 0.95, f"{100*above:.0f}% of grains sit above the line:\n"
            "the rotation shifts the prediction by more\nthan its distance to the truth",
            transform=ax.transAxes, fontsize=7.5, color=INK2, va="top")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("|prediction − truth|   [J]")
    ax.set_ylabel("orbit spread √EE   [J]")
    ax.set_title("Per grain: symmetry spread vs actual error", loc="left")
    _style(ax)

    # normalised by the realization's own energy scale, so this measures
    # sensitivity rather than grain size
    ax = axes[1]
    q = np.array([np.sqrt(ee[off[i]:off[i + 1]].mean())
                  / max(truth[off[i]:off[i + 1]].mean(), 1e-300)
                  for i in range(len(ng))])
    ax.plot(ng, q, lw=0, marker="o", ms=3.5, alpha=0.28,
            color=LADDER_COLOR["energy"], markeredgecolor="none")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("grains in the realization")
    ax.set_ylabel("√EE  ÷  mean |energy| of the realization")
    ax.set_title("Relative sensitivity vs microstructure size", loc="left")
    _style(ax)
    fig.suptitle("Energy MPNN: symmetry breaking is not a rare outlier — it "
                 "tracks the error itself.", x=0.01, ha="left", y=1.03)
    fig.tight_layout()
    fig.savefig(FIG / "06_where.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 7. Symmetrization payoff
# ---------------------------------------------------------------------------

def fig_symmetrization(meta, rungs):
    keys = list(rungs)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4),
                             gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    y = np.arange(len(keys))[::-1]
    for yi, key in zip(y, keys):
        r = rungs[key]
        base = r["sym"]["identity"]["mse"]
        g_d4 = 100 * (1 - r["sym"]["d4"]["mse"] / base)
        g_o2 = 100 * (1 - r["sym"]["o2"]["mse"] / base)
        col = LADDER_COLOR[r["ladder"]]
        ax.barh(yi + 0.19, g_d4, color=col, height=0.34)
        ax.barh(yi - 0.19, g_o2, color=col, height=0.34, alpha=0.40)
        # negative labels sit INSIDE the bar so they cannot collide with the
        # row labels on the left
        for gv, dy in ((g_d4, 0.19), (g_o2, -0.19)):
            if abs(gv) > 0.4:
                ax.text(gv + 2.0, yi + dy, f"{gv:+.1f}%", va="center",
                        fontsize=7.5, color=INK2, ha="left")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{LADDER_LABEL[rungs[k]['ladder']]} · {rungs[k]['display']}"
                        for k in keys], fontsize=7.5)
    ax.axvline(0, color=INK, lw=1)
    handles = [plt.Rectangle((0, 0), 1, 1, color=INK2),
               plt.Rectangle((0, 0), 1, 1, color=INK2, alpha=0.40)]
    ax.legend(handles, ["averaged over D4 (8 elements, on-distribution)",
                        "averaged over the full O(2) orbit"],
              fontsize=7.5, loc="upper left")
    ax.set_xlabel("MSE reduction from averaging predictions over the orbit  [%]")
    ax.set_title("Free accuracy — but only over the subgroup that preserves\n"
                 "the training distribution.", loc="left")
    ax.grid(axis="y", visible=False)
    _style(ax)

    # density within-R2 is the sharp metric for energy (RESULTS.md); a shared
    # axis with within-R2(J) ~ 0.999 would hide every difference
    ax = axes[1]
    r = rungs["energy_mpnn"]
    series = [("as trained", "identity", "#d8d7d2"),
              ("D4-averaged", "d4", LADDER_COLOR["energy"]),
              ("O(2)-averaged", "o2", "#f6bda3")]
    vals = [r["sym"][k]["density_r2_within"] for _, k, _ in series]
    x = np.arange(len(series))
    ax.bar(x, vals, width=0.6, color=[c for _, _, c in series])
    for xi, v in zip(x, vals):
        ax.text(xi, v, f"{v:.4f}", ha="center", va="bottom", fontsize=9, color=INK)
    lo, hi = min(vals), max(vals)
    pad = max(hi - lo, 1e-4) * 0.6
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xticks(x)
    ax.set_xticklabels([lab for lab, _, _ in series], fontsize=8.5)
    ax.set_ylabel("density within-R²")
    ax.set_title("Energy MPNN, held-out\n(the sharp metric for this target)",
                 loc="left")
    ax.grid(axis="x", visible=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "07_symmetrization.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 8. Rotation vs mirror
# ---------------------------------------------------------------------------

def fig_rot_vs_mirror(meta, rungs):
    keys = list(rungs)
    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    x = np.arange(len(keys))
    rot = np.array([max(rungs[k]["ee_over_mse_so2"], EPS_PLOT) for k in keys])
    mir = np.array([max(rungs[k]["mirror_only_mse"] / rungs[k]["mse_test"], EPS_PLOT)
                    for k in keys])
    cols = [LADDER_COLOR[rungs[k]["ladder"]] for k in keys]
    ax.bar(x - 0.2, rot, width=0.38, color=cols, alpha=0.42,
           edgecolor=SURFACE, linewidth=1.2)
    ax.bar(x + 0.2, mir, width=0.38, color=cols,
           edgecolor=SURFACE, linewidth=1.2)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{LADDER_LABEL[rungs[k]['ladder']]}\n{rungs[k]['display']}"
                        for k in keys], rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("prediction change  ÷  the rung's own test MSE")
    handles = [plt.Rectangle((0, 0), 1, 1, color=INK2, alpha=0.42),
               plt.Rectangle((0, 0), 1, 1, color=INK2)]
    ax.legend(handles, ["rotation (SO(2) orbit variance)", "mirror alone"],
              fontsize=8, loc="upper left")
    ax.set_title("Rotation and reflection fail independently.\n"
                 "Both thermal MPNNs are exactly rotation-safe yet move under a "
                 "mirror — they read the pseudoscalar sinψ.", loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "08_rotation_vs_mirror.png", bbox_inches="tight")
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    meta, rungs, arr, gates = load()
    fig_ee_sweep(meta, rungs)
    fig_orbit_fan(meta, rungs, arr)
    fig_parity_map(gates)
    fig_error_budget(meta, rungs)
    fig_spectrum(meta, rungs)
    fig_spatial(meta, rungs, arr)
    fig_symmetrization(meta, rungs)
    fig_rot_vs_mirror(meta, rungs)
    print("wrote:")
    for p in sorted(FIG.glob("*.png")):
        print(f"  {p.relative_to(HERE)}")


if __name__ == "__main__":
    sys.exit(main())
