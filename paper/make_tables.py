"""Appendix tables from results_numbers.json, printed to stdout for pasting into
the appendix of paper.tex (the tables live inline there).

One table per dataset with the mean-field estimate, the linear floor and all
network models (held-out pooled and within-R², MSE, MAE, equivariance audit,
parameters or coefficients) and one table with the data-efficiency grid
(within-R² at 5/15/50/100 % of the training realizations). Include with
the appendix.

Run from the repo root:  .venv/bin/python paper/make_tables.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = json.load(open(HERE / "results_numbers.json"))

ARM_NAME = {
    "lab": "lab frame", "augment": "lab frame + augmentation",
    "invariant": "invariant frame", "canonical": "invariant frame",
    "parity": "parity GNN", "e3nn": "equivariant GNN",
    "lab_h192": "lab frame, $H=192$, $L=6$",
    "augment_h192": "lab frame + augmentation, $H=192$, $L=6$",
    "canonical_h192": "invariant frame, $H=192$, $L=6$",
    "ablate_orientation": "orientation ablated",
    "ablate_boundary": "boundary features ablated",
}
TARGET = {"dissip": r"$\Phi_i$", "interface": r"$\Pi_{ij}$", "energy": r"$\Psi_i$"}
TARGET_ARMS = {"dissip": r"$\Phi_i$, thermal dissipation (natural log)",
               "interface": r"$\Pi_{ij}$, Kapitza dissipation (natural log)",
               "energy": r"$\Psi_i$, elastic energy per grain [J]",
               "energy_density": r"$\Psi_i/|\Omega_i|$, elastic energy density [J/m$^3$]"}
TARGET_FRAC = {"dissip": r"$\Phi_i$", "interface": r"$\Pi_{ij}$", "energy": r"$\Psi_i/|\Omega_i|$"}
ORDER = ["lab", "augment", "invariant", "canonical", "parity", "e3nn",
         "lab_h192", "augment_h192", "canonical_h192", "ablate_orientation"]   # only models the text uses


def f(v, nd=4):
    return "--" if v is None else ("0.0000" if abs(v) < 5e-5 else f"{v:.{nd}f}")


def sci(v):
    if v is None:
        return "--"
    m, e = f"{v:.2e}".split("e")
    return rf"${m}\times10^{{{int(e)}}}$"


def equiv(v):
    if v is None:
        return "--"
    if isinstance(v, str):
        return "0" if v.startswith("<") or "e-" in v else v
    return "0" if v == 0 else f"{v:.2g}"


def params(v):
    if v is None:
        return "--"
    return f"{v/1e6:.2f}M" if v >= 1e6 else f"{round(v/1e3):d}k"


def arms_table(ds, name):
    rows = []
    for t in ("dissip", "interface", "energy", "energy_density"):
        key_t = "energy" if t == "energy_density" else t
        A = D[ds][key_t]["arms"]
        L = D[ds][key_t]["ladder"]
        rows.append(rf"\multicolumn{{8}}{{@{{}}l}}{{\emph{{{TARGET_ARMS[t]}}}}} \\")
        # linear baselines first: the fitted mean-field estimate and the linear floor.
        # The mean-field estimate is built from invariants only (exact by construction);
        # the floors were not audited. "params" is the number of fitted coefficients.
        mf = next(e for e in L if e["name"].startswith("mean-field"))
        floor = L[-1]
        assert floor["name"].startswith("floor"), floor["name"]
        for label, e, rot, mir in (("mean-field estimate", mf, "0", "0"),
                                   ("linear floor", floor, "--", "--")):
            if t == "energy":
                r2, r2p, mse, mae = e["within_r2"], e["r2_pooled"], sci(e["mse"]), sci(e["mae"])
            elif t == "energy_density":
                r2, r2p, mse, mae = (e["density_r2_within"], e["density_r2_pooled"],
                                     f"{e['density_mse']:.0f}", f"{e['density_mae']:.1f}")
            else:
                r2, r2p, mse, mae = e["within_r2"], e["r2_pooled"], f(e["mse"], 6), f(e["mae"], 4)
            rows.append(" & ".join([label, f(r2p), f(r2), mse, mae, rot, mir, str(e["k"])]) + r" \\")
        for k in ORDER:
            if k not in A:
                continue
            e = A[k]
            if t == "energy":
                r2, r2p, mse, mae = e["within_r2_J"], e.get("r2_pooled"), sci(e["mse"]), sci(e["mae"])
            elif t == "energy_density":
                r2, r2p, mse, mae = (e["dens_within_r2"], e.get("density_r2_pooled"),
                                     f"{e['density_mse']:.0f}", f"{e['density_mae']:.1f}")
            else:
                r2, r2p, mse, mae = e["within_r2"], e.get("r2_pooled"), f(e["mse"], 6), f(e["mae"], 4)
            rows.append(" & ".join([ARM_NAME[k], f(r2p), f(r2), mse, mae, equiv(e.get("equiv_rot")),
                                    equiv(e.get("equiv_mir")), params(e.get("params"))]) + r" \\")
    body = "\n".join(rows)
    note = (r"The mean-field estimate is the fitted baseline of Section~\ref{sec:methods-meanfield} "
            r"that every network corrects, the linear floor the best linear model on the full feature "
            r"set of Section~\ref{sec:features}. $R^2$ pooled over all test grains or boundaries and "
            r"$R^2_{\mathrm{within}}$ within realizations (Section~\ref{sec:metrics-accuracy}); "
            r"rot/mir: equivariance audit (Section~\ref{sec:equivariance-audit}), 0 = exact, "
            r"-- = not audited; the mean-field estimates depend on invariants only. params: trainable "
            r"parameters of the networks, number of fitted coefficients of the linear models. The "
            r"energy is listed per grain in joules and as the density.")
    return rf"""\begin{{table}}[htbp]
\centering
\caption{{Mean-field estimate, linear floor and network models, {name}, held-out test set. {note}}}
\label{{tab:arms-{ds}}}
\footnotesize
\begin{{tabular}}{{@{{}}lccccccr@{{}}}}
\toprule
model & $R^2$ & $R^2_{{\mathrm{{within}}}}$ & MSE & MAE & rot & mir & params \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
"""


def frac_table():
    rows = []
    for ds, name in (("cubic", "2D cubic"), ("threed", "3D hexagonal")):
        rows.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\emph{{{name}}}}} \\")
        for t in ("dissip", "interface", "energy"):
            F = D[ds][t]["frac"]
            for k in ("lab", "augment", "invariant", "canonical", "parity", "e3nn"):
                if F.get(k) is None:
                    continue
                key = "dens_within_r2" if t == "energy" else "within_r2"
                # "--" if a fraction was not run
                vals = [f(F[k][p][key]) if F[k].get(p) is not None else "--"
                        for p in ("5", "15", "50", "100")]
                rows.append(" & ".join([TARGET_FRAC[t], ARM_NAME[k]] + vals) + r" \\")
    body = "\n".join(rows)
    return rf"""\begin{{table}}[htbp]
\centering
\caption{{Data efficiency: held-out within-$R^2$ against the fraction of training realizations. The subsets are nested and shared by all strategies. The augmented 3D energy model stalls early on all three subsets under the fixed learning-rate schedule (its validation loss plateaus within the first few hundred epochs and the plateau rule reduces the learning rate to its minimum), which is booked as part of the cost of augmentation under the frozen protocol.}}
\label{{tab:frac}}
\footnotesize
\begin{{tabular}}{{@{{}}llcccc@{{}}}}
\toprule
target & model & 5\,\% & 15\,\% & 50\,\% & 100\,\% \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
"""


def main():
    out = (arms_table("cubic", "2D cubic SiC") + "\n" + arms_table("threed", "3D hexagonal SiC")
           + "\n" + frac_table())
    print(out)


if __name__ == "__main__":
    main()
