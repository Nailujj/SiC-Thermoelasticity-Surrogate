"""Write results/<dataset>/RESULTS.md from the saved metrics.

Sources, per dataset: the baseline ladders in paper/results_numbers.json
(scripts/stage1_ols*.py) and eval_<run>.json (one per trained checkpoint,
poly.evaluate). Held-out test set throughout. Metric definitions: poly/metrics.py.

    python scripts/make_results_tables.py            # both datasets
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {"cubic": "2D cubic SiC", "3d": "3D hexagonal SiC"}
TARGETS = [("dissip", "Grain dissipation (log space)"),
           ("energy", "Grain elastic energy (J)"),
           ("interface", "Boundary dissipation (log space)")]
RUN_TARGET = {"dissip": "dissip", "energy": "energy", "interface": "interface",
              "edge_dissip": "interface"}
FRACS = [("frac05", "5 %"), ("frac15", "15 %"), ("frac50", "50 %"), ("", "100 %")]


def arm_label(run: str) -> str:
    if "noorient" in run:
        return "no orientation input (control)"
    if "h192" in run:
        return arm_label(run.replace("h192-l6", "h128-l5")) + ", h192/6 layers (control)"
    if "e3nnv3" in run:
        return "equivariant GNN (e3nn)"
    if "parity" in run:
        return "parity GNN"
    if "augment" in run:
        return "lab frame + augmentation"
    if "labframe" in run:
        return "lab frame"
    if "canon" in run:
        return "invariant frame"
    # thermal MPNN runs without a suffix use the invariant (gradient) frame,
    # energy runs without a suffix use the lab frame
    return "lab frame" if "energy" in run else "invariant frame"


def parse_run(run: str):
    """-> (target, arm, fraction suffix, control flag)"""
    name = run[3:] if run.startswith("3d-") else run
    target = RUN_TARGET[name.split("-mpnn")[0].split("-e3nn")[0]]
    frac = next((f for f, _ in FRACS if f and run.endswith(f)), "")
    control = any(s in run for s in ("nobnd", "noorient", "h192"))
    return target, arm_label(run), frac, control


def fmt(x, nd=4):
    if x is None:
        return "—"
    return f"{x:.{nd}g}" if abs(x) < 1e-3 or abs(x) >= 1e4 else f"{x:.{nd}f}"


def ladder_table(rows, target):
    mse_label = "density MSE" if target == "energy" else "MSE"
    out = [f"| features | k | R² within | {mse_label} |", "|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['name']} | {r['k']} | {fmt(r['within_r2'])} | {fmt(r['mse'])} |")
    return out


def network_table(runs, target):
    if target == "energy":
        cols = [("R² pooled", "r2_pooled"), ("R² within", "r2_within"),
                ("density R² within", "density_r2_within"), ("density MSE", "density_mse"),
                ("density MAE", "density_mae")]
    else:
        cols = [("R² pooled", "r2_pooled"), ("R² within", "r2_within"), ("MSE", "mse"),
                ("MAE", "mae"), ("exp(RMSE)", "exp_rmse_typical_factor")]
    out = ["| run | strategy | " + " | ".join(c for c, _ in cols) + " | corr adj / rand |",
           "|---|---|" + "---|" * len(cols) + "---|"]
    for run, m in runs:
        cells = " | ".join(fmt(m.get(k)) for _, k in cols)
        out.append(f"| `{run}` | {arm_label(run)} | {cells} "
                   f"| {fmt(m['corr_adjacent'], 3)} / {fmt(m['corr_random'], 3)} |")
    return out


def fraction_table(runs_by_frac, target):
    key, mkey = (("density_r2_within", "density_mse") if target == "energy"
                 else ("r2_within", "mse"))
    label = "density within-R² / density MSE" if target == "energy" else "within-R² / MSE"
    arms = []
    for frac, _ in FRACS:
        for run, _m in runs_by_frac.get(frac, []):
            a = arm_label(run)
            if a not in arms:
                arms.append(a)
    out = [f"| strategy | " + " | ".join(lbl for _, lbl in FRACS) + " |",
           "|---|" + "---|" * len(FRACS)]
    for a in arms:
        cells = []
        for frac, _ in FRACS:
            m = next((m for run, m in runs_by_frac.get(frac, []) if arm_label(run) == a), None)
            cells.append("—" if m is None else f"{fmt(m[key])} / {fmt(m[mkey], 3)}")
        out.append(f"| {a} | " + " | ".join(cells) + " |")
    return [f"{label} per training fraction."] + [""] + out


def build(dataset: str) -> str:
    d = ROOT / "results" / dataset
    numbers = json.loads((ROOT / "paper" / "results_numbers.json").read_text())
    ladders = numbers["threed" if dataset == "3d" else dataset]
    evals = {}
    for p in sorted(d.glob("eval_*.json")):
        evals[p.stem[5:]] = json.loads(p.read_text())
    lines = [f"# Results: {DATASETS[dataset]}", "",
             "Held-out test realizations, metrics as in `poly/metrics.py`. R² within "
             "= within-realization R² (per-realization means removed). Baseline rows "
             "from `paper/results_numbers.json` (the OLS ladders of `scripts/stage1_ols*.py`), "
             "network rows from `eval_<run>.json`; "
             "regenerate with `python scripts/make_results_tables.py`.", ""]
    for target, title in TARGETS:
        lines += [f"## {title}", "", "### Mean-field and linear baselines", ""]
        lines += ladder_table(ladders[target]["ladder"], target)
        full, by_frac, controls = [], {}, []
        for run, m in evals.items():
            t, _arm, frac, control = parse_run(run)
            if t != target:
                continue
            if control:
                controls.append((run, m))
            elif frac == "":
                full.append((run, m))
            by_frac.setdefault(frac, []).append((run, m))
        lines += ["", "### Networks, full training set", ""] + network_table(full, target)
        if any(f for f in by_frac if f):
            lines += ["", "### Data efficiency", ""] + fraction_table(by_frac, target)
        if controls:
            lines += ["", "### Control runs", ""] + network_table(controls, target)
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    for dataset in DATASETS:
        out = ROOT / "results" / dataset / "RESULTS.md"
        out.write_text(build(dataset))
        print(f"{out}: {sum(1 for _ in open(out))} lines")
