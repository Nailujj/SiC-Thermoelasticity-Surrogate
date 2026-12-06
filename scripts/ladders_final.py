"""Log complete ladders (OLS rows + MPNN rows) as one wandb summary run.

Produces the RESULTS.md-cited ladders-final run (current run id: see
the wandb project). Reads only results/cubic/*.json and
results/cubic/*.png — regenerating the tables needs no model or cache.
"""
import json
from pathlib import Path

import wandb

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "cubic"
FIGS = R

ladders = json.load(open(R / "stage1_ladders.json"))

# MPNN rows appended to each OLS ladder, in RESULTS.md row order:
# (eval name, row label, params). A row whose eval_*.json is missing is
# skipped — that run does not exist yet.
MPNN_ROWS = {
    "dissip": [
        ("dissip-mpnn-h128-l5", "MPNN h128/5L (delta row-1)", "629k"),
        ("dissip-mpnn-h128-l5-parity", "parity MPNN h128/5L (exact O(2))", "540k"),
    ],
    "energy": [
        ("energy-mpnn-h128-l5", "MPNN h128/5L (delta density)", "630k"),
        ("energy-mpnn-h128-l5-noorient", "MPNN, orientation ablated", "629k"),
        ("energy-mpnn-h128-l5-canon-so2",
         "+ canonical (strain-frame) features — exact SO(2)", "630k"),
        ("energy-mpnn-h128-l5-canon-parity",
         "+ parity trunk — exact O(2)", "540k"),
    ],
    "interface": [
        ("interface-mpnn-h128-l5", "EdgeMPNN h128/5L (delta mean-field)", "662k"),
        ("interface-mpnn-h128-l5-parity", "parity EdgeMPNN (exact O(2))", "568k"),
    ],
}
ev = {n: json.load(open(R / f"eval_{n}.json"))
      for rows in MPNN_ROWS.values() for n, _, _ in rows
      if (R / f"eval_{n}.json").exists()}
missing = [n for rows in MPNN_ROWS.values() for n, _, _ in rows if n not in ev]
if missing:
    print("skipped (no eval json):", ", ".join(missing))

run = wandb.init(project="sic-polycrystal-surrogate", name="ladders-final",
                 config={"stage": 4, "note": "complete ladders incl. MPNN rows; see results/cubic/RESULTS.md"})

cols = ["row", "k_or_params", "r2_pooled", "r2_within", "mse", "mae"]
d_rows = [(r["row"], str(r["k"]), r["r2_pooled"], r["r2_within"], r["mse"], r["mae"])
          for r in ladders["dissip"]]
for name, label, np_ in MPNN_ROWS["dissip"]:
    if name in ev:
        m = ev[name]
        d_rows.append((label, np_, m["r2_pooled"], m["r2_within"], m["mse"], m["mae"]))
d_rows.append(("ref MPNN h96/4L (60-epoch cap)", "235k", 0.9972, 0.9920, 0.0068, 0.0610))
run.log({"dissip_ladder_full": wandb.Table(columns=cols, data=d_rows)})

ecols = cols + ["density_r2_within", "rel_err_median"]
e_rows = [(r["row"], str(r["k"]), r["r2_pooled"], r["r2_within"], r["mse"], r["mae"],
           r.get("density_r2_within"), r.get("rel_err_median")) for r in ladders["energy"]]
for name, label, np_ in MPNN_ROWS["energy"]:
    if name not in ev:
        continue
    m = ev[name]
    e_rows.append((label, np_, m["r2_pooled"], m["r2_within"], m["mse"], m["mae"],
                   m["density_r2_within"], m["rel_err_median"]))
run.log({"energy_ladder_full": wandb.Table(columns=ecols, data=e_rows)})

if "interface" in ladders:
    icols = cols + ["exp_rmse"]
    i_rows = [(r["row"], str(r["k"]), r["r2_pooled"], r["r2_within"], r["mse"],
               r["mae"], r.get("exp_rmse_typical_factor")) for r in ladders["interface"]]
    for name, label, np_ in MPNN_ROWS["interface"]:
        if name in ev:
            m = ev[name]
            i_rows.append((label, np_, m["r2_pooled"], m["r2_within"], m["mse"],
                           m["mae"], m.get("exp_rmse_typical_factor")))
    run.log({"interface_ladder_full": wandb.Table(columns=icols, data=i_rows)})

for tag in ([n for rows in MPNN_ROWS.values() for n, _, _ in rows]
            + ["interface_floor_+squares", "dissip_floor",
               "energy_floor_+edge-mis", "energy_mean-field"]):
    p = FIGS / f"scatter_{tag}.png"
    if p.exists():
        run.log({f"scatter/{tag}": wandb.Image(str(p))})

# headline metric per run, keyed by run name (`.` is not allowed in wandb keys)
for name, m in ev.items():
    key = name.replace("mpnn-h128-l5", "mpnn")
    run.summary.update({f"{key}/mse": m["mse"], f"{key}/r2_within": m["r2_within"]})
    if "density_r2_within" in m:
        run.summary[f"{key}/density_r2_within"] = m["density_r2_within"]
run.finish()
print("done")
