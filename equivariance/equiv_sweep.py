"""Stage 2-6: the O(2) orbit sweep over every rung of all three ladders.

The true target is exactly constant along an orbit, so the spread of a
model's predictions across the orbit is pure model error. This measures it.

Structure: the orbit element is the OUTER loop -- for each of the 48 group
elements the rotated sub-cache and its Geometry are built once and shared by
every rung of every ladder, which is where nearly all the time goes.

Everything fitted is frozen (see equiv_rungs.precompute): OLS coefficients,
feature standardization, MPNN input stats and resid_std all come from the
original cache and are only APPLIED to rotated ones.

CPU only. index_add_ on CUDA is nondeterministic and its jitter would
masquerade as equivariance error.

    python equivariance/equiv_sweep.py --n-real 1500
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # determinism, see module docstring

from equiv_action import act_cache, is_d4, orbit, subset_cache  # noqa: E402
from equiv_rungs import (  # noqa: E402
    LADDER_ORDER, RUNGS, apply_ols, ckpt_path, load_frozen, mpnn_rungs,
    spec_key, target_arrays,
)
from poly import data as dataio  # noqa: E402
from poly.features import Geometry, interface_theory_col  # noqa: E402
from poly.metrics import full_metrics, realization_means  # noqa: E402
from poly.models import build_model  # noqa: E402
from poly.train import build_graph_features  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
STRAIN_BOX = 1e-4  # training range of exx, exy, eyy (data/README.md)
N_TRACES = 40      # grains kept at full resolution for the orbit-fan figure


# ---------------------------------------------------------------------------
# Rung predictors
# ---------------------------------------------------------------------------

def load_models(art, device, torch, dataset: str = "cubic"):
    """Every checkpoint that exists, on CPU, in eval mode.

    Rungs whose checkpoint is absent are skipped, so the sweep runs before and
    after a Stage-5 arm has been trained.
    """
    models, specs = {}, mpnn_rungs(dataset=dataset)
    for key, sp in specs.items():
        fz = art["mpnn"][spec_key(sp["target"], sp["ablate_orientation"],
                                  sp["canonical"], sp["odd_scaled"],
                                  sp["labframe"])]
        names = fz["names"]
        needs_sign = sp["model"].startswith("parity")
        m = build_model(
            sp["model"],
            node_in=len(names["node"]), edge_in=len(names["edge"]),
            glob_in=len(names["glob"]),
            mirror_sign=fz["mirror_sign"] if needs_sign else None,
            hidden=sp["hidden"], layers=sp["layers"],
        )
        m.load_state_dict(torch.load(ckpt_path(sp["ckpt"], dataset),
                                     map_location="cpu",
                                     weights_only=False)["model"])
        m.eval()
        models[key] = m
    return models, specs


def mpnn_predict(c, spec, art, model, torch, batch_nodes=50_000):
    """Frozen-pipeline MPNN prediction over ALL nodes/edges of `c`.

    Frozen-stats prediction (the pattern of the former apparent-tensor study), with the
    rotated arrays already in `c`.
    """
    from poly.evaluate import predict_test

    target = spec["target"]
    fz = art["mpnn"][spec_key(target, spec["ablate_orientation"],
                              spec["canonical"], spec["odd_scaled"],
                              spec["labframe"])]
    feats = build_graph_features(c, target,
                                 ablate_orientation=spec["ablate_orientation"],
                                 canonical=spec["canonical"],
                                 labframe=spec["labframe"],
                                 dataset=spec.get("dataset", "cubic"))
    nm, ns = fz["stats"]["node"]
    gm, gs = fz["stats"]["glob"]
    em, es = fz["stats"]["edge"]
    ms = feats["mirror_sign"]
    node_x = ((feats["node_raw"] - nm) / ns).astype(np.float32)
    glob_x = ((feats["glob_raw"] - gm) / gs).astype(np.float32)
    edge_f = ((feats["edge_raw"] - em) / es).astype(np.float32)
    # sign-flipping columns are SCALED, not centred (poly/train.py::_std_signed)
    mir = spec["odd_scaled"]
    for x, raw, sd, odd in (
            (node_x, feats["node_raw"], ns, (ms["node"] < 0) & mir),
            (glob_x, feats["glob_raw"], gs, (ms["glob"] < 0) & mir),
            (edge_f, feats["edge_raw"], es,
             (feats["edge_sign"] < 0) | ((ms["edge"] < 0) & mir))):
        if odd.any():
            x[:, odd] = (raw[:, odd] / sd[odd]).astype(np.float32)

    # delta-learning baseline: the ladder's own mean-field rung, frozen
    ols_key = {"dissip": "dissip_mf", "energy": "energy_mf",
               "edge_dissip": "iface_mf"}[target]
    Xb = dict(RUNG_BUILDERS)[ols_key](c, Geometry(c))
    baseline = apply_ols(art["ols"][ols_key], Xb)

    level = "edge" if target == "edge_dissip" else "node"
    n = c.E if level == "edge" else c.G
    scale = np.asarray(c.area, dtype=np.float64) if target == "energy" else np.ones(n)
    data = {
        "level": level, "node_x": node_x, "glob_x": glob_x, "edge_f": edge_f,
        "edge_sign": feats["edge_sign"], "deg": feats["deg"],
        "target_z": np.zeros(n, dtype=np.float32),
        "loss_mask": np.ones(n, dtype=np.float32),
        "baseline": baseline, "scale": scale, "resid_std": fz["resid_std"],
        "splits": (np.zeros(c.Nr, bool), np.zeros(c.Nr, bool), np.ones(c.Nr, bool)),
    }
    return predict_test(model, c, data, "cpu", torch, batch_nodes=batch_nodes)


RUNG_BUILDERS = [(k, b) for k, _l, _t, kind, b, _d in RUNGS if kind == "ols"]


def predict_rung(key, kind, builder, c, geo, art, models, specs, torch):
    if kind == "ols":
        return apply_ols(art["ols"][key], builder(c, geo))
    if kind == "theory":
        return interface_theory_col(c) + art["ols"]["iface_theory"]["offset"]
    return mpnn_predict(c, specs[key], art, models[key], torch)


# ---------------------------------------------------------------------------
# The sweep
# ---------------------------------------------------------------------------

def run(n_real=1500, n_angles=24, seed=0):
    import torch
    torch.set_num_threads(min(32, os.cpu_count()))
    torch.use_deterministic_algorithms(False)

    t0 = time.time()
    art = load_frozen()
    c_full = dataio.load_cache()
    _, _, test = dataio.make_split(c_full.Nr)
    test_ids = np.where(test)[0]
    ids = np.sort(np.random.default_rng(seed).choice(test_ids, n_real, replace=False))
    c0 = subset_cache(c_full, ids)
    del c_full
    print(f"subset: {n_real} test realizations, {c0.G} grains, {c0.E} edges "
          f"[{time.time()-t0:.0f}s]", flush=True)

    models, specs = load_models(art, "cpu", torch)
    active = [r for r in RUNGS if r[3] != "mpnn" or r[0] in models]
    skipped = [r[0] for r in RUNGS if r[3] == "mpnn" and r[0] not in models]
    if skipped:
        print(f"  skipping (no checkpoint yet): {skipped}", flush=True)
    els = orbit(n_angles=n_angles, mirrors=True)
    n_el = len(els)

    # per-rung prediction stack, filled element by element
    preds = {}
    for key, ladder, target, kind, builder, disp in active:
        n = c0.E if target == "edge_dissip" else c0.G
        preds[key] = np.empty((n_el, n), dtype=np.float64)

    for gi, (alpha, mirror) in enumerate(els):
        c = act_cache(c0, alpha, mirror)
        geo = Geometry(c)
        for key, ladder, target, kind, builder, disp in active:
            preds[key][gi] = predict_rung(key, kind, builder, c, geo, art,
                                          models, specs, torch)
        del c, geo
        print(f"  element {gi+1:2d}/{n_el}  alpha={np.degrees(alpha):6.1f} "
              f"mirror={int(mirror)}  [{time.time()-t0:.0f}s]", flush=True)

    return analyse(c0, ids, els, preds, art, t0, active)


# ---------------------------------------------------------------------------
# Stage 3-6 analysis
# ---------------------------------------------------------------------------

def _load_in_box(c0, alpha, mirror):
    """Realizations whose ROTATED strain stays inside the training box."""
    from equiv_action import act_strain, rot_matrix
    e = act_strain(np.asarray(c0.inputs)[:, 0:3], rot_matrix(alpha, mirror))
    return np.abs(e).max(axis=1) <= STRAIN_BOX


def analyse(c0, ids, els, preds, art, t0, active=RUNGS):
    n_el = len(els)
    rot_idx = np.array([i for i, (a, m) in enumerate(els) if not m])
    d4_idx = np.array([i for i, (a, m) in enumerate(els) if is_d4(a)])
    d4rot_idx = np.array([i for i, (a, m) in enumerate(els) if is_d4(a) and not m])
    id_idx = next(i for i, (a, m) in enumerate(els) if a == 0.0 and not m)
    mirror0_idx = next(i for i, (a, m) in enumerate(els) if a == 0.0 and m)
    angles = np.array([a for a, m in els])

    node_sizes = np.asarray(c0.ngrains, dtype=np.int64)
    edge_sizes = np.asarray(c0.nedges, dtype=np.int64)
    area = np.asarray(c0.area, dtype=np.float64)

    summary, arrays = {}, {}
    rng = np.random.default_rng(7)

    for key, ladder, target, kind, builder, disp in active:
        P = preds[key]                       # (n_el, N)
        y, pos = target_arrays(c0, target)
        sizes = edge_sizes if target == "edge_dissip" else node_sizes
        f_id = P[id_idx]

        def ee(idx):
            """Mean over items of the variance across the given group elements."""
            return float(np.mean(P[idx].var(axis=0)))

        m_id = full_metrics(y, f_id, sizes)
        rec = {
            "ladder": ladder, "target": target, "kind": kind, "display": disp,
            "mse_test": m_id["mse"], "r2_within": m_id["r2_within"],
            "ee_so2": ee(rot_idx), "ee_o2": ee(np.arange(n_el)),
            "ee_d4": ee(d4_idx), "ee_d4_rot": ee(d4rot_idx),
            "mirror_only_mse": float(np.mean((P[mirror0_idx] - f_id) ** 2)),
        }
        rec["ee_over_mse_so2"] = rec["ee_so2"] / m_id["mse"]
        rec["ee_over_mse_o2"] = rec["ee_o2"] / m_id["mse"]
        rec["ee_over_mse_d4"] = rec["ee_d4"] / m_id["mse"]

        # -- symmetrized predictions (Reynolds projection).
        # Over the FULL O(2) orbit this mixes in off-distribution rotations
        # (the loading was sampled in a box, not isotropically), so it is
        # reported alongside the D4 subgroup, which preserves the training
        # distribution exactly. They can disagree in sign.
        def sym_record(f):
            m = full_metrics(y, f, sizes)
            out = dict(m)
            if target == "energy":
                out["density_r2_within"] = full_metrics(
                    y / area, f / area, sizes)["r2_within"]
                out["rel_err_median"] = float(np.median(
                    realization_means(np.abs(y - f), sizes)
                    / realization_means(np.abs(y), sizes)))
            else:
                out["exp_rmse"] = float(np.exp(np.sqrt(m["mse"])))
            return out

        rec["sym"] = {
            "identity": sym_record(f_id),
            "o2": sym_record(P.mean(axis=0)),
            "so2": sym_record(P[rot_idx].mean(axis=0)),
            "d4": sym_record(P[d4_idx].mean(axis=0)),
            "d4_rot": sym_record(P[d4rot_idx].mean(axis=0)),
        }

        # -- per-element deviation from the identity (the EE(alpha) curve)
        dev = P - f_id
        rec["rms_dev_per_element"] = np.sqrt((dev ** 2).mean(axis=1)).tolist()
        rec["mean_dev_per_element"] = dev.mean(axis=1).tolist()

        # -- in-support control: only realizations whose rotated load is in box
        insup = []
        for i, (a, m) in enumerate(els):
            keep = _load_in_box(c0, a, m)
            item = np.repeat(keep, sizes)
            insup.append(float(np.mean(dev[i][item] ** 2)) if item.any() else np.nan)
        rec["mse_dev_in_support_per_element"] = insup
        rec["frac_in_support_per_element"] = [
            float(_load_in_box(c0, a, m).mean()) for a, m in els]

        # -- angular spectrum: harmonic power of the per-item rotation trace
        R = P[rot_idx]                                  # (n_rot, N)
        F = np.fft.rfft(R - R.mean(axis=0), axis=0) / len(rot_idx)
        rec["harmonic_power"] = (np.abs(F) ** 2).mean(axis=1).tolist()

        # -- arrays for the figures
        pick = rng.choice(P.shape[1], min(N_TRACES, P.shape[1]), replace=False)
        arrays[f"{key}__traces"] = R[:, pick].astype(np.float64)
        arrays[f"{key}__trace_truth"] = y[pick]
        arrays[f"{key}__ee_per_item"] = P.var(axis=0).astype(np.float64)
        arrays[f"{key}__resid_per_item"] = (y - f_id).astype(np.float64)
        arrays[f"{key}__truth_per_item"] = y.astype(np.float64)

        summary[key] = rec
        g_o2 = 100 * (1 - rec["sym"]["o2"]["mse"] / m_id["mse"])
        g_d4 = 100 * (1 - rec["sym"]["d4"]["mse"] / m_id["mse"])
        print(f"  {key:16s} EE/MSE={rec['ee_over_mse_so2']:9.5f}  "
              f"mirror/MSE={rec['mirror_only_mse']/m_id['mse']:9.5f}  "
              f"sym O(2) {g_o2:+7.2f}%  sym D4 {g_d4:+7.2f}%  "
              f"[{time.time()-t0:.0f}s]", flush=True)

    meta = {
        "n_realizations": int(len(ids)), "n_grains": int(c0.G), "n_edges": int(c0.E),
        "realization_ids": ids.tolist(), "angles_deg": np.degrees(angles).tolist(),
        "mirror": [bool(m) for a, m in els], "identity_index": int(id_idx),
        "rot_indices": rot_idx.tolist(), "d4_indices": d4_idx.tolist(),
        "strain_box": STRAIN_BOX, "device": "cpu",
        "frozen_meta": art["meta"],
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "sweep.json").write_text(json.dumps(
        {"meta": meta, "rungs": summary}, indent=1))
    np.savez_compressed(OUT / "sweep_arrays.npz", ngrains=node_sizes,
                        nedges=edge_sizes, **arrays)
    print(f"\nwrote {OUT/'sweep.json'} and {OUT/'sweep_arrays.npz'} "
          f"[{time.time()-t0:.0f}s]")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-real", type=int, default=1500)
    ap.add_argument("--n-angles", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run(n_real=args.n_real, n_angles=args.n_angles, seed=args.seed)


if __name__ == "__main__":
    main()
