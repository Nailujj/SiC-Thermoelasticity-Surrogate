"""Ladder rungs as pure functions of a cache, plus the frozen fit artifacts.

Every rung is a predictor `cache -> prediction in the ladder's target space`.
For the sweep to mean anything, everything fitted must be frozen against the
ORIGINAL cache and merely applied to rotated ones:

  * OLS coefficients and their feature standardization -- fit once on the
    39,532 non-test realizations (the protocol (README)), then reused verbatim.
  * MPNN input standardization (`stats`) and `resid_std` -- the training-time
    values, taken from prepare_graph_data on the full cache.

Re-fitting anything on rotated data would absorb part of the symmetry break
and understate the error.

`python equivariance/equiv_rungs.py` runs the one-time precompute and
writes results/frozen.pkl (~minutes, full cache).
"""

from __future__ import annotations

import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from poly import data as dataio  # noqa: E402
from poly.features import (  # noqa: E402
    Geometry, StandardizedOLS, dissip_base_features, dissip_features,
    energy_aniso_cols, energy_boundary_gfeats, energy_features_meanfield,
    energy_features_quadratic, energy_geometric_gfeats, energy_mis_aggregates,
    interact, interface_base_features, interface_theory_col, with_squares,
)

OUT = Path(__file__).resolve().parent / "results"
FROZEN = OUT / "frozen.pkl"          # cubic (the published audit)


def frozen_path(dataset: str = "cubic") -> Path:
    """Per-campaign frozen-fit cache. Cubic keeps its historical filename so
    an existing frozen.pkl stays valid."""
    return FROZEN if dataset == "cubic" else OUT / f"frozen_{dataset}.pkl"


# ---------------------------------------------------------------------------
# Feature builders -- each a pure function of (cache, Geometry(cache))
# ---------------------------------------------------------------------------

def X_dissip_mf(c, geo):
    """row 1: mean-field [logA, log|g|^2]."""
    return dissip_features(c, 1)[0]


def X_dissip_floor(c, geo):
    """row 10: 30 base geometric features + squares = 60 columns."""
    Xb, names = dissip_base_features(c, geo)
    return with_squares(Xb, names)[0]


def X_energy_mf(c, geo):
    """mean-field [A*T*tr(eps), A*|eps|^2] -- built only from invariants."""
    return energy_features_meanfield(c)[0]


def X_energy_aniso(c, geo):
    """quadratic(eps,T)xA + the cos4theta x deviatoric rung."""
    return np.concatenate([energy_features_quadratic(c)[0],
                           energy_aniso_cols(c)[0]], axis=1)


def _energy_channels(c):
    Xmf = energy_features_meanfield(c)[0]
    return {"A": np.asarray(c.area, dtype=np.float64),
            "A·T·tr": Xmf[:, 0], "A·|ε|²": Xmf[:, 1]}


def X_energy_floor(c, geo):
    """the 88-column floor: quadratic + aniso + (geometry, boundary,
    edge-misorientation) x loading channels."""
    ch = _energy_channels(c)
    parts = [energy_features_quadratic(c)[0], energy_aniso_cols(c)[0]]
    for fn in (energy_geometric_gfeats, energy_boundary_gfeats, energy_mis_aggregates):
        G, names = fn(c, geo)
        parts.append(interact(G, names, ch)[0])
    return np.concatenate(parts, axis=1)


def X_iface_mf(c, geo):
    """row 2: Kapitza mean-field [log b, log|g|^2, log((n.ghat)^2)]."""
    return interface_base_features(c, geo)[0][:, :3]


def X_iface_floor(c, geo):
    """row 6: 14 base features + squares = 28 columns."""
    Xi, names = interface_base_features(c, geo)
    return with_squares(Xi, names)[0]


# ---------------------------------------------------------------------------
# Rung table
# ---------------------------------------------------------------------------

# (key, ladder, target, kind, builder-or-checkpoint, display name)
RUNGS = [
    ("dissip_mf",      "dissip",      "dissip",      "ols",  X_dissip_mf,    "mean-field OLS (row 1)"),
    ("dissip_floor",   "dissip",      "dissip",      "ols",  X_dissip_floor, "extended OLS floor (row 10)"),
    ("dissip_mpnn",    "dissip",      "dissip",      "mpnn", "dissip-mpnn-h128-l5",        "MPNN h128/5L"),

    ("energy_mf",      "energy",      "energy",      "ols",  X_energy_mf,    "mean-field OLS"),
    ("energy_aniso",   "energy",      "energy",      "ols",  X_energy_aniso, "+ cos4θ×dev"),
    ("energy_floor",   "energy",      "energy",      "ols",  X_energy_floor, "feature floor (88)"),
    ("energy_mpnn",    "energy",      "energy",      "mpnn", "energy-mpnn-h128-l5",        "MPNN h128/5L"),
    ("energy_noorient", "energy",     "energy",      "mpnn", "energy-mpnn-h128-l5-noorient", "MPNN, orientation ablated"),

    ("iface_theory",   "interface",   "edge_dissip", "theory", None,         "theory-pinned (row 1)"),
    ("iface_mf",       "interface",   "edge_dissip", "ols",  X_iface_mf,     "mean-field OLS (row 2)"),
    ("iface_floor",    "interface",   "edge_dissip", "ols",  X_iface_floor,  "OLS floor (row 6)"),
    ("iface_mpnn",     "interface",   "edge_dissip", "mpnn", "interface-mpnn-h128-l5",     "EdgeMPNN h128/5L"),

    # Stage 5. Skipped automatically until their checkpoints exist.
    ("energy_canon_so2", "energy",    "energy",      "mpnn", "energy-mpnn-h128-l5-canon-so2", "MPNN, canonical (SO(2))"),
    ("energy_parity",  "energy",      "energy",      "mpnn", "energy-mpnn-h128-l5-canon-parity", "MPNN, canonical + parity (O(2), 1×)"),
    ("dissip_parity",  "dissip",      "dissip",      "mpnn", "dissip-mpnn-h128-l5-parity",       "MPNN, parity trunk"),
    ("iface_parity",   "interface",   "edge_dissip", "mpnn", "interface-mpnn-h128-l5-parity",    "EdgeMPNN, parity trunk"),

    # Stage 6: lab-frame thermal control arms and the rotation-augmented
    # arms (poly/train.py `labframe` / `augment`). Skipped until trained.
    ("dissip_labframe", "dissip",     "dissip",      "mpnn", "dissip-mpnn-h128-l5-labframe",     "MPNN, lab frame"),
    ("iface_labframe", "interface",   "edge_dissip", "mpnn", "interface-mpnn-h128-l5-labframe",  "EdgeMPNN, lab frame"),
    ("energy_augment", "energy",      "energy",      "mpnn", "energy-mpnn-h128-l5-augment",      "MPNN, lab frame + augmentation"),
    ("dissip_augment", "dissip",      "dissip",      "mpnn", "dissip-mpnn-h128-l5-labframe-augment",    "MPNN, lab frame + augmentation"),
    ("iface_augment",  "interface",   "edge_dissip", "mpnn", "interface-mpnn-h128-l5-labframe-augment", "EdgeMPNN, lab frame + augmentation"),
]




def rungs_for(dataset: str = "cubic"):
    if dataset != "cubic":
        raise ValueError(f"no audit rungs for dataset {dataset!r}")
    return RUNGS


def ckpt_path(name, dataset: str = "cubic"):
    return ROOT / "checkpoints" / dataset / f"{name}.pt"


def mpnn_rungs(only_existing: bool = True, dataset: str = "cubic"):
    """The MPNN rungs, paired with the feature spec read from their checkpoint.

    The flags live in the checkpoint's own `args`, so a rung is self-describing
    and nothing here has to be kept in sync with the configs by hand.
    """
    import torch

    out = {}
    for key, ladder, target, kind, ck, disp in rungs_for(dataset):
        if kind != "mpnn":
            continue
        path = ckpt_path(ck, dataset)
        if not path.exists():
            if only_existing:
                continue
            raise FileNotFoundError(path)
        a = torch.load(path, map_location="cpu", weights_only=False)["args"]
        out[key] = {
            "ckpt": ck,
            "target": target,
            "ablate_orientation": bool(a.get("ablate_orientation", False)),
            "canonical": bool(a.get("canonical", False)),
            "labframe": bool(a.get("labframe", False)),
            # odd_scaled: reflection-odd columns standardized scale-only
            # (the parity trunks route those columns into the odd stream)
            "odd_scaled": bool(a.get("parity", False)),
            "hidden": a["hidden"], "layers": a["layers"],
            "model": a.get("model", "mpnn"),
            "dataset": a.get("dataset", "cubic"),
        }
    return out


def spec_key(target, ablate, canonical, odd_scaled=False, labframe=False):
    """Cache key for one frozen feature pipeline.

    `odd_scaled` belongs in the key because parity/mirror runs standardize the
    reflection-odd columns differently (scaled, not centred). `labframe`
    appends only when set, so keys in an existing frozen.pkl stay valid.
    """
    key = f"{target}|ab{int(ablate)}|cn{int(canonical)}|os{int(odd_scaled)}"
    return key + "|lf1" if labframe else key

LADDER_ORDER = ["dissip", "energy", "interface"]
TARGET_SPACE = {"dissip": "log W/m", "energy": "J", "edge_dissip": "log W/m"}


def target_arrays(c, target):
    """(y, fit-eligibility mask) in the ladder's target space."""
    if target == "dissip":
        return np.log(np.asarray(c.dissip)), None
    if target == "energy":
        return np.asarray(c.energy, dtype=np.float64), None
    De = np.asarray(c.edge_dissip)
    pos = De > 0.0
    return np.log(np.where(pos, De, 1.0)), pos


# ---------------------------------------------------------------------------
# One-time precompute on the full cache
# ---------------------------------------------------------------------------

def precompute(cache_dir=None):
    t0 = time.time()
    c = dataio.load_cache(cache_dir) if cache_dir else dataio.load_cache()
    fails = dataio.verify_cache(c) + dataio.verify_mesh_features(c)
    assert not fails, f"cache gate failed: {fails}"
    train, val, test = dataio.make_split(c.Nr)
    fit_real = train | val
    fit_g = dataio.grain_mask(c, fit_real)
    print(f"cache: Nr={c.Nr} G={c.G} E={c.E}; fit on {int(fit_real.sum())} realizations")

    geo = Geometry(c)
    art = {"ols": {}, "mpnn": {}, "meta": {}}

    # -- OLS rungs -----------------------------------------------------------
    for key, ladder, target, kind, builder, disp in RUNGS:
        if kind != "ols":
            continue
        y, pos = target_arrays(c, target)
        mask = (fit_real[c.edge_rep_idx()] & pos) if target == "edge_dissip" else fit_g
        X = builder(c, geo)
        ols = StandardizedOLS().fit(X, y, mask)
        art["ols"][key] = {"mean_": ols.mean_, "std_": ols.std_, "coef_": ols.coef_,
                           "k": X.shape[1]}
        print(f"  [ols ] {key:16s} k={X.shape[1]:3d}  [{time.time()-t0:.0f}s]")
        del X

    # -- theory-pinned interface row (offset only) ---------------------------
    y, pos = target_arrays(c, "edge_dissip")
    emask = fit_real[c.edge_rep_idx()] & pos
    theory = interface_theory_col(c)
    art["ols"]["iface_theory"] = {
        "offset": float(np.mean(y[emask] - theory[emask])), "k": 1}
    print(f"  [thry] iface_theory    offset={art['ols']['iface_theory']['offset']:+.4f}"
          f"  [{time.time()-t0:.0f}s]")
    del theory

    # -- MPNN frozen pipelines ----------------------------------------------
    from poly.train import prepare_graph_data

    specs = {spec_key(r["target"], r["ablate_orientation"], r["canonical"],
                      r["odd_scaled"], r["labframe"]):
             (r["target"], r["ablate_orientation"], r["canonical"],
              r["odd_scaled"], r["labframe"])
             for r in mpnn_rungs().values()}
    for key, (target, ablate, canonical, odd_scaled, labframe) in sorted(specs.items()):
        d = prepare_graph_data(c, target, ablate_orientation=ablate,
                               canonical=canonical, odd_scaled=odd_scaled,
                               labframe=labframe)
        art["mpnn"][key] = {
            "stats": d["stats"], "resid_std": d["resid_std"],
            "edge_sign": d["edge_sign"], "mirror_sign": d["mirror_sign"],
            "names": d["names"], "level": d["level"],
        }
        print(f"  [mpnn] {key:24s} resid_std={d['resid_std']:.6g}  "
              f"[{time.time()-t0:.0f}s]")
        del d

    art["meta"] = {"Nr": int(c.Nr), "G": int(c.G), "E": int(c.E),
                   "n_fit_realizations": int(fit_real.sum())}
    OUT.mkdir(exist_ok=True)
    with open(FROZEN, "wb") as f:
        pickle.dump(art, f)
    print(f"wrote {FROZEN}  [{time.time()-t0:.0f}s]")
    return art


def load_frozen():
    with open(FROZEN, "rb") as f:
        return pickle.load(f)


def apply_ols(frozen_ols, X):
    """Predict with frozen coefficients -- never refit on rotated features."""
    Z = (np.asarray(X, dtype=np.float64) - frozen_ols["mean_"]) / frozen_ols["std_"]
    return Z @ frozen_ols["coef_"][:-1] + frozen_ols["coef_"][-1]


if __name__ == "__main__":
    precompute()
