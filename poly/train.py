#!/usr/bin/env python
"""MPNN training CLI for both targets.

Delta learning: the node target is the residual of the mean-field OLS
baseline (dissip: row-1 [logA, log|g|²]; energy: [A·T·tr(ε), A·|ε|²],
divided by area → density residual), standardized by the train std. Zero
network output therefore reproduces the baseline and all gains are
graph-earned.

A config (configs/*.yaml) fully defines the run — target, model,
architecture, optimization. The CLI adds only environment concerns:
--gpu, --cache, --no-wandb, --smoke.

Usage:
  python -m poly.train --config configs/cubic/dissip_mpnn_h128l5.yaml --gpu 2
  python -m poly.train --config configs/cubic/energy_mpnn_h128l5.yaml --gpu 2
  python -m poly.train --config configs/cubic/energy_mpnn_noorient.yaml --gpu 2

GPU pinning: CUDA_VISIBLE_DEVICES is set from --gpu BEFORE torch is
imported (torch imports live inside functions, not module level).
No epoch cap — early stopping on val loss (patience 30) + ReduceLROnPlateau.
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

from poly import data as dataio
from poly.features import EPS, StandardizedOLS, dissip_features, energy_features_meanfield
from poly.features import Geometry

WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "sic-polycrystal-surrogate")

# A run config = CONFIG_DEFAULTS overridden by the yaml. `target` is
# mandatory; `run_name: null` derives `<target>-mpnn-h<hidden>-l<layers>`.
CONFIG_DEFAULTS = {
    # `dataset` selects the cache root, feature set, delta-learning baseline,
    # and the output dirs results/<dataset>/, checkpoints/<dataset>/.
    "dataset": "cubic",
    "model": "mpnn",
    "hidden": 128,
    "layers": 5,
    "lr": 3e-4,
    "weight_decay": 1e-4,
    "batch_nodes": 50_000,
    "patience": 30,
    "lr_patience": 10,
    "min_lr": 1e-5,
    "seed": 0,
    "ablate_orientation": False,
    "ablate_boundary": False,
    # `canonical` writes the energy features in the strain frame -> exact
    # SO(2) invariance. `parity` selects odd-column standardization for the
    # parity-graded trunks -> exact mirror-evenness (for the thermal targets,
    # whose rotation invariance is already exact via the gradient frame, this
    # covers the sinψ pseudoscalar column). `labframe` (thermal only) writes
    # the thermal directions as raw lab-frame components instead of
    # gradient-frame projections, so the rotation invariance must be learned.
    "canonical": False,
    "parity": False,   # parity-graded trunk: exactly mirror-even
    "labframe": False,
    # `augment`: every epoch, every realization gets an independent random
    # O(2) element (uniform rotation + coin-flip mirror) applied through
    # equivariance/equiv_action.py::act_cache_multi; features are rebuilt with
    # the frozen train stats, validation stays clean. Lab-frame feature sets
    # only — the invariant sets do not move under the group.
    "augment": False,
    # `train_frac`: train on a deterministic subset of the training
    # realizations (fixed permutation, identical across configs and seeds so
    # data-efficiency curves are paired); val/test untouched.
    "train_frac": 1.0,
    # e3nn knobs (models e3nn_v3/edge_e3nn_v3; poly/models/e3nn_v3.py):
    # radial-MLP width, hidden irreps, and one flag per architectural
    # component so each can be ablated. `hidden` sizes the scalar readout MLP
    # and `layers` the convolution count.
    "radial_hidden": 64,
    "irreps_hidden": "128x0e+32x1o+16x2e",
    "self_tp": True,
    "receiver_msgs": True,
    "readout_tp": True,
    "edge_inv": True,
    "residual": True,
    "norm": "rms",
    "n_mis": 16,
    "k_inv": 32,
    # linear LR warmup over the first N epochs (0 = off); the plateau
    # scheduler only starts stepping after the warmup.
    "warmup_epochs": 0,
    "run_name": None,
}

# fixed permutation seed for train_frac subsets — never derived from the run
# seed, so every run of a data-efficiency curve trains on the same realizations
TRAIN_FRAC_SEED = 20260822

# feature columns that carry crystal orientation, dropped by ablate_orientation
ORIENTATION_COLS = {"cos4θ", "sin4θ", "cos4Δθ", "sin4Δθ",
                    "cos4(θ+φ)", "sin4(θ+φ)"}


def load_config(path: str | Path) -> dict:
    """Load and validate a run config yaml against CONFIG_DEFAULTS."""
    import yaml

    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    unknown = set(cfg) - set(CONFIG_DEFAULTS) - {"target"}
    if unknown:
        raise KeyError(f"unknown config keys in {path}: {sorted(unknown)}")
    if cfg.get("target") not in ("dissip", "energy", "edge_dissip"):
        raise KeyError(f"{path}: config must set target: dissip|energy|edge_dissip")
    full = dict(CONFIG_DEFAULTS) | cfg
    if full["dataset"] not in ("cubic", "3d"):
        raise KeyError(f"{path}: dataset must be cubic or 3d")
    from poly.models.registry import E3NN_MODELS

    if full["model"] in E3NN_MODELS:
        if full["dataset"] != "3d":
            raise KeyError(f"{path}: e3nn models are registered for dataset "
                           "3d only (poly/models/e3nn_v3.py)")
        bad = [k for k in ("canonical", "labframe", "augment", "parity",
                           "ablate_orientation", "ablate_boundary")
               if full[k]]
        if bad:
            # the typed feature path has no frames to switch and is exactly
            # invariant, so augmentation and frame switches do not apply
            raise KeyError(f"{path}: {bad} not applicable to e3nn models")
    if full["dataset"] == "3d" and (full["ablate_boundary"] or full["parity"]):
        # the 3D feature path implements orientation ablation only
        # (poly/features/threed.py drops the orientation columns by name)
        raise KeyError(f"{path}: ablate_boundary/parity are not registered "
                       "for dataset 3d")
    if full["labframe"] and full["target"] == "energy":
        raise KeyError(f"{path}: labframe is thermal-only (the energy default "
                       "already is the lab frame; `canonical` is its switch)")
    if full["augment"]:
        lab_features = ((full["target"] == "energy" and not full["canonical"])
                        or full["labframe"])
        if not lab_features:
            raise KeyError(f"{path}: augment requires a lab-frame feature set "
                           "(energy without canonical, or a thermal labframe "
                           "run) — invariant features do not move under the "
                           "group, so augmenting them is a no-op")
    if not 0.0 < full["train_frac"] <= 1.0:
        raise KeyError(f"{path}: train_frac must be in (0, 1]")
    return full


# ---------------------------------------------------------------------------
# Feature preparation (numpy only — shared with evaluate.py)
# ---------------------------------------------------------------------------

def load_cache_for(dataset: str, cache_dir: str | Path | None = None):
    """Load the cache for `dataset`.

    `cache_dir` None, or the cubic default path, means "this dataset's own
    default cache" (data/cache, data/3D/cache); an explicit path is used as
    given. Shared by training and checkpoint re-evaluation.
    """
    cache_dir = str(cache_dir) if cache_dir is not None else str(dataio.DEFAULT_CACHE)
    if dataset == "3d":
        from poly import data3d

        if cache_dir == str(dataio.DEFAULT_CACHE):
            cache_dir = str(data3d.DEFAULT_CACHE)
        return data3d.load_cache_3d(cache_dir)
    c = dataio.load_cache(cache_dir)
    mode = c.manifest.get("orientation_mode", "theta")
    want = "theta"
    assert mode == want, f"cache {cache_dir} is {mode}, config wants {want}"
    return c


def is_e3nn_model(name: str) -> bool:
    from poly.models.registry import E3NN_MODELS

    return name in E3NN_MODELS


def build_model_for(cfg: dict, data: dict, torch):
    """Construct the model a run config defines, sized by its prepared data.

    `cfg` is a resolved run config (or a checkpoint's saved `args`; missing
    keys fall back to CONFIG_DEFAULTS). The single place that maps config keys
    to constructor arguments, so training and re-evaluation agree on them.
    Returns the model on CPU in float32.
    """
    from poly.models import build_model
    from poly.models.registry import E3NN_V3_KEYS, E3NN_V3_MODELS

    cfg = dict(CONFIG_DEFAULTS) | cfg
    is_e3nn = is_e3nn_model(cfg["model"])
    arch_kwargs = {"mirror_sign": data["mirror_sign"] if cfg["parity"] else None,
                   "hidden": cfg["hidden"], "layers": cfg["layers"]}
    if cfg["model"] in E3NN_V3_MODELS:
        arch_kwargs = {"hidden": cfg["hidden"], "layers": cfg["layers"],
                       "radial_hidden": cfg["radial_hidden"],
                       "layout": data["layout"],
                       **{k: cfg[k] for k in E3NN_V3_KEYS}}
    if is_e3nn:
        # e3nn generates Wigner/change-of-basis constants at the default
        # dtype; generate them in float64, then cast (float32 generation
        # breaks exact equivariance)
        torch.set_default_dtype(torch.float64)
    try:
        model = build_model(
            cfg["model"],
            node_in=data["node_x"].shape[1],
            edge_in=data["edge_f"].shape[1],
            glob_in=data["glob_x"].shape[1],
            **arch_kwargs,
        )
    finally:
        if is_e3nn:
            torch.set_default_dtype(torch.float32)
    if is_e3nn:
        model = model.float()
    return model


def _standardize(arr: np.ndarray, mask: np.ndarray):
    m = arr[mask].mean(axis=0)
    s = arr[mask].std(axis=0)
    s[s == 0] = 1.0
    return ((arr - m) / s).astype(np.float32), m, s


def build_graph_features(c: dataio.Cache, target: str, ablate_orientation: bool = False,
                         ablate_boundary: bool = False, canonical: bool = False,
                         labframe: bool = False, dataset: str = "cubic"):
    """Raw (unstandardized, float64) MPNN input features for `target`.

    Pure function of the cache arrays — no split, no fitting, no
    standardization — shared by prepare_graph_data (training/eval) and the
    equivariance tests (equivariance/), so those tests exercise the true
    model input path. Edge features are for the forward (i<j) direction;
    `edge_sign` gives the per-column ±1 flip for the reversed direction,
    `mirror_sign` the per-column ±1 flip under a reflection.

    `canonical` (energy only) writes every direction in the strain frame
    instead of the lab frame, which makes the feature set exactly
    SO(2)-invariant — the property the thermal set has via the gradient
    frame.

    `labframe` (thermal only) is the inverse switch: it writes the thermal
    directions as raw lab-frame components (gx, gy on globals; ux, uy, nx, ny
    on edges) instead of the gradient-frame projections (cosψ, sinψ, n̂·ĝ) —
    same information, but the rotation invariance the projections provide
    structurally must be learned.

    Returns a dict: node_raw, glob_raw, edge_raw, edge_sign, mirror_sign,
    deg, names.
    """
    mf_fails = dataio.verify_mesh_features(c)
    if mf_fails:
        raise RuntimeError("mesh-derived cache arrays: " + "; ".join(mf_fails))

    geo = Geometry(c)
    rep = geo.rep
    inp = np.asarray(c.inputs)
    logA = geo.logA
    logN = np.log(geo.ng.astype(np.float64))[rep]
    deg = geo.deg

    # gradient-aligned frame quantities (dissip)
    g = inp[:, 4:6]
    gn = np.sqrt((g**2).sum(axis=1))
    ghat = (g / np.maximum(gn, EPS)[:, None])[c.edge_rep_idx()]
    cos_psi = (geo.u * ghat).sum(axis=1)
    sin_psi = geo.u[:, 0] * ghat[:, 1] - geo.u[:, 1] * ghat[:, 0]

    sqrtA = np.sqrt(geo.area)
    i, j = geo.eg[:, 0], geo.eg[:, 1]
    logL = np.log(geo.L)
    log_ratio = np.log(np.minimum(sqrtA[i], sqrtA[j]) / geo.L)
    dlogA = logA[j] - logA[i]

    # boundary geometry (mesh-derived cache arrays)
    log_b = np.log(np.asarray(c.blen, dtype=np.float64))
    nvec = np.asarray(c.nvec, dtype=np.float64)   # unit normal, i -> j
    ng_proj = (nvec * ghat).sum(axis=1)           # n̂·ĝ, antisymmetric
    perim = np.asarray(c.perim, dtype=np.float64)
    log_P = np.log(perim)
    bnd_frac = np.asarray(c.bnd_len, dtype=np.float64) / perim

    if dataset != "cubic":
        raise ValueError(f"unknown dataset {dataset!r}")
    if target in ("dissip", "edge_dissip"):
        # edge_dissip shares the thermal feature set (θ-free)
        node_raw = np.stack([logA, geo.relA, deg, logN, log_P, bnd_frac], axis=1)
        node_names = ["logA", "relA", "degree", "logN", "logP", "bnd_frac"]
        node_mirror = np.ones(6, dtype=np.float32)
        if labframe:
            # lab frame: raw components in place of the projections (the
            # globals keep log|g|², as the energy lab set keeps its invariants
            # tr(ε), |dev| beside the raw components)
            glob_raw = np.stack([g[:, 0], g[:, 1], np.log(gn**2)], axis=1)
            glob_names = ["gx", "gy", "log|g|^2"]
            glob_mirror = np.array([1, -1, 1], dtype=np.float32)
            edge_raw = np.stack(
                [geo.u[:, 0], geo.u[:, 1], logL, log_ratio, dlogA, log_b,
                 nvec[:, 0], nvec[:, 1]], axis=1
            )
            edge_names = ["ux", "uy", "logL", "log(min√A/L)", "ΔlogA", "logb",
                          "nx", "ny"]
            edge_sign = np.array([-1, -1, 1, 1, -1, 1, -1, -1], dtype=np.float32)
            edge_mirror = np.array([1, -1, 1, 1, 1, 1, 1, -1], dtype=np.float32)
        else:
            glob_raw = np.log(gn**2)[:, None]
            glob_names = ["log|g|^2"]
            glob_mirror = np.ones(1, dtype=np.float32)
            edge_raw = np.stack(
                [cos_psi, sin_psi, logL, log_ratio, dlogA, log_b, ng_proj], axis=1
            )
            edge_names = ["cosψ", "sinψ", "logL", "log(min√A/L)", "ΔlogA", "logb", "n·ĝ"]
            edge_sign = np.array([-1, -1, 1, 1, -1, 1, -1], dtype=np.float32)
            # sinψ = û × ĝ is a pseudoscalar: the one reflection-odd column
            edge_mirror = np.array([1, -1, 1, 1, 1, 1, 1], dtype=np.float32)
    elif target == "energy":
        if labframe:
            raise ValueError("labframe is thermal-only (the energy default "
                             "already is the lab frame)")
        th = np.asarray(c.theta)
        exx, exy, eyy, T = (inp[:, k] for k in range(4))
        tr = exx + eyy
        ed, es = (exx - eyy) / 2.0, exy          # deviatoric 2-vector
        dev = np.sqrt(ed**2 + es**2)
        dth = th[j] - th[i]

        if canonical:
            # strain frame. The deviator is dev·exp(2iφ), so cos2φ = ed/dev and
            # sin2φ = es/dev directly — no atan2, no branch cut, exact for any
            # dev > 0.
            dsafe = np.maximum(dev, EPS)
            c2p, s2p = ed / dsafe, es / dsafe
            c4p, s4p = 2 * c2p**2 - 1.0, 2 * c2p * s2p        # cos4φ, sin4φ

            c2pn, s2pn = c2p[rep], s2p[rep]
            c4pn, s4pn = c4p[rep], s4p[rep]
            # cos4(θ+φ), sin4(θ+φ): the anisotropy invariant. θ_stored → θ−α
            # under a rotation and φ → φ+α, so the sum is invariant.
            c4t, s4t = np.cos(4 * th), np.sin(4 * th)
            c4, s4 = c4t * c4pn - s4t * s4pn, s4t * c4pn + c4t * s4pn
            node_raw = np.stack([logA, geo.relA, deg, c4, s4, log_P, bnd_frac], axis=1)
            node_names = ["logA", "relA", "degree", "cos4(θ+φ)", "sin4(θ+φ)",
                          "logP", "bnd_frac"]
            node_mirror = np.array([1, 1, 1, 1, -1, 1, 1], dtype=np.float32)

            glob_raw = np.stack([tr, dev, T], axis=1)
            glob_names = ["tr(ε)", "|dev|", "T"]
            glob_mirror = np.ones(3, dtype=np.float32)

            # Directions enter a scalar energy only as û⊗û and n̂⊗n̂, so the
            # doubled angle relative to the strain frame is the complete
            # invariant — and doubling also removes φ's mod-π ambiguity.
            def _doubled(v):
                c2, s2 = v[:, 0] ** 2 - v[:, 1] ** 2, 2 * v[:, 0] * v[:, 1]
                cp, sp = c2p[c.edge_rep_idx()], s2p[c.edge_rep_idx()]
                return c2 * cp + s2 * sp, s2 * cp - c2 * sp

            cu, su = _doubled(geo.u)
            cn, sn = _doubled(nvec)
            edge_raw = np.stack(
                [logL, cu, su, dlogA, np.cos(4 * dth), np.sin(4 * dth),
                 log_b, cn, sn], axis=1,
            )
            edge_names = ["logL", "cos2(ψu−φ)", "sin2(ψu−φ)", "ΔlogA",
                          "cos4Δθ", "sin4Δθ", "logb", "cos2(ψn−φ)", "sin2(ψn−φ)"]
            # doubling makes the direction columns even under i↔j (û → −û
            # is a π shift, hence 2π in the doubled angle)
            edge_sign = np.array([1, 1, 1, -1, 1, -1, 1, 1, 1], dtype=np.float32)
            edge_mirror = np.array([1, 1, -1, 1, 1, -1, 1, 1, -1], dtype=np.float32)
        else:
            c4, s4 = np.cos(4 * th), np.sin(4 * th)
            node_raw = np.stack([logA, geo.relA, deg, c4, s4, log_P, bnd_frac], axis=1)
            node_names = ["logA", "relA", "degree", "cos4θ", "sin4θ", "logP",
                          "bnd_frac"]
            node_mirror = np.array([1, 1, 1, 1, -1, 1, 1], dtype=np.float32)
            glob_raw = np.stack([exx, exy, eyy, T, tr, dev], axis=1)
            glob_names = ["exx", "exy", "eyy", "T", "tr(ε)", "|dev|"]
            glob_mirror = np.array([1, -1, 1, 1, 1, 1], dtype=np.float32)
            # directions in the fixed lab frame (mechanics has no gradient axis)
            edge_raw = np.stack(
                [logL, geo.u[:, 0], geo.u[:, 1], dlogA, np.cos(4 * dth),
                 np.sin(4 * dth), log_b, nvec[:, 0], nvec[:, 1]],
                axis=1,
            )
            edge_names = ["logL", "ux", "uy", "ΔlogA", "cos4Δθ", "sin4Δθ",
                          "logb", "nx", "ny"]
            edge_sign = np.array([1, -1, -1, -1, 1, -1, 1, -1, -1], dtype=np.float32)
            edge_mirror = np.array([1, 1, -1, 1, 1, -1, 1, 1, -1], dtype=np.float32)

        if ablate_orientation:
            # drop the orientation harmonics by name (the ablation stays a
            # pure orientation test regardless of column order or frame)
            nkeep = [k for k, n in enumerate(node_names) if n not in ORIENTATION_COLS]
            ekeep = [k for k, n in enumerate(edge_names) if n not in ORIENTATION_COLS]
            node_raw, node_names = node_raw[:, nkeep], [node_names[k] for k in nkeep]
            node_mirror = node_mirror[nkeep]
            edge_raw, edge_names = edge_raw[:, ekeep], [edge_names[k] for k in ekeep]
            edge_sign, edge_mirror = edge_sign[ekeep], edge_mirror[ekeep]
    else:
        raise ValueError(target)

    if ablate_boundary:
        # drop the mesh-derived boundary geometry by name (node: perimeter,
        # domain contact; edge: shared-boundary length, interface normal)
        nkeep = [k for k, n in enumerate(node_names) if n not in ("logP", "bnd_frac")]
        ekeep = [k for k, n in enumerate(edge_names)
                 if n not in ("logb", "nx", "ny", "n·ĝ",
                              "cos2(ψn−φ)", "sin2(ψn−φ)")]
        node_raw = node_raw[:, nkeep]
        node_names = [node_names[k] for k in nkeep]
        node_mirror = node_mirror[nkeep]
        edge_raw = edge_raw[:, ekeep]
        edge_names = [edge_names[k] for k in ekeep]
        edge_sign = edge_sign[ekeep]
        edge_mirror = edge_mirror[ekeep]

    return {
        "target": target,
        "ablate_orientation": ablate_orientation,
        "ablate_boundary": ablate_boundary,
        "canonical": canonical,
        "labframe": labframe,
        "dataset": dataset,
        "node_raw": node_raw,
        "glob_raw": glob_raw,
        "edge_raw": edge_raw,
        "edge_sign": edge_sign,
        "mirror_sign": {"node": node_mirror, "glob": glob_mirror,
                        "edge": edge_mirror},
        "deg": deg,
        "names": {"node": node_names, "glob": glob_names, "edge": edge_names},
    }


def _delta_baseline(c: dataio.Cache, target: str, fit_gmask: np.ndarray,
                    edge_train_mask: np.ndarray):
    """The delta-learning OLS baseline for `target`.

    Returns (y, baseline, resid, scale, loss_mask)."""
    loss_mask = None
    if target == "dissip":
        # baseline: row-1 mean-field OLS (delta target)
        y = np.log(np.asarray(c.dissip))
        Xb, _ = dissip_features(c, 1)
        ols = StandardizedOLS().fit(Xb, y, fit_gmask)
        baseline = ols.predict(Xb)
        resid = y - baseline
        scale = np.ones(c.G)  # residual is used as-is (log space)
    elif target == "edge_dissip":
        # baseline: Kapitza mean-field OLS [log b, log|g|², log((n̂·ĝ)²)]
        # (poly/features/extended.py); the 4 exact-zero edges are masked out
        # of the loss and of resid_std.
        from poly.features import Geometry, interface_base_features

        De = np.asarray(c.edge_dissip)
        pos = De > 0.0
        assert int((~pos).sum()) == 4, "expected exactly 4 zero interface values"
        y = np.log(np.where(pos, De, 1.0))
        Xb = interface_base_features(c, Geometry(c))[0][:, :3]
        efit = edge_train_mask & pos
        ols = StandardizedOLS().fit(Xb, y, efit)
        baseline = ols.predict(Xb)
        resid = np.where(pos, y - baseline, 0.0)
        scale = np.ones(c.E)  # residual is used as-is (log space)
        loss_mask = pos.astype(np.float32)
    else:
        y = np.asarray(c.energy, dtype=np.float64)
        Xb, _ = energy_features_meanfield(c)
        ols = StandardizedOLS().fit(Xb, y, fit_gmask)
        baseline = ols.predict(Xb)
        scale = np.asarray(c.area, dtype=np.float64)  # density residual
        resid = (y - baseline) / scale
    return y, baseline, resid, scale, loss_mask


def prepare_graph_data(c: dataio.Cache, target: str, ablate_orientation: bool = False,
                       ablate_boundary: bool = False, canonical: bool = False,
                       odd_scaled: bool = False, labframe: bool = False,
                       dataset: str = "cubic", e3nn: bool = False):
    """Build all arrays needed for MPNN training/eval on `target`.

    Raw features come from build_graph_features (the shared builder); this
    adds everything that depends on the split: the delta-learning OLS
    baseline, train-stat standardization, and the standardized residual
    target. Returns a dict of float32 numpy arrays + metadata.
    """
    if e3nn:
        assert dataset == "3d", "e3nn feature path is 3d-only"
        from poly.features.threed import build_e3nn_features_3d

        feats = build_e3nn_features_3d(c, target)
    elif dataset == "3d":
        from poly.features.threed import build_graph_features_3d

        feats = build_graph_features_3d(c, target, canonical=canonical,
                                        labframe=labframe,
                                        ablate_orientation=ablate_orientation)
    else:
        feats = build_graph_features(c, target, ablate_orientation,
                                     ablate_boundary, canonical, labframe,
                                     dataset=dataset)
    node_raw, glob_raw, edge_raw = (
        feats["node_raw"], feats["glob_raw"], feats["edge_raw"]
    )
    edge_sign = feats["edge_sign"]

    train, val, test = dataio.make_split(c.Nr)
    fit_real = train | val
    fit_gmask = dataio.grain_mask(c, fit_real)
    edge_train_mask = fit_real[c.edge_rep_idx()]

    level = "edge" if target == "edge_dissip" else "node"
    if dataset == "3d":
        from poly.features.threed import delta_baseline_3d

        y, baseline, resid, scale, loss_mask = delta_baseline_3d(
            c, target, fit_gmask, edge_train_mask)
    else:
        y, baseline, resid, scale, loss_mask = _delta_baseline(
            c, target, fit_gmask, edge_train_mask)

    # Any column that flips sign under a symmetry operation is scaled, not
    # centred: subtracting a non-zero mean would break
    # standardize(-raw) == -standardize(raw), and with it the exactness of the
    # i↔j and mirror averaging. The means are ~0 anyway by symmetry.
    #
    # The i↔j rule always applies (every model uses the two-direction batch).
    # The mirror rule (`odd_scaled`) applies only when the model treats the
    # reflection-odd columns as odd — the parity trunks. Non-parity models
    # centre those columns (energy: sin4θ, exy) like any other.
    ms = feats["mirror_sign"]
    zero = {b: np.zeros_like(ms[b], dtype=bool) for b in ms}
    mo = {b: (ms[b] < 0) for b in ms} if odd_scaled else zero

    def _std_signed(raw, mask, odd):
        x, m, s = _standardize(raw, mask)
        if odd.any():
            x[:, odd] = (raw[:, odd] / s[odd]).astype(np.float32)
            m[odd] = 0.0
        return x, m, s

    node_x, node_m, node_s = _std_signed(node_raw, fit_gmask, mo["node"])
    glob_x, glob_m, glob_s = _std_signed(glob_raw, fit_real, mo["glob"])
    edge_f, edge_m, edge_s = _std_signed(
        edge_raw, edge_train_mask, (edge_sign < 0) | mo["edge"])

    if "irrep_blocks" in feats:
        # e3nn typed blocks: one shared scale per irrep block, never centred
        # — per-component statistics or a nonzero mean would break the
        # Wigner covariance of the block. Stored in the same (mean, std)
        # format, so apply_feature_stats needs no branch.
        for blocks, raw, mask, x, m, s in (
                (feats["irrep_blocks"]["node"], node_raw, fit_gmask,
                 node_x, node_m, node_s),
                (feats["irrep_blocks"]["glob"], glob_raw, fit_real,
                 glob_x, glob_m, glob_s),
                (feats["irrep_blocks"]["edge"], edge_raw, edge_train_mask,
                 edge_f, edge_m, edge_s)):
            for lo, hi, _l in blocks:
                sd = float(raw[mask, lo:hi].std()) or 1.0
                m[lo:hi] = 0.0
                s[lo:hi] = sd
                x[:, lo:hi] = (raw[:, lo:hi] / sd).astype(np.float32)

    resid_fit = edge_train_mask & (loss_mask > 0) if level == "edge" else fit_gmask
    resid_std = float(resid[resid_fit].std())
    target_z = (resid / resid_std).astype(np.float32)

    return {
        "target": target,
        "level": level,
        "loss_mask": loss_mask,
        "ablate_orientation": ablate_orientation,
        "ablate_boundary": ablate_boundary,
        "canonical": canonical,
        "labframe": labframe,
        "dataset": dataset,
        "odd_scaled": odd_scaled,
        "mirror_sign": feats["mirror_sign"],
        "layout": feats.get("layout"),
        "node_x": node_x,
        "glob_x": glob_x.astype(np.float32),
        "edge_f": edge_f,
        "edge_sign": edge_sign,
        "target_z": target_z,
        "baseline": baseline,
        "scale": scale,
        "resid_std": resid_std,
        "y": y,
        "deg": feats["deg"],
        "splits": (train, val, test),
        "names": feats["names"],
        "stats": {
            "node": (node_m, node_s),
            "glob": (glob_m, glob_s),
            "edge": (edge_m, edge_s),
        },
    }


def apply_feature_stats(feats, stats, odd_scaled: bool = False):
    """Standardize raw features with frozen train stats.

    The application half of `_std_signed`, for features rebuilt from a
    transformed cache (rotation augmentation): sign-flipping columns are
    scaled, not centred, under exactly the rules prepare_graph_data used when
    it fit `stats`. Returns {node_x, glob_x, edge_f} (float32).
    """
    ms = feats["mirror_sign"]
    out = {}
    for block, raw, key in (("node", feats["node_raw"], "node_x"),
                            ("glob", feats["glob_raw"], "glob_x"),
                            ("edge", feats["edge_raw"], "edge_f")):
        m, s = stats[block]
        x = ((raw - m) / s).astype(np.float32)
        odd = (ms[block] < 0) if odd_scaled else np.zeros(len(s), dtype=bool)
        if block == "edge":
            odd = odd | (feats["edge_sign"] < 0)
        if odd.any():
            x[:, odd] = (raw[:, odd] / s[odd]).astype(np.float32)
        out[key] = x
    return out


class Batcher:
    """Packs whole realizations into batches of ~max_nodes grains."""

    def __init__(self, c: dataio.Cache, data: dict, real_ids: np.ndarray,
                 max_nodes: int = 50_000, shuffle: bool = False, seed: int = 0):
        self.c = c
        self.d = data
        self.real_ids = np.asarray(real_ids)
        self.max_nodes = max_nodes
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self.node_off = np.asarray(c.node_offsets)
        self.edge_off = np.asarray(c.edge_offsets)
        self.ng = np.asarray(c.ngrains, dtype=np.int64)

    def __iter__(self):
        ids = self.real_ids.copy()
        if self.shuffle:
            self.rng.shuffle(ids)
        pack: list[int] = []
        n = 0
        for r in ids:
            if pack and n + self.ng[r] > self.max_nodes:
                yield self._assemble(pack)
                pack, n = [], 0
            pack.append(int(r))
            n += self.ng[r]
        if pack:
            yield self._assemble(pack)

    def _assemble(self, pack: list[int]):
        d = self.d
        edge_level = d.get("level", "node") == "edge"
        edges_l = np.asarray(self.c.edges)
        xs, gs, zs, ws, efs, srcs, dsts, degs = [], [], [], [], [], [], [], []
        base = 0
        for r in pack:
            n0, n1 = self.node_off[r], self.node_off[r + 1]
            e0, e1 = self.edge_off[r], self.edge_off[r + 1]
            nn = n1 - n0
            xs.append(d["node_x"][n0:n1])
            gs.append(np.broadcast_to(d["glob_x"][r], (nn, d["glob_x"].shape[1])))
            if edge_level:
                zs.append(d["target_z"][e0:e1])
                ws.append(d["loss_mask"][e0:e1])
            else:
                zs.append(d["target_z"][n0:n1])
            degs.append(d["deg"][n0:n1])
            e = edges_l[e0:e1].astype(np.int64) + base
            srcs.append(e[:, 0]); dsts.append(e[:, 1])
            efs.append(d["edge_f"][e0:e1])
            base += nn
        x = np.concatenate(xs)
        g = np.concatenate(gs)
        z = np.concatenate(zs)
        w = np.concatenate(ws) if edge_level else np.ones(len(z), dtype=np.float32)
        deg = np.concatenate(degs)
        ef = np.concatenate(efs)
        s = np.concatenate(srcs)
        t = np.concatenate(dsts)
        # both directions
        src = np.concatenate([s, t])
        dst = np.concatenate([t, s])
        ef2 = np.concatenate([ef, ef * self.d["edge_sign"][None, :]])
        inv_deg = (1.0 / np.maximum(deg, 1.0)).astype(np.float32)[:, None]
        return x, g, ef2, src, dst, inv_deg, z, w, pack


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def to_device(batch, device, torch):
    x, g, ef, src, dst, inv_deg, z, w, _pack = batch

    def f(a):
        return torch.from_numpy(np.ascontiguousarray(a)).to(device)

    return f(x), f(g), f(ef), f(src), f(dst), f(inv_deg), f(z), f(w)


def run_epoch(model, batcher, device, torch, opt=None, clip=1.0):
    training = opt is not None
    model.train(training)
    tot_loss, tot_n, tot_gnorm, n_steps = 0.0, 0, 0.0, 0
    for batch in batcher:
        x, g, ef, src, dst, inv_deg, z, w = to_device(batch, device, torch)
        with torch.set_grad_enabled(training):
            pred = model(x, g, ef, src, dst, inv_deg)
            # weighted MSE; w is all-ones for node targets, and masks the 4
            # zero-valued interface edges for the edge target
            wsum = w.sum()
            loss = (w * (pred - z) ** 2).sum() / wsum
        if training:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            tot_gnorm += float(gnorm)
            n_steps += 1
        tot_loss += float(loss.detach()) * float(wsum)
        tot_n += float(wsum)
    return tot_loss / tot_n, (tot_gnorm / max(n_steps, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True,
                    help="configs/*.yaml fully defining the run")
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--cache", default=str(dataio.DEFAULT_CACHE))
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--smoke", action="store_true",
                    help="debug: 300 train/50 val realizations, 2 epochs, no eval")
    ap.add_argument("--no-eval", action="store_true",
                    help="validation-only run: train + checkpoint, but never "
                         "touch the test set (no eval_<run>.json / preds)")
    args = ap.parse_args()

    cfg = load_config(args.config)

    # pin GPU before importing torch
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch

    torch.set_num_threads(8)
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA unavailable after pinning — aborting"

    from poly.models.registry import E3NN_V3_MODELS

    suffix = "-noorient" if cfg["ablate_orientation"] else ""
    suffix += "-nobnd" if cfg["ablate_boundary"] else ""
    suffix += "-labframe" if cfg["labframe"] else ""
    suffix += "-canon" if cfg["canonical"] else ""
    suffix += "-parity" if cfg["parity"] else ""
    suffix += "-augment" if cfg["augment"] else ""
    if cfg["train_frac"] < 1.0:
        suffix += f"-frac{round(cfg['train_frac'] * 100):02d}"
    prefix = "" if cfg["dataset"] == "cubic" else f"{cfg['dataset']}-"
    if cfg["model"] in E3NN_V3_MODELS:
        arch = "e3nnv3"
    else:
        arch = f"mpnn-h{cfg['hidden']}"
    run_name = cfg["run_name"] or (
        f"{prefix}{cfg['target']}-{arch}-l{cfg['layers']}{suffix}")
    if args.smoke:
        # smoke runs never overwrite a real checkpoint under the run's name
        run_name = f"smoke-{run_name}"

    c = load_cache_for(cfg["dataset"], args.cache)
    is_e3nn = is_e3nn_model(cfg["model"])
    print("preparing graph data ...")
    t0 = time.time()
    data = prepare_graph_data(c, cfg["target"], cfg["ablate_orientation"],
                              cfg["ablate_boundary"], cfg["canonical"],
                              cfg["parity"], labframe=cfg["labframe"],
                              dataset=cfg["dataset"], e3nn=is_e3nn)
    train, val, _ = data["splits"]
    print(f"  done [{time.time()-t0:.0f}s]  resid_std={data['resid_std']:.4g}")

    model = build_model_for(cfg, data, torch).to(device)
    print(f"model: {arch} x {cfg['layers']} layers, {model.num_params():,} params")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, factor=0.5, patience=cfg["lr_patience"], min_lr=cfg["min_lr"]
    )

    # the full resolved run definition; saved into the checkpoint (read back
    # by evaluate.py) and logged to wandb
    run_cfg = cfg | {"run_name": run_name, "gpu": args.gpu, "cache": args.cache,
                     "no_wandb": args.no_wandb, "smoke": args.smoke,
                     "config": str(args.config)}

    wb = None
    if not args.no_wandb:
        import wandb

        wb = wandb.init(project=WANDB_PROJECT, name=run_name, config=run_cfg
                        | {"num_params": model.num_params(),
                           "features": data["names"], "resid_std": data["resid_std"]})

    train_ids = np.where(train)[0]
    val_ids = np.where(val)[0]
    if cfg["train_frac"] < 1.0:
        # deterministic, seed-independent subset: every run of a
        # data-efficiency curve trains on the same realizations
        perm = np.random.default_rng(TRAIN_FRAC_SEED).permutation(train_ids)
        n_keep = int(np.ceil(cfg["train_frac"] * len(train_ids)))
        train_ids = np.sort(perm[:n_keep])
        print(f"train_frac {cfg['train_frac']}: {len(train_ids)} of "
              f"{len(perm)} training realizations")
    if args.smoke:
        train_ids, val_ids = train_ids[:300], val_ids[:50]
    val_batcher = Batcher(c, data, val_ids, cfg["batch_nodes"])

    ckpt_path = ROOT / "checkpoints" / cfg["dataset"] / f"{run_name}.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    if cfg["augment"]:
        # the group action (O(2): equivariance/equiv_action.py;
        # O(3): equiv_action3d.py), per realization; sys.path already holds
        # ROOT. The per-epoch rebuild runs only on the training realizations
        # (the batcher never reads the others), so its cost scales with
        # train_frac; the transformed rows are scattered back into copies of
        # the full arrays at their global offsets.
        if cfg["dataset"] == "3d":
            from equivariance.equiv_action3d import (
                act_cache_multi_3d, random_group_elements, subset_cache_3d)

            aug_sub = subset_cache_3d(c, train_ids)
        else:
            from equivariance.equiv_action import act_cache_multi, subset_cache

            aug_sub = subset_cache(c, train_ids)
        train_real_mask = np.zeros(c.Nr, dtype=bool)
        train_real_mask[train_ids] = True
        aug_gmask = train_real_mask[c.rep_idx()]
        aug_emask = train_real_mask[c.edge_rep_idx()]

        def _scatter(base, mask, rows):
            out = base.copy()
            out[mask] = rows
            return out

    best_val, best_epoch = np.inf, -1
    epoch = 0
    while True:
        if cfg["augment"]:
            # fresh per-realization group elements every epoch; features are
            # rebuilt from the transformed cache and standardized with the
            # frozen train stats. Targets and baseline are invariant, so
            # target_z/resid_std carry over. Validation stays clean: the val
            # batcher reads the untouched `data`. Elements are drawn for all
            # realizations (train rows use their own indices) so the values
            # are independent of train_frac.
            rng = np.random.default_rng(cfg["seed"] * 100_003 + epoch)
            if cfg["dataset"] == "3d":
                Qs = random_group_elements(rng, c.Nr)
                aug = act_cache_multi_3d(aug_sub, Qs[train_ids])
                from poly.features.threed import build_graph_features_3d

                feats = build_graph_features_3d(
                    aug, cfg["target"], canonical=cfg["canonical"],
                    labframe=cfg["labframe"],
                    ablate_orientation=cfg["ablate_orientation"])
            else:
                alphas = rng.uniform(0.0, 2.0 * np.pi, c.Nr)
                mirrors = rng.random(c.Nr) < 0.5
                aug = act_cache_multi(aug_sub, alphas[train_ids],
                                      mirrors[train_ids])
                feats = build_graph_features(aug, cfg["target"],
                                             cfg["ablate_orientation"],
                                             cfg["ablate_boundary"],
                                             cfg["canonical"], cfg["labframe"],
                                             dataset=cfg["dataset"],
)
            x = apply_feature_stats(feats, data["stats"],
                                    odd_scaled=cfg["parity"])
            train_data = data | {
                "node_x": _scatter(data["node_x"], aug_gmask, x["node_x"]),
                "glob_x": _scatter(data["glob_x"], train_real_mask, x["glob_x"]),
                "edge_f": _scatter(data["edge_f"], aug_emask, x["edge_f"]),
            }
        else:
            train_data = data
        tb = Batcher(c, train_data, train_ids, cfg["batch_nodes"], shuffle=True,
                     seed=cfg["seed"] + epoch)
        warming = epoch < cfg["warmup_epochs"]
        if warming:
            for grp in opt.param_groups:
                grp["lr"] = cfg["lr"] * (epoch + 1) / cfg["warmup_epochs"]
        tr_loss, gnorm = run_epoch(model, tb, device, torch, opt)
        with torch.no_grad():
            va_loss, _ = run_epoch(model, val_batcher, device, torch)
        if not warming:
            sched.step(va_loss)
        lr = opt.param_groups[0]["lr"]
        print(f"epoch {epoch:4d} train {tr_loss:.5f} val {va_loss:.5f} "
              f"lr {lr:.2e} gnorm {gnorm:.2f}", flush=True)
        if wb is not None:
            wb.log({"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss,
                    "lr": lr, "grad_norm": gnorm})
        if va_loss < best_val - 1e-6:
            best_val, best_epoch = va_loss, epoch
            torch.save(
                {"model": model.state_dict(), "args": run_cfg,
                 "epoch": epoch, "val_loss": va_loss,
                 "resid_std": data["resid_std"]},
                ckpt_path,
            )
        if epoch - best_epoch >= cfg["patience"]:
            print(f"early stop at epoch {epoch} (best {best_epoch}: {best_val:.5f})")
            break
        if args.smoke and epoch >= 1:
            print("smoke test done")
            return
        epoch += 1

    if args.no_eval:
        print(f"--no-eval: best val {best_val:.5f} at epoch {best_epoch}; "
              f"checkpoint {ckpt_path}; test set untouched")
        if wb is not None:
            wb.summary.update({"best_val_loss": best_val, "best_epoch": best_epoch})
            wb.finish()
        return

    # final held-out evaluation with best checkpoint
    from poly.evaluate import evaluate_model

    model.load_state_dict(torch.load(ckpt_path, map_location=device)["model"])
    results = evaluate_model(model, c, data, device, torch, run_name, wandb_run=wb,
                             results_dir=ROOT / "results" / cfg["dataset"])
    print(json.dumps(results, indent=2, default=float))
    if wb is not None:
        wb.summary.update({f"test/{k}": v for k, v in results.items()
                           if isinstance(v, (int, float))})
        wb.finish()


if __name__ == "__main__":
    main()
