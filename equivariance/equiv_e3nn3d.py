"""Equivariance gate for the 3D e3nn arms (poly/models/e3nn_v3.py) — the
pre-training BLOCKER: no e3nn training run may start before this passes.

Drives the REAL input path — build_e3nn_features_3d, frozen train-stat
scaling (prepare_graph_data's per-irrep-block rule), Batcher packing —
from act_cache_3d-transformed caches on UNTRAINED models (equivariance is
architectural; weights are irrelevant). Everything under a float64
default: e3nn generates its Wigner/change-of-basis constants at the
default dtype (the measured 5.6e-8 float32 trap).

Cases per target (dissip, energy, edge_dissip):
  - 4 Haar SO(3) rotations, the reflection diag(1,1,−1), one composed
    element: predictions must be identical to ≤ 1e-11 relative (of the
    prediction std).
  - negative controls: skipping the transform of caxis / g / eps / nvec /
    xyz must move predictions by ≫ threshold (the gate must discriminate).

Usage: python -m equivariance.equiv_e3nn3d [--nreal 15] [--mul 16]
Exits nonzero on any miss. CPU, a few minutes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from equivariance.equiv_action3d import (MIRROR, act_cache_3d,
                                         random_group_elements,
                                         subset_cache_3d)
from poly import data3d as dataio
from poly.features.threed import build_e3nn_features_3d
from poly.models import build_model
from poly.train import Batcher, apply_feature_stats

PASS_REL = 1e-11
CONTROL_MIN = 1e-2

FAILS: list[str] = []


def gate(tag: str, ok: bool, detail: str):
    print(f"  {'PASS' if ok else 'FAIL'}  {tag}: {detail}")
    if not ok:
        FAILS.append(tag)


def _predict(model, c, feats, stats, blocks, torch):
    # float64 counterpart of apply_feature_stats (which casts to float32 —
    # that truncation alone shows up at the 1e-7 level and would mask the
    # constants we are gating)
    x = {}
    for blk, key, out in (("node", "node_raw", "node_x"),
                          ("glob", "glob_raw", "glob_x"),
                          ("edge", "edge_raw", "edge_f")):
        m, s = stats[blk]
        x[out] = (np.asarray(feats[key], dtype=np.float64) - m) / s
    n = c.E if feats["target"] == "edge_dissip" else c.G
    data = {
        "level": "edge" if feats["target"] == "edge_dissip" else "node",
        "edge_sign": feats["edge_sign"], "deg": feats["deg"],
        "target_z": np.zeros(n, dtype=np.float32),
        "loss_mask": np.ones(n, dtype=np.float32),
        **x,
    }
    batcher = Batcher(c, data, np.arange(c.Nr), 1_000_000)
    outs = []
    model.eval()
    with torch.no_grad():
        for batch in batcher:
            xb, gb, ef, src, dst, inv_deg, _, _, _ = batch
            f = lambda a: torch.from_numpy(np.ascontiguousarray(a)).double()
            outs.append(model(f(xb), f(gb), f(ef), torch.from_numpy(src),
                              torch.from_numpy(dst), f(inv_deg)).numpy())
    return np.concatenate(outs)


def _frozen_stats(feats, blocks):
    """Train-free scaling frozen from the SUBSET identity cache: scalars
    standardized, sign-flipping columns scaled only, irrep blocks scaled by
    one shared std (mirrors prepare_graph_data; using subset stats is valid
    because the SAME frozen stats are applied to every group element)."""
    stats = {}
    for key, blkkey in (("node_raw", "node"), ("glob_raw", "glob"),
                        ("edge_raw", "edge")):
        raw = feats[key]
        m = raw.mean(axis=0)
        s = raw.std(axis=0)
        s[s == 0] = 1.0
        if blkkey == "edge":
            m[feats["edge_sign"] < 0] = 0.0
        for lo, hi, _l in blocks[blkkey]:
            m[lo:hi] = 0.0
            s[lo:hi] = float(raw[:, lo:hi].std()) or 1.0
        stats[blkkey] = (m, s)
    return stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(dataio.DEFAULT_CACHE))
    ap.add_argument("--nreal", type=int, default=15)
    ap.add_argument("--mul", type=int, default=16)
    args = ap.parse_args()

    import torch
    torch.set_default_dtype(torch.float64)  # BEFORE any e3nn constant
    torch.manual_seed(0)

    full = dataio.load_cache_3d(args.cache)
    rng = np.random.default_rng(3)
    ids = np.sort(rng.choice(full.Nr, size=args.nreal, replace=False))
    c0 = subset_cache_3d(full, ids)
    print(f"gate on {c0.Nr} realizations ({c0.G} grains, {c0.E} edges), "
          f"mul {args.mul}, float64")

    rots = random_group_elements(np.random.default_rng(4), 4,
                                 mirrors=np.zeros(4, dtype=bool))
    composed = rots[0] @ MIRROR @ rots[1]
    elements = ([(f"rot{k}", Q) for k, Q in enumerate(rots)]
                + [("mirror", MIRROR), ("composed", composed)])

    cases = (("dissip", "e3nn_v3"), ("energy", "e3nn_v3"),
             ("edge_dissip", "edge_e3nn_v3"))
    # both parities: the superset of the natural-parity default
    arch = dict(irreps_hidden=f"{2*args.mul}x0e+{args.mul}x0o+{args.mul}x1o"
                              f"+{args.mul}x1e+{args.mul}x2e+{args.mul}x2o")
    for target, kind in cases:
        f0 = build_e3nn_features_3d(c0, target)
        stats = _frozen_stats(f0, f0["irrep_blocks"])
        model = build_model(kind, node_in=f0["node_raw"].shape[1],
                            edge_in=f0["edge_raw"].shape[1],
                            glob_in=f0["glob_raw"].shape[1],
                            hidden=32, layers=3, radial_hidden=32,
                            layout=f0["layout"], **arch)
        p0 = _predict(model, c0, f0, stats, f0["irrep_blocks"], torch)
        ref = float(p0.std()) or 1.0

        worst = 0.0
        for name, Q in elements:
            fq = build_e3nn_features_3d(act_cache_3d(c0, Q), target)
            pq = _predict(model, c0, fq, stats, f0["irrep_blocks"], torch)
            worst = max(worst, float(np.abs(pq - p0).max()) / ref)
        gate(f"equivariance {target}/{kind}", worst <= PASS_REL,
             f"max |Δpred|/std over {len(elements)} elements: {worst:.2e}")

        Q = rots[2] @ MIRROR
        # only fields the target's feature set actually consumes (thermal
        # takes no strain, energy takes no gradient — a broken transform of
        # an unused array must NOT move anything, so it is no control)
        fields = (("caxis", "g", "nvec", "xyz") if target != "energy"
                  else ("caxis", "eps", "nvec", "xyz"))
        for bf in fields:
            fb = build_e3nn_features_3d(act_cache_3d(c0, Q, break_field=bf),
                                        target)
            pb = _predict(model, c0, fb, stats, f0["irrep_blocks"], torch)
            dev = float(np.abs(pb - p0).max()) / ref
            gate(f"control {target}/{kind}/{bf}", dev > CONTROL_MIN,
                 f"broken transform moves predictions by {dev:.2e}")

    print(f"\n{'ALL GATES PASSED' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
