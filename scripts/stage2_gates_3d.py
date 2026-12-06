#!/usr/bin/env python
"""STAGE 2 pre-training gates for the 3D campaign (3d_plan.md stage 2).

Blocks training until ALL pass (exits nonzero on any miss):

  1. Group-action self-checks (equivariance/equiv_action3d.py): composition,
     single==multi, invariant arrays untouched, Voigt strain transform
     against an independent full-matrix implementation.
  2. Negative controls: skipping any one array's transform (xyz, nvec, eps,
     g, caxis) must move the invariant feature sets.
  3. Rotation/mirror gate: the invariant arms (thermal default, energy
     canonical) are fixed under random O(3) elements to float precision;
     under the audit reflection diag(1,1,-1), EVERY arm's columns transform
     exactly by their declared mirror_sign.
  4. i<->j gate: relabelling each realization's nodes (reversing local ids,
     which swaps the endpoint roles of every edge whose pair got reordered,
     with n̂ re-oriented) must permute node features and multiply edge
     features by edge_sign on exactly the swapped edges — the sign table the
     Batcher uses for the two-direction pass, checked end-to-end through the
     real builder.
  5. Completeness gate: from the invariant edge features alone, M_i = c_i·c_iᵀ
     is reconstructed through the edge frame (thermal: ĝ,û,n̂; energy:
     û,n̂,ŵ) and must match the lab-frame value to float precision — the
     information-matching claim of the frame comparison, made numerical

Pure CPU / numpy, ~1 min on a 40-realization subset.
Usage: python scripts/stage2_gates_3d.py [--cache PATH] [--nreal 40]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from equivariance.equiv_action3d import (MIRROR, act_cache_3d,
                                         act_cache_multi_3d, quat_to_mat,
                                         random_group_elements,
                                         subset_cache_3d)
from poly import data3d as dataio
from poly.features.threed import Geometry3D, build_graph_features_3d

ARMS = [("dissip", {}), ("dissip", {"labframe": True}),
        ("energy", {}), ("energy", {"canonical": True}),
        ("edge_dissip", {}), ("edge_dissip", {"labframe": True})]
INVARIANT = [("dissip", {}), ("energy", {"canonical": True}),
             ("edge_dissip", {})]

FAILS: list[str] = []


def gate(tag: str, ok: bool, detail: str):
    print(f"  {'PASS' if ok else 'FAIL'}  {tag}: {detail}")
    if not ok:
        FAILS.append(tag)


def _blocks(f):
    return (("node", f["node_raw"]), ("glob", f["glob_raw"]),
            ("edge", f["edge_raw"]))


def _scaled_diff(f0, f1):
    """Worst per-column |Δ| / column std over the three blocks."""
    worst = 0.0
    for b, x0 in _blocks(f0):
        x1 = dict(_blocks(f1))[b]
        s = np.maximum(x0.std(axis=0), 1e-30)
        worst = max(worst, float((np.abs(x1 - x0) / s).max()))
    return worst


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(dataio.DEFAULT_CACHE))
    ap.add_argument("--nreal", type=int, default=40)
    args = ap.parse_args()

    full = dataio.load_cache_3d(args.cache)
    rng = np.random.default_rng(0)
    sub_ids = np.sort(rng.choice(full.Nr, size=args.nreal, replace=False))
    c = subset_cache_3d(full, sub_ids)
    print(f"gates on a {c.Nr}-realization subset ({c.G} grains, {c.E} edges)")

    # ---- 1. group-action self-checks --------------------------------------
    print("== 1. group action ==")
    Q1, Q2 = random_group_elements(rng, 2)
    a = act_cache_3d(act_cache_3d(c, Q1), Q2)
    b = act_cache_3d(c, Q2 @ Q1)
    comp = max(float(np.abs(np.asarray(a.inputs) - np.asarray(b.inputs)).max()),
               float(np.abs(np.asarray(a.xyz) - np.asarray(b.xyz)).max()),
               float(np.abs(np.asarray(a.caxis) - np.asarray(b.caxis)).max()),
               float(np.abs(np.asarray(a.nvec) - np.asarray(b.nvec)).max()))
    gate("composition", comp < 1e-12, f"act∘act vs act(Q2Q1): {comp:.1e}")

    tiled = act_cache_multi_3d(c, np.broadcast_to(Q1, (c.Nr, 3, 3)))
    single = act_cache_3d(c, Q1)
    sm = max(float(np.abs(np.asarray(tiled.inputs)
                          - np.asarray(single.inputs)).max()),
             float(np.abs(np.asarray(tiled.caxis)
                          - np.asarray(single.caxis)).max()))
    gate("multi==single", sm < 1e-12,
         f"tiled multi vs single: {sm:.1e} (einsum/matmul op order)")

    inv_ok = all(
        np.array_equal(np.asarray(getattr(c, n)), np.asarray(getattr(single, n)))
        for n in ("vol", "energy", "dissip", "edge_dissip", "iface_area",
                  "surf", "bnd_area", "theta"))
    gate("invariant arrays", inv_ok, "targets + scalar geometry untouched")

    # independent Voigt check: rotate a strain tensor with plain matmul
    inp = np.asarray(c.inputs)
    k = 3
    e = np.array([[inp[k, 0], inp[k, 5], inp[k, 4]],
                  [inp[k, 5], inp[k, 1], inp[k, 3]],
                  [inp[k, 4], inp[k, 3], inp[k, 2]]])
    er = Q1 @ e @ Q1.T
    si = np.asarray(single.inputs)[k]
    ref = np.array([er[0, 0], er[1, 1], er[2, 2], er[1, 2], er[0, 2], er[0, 1]])
    vd = float(np.abs(si[0:6] - ref).max())
    gate("voigt strain", vd < 1e-18, f"vs independent matmul: {vd:.1e}")

    # ---- 2. negative controls ---------------------------------------------
    print("== 2. negative controls (invariant arms must MOVE) ==")
    Q = random_group_elements(rng, 1)[0]
    for bf in ("xyz", "nvec", "eps", "g", "caxis"):
        broken = act_cache_3d(c, Q, break_field=bf)
        worst = 0.0
        for target, kw in INVARIANT:
            worst = max(worst, _scaled_diff(
                build_graph_features_3d(c, target, **kw),
                build_graph_features_3d(broken, target, **kw)))
        gate(f"break {bf}", worst > 1e-2, f"max scaled move {worst:.2e}")

    # ---- 3. rotation / mirror ----------------------------------------------
    # Invariant arms are SO(3)-INVARIANT; under improper elements their
    # pseudoscalar columns (det[û,n̂,ĝ], odd-ŵ-count projections) flip by
    # mirror_sign — that covariance is gate 3b, tested for the audit
    # reflection AND random improper elements (any improper = rotation ∘
    # reflection, and the proper part is invariant, so mirror_sign must be
    # exact for the whole improper coset).
    print("== 3. rotation invariance (invariant arms, SO(3)) ==")
    no_mirror = np.zeros(4, dtype=bool)
    for target, kw in INVARIANT:
        f0 = build_graph_features_3d(c, target, **kw)
        worst = 0.0
        for Q in random_group_elements(rng, 4, mirrors=no_mirror):
            f1 = build_graph_features_3d(act_cache_3d(c, Q), target, **kw)
            worst = max(worst, _scaled_diff(f0, f1))
        tag = f"{target}{'+canon' if kw.get('canonical') else ''}"
        gate(f"rot {tag}", worst < 1e-11, f"max scaled move {worst:.2e}")

    print("== 3b. mirror parity (all arms, diag(1,1,-1) + random improper) ==")
    impropers = [MIRROR] + list(
        random_group_elements(rng, 2, mirrors=np.ones(2, dtype=bool)))
    for target, kw in ARMS:
        lab = kw.get("labframe") or (target == "energy"
                                     and not kw.get("canonical"))
        f0 = build_graph_features_3d(c, target, **kw)
        worst = 0.0
        # lab arms: covariant only under the axis-aligned audit reflection
        # (their raw x,y,z components mix under general rotations);
        # invariant arms: covariant under EVERY improper element.
        for Q in (impropers if not lab else impropers[:1]):
            f1 = build_graph_features_3d(act_cache_3d(c, Q), target, **kw)
            for blk, x0 in _blocks(f0):
                x1 = dict(_blocks(f1))[blk]
                sgn = f0["mirror_sign"][blk][None, :]
                s = np.maximum(x0.std(axis=0), 1e-30)
                worst = max(worst, float((np.abs(x1 - sgn * x0) / s).max()))
        tag = f"{target}{'+lab' if kw.get('labframe') else ''}" \
              f"{'+canon' if kw.get('canonical') else ''}"
        gate(f"mirror {tag}", worst < 1e-11, f"max scaled parity err {worst:.2e}")

    # ---- 4. i<->j sign table -----------------------------------------------
    print("== 4. i<->j edge_sign (node relabelling through the builder) ==")
    perm_c, swapped = _relabelled_cache(c)
    gperm = _global_perm(c)
    for target, kw in ARMS:
        f0 = build_graph_features_3d(c, target, **kw)
        f1 = build_graph_features_3d(perm_c, target, **kw)
        node_err = float(np.abs(f1["node_raw"] - f0["node_raw"][gperm]).max())
        want = np.where(swapped[:, None], f0["edge_sign"][None, :], 1.0) \
            * f0["edge_raw"]
        s = np.maximum(f0["edge_raw"].std(axis=0), 1e-30)
        edge_err = float((np.abs(f1["edge_raw"] - want) / s).max())
        tag = f"{target}{'+lab' if kw.get('labframe') else ''}" \
              f"{'+canon' if kw.get('canonical') else ''}"
        gate(f"i<->j {tag}", node_err < 1e-12 and edge_err < 1e-11,
             f"node {node_err:.1e}, edge {edge_err:.2e} "
             f"({int(swapped.sum())}/{len(swapped)} edges swapped)")

    # ---- 5. completeness: reconstruct M from the invariant features --------
    print("== 5. completeness (M reconstructed from frame projections) ==")
    geo = Geometry3D(c)
    eg = geo.eg
    cax = np.asarray(c.caxis)
    g = np.asarray(c.inputs)[:, 7:10]
    ghat = (g / np.linalg.norm(g, axis=1, keepdims=True))[c.edge_rep_idx()]
    nvec = np.asarray(c.nvec, dtype=np.float64)
    for tag, target, kw, frame in (
            ("thermal", "dissip", {},
             lambda k: (ghat[k], geo.u[k], nvec[k])),
            ("energy", "energy", {"canonical": True},
             lambda k: (geo.u[k], nvec[k], np.cross(geo.u[k], nvec[k])))):
        f = build_graph_features_3d(c, target, **kw)
        names = f["names"]["edge"]
        pick = rng.choice(c.E, size=2000, replace=False)
        worst, degen = 0.0, 0
        base = {n: q for q, n in enumerate(names)}
        keys = ("g", "u", "n") if tag == "thermal" else ("u", "n", "w")
        for k in pick:
            B = np.stack(frame(k), axis=1)              # columns = frame vecs
            if abs(np.linalg.det(B)) < 1e-3:
                degen += 1
                continue
            P = np.empty((3, 3))
            for a_ in range(3):
                for b_ in range(a_, 3):
                    va, vb = keys[a_], keys[b_]
                    S = f["edge_raw"][k, base[f"{va}S{vb}"]]
                    D = f["edge_raw"][k, base[f"{va}D{vb}"]]
                    P[a_, b_] = P[b_, a_] = 0.5 * (S - D)   # M_i projection
            Binv = np.linalg.inv(B)
            M = Binv.T @ P @ Binv
            ci = cax[eg[k, 0]]
            worst = max(worst, float(np.abs(M - np.outer(ci, ci)).max()))
        gate(f"reconstruct M_i ({tag} frame)", worst < 1e-9,
             f"max |M - ccᵀ| {worst:.2e} over {len(pick) - degen} edges "
             f"({degen} near-degenerate frames skipped)")

    print(f"\n{'ALL GATES PASSED' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
    return 1 if FAILS else 0


def _global_perm(c) -> np.ndarray:
    """Global node permutation of the local-id reversal."""
    out = np.empty(c.G, dtype=np.int64)
    noff = np.asarray(c.node_offsets)
    for r in range(c.Nr):
        n0, n1 = noff[r], noff[r + 1]
        out[n0:n1] = np.arange(n1 - 1, n0 - 1, -1)
    return out


def _relabelled_cache(c):
    """A cache with each realization's local node ids reversed
    (k -> ng-1-k). Per-grain arrays are permuted; each edge (i, j) becomes
    (ng-1-j, ng-1-i) — endpoint ROLES swap wherever the reversal reorders
    the pair, and n̂ (oriented i -> j) flips there. Returns (cache, swapped)
    with `swapped` the per-edge bool of role swaps.

    The reversal keeps i<j for every edge (i<j ⇒ ng-1-j < ng-1-i), so the
    relabelled cache is layout-valid and the builder runs unmodified."""
    import dataclasses

    gperm = _global_perm(c)
    ng_e = np.asarray(c.ngrains)[c.edge_rep_idx()]
    ed = np.asarray(c.edges).astype(np.int64)
    new = np.stack([ng_e - 1 - ed[:, 1], ng_e - 1 - ed[:, 0]], axis=1)
    swapped = np.ones(c.E, dtype=bool)   # reversal always swaps the roles
    nvec = -np.asarray(c.nvec, dtype=np.float64)

    kw = {n: np.asarray(getattr(c, n))[gperm]
          for n in ("theta", "vol", "energy", "dissip", "surf", "bnd_area",
                    "caxis") if getattr(c, n) is not None}
    kw["xyz"] = np.asarray(c.xyz)[gperm]
    kw["rotvec"] = (np.asarray(c.rotvec)[gperm]
                    if c.rotvec is not None else None)
    kw["edges"] = new.astype(np.asarray(c.edges).dtype)
    kw["nvec"] = nvec
    return dataclasses.replace(c, _rep_idx=None, _edge_rep_idx=None, **kw), \
        swapped


if __name__ == "__main__":
    sys.exit(main())
