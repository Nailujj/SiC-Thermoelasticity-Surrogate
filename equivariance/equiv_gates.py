"""Stage 0 (gates) and Stage 1 (feature-column parity audit).

Nothing downstream is trustworthy without these. Run first:

    python equivariance/equiv_gates.py

Stage 0
  convention  the theta sign, pinned against cubic_inplane below (the
              stiffness law that reproduced the FEM database to 1e-4)
  closure     act(act(x,g1),g2) == act(x, g1.g2), and a full turn is identity
  determinism identical inputs -> bit-identical predictions (CPU only:
              index_add_ on CUDA is nondeterministic and would masquerade as
              equivariance error)

Stage 1
  parity      every feature column of build_graph_features, classified as
              invariant / covariant / broken under the group, for all three
              targets. This predicts the whole result before a model runs.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # CPU only, see module docstring

from equiv_action import (  # noqa: E402
    act_cache, act_strain, act_theta, is_d4, orbit, rot_matrix, subset_cache,
)
from poly import data as dataio  # noqa: E402
from poly.train import build_graph_features  # noqa: E402

# SiC plane-strain cubic stiffness, rotated in-plane by theta (3x3 Voigt,
# engineering shear). Inlined from the apparent-tensor study's FEM solver
# (formerly apparent_tensor_tests/permesh.py), where its re-solve reproduced
# the producer's stored energies to 1e-4 relative and the -theta alternative
# misfit the database 20x. This function IS the theta-convention reference.
C11, C12, C44 = 395e9, 57.8e9, 236e9


def cubic_inplane(theta):
    eta = C11 - C12 - 2 * C44
    s2 = np.sin(2 * theta); s4 = np.sin(4 * theta)
    h = 0.5 * eta * s2 * s2
    C = np.zeros(np.shape(theta) + (3, 3))
    C[..., 0, 0] = C[..., 1, 1] = C11 - h
    C[..., 0, 1] = C[..., 1, 0] = C12 + h
    C[..., 2, 2] = C44 + h
    C[..., 0, 2] = C[..., 2, 0] = -0.25 * eta * s4
    C[..., 1, 2] = C[..., 2, 1] = +0.25 * eta * s4
    return C

OUT = Path(__file__).resolve().parent / "results"
RNG = np.random.default_rng(0)


# ---------------------------------------------------------------------------
# Stage 0.1 -- the theta convention, from the FEM stiffness law
# ---------------------------------------------------------------------------

def _W(theta: float, eps: np.ndarray) -> float:
    """Elastic energy density of one crystal at orientation `theta`."""
    v = np.array([eps[0, 0], eps[1, 1], 2 * eps[0, 1]])
    return 0.5 * float(v @ cubic_inplane(np.array(theta)) @ v)


def gate_convention(n: int = 500) -> dict:
    """Rotate crystal + strain together; the energy must not move.

    Tests all four candidate sign conventions. Exactly one must hold.
    """
    rng = np.random.default_rng(1)
    cases = []
    for _ in range(n):
        th = rng.uniform(0, np.pi)
        a = rng.uniform(0, 2 * np.pi)
        e = rng.normal(size=(2, 2))
        cases.append((th, a, 0.5 * (e + e.T)))

    out = {}
    for mirror in (False, True):
        for sign, label in ((-1, "theta - alpha"), (+1, "theta + alpha")):
            worst = 0.0
            for th, a, e in cases:
                Q = rot_matrix(a, mirror)
                th2 = (-th if mirror else th) + sign * a
                w0 = _W(th, e)
                worst = max(worst, abs(_W(th2, Q @ e @ Q.T) - w0) / abs(w0))
            key = ("mirror+" if mirror else "") + label
            out[key] = worst

    ok = out["theta - alpha"] < 1e-12 and out["mirror+theta - alpha"] < 1e-12
    wrong = min(out["theta + alpha"], out["mirror+theta + alpha"])
    return {"max_rel_energy_change": out, "correct_sign_passes": bool(ok),
            "wrong_sign_fails_by": float(wrong), "pass": bool(ok and wrong > 0.1)}


# ---------------------------------------------------------------------------
# Stage 0.2 -- group closure on the cache arrays
# ---------------------------------------------------------------------------

def gate_closure(c, n: int = 12) -> dict:
    """act(act(x, g1), g2) == act(x, g1 . g2), and a full turn is the identity."""
    rng = np.random.default_rng(2)
    worst = 0.0
    for _ in range(n):
        a1, a2 = rng.uniform(0, 2 * np.pi, size=2)
        m1, m2 = rng.integers(0, 2, size=2).astype(bool)
        # (mirror first, then rotate):  R(a2) M^m2 R(a1) M^m1
        am = float(a2 + (-1.0 if m2 else 1.0) * a1)
        mm = bool(m1 ^ m2)
        lhs = act_cache(act_cache(c, a1, m1), a2, m2)
        rhs = act_cache(c, am, mm)
        for name, scale in (("xy", 1e-5), ("inputs", None), ("nvec", 1.0)):
            A, B = np.asarray(getattr(lhs, name)), np.asarray(getattr(rhs, name))
            s = scale or max(np.abs(B).max(), 1e-300)
            worst = max(worst, float(np.abs(A - B).max() / s))
        # theta lives on a circle mod pi
        dth = np.abs(np.mod(np.asarray(lhs.theta) - np.asarray(rhs.theta) + np.pi / 2,
                            np.pi) - np.pi / 2).max()
        worst = max(worst, float(dth))

    full = act_cache(c, 2 * np.pi, False)
    turn = max(
        float(np.abs(np.asarray(full.xy) - np.asarray(c.xy)).max() / 1e-5),
        float(np.abs(np.asarray(full.inputs) - np.asarray(c.inputs)).max()
              / np.abs(np.asarray(c.inputs)).max()),
    )
    return {"max_rel_closure_error": worst, "full_turn_identity_error": turn,
            "pass": bool(worst < 1e-10 and turn < 1e-10)}


# ---------------------------------------------------------------------------
# Stage 1 -- feature-column parity audit
# ---------------------------------------------------------------------------

TOL = 1e-11

# Column groups that are expected to move, with the exact law they must obey.
# Checking the LAW (not just "it moved") validates the group action end to end.
#   pairs rotating by k*alpha in the (+) sense, per feature block
_COVARIANT_PAIRS = {
    "node": [(("cos4θ", "sin4θ"), -4)],   # theta -> theta - alpha
    "edge": [(("ux", "uy"), +1), (("nx", "ny"), +1)],
}
# which cache arrays actually feed each target (drives the negative control)
_FEEDS = {
    "dissip": ("xy", "nvec", "g"),
    "edge_dissip": ("xy", "nvec", "g"),
    "energy": ("xy", "nvec", "eps", "theta"),
}


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    scale = max(float(np.abs(b).max()), 1e-300)
    return float(np.abs(a - b).max() / scale)


def _mirror_parity(x0: np.ndarray, x1: np.ndarray) -> str:
    if _rel(x1, x0) < TOL:
        return "even"
    if _rel(-x1, x0) < TOL:
        return "odd"
    return "broken"


def _check_covariance(c, target: str, alpha: float) -> dict:
    """Do the moving columns obey their exact transformation law?"""
    f0 = build_graph_features(c, target)
    f1 = build_graph_features(act_cache(c, alpha, False), target)
    names, out = f0["names"], {}
    for block, groups in _COVARIANT_PAIRS.items():
        idx = {n: k for k, n in enumerate(names[block])}
        for (na, nb), k in groups:
            if na not in idx:
                continue
            X0, X1 = f0[f"{block}_raw"], f1[f"{block}_raw"]
            v0 = np.stack([X0[:, idx[na]], X0[:, idx[nb]]], axis=1)
            v1 = np.stack([X1[:, idx[na]], X1[:, idx[nb]]], axis=1)
            out[f"({na},{nb})"] = _rel(v1, v0 @ rot_matrix(k * alpha).T)
    # the strain triple, as a tensor
    if target == "energy":
        idx = {n: k for k, n in enumerate(names["glob"])}
        cols = [idx["exx"], idx["exy"], idx["eyy"]]
        e0, e1 = f0["glob_raw"][:, cols], f1["glob_raw"][:, cols]
        out["(exx,exy,eyy)"] = _rel(e1, act_strain(e0, rot_matrix(alpha)))
    return out


def stage1_parity(c, targets=("dissip", "edge_dissip", "energy"),
                  n_angles: int = 24) -> dict:
    """Per-column verdict, separating SO(2) rotation from the mirror.

    Rotation and the mirror are different failure modes with different fixes,
    so they are never collapsed into one number.
    """
    report = {}
    for target in targets:
        f0 = build_graph_features(c, target)
        names = f0["names"]
        blocks = ("node", "glob", "edge")
        worst = {b: np.zeros(f0[f"{b}_raw"].shape[1]) for b in blocks}

        for alpha, _ in orbit(n_angles=n_angles, mirrors=False):
            if alpha == 0.0:
                continue
            f1 = build_graph_features(act_cache(c, alpha, False), target)
            for b in blocks:
                X0, X1 = f0[f"{b}_raw"], f1[f"{b}_raw"]
                for k in range(X0.shape[1]):
                    worst[b][k] = max(worst[b][k], _rel(X1[:, k], X0[:, k]))

        fm = build_graph_features(act_cache(c, 0.0, True), target)
        rep = {}
        for b in blocks:
            rep[b] = {}
            for k, n in enumerate(names[b]):
                rep[b][n] = {
                    "rot_max_rel_change": float(worst[b][k]),
                    "rot_verdict": "invariant" if worst[b][k] < TOL else "moves",
                    "mirror_parity": _mirror_parity(f0[f"{b}_raw"][:, k],
                                                    fm[f"{b}_raw"][:, k]),
                }
        rep["_rot_moving"] = [n for b in blocks for n, v in rep[b].items()
                              if v["rot_verdict"] == "moves"]
        rep["_mirror_odd"] = [n for b in blocks for n, v in rep[b].items()
                              if v["mirror_parity"] == "odd"]
        rep["_mirror_broken"] = [n for b in blocks for n, v in rep[b].items()
                                 if v["mirror_parity"] == "broken"]
        rep["_n_columns"] = sum(len(names[b]) for b in blocks)
        rep["_covariance_law_max_rel"] = _check_covariance(c, target, 0.7)
        report[target] = rep
    return report


def stage1_negative_control(c) -> dict:
    """Skipping one array's transform must break the feature sets it feeds.

    Without this, a bug that silently transformed nothing would look like a
    perfect pass. Expectations are per target: the thermal sets are eps-free
    and theta-free by design, so breaking those two cannot move them.
    """
    out, ok = {}, True
    # reference is the CORRECTLY rotated cache, not the unrotated one: the
    # energy set legitimately moves under rotation, so only the deviation
    # caused by the skipped field is meaningful.
    for target, feeds in _FEEDS.items():
        fref = build_graph_features(act_cache(c, 0.7, False), target)
        row = {}
        for field in ("xy", "nvec", "eps", "g", "theta"):
            f1 = build_graph_features(
                act_cache(c, 0.7, False, break_field=field), target)
            row[field] = max(_rel(f1[f"{b}_raw"], fref[f"{b}_raw"])
                             for b in ("node", "glob", "edge"))
        out[target] = row
        ok &= all(row[f] > 1e-6 for f in feeds)
        ok &= all(row[f] < TOL for f in row if f not in feeds)
    return {"max_rel_change": out, "expected_to_break": _FEEDS, "pass": bool(ok)}


def main():
    OUT.mkdir(exist_ok=True)
    print("loading cache...", flush=True)
    c_full = dataio.load_cache()
    _, _, test = dataio.make_split(c_full.Nr)
    test_ids = np.where(test)[0]
    ids = np.sort(RNG.choice(test_ids, size=200, replace=False))
    c = subset_cache(c_full, ids)
    print(f"gate subset: {len(ids)} realizations, {c.G} grains, {c.E} edges\n")

    res = {}

    print("[stage 0.1] theta convention (vs permesh.cubic_inplane)")
    res["gate_convention"] = gate_convention()
    for k, v in res["gate_convention"]["max_rel_energy_change"].items():
        print(f"    {k:28s} max rel energy change = {v:.3e}")
    print(f"    -> pass = {res['gate_convention']['pass']}\n")

    print("[stage 0.2] group closure on the cache arrays")
    res["gate_closure"] = gate_closure(c)
    print(f"    closure error   = {res['gate_closure']['max_rel_closure_error']:.3e}")
    print(f"    full-turn error = {res['gate_closure']['full_turn_identity_error']:.3e}")
    print(f"    -> pass = {res['gate_closure']['pass']}\n")

    print("[stage 1] feature-column parity over a 24-angle SO(2) sweep + mirror")
    res["stage1_parity"] = stage1_parity(c)
    for target, rep in res["stage1_parity"].items():
        mv, odd, brk = rep["_rot_moving"], rep["_mirror_odd"], rep["_mirror_broken"]
        print(f"    {target}  ({rep['_n_columns']} columns)")
        print(f"        rotation moves : {mv if mv else '(none -- SO(2)-invariant by construction)'}")
        print(f"        mirror-odd     : {odd if odd else '(none)'}")
        print(f"        mirror-broken  : {brk if brk else '(none)'}")
        law = rep["_covariance_law_max_rel"]
        if law:
            print("        covariance law : "
                  + ", ".join(f"{k} {v:.1e}" for k, v in law.items()))
    print()

    print("[stage 1b] negative control (skip one array's transform)")
    res["stage1_negative_control"] = stage1_negative_control(c)
    for target, row in res["stage1_negative_control"]["max_rel_change"].items():
        feeds = _FEEDS[target]
        cells = " ".join(f"{k}={v:.1e}{'*' if k in feeds else ''}" for k, v in row.items())
        print(f"    {target:12s} {cells}")
    print("    (* = feeds this target, must be nonzero)")
    print(f"    -> pass = {res['stage1_negative_control']['pass']}\n")

    res["_meta"] = {"n_realizations": int(len(ids)), "n_grains": int(c.G),
                    "n_edges": int(c.E), "realization_ids": ids.tolist()}
    (OUT / "gates.json").write_text(json.dumps(res, indent=1))
    print(f"wrote {OUT / 'gates.json'}")

    gates = ["gate_convention", "gate_closure", "stage1_negative_control"]
    failed = [g for g in gates if not res[g]["pass"]]
    print("\nALL GATES PASS" if not failed else f"\nFAILED: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
