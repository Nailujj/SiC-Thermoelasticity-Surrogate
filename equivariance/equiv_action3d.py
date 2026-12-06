"""The O(3) action on a 3D cache (poly/data3d.py), plus realization
subsetting. The 3D counterpart of equiv_action.py.

All three targets are SCALARS, so the group acts on the inputs only: the
true target is exactly constant along every orbit. Rotating a stored 3D
realization touches exactly five arrays; everything else (vol, iface_area,
surf, bnd_area, nfacet, edges, ngrains, theta = |rv| and all three targets)
is invariant. For a group element Q ∈ O(3):

    xyz            ->  Q (xyz - centre) + centre
    nvec           ->  Q nvec
    inputs[:,0:6]  ->  Q eps Q^T    (Voigt order exx eyy ezz eyz exz exy,
                                     TENSOR shear — the development notes)
    inputs[:,7:10] ->  Q g
    caxis          ->  Q caxis

Unlike 2D-cubic there is no theta-handedness twist: the c-axis is a genuine
lab vector (pinned by the stage-0 alignment gate, poly/features/threed.py),
so it transforms by Q like any other vector. `theta` is the rotation ANGLE |rv| and is untouched; `rotvec` is stale
on a transformed cache and set to None so nothing can silently consume it.

Group elements: Haar-uniform SO(3) rotations (random unit quaternions —
the same construction the generator uses for orientations), optionally
composed with the reflection M = diag(1, 1, -1) (mirror FIRST, then
rotate — matching the 2D convention). R·M over Haar R covers every
improper element.

The domain is the cube [0, L]^3 with L = 1e-5 exactly (grain volumes sum
to 1e-15 per realization, data/3D/README.md); centre = L/2.
"""

from __future__ import annotations

import dataclasses

import numpy as np

DOMAIN = 1e-5
CENTRE = np.array([DOMAIN / 2.0] * 3)

MIRROR = np.diag([1.0, 1.0, -1.0])

# per-grain / per-edge / per-realization array names on Cache3D
_NODE_ARRAYS = ("theta", "vol", "energy", "dissip", "surf", "bnd_area",
                "caxis", "rotvec")
_EDGE_ARRAYS = ("edge_dissip", "iface_area", "nfacet")
_REAL_ARRAYS = ("ngrains", "nedges", "seed")

# Voigt order of the 3D inputs and the (row, col) each slot addresses
_VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """(...,4) unit quaternions (w,x,y,z) -> (...,3,3) rotation matrices."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - w * z)
    R[..., 0, 2] = 2 * (x * z + w * y)
    R[..., 1, 0] = 2 * (x * y + w * z)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - w * x)
    R[..., 2, 0] = 2 * (x * z - w * y)
    R[..., 2, 1] = 2 * (y * z + w * x)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def random_group_elements(rng: np.random.Generator, n: int,
                          mirrors: np.ndarray | None = None) -> np.ndarray:
    """(n,3,3) Haar-uniform O(3) elements: Haar SO(3) rotation, mirror
    first where `mirrors` (coin-flip when None)."""
    R = quat_to_mat(rng.standard_normal((n, 4)))
    if mirrors is None:
        mirrors = rng.random(n) < 0.5
    out = R.copy()
    out[mirrors] = R[mirrors] @ MIRROR
    return out


def act_strain_voigt(eps_cols: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """(N,6) Voigt tensor-strain columns -> the same columns of Q eps Q^T.
    Q is (3,3) or (N,3,3)."""
    e = np.empty((len(eps_cols), 3, 3))
    for k, (a, b) in enumerate(_VOIGT):
        e[:, a, b] = e[:, b, a] = eps_cols[:, k]
    if Q.ndim == 2:
        er = np.einsum("ij,njk,lk->nil", Q, e, Q)
    else:
        er = np.einsum("nij,njk,nlk->nil", Q, e, Q)
    return np.stack([er[:, a, b] for a, b in _VOIGT], axis=1)


def act_cache_3d(c, Q: np.ndarray, break_field: str | None = None):
    """A transformed copy of the 3D cache under one group element Q ∈ O(3).
    Targets are untouched. `break_field` deliberately skips one array's
    transform — a negative control that must make an otherwise-invariant
    quantity move."""
    Q = np.asarray(Q, dtype=np.float64)
    assert Q.shape == (3, 3)

    xyz = np.asarray(c.xyz, dtype=np.float64)
    inp = np.asarray(c.inputs, dtype=np.float64).copy()
    nvec = np.asarray(c.nvec, dtype=np.float64) if c.nvec is not None else None
    caxis = np.asarray(c.caxis, dtype=np.float64)

    if break_field != "xyz":
        xyz = (xyz - CENTRE) @ Q.T + CENTRE
    if break_field != "nvec" and nvec is not None:
        nvec = nvec @ Q.T
    if break_field != "eps":
        inp[:, 0:6] = act_strain_voigt(inp[:, 0:6], Q)
    if break_field != "g":
        inp[:, 7:10] = inp[:, 7:10] @ Q.T
    if break_field != "caxis":
        caxis = caxis @ Q.T

    out = dataclasses.replace(
        c, xyz=xyz, inputs=inp, nvec=nvec, caxis=caxis, rotvec=None,
        _rep_idx=None, _edge_rep_idx=None,
    )
    if nvec is not None:
        assert np.abs((nvec**2).sum(axis=1) - 1.0).max() < 1e-9, "nvec not unit"
    return out


def act_cache_multi_3d(c, Qs: np.ndarray):
    """One group element PER REALIZATION: (Nr,3,3) O(3) matrices. The
    training-time counterpart of act_cache_3d (rotation augmentation);
    `act_cache_multi_3d(c, tile(Q))` equals `act_cache_3d(c, Q)`."""
    Qs = np.asarray(Qs, dtype=np.float64)
    assert Qs.shape == (c.Nr, 3, 3)
    rep, erep = c.rep_idx(), c.edge_rep_idx()

    xyz = np.asarray(c.xyz, dtype=np.float64)
    xyz = np.einsum("nij,nj->ni", Qs[rep], xyz - CENTRE) + CENTRE

    nvec = c.nvec
    if nvec is not None:
        nvec = np.einsum("nij,nj->ni", Qs[erep],
                         np.asarray(nvec, dtype=np.float64))
        assert np.abs((nvec**2).sum(axis=1) - 1.0).max() < 1e-9, "nvec not unit"

    inp = np.asarray(c.inputs, dtype=np.float64).copy()
    inp[:, 0:6] = act_strain_voigt(inp[:, 0:6], Qs)
    inp[:, 7:10] = np.einsum("nij,nj->ni", Qs, inp[:, 7:10])

    caxis = np.einsum("nij,nj->ni", Qs[rep],
                      np.asarray(c.caxis, dtype=np.float64))

    return dataclasses.replace(
        c, xyz=xyz, inputs=inp, nvec=nvec, caxis=caxis, rotvec=None,
        _rep_idx=None, _edge_rep_idx=None,
    )


def subset_cache_3d(c, real_ids: np.ndarray):
    """A standalone Cache3D holding only `real_ids`, in the given order.
    Edge endpoints are LOCAL ids, so they slice unchanged."""
    real_ids = np.asarray(real_ids, dtype=np.int64)
    noff = np.asarray(c.node_offsets)
    eoff = np.asarray(c.edge_offsets)
    ng = np.asarray(c.ngrains)[real_ids].astype(np.int32)
    ne = np.asarray(c.nedges)[real_ids].astype(np.int32)

    gsel = np.concatenate([np.arange(noff[r], noff[r + 1]) for r in real_ids])
    esel = np.concatenate([np.arange(eoff[r], eoff[r + 1]) for r in real_ids])

    kw = {n: np.asarray(getattr(c, n))[gsel] for n in _NODE_ARRAYS
          if getattr(c, n) is not None}
    kw.update({n: np.asarray(getattr(c, n))[esel] for n in _EDGE_ARRAYS
               if getattr(c, n) is not None})
    kw.update({n: np.asarray(getattr(c, n))[real_ids] for n in _REAL_ARRAYS})
    kw["xyz"] = np.asarray(c.xyz)[gsel]
    kw["inputs"] = np.asarray(c.inputs)[real_ids]
    kw["edges"] = np.asarray(c.edges)[esel]
    if c.nvec is not None:
        kw["nvec"] = np.asarray(c.nvec)[esel]

    kw["node_offsets"] = np.concatenate([[0], np.cumsum(ng)]).astype(np.int64)
    kw["edge_offsets"] = np.concatenate([[0], np.cumsum(ne)]).astype(np.int64)
    return dataclasses.replace(c, _rep_idx=None, _edge_rep_idx=None, **kw)
