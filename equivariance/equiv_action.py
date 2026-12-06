"""The O(2) action on a cache, plus realization subsetting.

All three ladder targets are SCALARS, so the group acts on the inputs only:
the true target is exactly constant along every orbit. Rotating a stored
realization touches exactly five arrays; everything else (area, blen, perim,
bnd_len, edges, ngrains, and all three targets) is invariant.

For a rotation by alpha, R = [[cos, -sin], [sin, cos]]:

    xy           ->  R (xy - centre) + centre
    nvec         ->  R nvec
    inputs[:,0:3]->  R eps R^T          (exx, exy, eyy)
    inputs[:,4:6]->  R g                (g1, g2)
    theta        ->  theta - alpha      (mod pi)

For the mirror about the x axis, M = diag(1, -1): fields by M, theta -> -theta.

The theta sign is NOT the textbook one: the stored orientation runs opposite
in handedness to the lab frame. It is pinned in equiv_gates.py against
permesh.cubic_inplane, the stiffness law that reproduces the FEM database to
1e-4 relative -- not assumed here.
"""

from __future__ import annotations

import dataclasses

import numpy as np

# domain is the square [0, L]^2 (data/cache/manifest.json: domain_extent_m)
DOMAIN = 9.995036666666666e-06
CENTRE = np.array([DOMAIN / 2.0, DOMAIN / 2.0])

# per-grain / per-edge / per-realization array names on Cache
_NODE_ARRAYS = ("theta", "area", "energy", "dissip", "perim", "bnd_len")
_EDGE_ARRAYS = ("edge_dissip", "blen", "nseg")
_REAL_ARRAYS = ("ngrains", "nedges", "seed")


def rot_matrix(alpha: float, mirror: bool = False) -> np.ndarray:
    """The 2x2 matrix Q of the group element (mirror first, then rotate)."""
    c, s = np.cos(alpha), np.sin(alpha)
    R = np.array([[c, -s], [s, c]])
    if mirror:
        return R @ np.diag([1.0, -1.0])
    return R


def act_theta(theta: np.ndarray, alpha: float, mirror: bool = False) -> np.ndarray:
    """Stored crystal orientation under the group element, folded to [0, pi)."""
    th = -theta if mirror else theta
    return np.mod(th - alpha, np.pi)


def act_strain(eps_cols: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """(N,3) [exx, exy, eyy] -> the same components of Q eps Q^T."""
    e = np.empty((len(eps_cols), 2, 2))
    e[:, 0, 0] = eps_cols[:, 0]
    e[:, 0, 1] = e[:, 1, 0] = eps_cols[:, 1]
    e[:, 1, 1] = eps_cols[:, 2]
    er = np.einsum("ij,njk,lk->nil", Q, e, Q)
    return np.stack([er[:, 0, 0], er[:, 0, 1], er[:, 1, 1]], axis=1)


def act_cache(c, alpha: float, mirror: bool = False, break_field: str | None = None):
    """A rotated/reflected copy of the cache. Targets are untouched.

    `break_field` deliberately skips one array's transform -- a negative
    control that must make an otherwise-invariant quantity move.
    """
    Q = rot_matrix(alpha, mirror)

    xy = np.asarray(c.xy, dtype=np.float64)
    inp = np.asarray(c.inputs, dtype=np.float64).copy()
    theta = np.asarray(c.theta, dtype=np.float64)
    nvec = np.asarray(c.nvec, dtype=np.float64) if c.nvec is not None else None

    if break_field != "xy":
        xy = (xy - CENTRE) @ Q.T + CENTRE
    if break_field != "nvec" and nvec is not None:
        nvec = nvec @ Q.T
    if break_field != "eps":
        inp[:, 0:3] = act_strain(inp[:, 0:3], Q)
    if break_field != "g":
        inp[:, 4:6] = inp[:, 4:6] @ Q.T
    if break_field != "theta":
        theta = act_theta(theta, alpha, mirror)

    out = dataclasses.replace(
        c, xy=xy, inputs=inp, theta=theta, nvec=nvec,
        _rep_idx=None, _edge_rep_idx=None,
    )
    # unit-normal and orientation sanity (mirror flips det Q, not the i->j sense)
    if nvec is not None:
        assert np.abs((nvec**2).sum(axis=1) - 1.0).max() < 1e-9, "nvec not unit"
    return out


def act_cache_multi(c, alphas: np.ndarray, mirrors: np.ndarray):
    """One group element PER REALIZATION: realization r is mirrored where
    `mirrors[r]`, then rotated by `alphas[r]`.

    The training-time counterpart of `act_cache` (rotation augmentation,
    poly/train.py `augment`): same arrays, same conventions — mirror-then-
    rotate, theta -> theta - alpha — vectorized over realizations instead of
    one global element. `act_cache_multi(c, full(a), full(m))` equals
    `act_cache(c, a, m)`.
    """
    alphas = np.asarray(alphas, dtype=np.float64)
    mirrors = np.asarray(mirrors, dtype=bool)
    assert alphas.shape == mirrors.shape == (c.Nr,)

    ca, sa = np.cos(alphas), np.sin(alphas)
    Q = np.empty((c.Nr, 2, 2))
    Q[:, 0, 0] = ca
    Q[:, 0, 1] = -sa
    Q[:, 1, 0] = sa
    Q[:, 1, 1] = ca
    Q[mirrors, :, 1] *= -1.0          # R @ diag(1, -1): mirror first

    rep, erep = c.rep_idx(), c.edge_rep_idx()

    xy = np.asarray(c.xy, dtype=np.float64)
    xy = np.einsum("nij,nj->ni", Q[rep], xy - CENTRE) + CENTRE

    nvec = c.nvec
    if nvec is not None:
        nvec = np.einsum("nij,nj->ni", Q[erep],
                         np.asarray(nvec, dtype=np.float64))
        assert np.abs((nvec**2).sum(axis=1) - 1.0).max() < 1e-9, "nvec not unit"

    inp = np.asarray(c.inputs, dtype=np.float64).copy()
    e = np.empty((c.Nr, 2, 2))
    e[:, 0, 0] = inp[:, 0]
    e[:, 0, 1] = e[:, 1, 0] = inp[:, 1]
    e[:, 1, 1] = inp[:, 2]
    er = np.einsum("nij,njk,nlk->nil", Q, e, Q)
    inp[:, 0], inp[:, 1], inp[:, 2] = er[:, 0, 0], er[:, 0, 1], er[:, 1, 1]
    inp[:, 4:6] = np.einsum("nij,nj->ni", Q, inp[:, 4:6])

    theta = np.asarray(c.theta, dtype=np.float64)
    theta = np.where(mirrors[rep], -theta, theta)
    theta = np.mod(theta - alphas[rep], np.pi)

    return dataclasses.replace(
        c, xy=xy, inputs=inp, theta=theta, nvec=nvec,
        _rep_idx=None, _edge_rep_idx=None,
    )


def subset_cache(c, real_ids: np.ndarray):
    """A standalone Cache holding only `real_ids`, in the given order.

    Edge endpoints are LOCAL ids, so they slice unchanged. Offsets are
    rebuilt. Used to make the orbit sweep affordable: feature construction
    is the bottleneck and it scales with the number of grains.
    """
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
    kw["xy"] = np.asarray(c.xy)[gsel]
    kw["inputs"] = np.asarray(c.inputs)[real_ids]
    kw["edges"] = np.asarray(c.edges)[esel]
    if c.nvec is not None:
        kw["nvec"] = np.asarray(c.nvec)[esel]

    kw["node_offsets"] = np.concatenate([[0], np.cumsum(ng)]).astype(np.int64)
    kw["edge_offsets"] = np.concatenate([[0], np.cumsum(ne)]).astype(np.int64)
    return dataclasses.replace(c, _rep_idx=None, _edge_rep_idx=None, **kw)


def orbit(n_angles: int = 24, mirrors: bool = True):
    """The group elements of the sweep: (alpha, mirror) pairs.

    n_angles=24 puts the four D4 rotations exactly on grid points
    (90 deg = index 6), which the confound analysis needs.
    """
    alphas = 2.0 * np.pi * np.arange(n_angles) / n_angles
    els = [(float(a), False) for a in alphas]
    if mirrors:
        els += [(float(a), True) for a in alphas]
    return els


def is_d4(alpha: float, tol: float = 1e-9) -> bool:
    """True for the four rotations that also preserve the loading box."""
    return bool(np.min(np.abs(np.mod(alpha, np.pi / 2) - np.array([0.0, np.pi / 2]))) < tol)
