"""Chunked standardized OLS baselines + feature builders for both targets.

Features are standardized with TRAIN mean/std before solving — raw feature
scales span ~1e-19..1 and an unstandardized lstsq silently truncates via
rcond. The normal equations XᵀX, Xᵀy are accumulated over ~2M-grain chunks
so peak RAM stays low regardless of feature count.
"""

from __future__ import annotations

import numpy as np

from ..data import Cache

CHUNK = 2_000_000


def _chunks(n: int, chunk: int = CHUNK):
    for lo in range(0, n, chunk):
        yield lo, min(lo + chunk, n)


class StandardizedOLS:
    """OLS on standardized features with an intercept, fit via chunked
    normal equations. `X` may be any (G, k) float64 array (memmap ok)."""

    def __init__(self):
        self.mean_ = None
        self.std_ = None
        self.coef_ = None  # (k+1,), last entry = intercept

    def fit(self, X: np.ndarray, y: np.ndarray, mask: np.ndarray, chunk: int = CHUNK):
        G, k = X.shape
        # pass 1: train mean/std
        s = np.zeros(k)
        ss = np.zeros(k)
        n = 0
        for lo, hi in _chunks(G, chunk):
            m = mask[lo:hi]
            if not m.any():
                continue
            xb = np.asarray(X[lo:hi][m], dtype=np.float64)
            s += xb.sum(axis=0)
            ss += (xb * xb).sum(axis=0)
            n += len(xb)
        mean = s / n
        var = ss / n - mean**2
        std = np.sqrt(np.maximum(var, 0.0))
        std[std == 0] = 1.0
        self.mean_, self.std_ = mean, std

        # pass 2: normal equations with intercept column
        kk = k + 1
        xtx = np.zeros((kk, kk))
        xty = np.zeros(kk)
        for lo, hi in _chunks(G, chunk):
            m = mask[lo:hi]
            if not m.any():
                continue
            xb = (np.asarray(X[lo:hi][m], dtype=np.float64) - mean) / std
            xb = np.concatenate([xb, np.ones((len(xb), 1))], axis=1)
            yb = np.asarray(y[lo:hi][m], dtype=np.float64)
            xtx += xb.T @ xb
            xty += xb.T @ yb
        self.coef_ = np.linalg.lstsq(xtx, xty, rcond=None)[0]
        return self

    def predict(self, X: np.ndarray, mask: np.ndarray | None = None, chunk: int = CHUNK) -> np.ndarray:
        G = X.shape[0]
        sel_n = G if mask is None else int(mask.sum())
        out = np.empty(sel_n)
        pos = 0
        for lo, hi in _chunks(G, chunk):
            xb = np.asarray(X[lo:hi], dtype=np.float64)
            if mask is not None:
                m = mask[lo:hi]
                if not m.any():
                    continue
                xb = xb[m]
            xb = (xb - self.mean_) / self.std_
            out[pos : pos + len(xb)] = xb @ self.coef_[:-1] + self.coef_[-1]
            pos += len(xb)
        assert pos == sel_n
        return out


# ---------------------------------------------------------------------------
# Dissipation baseline features (cumulative sets 1–3). Everything in natural log.
# ---------------------------------------------------------------------------

def misorientation_fold(dtheta: np.ndarray) -> np.ndarray:
    """Cubic [001] in-plane misorientation folded to [0, π/4] (π/2 symmetry)."""
    d = np.abs(dtheta) % (np.pi / 2)
    return np.minimum(d, np.pi / 2 - d)


def mean_neighbor_misorientation(c: Cache) -> np.ndarray:
    """(G,) mean folded misorientation over each grain's incident edges."""
    eg = c.edges_global()
    th = np.asarray(c.theta)
    d = misorientation_fold(th[eg[:, 0]] - th[eg[:, 1]])
    num = np.bincount(eg[:, 0], weights=d, minlength=c.G) + np.bincount(
        eg[:, 1], weights=d, minlength=c.G
    )
    deg = c.degree()
    return num / np.maximum(deg, 1)


def dissip_features(c: Cache, row: int) -> tuple[np.ndarray, list[str]]:
    """Cumulative feature matrix selected by `row` (1, 2 or 3).

    row=1: [log A_i, log(g1²+g2²)]           (mean-field)
    row=2: + log n_grains
    row=3: + degree, mean folded misorientation over incident edges,
             relA = A_i / realization-mean area
    """
    rep = c.rep_idx()
    inputs = np.asarray(c.inputs)
    area = np.asarray(c.area, dtype=np.float64)
    logA = np.log(area)
    g2 = inputs[:, 4] ** 2 + inputs[:, 5] ** 2
    log_g2 = np.log(g2)[rep]

    cols = [logA, log_g2]
    names = ["logA", "log|g|^2"]
    if row >= 2:
        cols.append(np.log(np.asarray(c.ngrains, dtype=np.float64))[rep])
        names.append("log n_grains")
    if row >= 3:
        deg = c.degree().astype(np.float64)
        mis = mean_neighbor_misorientation(c)
        mean_area = (
            np.add.reduceat(area, np.asarray(c.node_offsets[:-1]))
            / np.asarray(c.ngrains)
        )
        relA = area / mean_area[rep]
        cols += [deg, mis, relA]
        names += ["degree", "misorientation", "relA"]
    return np.stack(cols, axis=1), names


# ---------------------------------------------------------------------------
# Energy baselines. Target is raw signed Joules — never log-transformed.
# ---------------------------------------------------------------------------

def energy_features_meanfield(c: Cache) -> tuple[np.ndarray, list[str]]:
    """[area·T·(exx+eyy), area·(exx² + 2exy² + eyy²)]"""
    rep = c.rep_idx()
    inp = np.asarray(c.inputs)
    area = np.asarray(c.area, dtype=np.float64)
    exx, exy, eyy, T = (inp[:, i][rep] for i in range(4))
    f1 = area * T * (exx + eyy)
    f2 = area * (exx**2 + 2 * exy**2 + eyy**2)
    return np.stack([f1, f2], axis=1), ["A·T·tr(ε)", "A·|ε|²"]


def energy_features_quadratic(c: Cache) -> tuple[np.ndarray, list[str]]:
    """area × full quadratic in (exx, exy, eyy, T): area, area·lin(4), area·quad(10)."""
    rep = c.rep_idx()
    inp = np.asarray(c.inputs)
    area = np.asarray(c.area, dtype=np.float64)
    v = {n: inp[:, i][rep] for i, n in enumerate(["exx", "exy", "eyy", "T"])}
    names = ["A"]
    cols = [area]
    keys = list(v)
    for n in keys:
        cols.append(area * v[n])
        names.append(f"A·{n}")
    for i, n1 in enumerate(keys):
        for n2 in keys[i:]:
            cols.append(area * v[n1] * v[n2])
            names.append(f"A·{n1}·{n2}")
    return np.stack(cols, axis=1), names


def thermal_expansion_slope_check(c: Cache, train_grain_mask: np.ndarray) -> float:
    """Fit energy on area·T·(exx+eyy) alone (train grains, with intercept);
    return slope / (−(C11+2·C12)·α); a value near 1 confirms the data's
    thermal-expansion scaling.

    Plane strain with cubic symmetry: the thermal stress coefficient is
    (C:α)₁₁ = (C11 + C12 + C13)·α with C13 = C12, hence the 2·C12."""
    C11, C12, alpha = 395e9, 57.8e9, 4e-6
    rep = c.rep_idx()
    inp = np.asarray(c.inputs)
    area = np.asarray(c.area, dtype=np.float64)
    x = (area * inp[:, 3][rep] * (inp[:, 0] + inp[:, 2])[rep])[train_grain_mask]
    y = np.asarray(c.energy)[train_grain_mask]
    xc = x - x.mean()
    slope = float(np.dot(xc, y - y.mean()) / np.dot(xc, xc))
    return slope / (-(C11 + 2 * C12) * alpha)
