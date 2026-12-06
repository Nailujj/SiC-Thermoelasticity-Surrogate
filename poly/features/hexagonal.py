"""6H-SiC single-crystal constants and c-axis helpers shared by the 3D features.

The crystal is transversely isotropic about its c-axis; the constants are the
Kamitani values used in the finite-element input decks.
"""
from __future__ import annotations

import numpy as np

# 6H-SiC, Kamitani constants (as in the finite-element input decks)
C11, C12, C13, C33, C44 = 501e9, 111e9, 52e9, 553e9, 163e9
ALPHA_PERP, ALPHA_PARA = 3.27e-6, 3.18e-6

# plane-strain thermal stress coefficients [Pa/K]
BETA_A = (C11 + C12) * ALPHA_PERP + C13 * ALPHA_PARA   # 2.1666 MPa/K
BETA_C = 2 * C13 * ALPHA_PERP + C33 * ALPHA_PARA       # 2.0986 MPa/K
K_A, K_C = 390.0, 273.0  # W/(m K): conduction perpendicular / parallel to the c-axis


def caxis_from_rotvec(rv: np.ndarray, transpose: bool = True) -> np.ndarray:
    """c-axis from rotation vectors. transpose=True is the solver convention
    c = R(axis,θ)ᵀ ẑ (third row of the standard axis-angle R); False gives
    c = R ẑ (third column). Implemented independently of the data-generation
    code so the convention can be cross-checked."""
    theta = np.linalg.norm(rv, axis=1)
    ax = rv / np.maximum(theta, 1e-300)[:, None]
    ct, st = np.cos(theta), np.sin(theta)
    if not transpose:
        st = -st
    return np.column_stack([
        -st * ax[:, 1] + (1 - ct) * ax[:, 2] * ax[:, 0],
        st * ax[:, 0] + (1 - ct) * ax[:, 2] * ax[:, 1],
        ct + (1 - ct) * ax[:, 2] ** 2,
    ])


def per_realization_corr(x, y, offsets) -> tuple[float, float]:
    """Mean ± SEM over realizations of the within-realization Pearson corr."""
    off = np.asarray(offsets)
    n = np.diff(off).astype(np.float64)
    sx = np.add.reduceat(x, off[:-1])
    sy = np.add.reduceat(y, off[:-1])
    sxx = np.add.reduceat(x * x, off[:-1])
    syy = np.add.reduceat(y * y, off[:-1])
    sxy = np.add.reduceat(x * y, off[:-1])
    cov = sxy / n - sx * sy / n**2
    vx = sxx / n - (sx / n) ** 2
    vy = syy / n - (sy / n) ** 2
    ok = (vx > 0) & (vy > 0)
    r = cov[ok] / np.sqrt(vx[ok] * vy[ok])
    return float(r.mean()), float(r.std() / np.sqrt(r.size))


def scramble_within_realizations(x, offsets, seed: int = 0) -> np.ndarray:
    """Permute grain values within each realization (fixed seed)."""
    off = np.asarray(offsets)
    real_id = np.repeat(np.arange(off.size - 1), np.diff(off))
    order = np.lexsort((np.random.default_rng(seed).random(x.size), real_id))
    return x[order]
