"""Evaluation metrics.

All functions take y_true, y_pred as flat per-grain arrays for a subset of
realizations, plus `sizes` = grain counts of those realizations in order.
Pooled R² is the ordinary coefficient of determination over all grains.
Within-realization R² subtracts the per-realization mean of both target and
prediction, so it measures grain-to-grain skill only.
"""

from __future__ import annotations

import numpy as np


def _offsets(sizes: np.ndarray) -> np.ndarray:
    off = np.zeros(len(sizes), dtype=np.int64)
    np.cumsum(sizes[:-1], out=off[1:])
    return off


def realization_means(y: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Per-realization means via np.add.reduceat."""
    return np.add.reduceat(y, _offsets(sizes)) / sizes


def center_within(y: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Subtract each realization's mean from its grains."""
    return y - np.repeat(realization_means(y, sizes), sizes)


def pooled_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return 1.0 - ss_res / ss_tot


def within_r2(y_true: np.ndarray, y_pred: np.ndarray, sizes: np.ndarray) -> float:
    yt = center_within(y_true, sizes)
    yp = center_within(y_pred, sizes)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum(yt**2))
    return 1.0 - ss_res / ss_tot


def residual_decomposition(resid: np.ndarray, sizes: np.ndarray) -> dict:
    """Split residual MSE into between-realization and within-realization parts."""
    means = realization_means(resid, sizes)
    between = float(np.sum(sizes * means**2) / len(resid))
    within = float(np.sum((resid - np.repeat(means, sizes)) ** 2) / len(resid))
    return {"mse_between": between, "mse_within": within}


def full_metrics(y_true: np.ndarray, y_pred: np.ndarray, sizes: np.ndarray) -> dict:
    """Pooled R², within-realization R², MSE, MAE, plus the residual decomposition."""
    resid = y_true - y_pred
    out = {
        "r2_pooled": pooled_r2(y_true, y_pred),
        "r2_within": within_r2(y_true, y_pred, sizes),
        "mse": float(np.mean(resid**2)),
        "mae": float(np.mean(np.abs(resid))),
    }
    out.update(residual_decomposition(resid, sizes))
    return out


def fmt_metrics(m: dict) -> str:
    return (
        f"R2={m['r2_pooled']:.4f} withinR2={m['r2_within']:.4f} "
        f"MSE={m['mse']:.4g} MAE={m['mae']:.4g} "
        f"(between={m['mse_between']:.3g} within={m['mse_within']:.3g})"
    )
