"""Residual diagnostics computed for every evaluated model.

(a) edge-vs-random correlation: corr(resid_i, resid_j) over adjacent pairs
    vs random same-realization pairs, sampled over up to 3000 held-out
    realizations. Adjacent correlation well above random indicates
    unexplained neighbour-dependent signal in the residuals.
(b) between/within decomposition lives in metrics.residual_decomposition.
(c) held-out true-vs-predicted scatter (PNG) and saved (actual, predicted) .npy.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import Cache


def edge_vs_random_corr(
    c: Cache,
    resid_test: np.ndarray,
    test_real_mask: np.ndarray,
    n_sample: int = 3000,
    seed: int = 42,
) -> dict:
    """corr(resid_i, resid_j) over adjacent pairs vs random same-realization
    pairs, on a sample of held-out realizations.

    `resid_test` is the flat residual vector over TEST grains only, in the
    order produced by masking global per-grain arrays with the test grain
    mask (i.e. realization-sorted).
    """
    rng = np.random.default_rng(seed)
    test_ids = np.where(test_real_mask)[0]
    pick = rng.choice(test_ids, size=min(n_sample, len(test_ids)), replace=False)

    # map global grain id -> position in resid_test
    ng = np.asarray(c.ngrains, dtype=np.int64)
    test_sizes = ng[test_real_mask]
    test_starts_local = np.zeros(len(test_sizes), dtype=np.int64)
    np.cumsum(test_sizes[:-1], out=test_starts_local[1:])
    local_start = np.full(c.Nr, -1, dtype=np.int64)
    local_start[test_real_mask] = test_starts_local

    adj_pairs = []  # (ri, rj) residual value pairs
    rnd_pairs = []
    edge_off = np.asarray(c.edge_offsets)
    edges = np.asarray(c.edges)
    for r in pick:
        n = ng[r]
        base = local_start[r]
        res_r = resid_test[base : base + n]
        e = edges[edge_off[r] : edge_off[r + 1]]
        if len(e):
            adj_pairs.append((res_r[e[:, 0]], res_r[e[:, 1]]))
        if n >= 2:
            i = rng.integers(0, n, size=len(e))
            j = rng.integers(0, n, size=len(e))
            keep = i != j
            rnd_pairs.append((res_r[i[keep]], res_r[j[keep]]))

    def corr(pairs):
        a = np.concatenate([p[0] for p in pairs])
        b = np.concatenate([p[1] for p in pairs])
        # symmetrize (undirected pairs)
        x = np.concatenate([a, b])
        y = np.concatenate([b, a])
        return float(np.corrcoef(x, y)[0, 1])

    return {
        "corr_adjacent": corr(adj_pairs),
        "corr_random": corr(rnd_pairs),
        "n_realizations_sampled": len(pick),
    }


def linegraph_vs_random_corr(
    c: Cache,
    resid_test: np.ndarray,
    test_real_mask: np.ndarray,
    n_sample: int = 3000,
    seed: int = 42,
) -> dict:
    """Per-edge analog of edge_vs_random_corr: residual
    correlation over line-graph pairs (edges sharing a grain) vs random
    same-realization edge pairs.

    `resid_test` is the flat residual vector over TEST edges only, in
    realization-sorted order (global per-edge arrays masked with the test
    edge mask)."""
    rng = np.random.default_rng(seed)
    test_ids = np.where(test_real_mask)[0]
    pick = rng.choice(test_ids, size=min(n_sample, len(test_ids)), replace=False)

    ne = np.asarray(c.nedges, dtype=np.int64)
    test_sizes = ne[test_real_mask]
    test_starts_local = np.zeros(len(test_sizes), dtype=np.int64)
    np.cumsum(test_sizes[:-1], out=test_starts_local[1:])
    local_start = np.full(c.Nr, -1, dtype=np.int64)
    local_start[test_real_mask] = test_starts_local

    adj_pairs = []
    rnd_pairs = []
    edge_off = np.asarray(c.edge_offsets)
    edges = np.asarray(c.edges)
    ng = np.asarray(c.ngrains, dtype=np.int64)
    for r in pick:
        E = ne[r]
        if E < 2:
            continue
        base = local_start[r]
        res_r = resid_test[base : base + E]
        e = edges[edge_off[r] : edge_off[r + 1]]
        # line-graph pairs: for every grain, all pairs of incident edges
        flat = e.ravel()
        order = np.argsort(flat, kind="stable")
        eid = order // 2  # edge id of each sorted endpoint
        counts = np.bincount(flat, minlength=ng[r])
        stops = np.cumsum(counts)
        n_adj = 0
        for k in range(ng[r]):
            s = stops[k] - counts[k]
            d = counts[k]
            if d < 2:
                continue
            inc = eid[s : s + d]
            a, b = np.triu_indices(d, k=1)
            adj_pairs.append((res_r[inc[a]], res_r[inc[b]]))
            n_adj += len(a)
        i = rng.integers(0, E, size=max(n_adj, 1))
        j = rng.integers(0, E, size=max(n_adj, 1))
        keep = i != j
        if keep.any():
            rnd_pairs.append((res_r[i[keep]], res_r[j[keep]]))

    def corr(pairs):
        a = np.concatenate([p[0] for p in pairs])
        b = np.concatenate([p[1] for p in pairs])
        x = np.concatenate([a, b])
        y = np.concatenate([b, a])
        return float(np.corrcoef(x, y)[0, 1])

    return {
        "corr_adjacent": corr(adj_pairs),
        "corr_random": corr(rnd_pairs),
        "n_realizations_sampled": len(pick),
    }


def scatter_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    out_png: str | Path,
    max_points: int = 200_000,
    seed: int = 0,
) -> Path:
    """Held-out true-vs-predicted scatter, saved as PNG. Returns the path."""
    rng = np.random.default_rng(seed)
    if len(y_true) > max_points:
        idx = rng.choice(len(y_true), size=max_points, replace=False)
        y_true, y_pred = y_true[idx], y_pred[idx]
    fig, ax = plt.subplots(figsize=(6, 6), dpi=140)
    ax.scatter(y_true, y_pred, s=1, alpha=0.15, rasterized=True, lw=0)
    lo = min(y_true.min(), y_pred.min())
    hi = max(y_true.max(), y_pred.max())
    ax.plot([lo, hi], [lo, hi], "r-", lw=1)
    ax.set_xlabel("actual")
    ax.set_ylabel("predicted")
    ax.set_title(title)
    fig.tight_layout()
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def save_preds(y_true: np.ndarray, y_pred: np.ndarray, out_npy: str | Path) -> Path:
    """Save (actual, predicted) as a (N, 2) .npy."""
    out_npy = Path(out_npy)
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_npy, np.stack([y_true, y_pred], axis=1))
    return out_npy
