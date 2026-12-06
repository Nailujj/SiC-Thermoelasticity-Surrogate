"""Extended feature sets: 30 base dissipation features (60 columns with
squares), the energy feature groups, and the per-edge interface features.

All features are per-grain (or per-edge) scalars computed from cache arrays
with global vectorized ops (bincount / ufunc.at / lexsort) — no Python loop
over realizations. Boundary-geometry features consume the mesh-derived cache
arrays (data/README.md, "Cache"; gated by poly.data.verify_mesh_features).
No theta enters any thermal feature; theta enters the energy features only
as (cos4θ, sin4θ) harmonics.
"""

from __future__ import annotations

import numpy as np

from .baselines import misorientation_fold
from ..data import Cache

EPS = 1e-300  # guards logs of exact zeros; feature scales are ~1e-6..1e2


class Geometry:
    """Shared per-edge / per-node geometric quantities, computed once.

    L = |c_j − c_i| (centroid distance; the exact shared-boundary length
    b_ij is a separate mesh-derived array), u = (c_j − c_i)/L (edge unit vector, sign arbitrary), ug = û·ĝ
    (projection on the realization's unit thermal gradient), relA = A_i
    divided by its REALIZATION-mean area."""

    def __init__(self, c: Cache):
        self.c = c
        self.eg = eg = c.edges_global()  # (E,2) int64
        xy = np.asarray(c.xy)
        dxy = xy[eg[:, 1]] - xy[eg[:, 0]]
        self.L = L = np.sqrt((dxy**2).sum(axis=1))  # (E,) centroid distance
        self.u = dxy / L[:, None]  # (E,2) edge unit vector (sign arbitrary)

        self.deg = c.degree().astype(np.float64)
        self.degc = np.maximum(self.deg, 1.0)

        # gradient direction per realization -> per edge
        inp = np.asarray(c.inputs)
        g = inp[:, 4:6]
        gn = np.sqrt((g**2).sum(axis=1))
        ghat = g / np.maximum(gn, EPS)[:, None]
        self.ug = (self.u * ghat[c.edge_rep_idx()]).sum(axis=1)  # û·ĝ per edge

        # per-realization helpers
        self.rep = c.rep_idx()
        self.node_off = np.asarray(c.node_offsets[:-1])
        self.ng = np.asarray(c.ngrains, dtype=np.int64)

        area = np.asarray(c.area, dtype=np.float64)
        self.area = area
        self.logA = np.log(area)
        mean_area = np.add.reduceat(area, self.node_off) / self.ng
        self.relA = area / mean_area[self.rep]

    # -- generic per-node aggregations over incident edges ------------------
    def node_sum(self, edge_vals: np.ndarray) -> np.ndarray:
        """Σ over incident edges of a symmetric per-edge value."""
        G = self.c.G
        return np.bincount(self.eg[:, 0], weights=edge_vals, minlength=G) + np.bincount(
            self.eg[:, 1], weights=edge_vals, minlength=G
        )

    def node_mean(self, edge_vals: np.ndarray) -> np.ndarray:
        return self.node_sum(edge_vals) / self.degc

    def neighbor_sum(self, node_vals: np.ndarray) -> np.ndarray:
        """Σ over neighbours j of node_vals[j]."""
        G = self.c.G
        return np.bincount(
            self.eg[:, 0], weights=node_vals[self.eg[:, 1]], minlength=G
        ) + np.bincount(self.eg[:, 1], weights=node_vals[self.eg[:, 0]], minlength=G)

    def neighbor_mean(self, node_vals: np.ndarray) -> np.ndarray:
        return self.neighbor_sum(node_vals) / self.degc

    def neighbor_min(self, node_vals: np.ndarray) -> np.ndarray:
        out = np.full(self.c.G, np.inf)
        np.minimum.at(out, self.eg[:, 0], node_vals[self.eg[:, 1]])
        np.minimum.at(out, self.eg[:, 1], node_vals[self.eg[:, 0]])
        out[~np.isfinite(out)] = 0.0  # isolated nodes (none expected)
        return out

    def neighbor_max(self, node_vals: np.ndarray) -> np.ndarray:
        out = np.full(self.c.G, -np.inf)
        np.maximum.at(out, self.eg[:, 0], node_vals[self.eg[:, 1]])
        np.maximum.at(out, self.eg[:, 1], node_vals[self.eg[:, 0]])
        out[~np.isfinite(out)] = 0.0
        return out

    def neighbor_std(self, node_vals: np.ndarray) -> np.ndarray:
        m1 = self.neighbor_mean(node_vals)
        m2 = self.neighbor_mean(node_vals**2)
        return np.sqrt(np.maximum(m2 - m1**2, 0.0))

    def edge_min(self, edge_vals: np.ndarray) -> np.ndarray:
        """min over incident edges of a per-edge value."""
        out = np.full(self.c.G, np.inf)
        np.minimum.at(out, self.eg[:, 0], edge_vals)
        np.minimum.at(out, self.eg[:, 1], edge_vals)
        out[~np.isfinite(out)] = 1.0
        return out

    def area_rank(self) -> np.ndarray:
        """Own area rank within its realization, scaled to [0, 1]."""
        order = np.lexsort((self.area, self.rep))
        # stable sort by (rep, area): sorted segments align with node_off, so
        # rank within segment = sorted position − segment start
        rank = np.empty(self.c.G)
        rank[order] = np.arange(self.c.G) - np.repeat(self.node_off, self.ng)
        denom = np.maximum(self.ng - 1, 1)[self.rep]
        return rank / denom


# ---------------------------------------------------------------------------
# Dissipation: base geometric feature list (squares appended -> 60 columns)
# ---------------------------------------------------------------------------

def dissip_base_features(c: Cache, geo: Geometry) -> tuple[np.ndarray, list[str]]:
    """The 30 base dissipation features; squares appended via `with_squares`
    give the 60-feature floor (30 + 30 = 60).

    Exact formulas (grain i, neighbours N(i), realization R(i); c_i =
    centroid, L_ij = |c_j − c_i| centroid distance, û_ij = (c_j − c_i)/L_ij,
    ĝ = g/|g| unit thermal gradient; b_ij = shared-boundary length, n̂_ij =
    unit interface normal, P_i = grain perimeter, d_i = domain-edge contact
    length — all four from the mesh-derived cache arrays; eps guards empty
    logs):

      logA          = log A_i
      log|g|^2      = log(g1² + g2²)                        [per realization]
      logN          = log n_grains                          [per realization]
      degree        = |N(i)|
      mis           = mean over incident edges of fold(θ_i − θ_j),
                      fold(d) = min(|d| mod π/2, π/2 − |d| mod π/2)
      relA          = A_i / mean_{j∈R(i)} A_j   (REALIZATION-mean area,
                      not domain area)
      sum|u.g|      = Σ_{j∈N(i)} |û_ij·ĝ|
      sum(u.g)^2    = Σ_{j∈N(i)} (û_ij·ĝ)²
      log_perim     = log(Σ_{j∈N(i)} L_ij + eps)      centroid-distance
      log_flux      = log(Σ_{j∈N(i)} L_ij·|û_ij·ĝ| + eps)  proxies of the
                      exact perimeter / flux cross-section further down
      nbr_logA_min  = min_{j∈N(i)} log A_j   (analogous max / std)
      rank          = rank of A_i within R(i), scaled to [0, 1]
      log_sum_nbrA  = log(Σ_{j∈N(i)} A_j + eps)
      log_deg       = log(max(degree, 1))
      log_meanL     = log(mean_{j∈N(i)} L_ij + eps)
      log_minL      = log(min_{j∈N(i)} L_ij + eps)
      log Σb        = log Σ_{j∈N(i)} b_ij
      log mean b    = log(Σb / degree)
      log min b     = log min_{j∈N(i)} b_ij
      log Σb|u.g|   = log(Σ b_ij·|û_ij·ĝ| + eps)
      log Σb/ΣL     = log Σb − log Σ L_ij
      b-wt align    = Σ b_ij·|û_ij·ĝ| / Σb
      log Σb|n.g|   = log(Σ b_ij·|n̂_ij·ĝ| + eps)     (true flux cross-section)
      log P         = log P_i
      bnd_frac      = d_i / P_i                        (domain-BC exposure)
      nbr_mean_deg  = mean_{j∈N(i)} degree_j
      nbr_mean_relA = mean_{j∈N(i)} relA_j
      mean|u.g|     = mean_{j∈N(i)} |û_ij·ĝ|
    """
    _require_mesh_features(c)
    inp = np.asarray(c.inputs)
    rep = geo.rep
    logA = geo.logA
    log_g2 = np.log(inp[:, 4] ** 2 + inp[:, 5] ** 2)[rep]
    logN = np.log(geo.ng.astype(np.float64))[rep]

    th = np.asarray(c.theta)
    mis = geo.node_mean(misorientation_fold(th[geo.eg[:, 0]] - th[geo.eg[:, 1]]))

    abs_ug = np.abs(geo.ug)
    nbr_logA = {
        "min": geo.neighbor_min(logA),
        "max": geo.neighbor_max(logA),
        "std": geo.neighbor_std(logA),
    }

    # boundary geometry (mesh-derived arrays; lengths strictly positive)
    blen = np.asarray(c.blen, dtype=np.float64)
    perim = np.asarray(c.perim, dtype=np.float64)
    g = inp[:, 4:6]
    ghat = g / np.maximum(np.sqrt((g**2).sum(axis=1)), EPS)[:, None]
    abs_ng = np.abs((np.asarray(c.nvec) * ghat[c.edge_rep_idx()]).sum(axis=1))
    sum_b = geo.node_sum(blen)
    sum_b_ug = geo.node_sum(blen * abs_ug)

    cols = {
        # mean-field + local set
        "logA": logA,
        "log|g|^2": log_g2,
        "logN": logN,
        "degree": geo.deg,
        "mis": mis,
        "relA": geo.relA,
        # alignment family
        "sum|u.g|": geo.node_sum(abs_ug),
        "sum(u.g)^2": geo.node_sum(geo.ug**2),
        # perimeter / flux proxies
        "log_perim": np.log(geo.node_sum(geo.L) + EPS),
        "log_flux": np.log(geo.node_sum(geo.L * abs_ug) + EPS),
        # neighbour size stats
        "nbr_logA_min": nbr_logA["min"],
        "nbr_logA_max": nbr_logA["max"],
        "nbr_logA_std": nbr_logA["std"],
        "rank": geo.area_rank(),
        "log_sum_nbrA": np.log(geo.neighbor_sum(geo.area) + EPS),
        # centroid-distance stats
        "log_deg": np.log(geo.degc),
        "log_meanL": np.log(geo.node_mean(geo.L) + EPS),
        "log_minL": np.log(geo.edge_min(geo.L) + EPS),
        # boundary geometry
        "log Σb": np.log(sum_b + EPS),
        "log mean b": np.log(geo.node_mean(blen) + EPS),
        "log min b": np.log(geo.edge_min(blen) + EPS),
        "log Σb|u.g|": np.log(sum_b_ug + EPS),
        "log Σb/ΣL": np.log(sum_b + EPS) - np.log(geo.node_sum(geo.L) + EPS),
        "b-wt align": sum_b_ug / np.maximum(sum_b, EPS),
        "log Σb|n.g|": np.log(geo.node_sum(blen * abs_ng) + EPS),
        "log P": np.log(perim),
        "bnd_frac": np.asarray(c.bnd_len) / perim,
        # 2-hop context
        "nbr_mean_deg": geo.neighbor_mean(geo.deg),
        "nbr_mean_relA": geo.neighbor_mean(geo.relA),
        # alignment mean
        "mean|u.g|": geo.node_mean(abs_ug),
    }
    names = list(cols)
    return np.stack([cols[n] for n in names], axis=1), names


def with_squares(X: np.ndarray, names: list[str]) -> tuple[np.ndarray, list[str]]:
    """Append the square of every column."""
    return np.concatenate([X, X**2], axis=1), names + [f"{n}^2" for n in names]


# Cumulative group slices for the dissipation features (end index into base cols)
DISSIP_GROUPS = [
    ("row3", 6),
    ("+alignment", 8),
    ("+perim/flux", 10),
    ("+nbr size", 15),
    ("+centroid-dist", 18),
    ("+bnd-len", 27),
    ("+2hop", 30),
]


# ---------------------------------------------------------------------------
# Energy feature groups
# ---------------------------------------------------------------------------

def energy_loading_cols(c: Cache) -> dict[str, np.ndarray]:
    """Per-realization loading channels broadcast to grains."""
    rep = c.rep_idx()
    inp = np.asarray(c.inputs)
    exx, exy, eyy, T = (inp[:, i][rep] for i in range(4))
    tr = exx + eyy
    mag2 = exx**2 + 2 * exy**2 + eyy**2
    return {"exx": exx, "exy": exy, "eyy": eyy, "T": T, "tr": tr, "mag2": mag2}


def energy_geometric_gfeats(c: Cache, geo: Geometry) -> tuple[np.ndarray, list[str]]:
    """Theta-free geometric neighbourhood features for the energy target."""
    logA = geo.logA
    cols = {
        "log_deg": np.log(geo.degc),
        "relA": geo.relA,
        "rank": geo.area_rank(),
        "logN": np.log(geo.ng.astype(np.float64))[geo.rep],
        "nbr_logA_min": geo.neighbor_min(logA),
        "nbr_logA_max": geo.neighbor_max(logA),
        "nbr_logA_std": geo.neighbor_std(logA),
        "log_meanL": np.log(geo.node_mean(geo.L) + EPS),
        "log_minL": np.log(geo.edge_min(geo.L) + EPS),
        "log_perim": np.log(geo.node_sum(geo.L) + EPS),
        "nbr_mean_deg": geo.neighbor_mean(geo.deg),
        "nbr_mean_relA": geo.neighbor_mean(geo.relA),
    }
    names = list(cols)
    return np.stack([cols[n] for n in names], axis=1), names


def energy_aniso_cols(c: Cache) -> tuple[np.ndarray, list[str]]:
    """Area-weighted (cos4θ, sin4θ) × deviatoric-strain interaction terms;
    ed = (exx − eyy)/2 is the deviatoric normal strain, es = exy the shear."""
    rep = c.rep_idx()
    inp = np.asarray(c.inputs)
    area = np.asarray(c.area, dtype=np.float64)
    th = np.asarray(c.theta)
    c4, s4 = np.cos(4 * th), np.sin(4 * th)
    ed = (inp[:, 0] - inp[:, 2])[rep] / 2.0  # deviatoric normal
    es = inp[:, 1][rep]  # shear
    cols = {
        "A·c4·(ed²−es²)": area * c4 * (ed**2 - es**2),
        "A·s4·ed·es": area * s4 * ed * es,
        "A·c4·ed²": area * c4 * ed**2,
        "A·s4·(ed²−es²)": area * s4 * (ed**2 - es**2),
    }
    names = list(cols)
    return np.stack([cols[n] for n in names], axis=1), names


def energy_mis_aggregates(c: Cache, geo: Geometry) -> tuple[np.ndarray, list[str]]:
    """Edge-misorientation aggregates: mean cos4Δθ, 1/L-weighted mean cos4Δθ,
    mean folded misorientation, and the boundary-length-weighted variants
    Σb·cos4Δθ/Σb and Σb·fold(Δθ)/Σb (b_ij = shared-boundary length)."""
    _require_mesh_features(c)
    th = np.asarray(c.theta)
    dth = th[geo.eg[:, 0]] - th[geo.eg[:, 1]]
    c4d = np.cos(4 * dth)
    invL = 1.0 / geo.L
    wsum = geo.node_sum(invL)
    blen = np.asarray(c.blen, dtype=np.float64)
    sum_b = geo.node_sum(blen)
    cols = {
        "mean_c4dth": geo.node_mean(c4d),
        "meanW_c4dth": geo.node_sum(c4d * invL) / np.maximum(wsum, EPS),
        "mean_fold": geo.node_mean(misorientation_fold(dth)),
        "bW_c4dth": geo.node_sum(blen * c4d) / np.maximum(sum_b, EPS),
        "bW_fold": geo.node_sum(blen * misorientation_fold(dth)) / np.maximum(sum_b, EPS),
    }
    names = list(cols)
    return np.stack([cols[n] for n in names], axis=1), names


def interact(
    X: np.ndarray, names: list[str], channels: dict[str, np.ndarray]
) -> tuple[np.ndarray, list[str]]:
    """Interact every column of X with every channel (feature × channel)."""
    outs, onames = [], []
    for cn, cv in channels.items():
        outs.append(X * cv[:, None])
        onames += [f"{n}×{cn}" for n in names]
    return np.concatenate(outs, axis=1), onames


# ---------------------------------------------------------------------------
# Mesh-derived array gate + energy boundary-geometry block
# ---------------------------------------------------------------------------

def _require_mesh_features(c: Cache) -> None:
    from ..data import verify_mesh_features

    fails = verify_mesh_features(c)
    if fails:
        raise RuntimeError("mesh-derived cache arrays: " + "; ".join(fails))


def energy_boundary_gfeats(c: Cache, geo: Geometry) -> tuple[np.ndarray, list[str]]:
    """Theta-free boundary-geometry features for the energy target (b_ij =
    shared-boundary length, P_i = grain perimeter, d_i = domain-edge contact;
    mesh-derived cache arrays): log Σb, log mean b, log min b, log Σb − log ΣL,
    log P, d_i/P_i."""
    _require_mesh_features(c)
    blen = np.asarray(c.blen, dtype=np.float64)
    perim = np.asarray(c.perim, dtype=np.float64)
    sum_b = geo.node_sum(blen)
    cols = {
        "log Σb": np.log(sum_b + EPS),
        "log mean b": np.log(geo.node_mean(blen) + EPS),
        "log min b": np.log(geo.edge_min(blen) + EPS),
        "log Σb/ΣL": np.log(sum_b + EPS) - np.log(geo.node_sum(geo.L) + EPS),
        "log P": np.log(perim),
        "bnd_frac": np.asarray(c.bnd_len) / perim,
    }
    names = list(cols)
    return np.stack([cols[n] for n in names], axis=1), names


# ---------------------------------------------------------------------------
# Interface-dissipation features (per-EDGE target; Kapitza mean-field law)
# ---------------------------------------------------------------------------

# Cap for log((n̂·ĝ)²): the alignment can be arbitrarily small (edges parallel
# to the gradient); the cap bounds the feature below at ln(1e-12) ≈ −27.6.
ALIGN_EPS = 1e-12


def interface_theory_col(c: Cache) -> np.ndarray:
    """(E,) Kapitza mean-field bundle log b + log|g|² + log((n̂·ĝ)²).

    The mean-field law predicts the log interface dissipation with slope 1 in
    this column; a theory-constrained fit uses it with only a free offset."""
    _require_mesh_features(c)
    inp = np.asarray(c.inputs)
    ge = inp[:, 4:6][c.edge_rep_idx()]
    gn2 = (ge**2).sum(axis=1)
    nv = np.asarray(c.nvec, dtype=np.float64)
    ndg2 = ((nv * ge).sum(axis=1)) ** 2 / np.maximum(gn2, EPS)
    b = np.asarray(c.blen, dtype=np.float64)
    return np.log(b) + np.log(gn2) + np.log(ndg2 + ALIGN_EPS)


def interface_base_features(c: Cache, geo: Geometry) -> tuple[np.ndarray, list[str]]:
    """Per-edge feature columns for the interface target; cumulative groups
    are sliced by INTERFACE_GROUPS. All columns are symmetric under i↔j
    (undirected target). θ appears only in the misorientation group."""
    _require_mesh_features(c)
    eg = geo.eg
    i, j = eg[:, 0], eg[:, 1]
    inp = np.asarray(c.inputs)
    ge = inp[:, 4:6][c.edge_rep_idx()]
    gn2 = (ge**2).sum(axis=1)
    nv = np.asarray(c.nvec, dtype=np.float64)
    ndg2 = ((nv * ge).sum(axis=1)) ** 2 / np.maximum(gn2, EPS)

    th = np.asarray(c.theta)
    dth = th[i] - th[j]
    fold = np.minimum(np.abs(dth), np.pi - np.abs(dth))

    logA = geo.logA
    deg = geo.deg
    perim = np.asarray(c.perim, dtype=np.float64)
    logP = np.log(perim)
    bnd_frac = np.asarray(c.bnd_len, dtype=np.float64) / perim
    sqrtA = np.sqrt(geo.area)

    cols = {
        # mean field (Kapitza mean-field law)
        "log b": np.log(np.asarray(c.blen, dtype=np.float64)),
        "log|g|^2": np.log(gn2),
        "log(n.g)^2": np.log(ndg2 + ALIGN_EPS),
        # endpoint size
        "logA_i+logA_j": logA[i] + logA[j],
        "|dlogA|": np.abs(logA[i] - logA[j]),
        # misorientation
        "cos4dθ": np.cos(4 * dth),
        "fold(dθ)": fold,
        # endpoint context
        "deg_i+deg_j": deg[i] + deg[j],
        "|ddeg|": np.abs(deg[i] - deg[j]),
        "logP_i+logP_j": logP[i] + logP[j],
        "bndfrac_i+bndfrac_j": bnd_frac[i] + bnd_frac[j],
        "log nseg": np.log(np.asarray(c.nseg, dtype=np.float64)),
        "logL": np.log(geo.L),
        "log(min√A/L)": np.log(np.minimum(sqrtA[i], sqrtA[j]) / geo.L),
    }
    names = list(cols)
    return np.stack([cols[n] for n in names], axis=1), names


# Cumulative group slices for the interface features (end index into base cols)
INTERFACE_GROUPS = [
    ("mean-field", 3),
    ("+endpoint size", 5),
    ("+misorientation", 7),
    ("+endpoint context", 14),
]
