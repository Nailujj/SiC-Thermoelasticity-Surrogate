"""Features and verification gates for the 3D hexagonal (6H-SiC) dataset.

Feature builders: OLS ladder blocks (thermal, energy, interface), MPNN graph
features (`build_graph_features_3d`), e3nn typed features
(`build_e3nn_features_3d`) and the delta-learning OLS baseline.

Run as a script, the module checks the 3D cache against three gates:

  1. Slope gate: regressing energy on V·T·(exx+eyy+ezz) over all grains
     recovers −(2·β_a+β_c)/3, the orientation-averaged thermal stress
     coefficient. Reference ratio 0.9945.
  2. Orientation-uniformity gate: c Haar-uniform on the sphere — E[c_z] ≈ 0,
     E[c cᵀ] = I/3, c_z density flat, |c| = 1, and caxis.npy consistent with
     the transpose convention c = Rᵀẑ (recomputed here independently of
     data/3D/polydata3d.py::caxis_from_rotvec).
  3. Per-grain alignment gate: per-realization Pearson correlation of the
     energy density with the grain's single-crystal (Voigt) energy density.
     Reference +0.3239. Scrambled orientations give 0; the naive
     (non-transpose) c-axis convention must sit at least 0.10 below.

The stiffness law, material constants and the correlation helpers are imported
from poly.features.hexagonal. Only the strain assembly differs from the 2D
case: 2D assumes plane strain (ε_zz purely thermal), 3D carries all six
components.

Usage: python -m poly.features.threed [--cache data/3D/cache]
Exits nonzero on any miss. Pure CPU / numpy.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from .. import data3d as dataio
from .extended import ALIGN_EPS, EPS, Geometry
from .hexagonal import (ALPHA_PARA, ALPHA_PERP, BETA_A, BETA_C, C11, C12, C13, C33,
                  C44, K_A, K_C, caxis_from_rotvec, per_realization_corr,
                  scramble_within_realizations)

# Reference gate values and tolerances
REF_SLOPE = 0.9945            # tol ±0.02
REF_MEAN_CZ = -0.00066        # gate |E[c_z]| ≤ 1e-3
REF_CCT_DIAG = (0.33341, 0.33326, 0.33333)   # gate max|diag−1/3| ≤ 1e-3
CZ_DENSITY_BAND = (0.497, 0.503)             # 10 bins over [−1, 1]
REF_ALIGN = +0.3239           # tol ±0.004
ALIGN_SCRAMBLED_MAX = 0.003   # |corr| under within-realization scramble
ALIGN_CONVENTION_GAP = 0.10   # naive-convention corr must sit this far below


def voigt_energy_density(c: dataio.Cache3D, caxis: np.ndarray) -> np.ndarray:
    """(G,) single-crystal energy density u = ½(ε−αT):C:(ε−αT) under the
    realization's loading, per grain from its c-axis.

    The elastic strain carries all six applied components (no plane-strain
    assumption). `inputs` is in VOIGT ORDER (exx eyy ezz eyz exz exy) and the
    shear entries are TENSOR components ε_ij, not engineering γ_ij = 2ε_ij.
    """
    rep = c.rep_idx()
    inp = np.asarray(c.inputs)
    exx, eyy, ezz, eyz, exz, exy, T = (inp[:, i][rep] for i in range(7))
    cx, cy, cz = caxis[:, 0], caxis[:, 1], caxis[:, 2]
    da = (ALPHA_PARA - ALPHA_PERP) * T
    ap = ALPHA_PERP * T
    # elastic strain e = ε − α_lab·T,  α_lab = α⊥I + (α∥−α⊥)ccᵀ
    e_xx = exx - ap - da * cx * cx
    e_yy = eyy - ap - da * cy * cy
    e_zz = ezz - ap - da * cz * cz
    e_xy = exy - da * cx * cy
    e_xz = exz - da * cx * cz
    e_yz = eyz - da * cy * cz
    ecx = e_xx * cx + e_xy * cy + e_xz * cz
    ecy = e_xy * cx + e_yy * cy + e_yz * cz
    ecz = e_xz * cx + e_yz * cy + e_zz * cz
    e33 = ecx * cx + ecy * cy + ecz * cz          # axial normal strain
    ec2 = ecx**2 + ecy**2 + ecz**2
    tr = e_xx + e_yy + e_zz
    tr2 = e_xx**2 + e_yy**2 + e_zz**2 + 2 * (e_xy**2 + e_xz**2 + e_yz**2)
    tp = tr - e33                                 # trace of the ⊥c block
    s2 = ec2 - e33**2                             # axial shear e13²+e23²
    i2p = 0.5 * (tp**2 - tr2 + 2 * ec2 - e33**2)  # det of the ⊥c block
    return 0.5 * (C11 * tp**2 - 2 * (C11 - C12) * i2p + C33 * e33**2
                  + 2 * C13 * e33 * tp + 4 * C44 * s2)


# ---------------------------------------------------------------------------
# OLS ladder features. Every orientation feature is even in each grain's c
# (±c identified) and invariant under the joint O(3) action on geometry,
# loading and orientations: single-grain orientation state vs a direction v
# is the single invariant (c·v)² (transverse isotropy), pair state is
# (c_i·c_j)². Mirror-odd invariants (triple products) are null in a linear
# fit and stay out of the OLS ladders; they enter in the MPNN features.
# Boundary weights use the interface AREA (2D: boundary length).
# ---------------------------------------------------------------------------


class Geometry3D(Geometry):
    """3D counterpart of the shared Geometry helper. Reuses every aggregation
    method (node_sum/mean, neighbor_*, edge_min, area_rank) — they only touch
    self.c.G, self.eg, self.degc and self.area/rep/node_off/ng — and rebuilds
    the per-edge quantities from the 3D arrays. `area`/`logA`/`relA` are bound
    to the grain VOLUME so the inherited helpers (incl. area_rank) act on the
    3D size variable; `vol`/`logV`/`relV` are the honest aliases."""

    def __init__(self, c: dataio.Cache3D):  # does not call Geometry.__init__
        self.c = c
        self.eg = eg = c.edges_global()
        xyz = np.asarray(c.xyz)
        d = xyz[eg[:, 1]] - xyz[eg[:, 0]]
        self.L = L = np.sqrt((d**2).sum(axis=1))
        self.u = d / L[:, None]                      # (E,3), sign arbitrary

        self.deg = c.degree().astype(np.float64)
        self.degc = np.maximum(self.deg, 1.0)

        inp = np.asarray(c.inputs)
        g = inp[:, 7:10]
        gn = np.sqrt((g**2).sum(axis=1))
        self.ghat = g / np.maximum(gn, EPS)[:, None]  # (Nr,3)
        self.ug = (self.u * self.ghat[c.edge_rep_idx()]).sum(axis=1)

        self.rep = c.rep_idx()
        self.node_off = np.asarray(c.node_offsets[:-1])
        self.ng = np.asarray(c.ngrains, dtype=np.int64)

        vol = np.asarray(c.vol, dtype=np.float64)
        self.vol = self.area = vol
        self.logV = self.logA = np.log(vol)
        mean_vol = np.add.reduceat(vol, self.node_off) / self.ng
        self.relV = self.relA = vol / mean_vol[self.rep]

    def ghat_grain(self) -> np.ndarray:
        """(G,3) unit thermal gradient broadcast to grains."""
        return self.ghat[self.rep]


def _require_mesh_features_3d(c: dataio.Cache3D) -> None:
    fails = dataio.verify_mesh_features_3d(c)
    if fails:
        raise RuntimeError("3D mesh-derived cache arrays: " + "; ".join(fails))


def thermal_orientation_cols_3d(c: dataio.Cache3D,
                                geo: Geometry3D) -> tuple[np.ndarray, list[str]]:
    """[log k_gg, (c·ĝ)²] — k_gg = ĝ·k·ĝ = k_a + (k_c−k_a)(c·ĝ)² is the
    grain's exact conductivity along the applied gradient. The full-3D
    single-grain orientation state vs ĝ is the ONE invariant (c·ĝ)²; the two columns are its log-conductivity
    and raw forms."""
    cg2 = ((np.asarray(c.caxis) * geo.ghat_grain()).sum(axis=1)) ** 2
    cols = {"log k_gg": np.log(K_A + (K_C - K_A) * cg2), "(c.ĝ)^2": cg2}
    return np.stack(list(cols.values()), axis=1), list(cols)


def mis_edge_vals_3d(c: dataio.Cache3D, eg: np.ndarray) -> dict[str, np.ndarray]:
    """Per-edge misorientation invariants: cc2 = (c_i·c_j)² and
    dis = arccos|c_i·c_j| (c-axis disorientation angle). The 2D q2 (relative
    azimuth about ẑ) has no 3D analog — no distinguished lab axis."""
    cax = np.asarray(c.caxis)
    cdot = (cax[eg[:, 0]] * cax[eg[:, 1]]).sum(axis=1)
    return {"cc2": cdot**2,
            "dis": np.arccos(np.minimum(np.abs(cdot), 1.0))}


def thermal_mis_cols_3d(c: dataio.Cache3D,
                        geo: Geometry3D) -> tuple[np.ndarray, list[str]]:
    """Node aggregates of neighbour orientation contrast for the thermal
    ladder: mean/area-weighted (c_i·c_j)², mean disorientation angle, mean
    |Δ(c·ĝ)²| (conductivity contrast along ĝ)."""
    _require_mesh_features_3d(c)
    ev = mis_edge_vals_3d(c, geo.eg)
    a = np.asarray(c.iface_area, dtype=np.float64)
    sum_a = geo.node_sum(a)
    cg2 = ((np.asarray(c.caxis) * geo.ghat_grain()).sum(axis=1)) ** 2
    dcg2 = np.abs(cg2[geo.eg[:, 0]] - cg2[geo.eg[:, 1]])
    cols = {
        "mean_cc2": geo.node_mean(ev["cc2"]),
        "aW_cc2": geo.node_sum(a * ev["cc2"]) / np.maximum(sum_a, EPS),
        "mean_dis": geo.node_mean(ev["dis"]),
        "mean_dcg2": geo.node_mean(dcg2),
    }
    return np.stack(list(cols.values()), axis=1), list(cols)


def thermal_orientation_aggregates_3d(c: dataio.Cache3D,
                                      geo: Geometry3D) -> tuple[np.ndarray, list[str]]:
    """Neighbourhood aggregates of the orientation channel."""
    _require_mesh_features_3d(c)
    X, _ = thermal_orientation_cols_3d(c, geo)
    log_kgg, cg2 = X[:, 0], X[:, 1]
    a = np.asarray(c.iface_area, dtype=np.float64)
    dcg2 = np.abs(cg2[geo.eg[:, 0]] - cg2[geo.eg[:, 1]])
    cols = {
        "nbr_mean_log_kgg": geo.neighbor_mean(log_kgg),
        "nbr_std_log_kgg": geo.neighbor_std(log_kgg),
        "aW_dcg2": geo.node_sum(a * dcg2) / np.maximum(geo.node_sum(a), EPS),
    }
    return np.stack(list(cols.values()), axis=1), list(cols)


def dissip_geo_features_3d(c: dataio.Cache3D,
                           geo: Geometry3D) -> tuple[np.ndarray, list[str]]:
    """The θ/c-free geometric dissipation block — the cubic 30-col base
    (poly/features/extended.py::dissip_base_features) minus its cubic-θ
    `mis` column, dimension-substituted: A→V (volume), b→a (interface
    area), P→S (surface area), bnd_len→bnd_area, 2-vectors→3-vectors.
    29 columns; the ladder inserts the orientation/misorientation blocks
    after column 5 (cumulative groups are defined by the ladder script)."""
    _require_mesh_features_3d(c)
    inp = np.asarray(c.inputs)
    rep = geo.rep
    logV = geo.logV
    log_g2 = np.log((inp[:, 7:10] ** 2).sum(axis=1))[rep]
    logN = np.log(geo.ng.astype(np.float64))[rep]

    abs_ug = np.abs(geo.ug)
    nbr_logV = {
        "min": geo.neighbor_min(logV),
        "max": geo.neighbor_max(logV),
        "std": geo.neighbor_std(logV),
    }

    a = np.asarray(c.iface_area, dtype=np.float64)
    surf = np.asarray(c.surf, dtype=np.float64)
    abs_ng = np.abs((np.asarray(c.nvec, dtype=np.float64)
                     * geo.ghat[c.edge_rep_idx()]).sum(axis=1))
    sum_a = geo.node_sum(a)
    sum_a_ug = geo.node_sum(a * abs_ug)

    cols = {
        # mean-field + size/context
        "logV": logV,
        "log|g|^2": log_g2,
        "logN": logN,
        "degree": geo.deg,
        "relV": geo.relV,
        # alignment family
        "sum|u.g|": geo.node_sum(abs_ug),
        "sum(u.g)^2": geo.node_sum(geo.ug**2),
        # centroid-distance perimeter / flux proxies
        "log_perim": np.log(geo.node_sum(geo.L) + EPS),
        "log_flux": np.log(geo.node_sum(geo.L * abs_ug) + EPS),
        # neighbour size stats
        "nbr_logV_min": nbr_logV["min"],
        "nbr_logV_max": nbr_logV["max"],
        "nbr_logV_std": nbr_logV["std"],
        "rank": geo.area_rank(),
        "log_sum_nbrV": np.log(geo.neighbor_sum(geo.vol) + EPS),
        # centroid-distance stats
        "log_deg": np.log(geo.degc),
        "log_meanL": np.log(geo.node_mean(geo.L) + EPS),
        "log_minL": np.log(geo.edge_min(geo.L) + EPS),
        # boundary geometry (mesh-derived)
        "log Σa": np.log(sum_a + EPS),
        "log mean a": np.log(geo.node_mean(a) + EPS),
        "log min a": np.log(geo.edge_min(a) + EPS),
        "log Σa|u.g|": np.log(sum_a_ug + EPS),
        "log Σa/ΣL": np.log(sum_a + EPS) - np.log(geo.node_sum(geo.L) + EPS),
        "a-wt align": sum_a_ug / np.maximum(sum_a, EPS),
        "log Σa|n.g|": np.log(geo.node_sum(a * abs_ng) + EPS),
        "log S": np.log(surf),
        "bnd_frac": np.asarray(c.bnd_area) / surf,
        # 2-hop context + alignment mean
        "nbr_mean_deg": geo.neighbor_mean(geo.deg),
        "nbr_mean_relV": geo.neighbor_mean(geo.relV),
        "mean|u.g|": geo.node_mean(abs_ug),
    }
    names = list(cols)
    return np.stack([cols[n] for n in names], axis=1), names


# ---------------------------------------------------------------------------
# Energy ladder
# ---------------------------------------------------------------------------

_STRAIN_NAMES = ("exx", "eyy", "ezz", "eyz", "exz", "exy")


def _strain_channels_3d(c: dataio.Cache3D) -> dict[str, np.ndarray]:
    """Per-grain loading channels. Voigt ORDER, tensor shear components."""
    rep = c.rep_idx()
    inp = np.asarray(c.inputs)
    v = {n: inp[:, i][rep] for i, n in enumerate(_STRAIN_NAMES)}
    v["T"] = inp[:, 6][rep]
    v["tr"] = v["exx"] + v["eyy"] + v["ezz"]
    v["mag2"] = (v["exx"] ** 2 + v["eyy"] ** 2 + v["ezz"] ** 2
                 + 2 * (v["eyz"] ** 2 + v["exz"] ** 2 + v["exy"] ** 2))
    return v


def energy_features_meanfield_3d(c: dataio.Cache3D) -> tuple[np.ndarray, list[str]]:
    """[V·T·tr(ε), V·|ε|²] — the θ-free cross-dataset anchor (2D: A·)."""
    v = _strain_channels_3d(c)
    vol = np.asarray(c.vol, dtype=np.float64)
    return (np.stack([vol * v["T"] * v["tr"], vol * v["mag2"]], axis=1),
            ["V·T·tr(ε)", "V·|ε|²"])


def energy_features_quadratic_3d(c: dataio.Cache3D) -> tuple[np.ndarray, list[str]]:
    """V × full quadratic in (6 strain components, T): V, V·lin(7),
    V·quad(28) = 36 columns (2D analog: 15)."""
    v = _strain_channels_3d(c)
    vol = np.asarray(c.vol, dtype=np.float64)
    keys = list(_STRAIN_NAMES) + ["T"]
    cols, names = [vol], ["V"]
    for n in keys:
        cols.append(vol * v[n])
        names.append(f"V·{n}")
    for i, n1 in enumerate(keys):
        for n2 in keys[i:]:
            cols.append(vol * v[n1] * v[n2])
            names.append(f"V·{n1}·{n2}")
    return np.stack(cols, axis=1), names


def _c_strain_contractions(c: dataio.Cache3D) -> tuple[np.ndarray, np.ndarray]:
    """(cεc, cε²c) per grain — the two invariant contractions of the APPLIED
    strain with the c-axis (transverse isotropy: with tr ε, tr ε², tr ε³
    they exhaust the joint invariants that are quadratic in ε)."""
    v = _strain_channels_3d(c)
    cax = np.asarray(c.caxis)
    cx, cy, cz = cax[:, 0], cax[:, 1], cax[:, 2]
    ecx = v["exx"] * cx + v["exy"] * cy + v["exz"] * cz
    ecy = v["exy"] * cx + v["eyy"] * cy + v["eyz"] * cz
    ecz = v["exz"] * cx + v["eyz"] * cy + v["ezz"] * cz
    cec = ecx * cx + ecy * cy + ecz * cz
    ce2c = ecx**2 + ecy**2 + ecz**2
    return cec, ce2c


def energy_orientation_cols_3d(c: dataio.Cache3D) -> tuple[np.ndarray, list[str]]:
    """V·u_voigt (exact single-crystal density — the physics anchor) plus the
    free invariant couplings of c with the applied loading: V·(cεc),
    V·T·(cεc), V·(cεc)², V·(cε²c), V·tr·(cεc). The 3D analog of the 2D
    harmonics block — same altitude (single-grain orientation × loading),
    written in contractions because 3D has no distinguished axis."""
    v = _strain_channels_3d(c)
    vol = np.asarray(c.vol, dtype=np.float64)
    cec, ce2c = _c_strain_contractions(c)
    cols = {
        "V·u_voigt": vol * voigt_energy_density(c, np.asarray(c.caxis)),
        "V·(cεc)": vol * cec,
        "V·T·(cεc)": vol * v["T"] * cec,
        "V·(cεc)²": vol * cec**2,
        "V·(cε²c)": vol * ce2c,
        "V·tr·(cεc)": vol * v["tr"] * cec,
    }
    return np.stack(list(cols.values()), axis=1), list(cols)


def energy_mis_base_3d(c: dataio.Cache3D,
                       geo: Geometry3D) -> tuple[np.ndarray, list[str]]:
    """Misorientation aggregates for the energy ladder (interacted with the
    loading channels by the ladder script)."""
    _require_mesh_features_3d(c)
    ev = mis_edge_vals_3d(c, geo.eg)
    a = np.asarray(c.iface_area, dtype=np.float64)
    sum_a = np.maximum(geo.node_sum(a), EPS)
    cols = {
        "mean_cc2": geo.node_mean(ev["cc2"]),
        "aW_cc2": geo.node_sum(a * ev["cc2"]) / sum_a,
        "mean_dis": geo.node_mean(ev["dis"]),
        "aW_dis": geo.node_sum(a * ev["dis"]) / sum_a,
    }
    return np.stack(list(cols.values()), axis=1), list(cols)


def energy_geometric_gfeats_3d(c: dataio.Cache3D,
                               geo: Geometry3D) -> tuple[np.ndarray, list[str]]:
    """c-free geometric neighbourhood features (cubic list, V for A)."""
    logV = geo.logV
    cols = {
        "log_deg": np.log(geo.degc),
        "relV": geo.relV,
        "rank": geo.area_rank(),
        "logN": np.log(geo.ng.astype(np.float64))[geo.rep],
        "nbr_logV_min": geo.neighbor_min(logV),
        "nbr_logV_max": geo.neighbor_max(logV),
        "nbr_logV_std": geo.neighbor_std(logV),
        "log_meanL": np.log(geo.node_mean(geo.L) + EPS),
        "log_minL": np.log(geo.edge_min(geo.L) + EPS),
        "log_perim": np.log(geo.node_sum(geo.L) + EPS),
        "nbr_mean_deg": geo.neighbor_mean(geo.deg),
        "nbr_mean_relV": geo.neighbor_mean(geo.relV),
    }
    names = list(cols)
    return np.stack([cols[n] for n in names], axis=1), names


def energy_boundary_gfeats_3d(c: dataio.Cache3D,
                              geo: Geometry3D) -> tuple[np.ndarray, list[str]]:
    """c-free boundary-geometry features (cubic list, areas for lengths)."""
    _require_mesh_features_3d(c)
    a = np.asarray(c.iface_area, dtype=np.float64)
    surf = np.asarray(c.surf, dtype=np.float64)
    sum_a = geo.node_sum(a)
    cols = {
        "log Σa": np.log(sum_a + EPS),
        "log mean a": np.log(geo.node_mean(a) + EPS),
        "log min a": np.log(geo.edge_min(a) + EPS),
        "log Σa/ΣL": np.log(sum_a + EPS) - np.log(geo.node_sum(geo.L) + EPS),
        "log S": np.log(surf),
        "bnd_frac": np.asarray(c.bnd_area) / surf,
    }
    names = list(cols)
    return np.stack([cols[n] for n in names], axis=1), names


# ---------------------------------------------------------------------------
# Interface ladder (per-edge target)
# ---------------------------------------------------------------------------

def interface_theory_col_3d(c: dataio.Cache3D) -> np.ndarray:
    """(E,) the Kapitza mean-field bundle log a + log|g|² + log((n̂·ĝ)²) —
    the 2D Kapitza mean-field law (poly/features/extended.py) with interface
    AREA for length; the theory ladder row fits only an offset on top."""
    _require_mesh_features_3d(c)
    inp = np.asarray(c.inputs)
    ge = inp[:, 7:10][c.edge_rep_idx()]
    gn2 = (ge**2).sum(axis=1)
    nv = np.asarray(c.nvec, dtype=np.float64)
    ndg2 = ((nv * ge).sum(axis=1)) ** 2 / np.maximum(gn2, EPS)
    a = np.asarray(c.iface_area, dtype=np.float64)
    return np.log(a) + np.log(gn2) + np.log(ndg2 + ALIGN_EPS)


def interface_base_features_3d(c: dataio.Cache3D,
                               geo: Geometry3D) -> tuple[np.ndarray, list[str]]:
    """Per-edge columns, cumulative groups sliced by INTERFACE_GROUPS_3D.
    All columns symmetric under i↔j. Orientation: endpoint conductivity along
    the interface normal k_nn = k_a + (k_c−k_a)(c·n̂)² (log-sum + contrast);
    misorientation: (c_i·c_j)² and the disorientation angle."""
    _require_mesh_features_3d(c)
    eg = geo.eg
    i, j = eg[:, 0], eg[:, 1]
    inp = np.asarray(c.inputs)
    ge = inp[:, 7:10][c.edge_rep_idx()]
    gn2 = (ge**2).sum(axis=1)
    nv = np.asarray(c.nvec, dtype=np.float64)
    ndg2 = ((nv * ge).sum(axis=1)) ** 2 / np.maximum(gn2, EPS)

    cax = np.asarray(c.caxis)
    cn2_i = ((cax[i] * nv).sum(axis=1)) ** 2
    cn2_j = ((cax[j] * nv).sum(axis=1)) ** 2
    ev = mis_edge_vals_3d(c, eg)

    logV = geo.logV
    deg = geo.deg
    surf = np.asarray(c.surf, dtype=np.float64)
    logS = np.log(surf)
    bnd_frac = np.asarray(c.bnd_area, dtype=np.float64) / surf
    cbrtV = np.cbrt(geo.vol)

    cols = {
        # mean field
        "log a": np.log(np.asarray(c.iface_area, dtype=np.float64)),
        "log|g|^2": np.log(gn2),
        "log(n.g)^2": np.log(ndg2 + ALIGN_EPS),
        # endpoint size
        "logV_i+logV_j": logV[i] + logV[j],
        "|dlogV|": np.abs(logV[i] - logV[j]),
        # orientation
        "log knn_i+log knn_j": (np.log(K_A + (K_C - K_A) * cn2_i)
                                + np.log(K_A + (K_C - K_A) * cn2_j)),
        "|Δ(c.n̂)²|": np.abs(cn2_i - cn2_j),
        # misorientation
        "cc2": ev["cc2"],
        "dis": ev["dis"],
        # endpoint context
        "deg_i+deg_j": deg[i] + deg[j],
        "|ddeg|": np.abs(deg[i] - deg[j]),
        "logS_i+logS_j": logS[i] + logS[j],
        "bndfrac_i+bndfrac_j": bnd_frac[i] + bnd_frac[j],
        "log nfacet": np.log(np.asarray(c.nfacet, dtype=np.float64)),
        "logL": np.log(geo.L),
        "log(min∛V/L)": np.log(np.minimum(cbrtV[i], cbrtV[j]) / geo.L),
    }
    names = list(cols)
    return np.stack([cols[n] for n in names], axis=1), names


# Cumulative group slices for the interface ladder (indices into base cols)
INTERFACE_GROUPS_3D = [
    ("mean-field", 3),
    ("+endpoint size", 5),
    ("+orientation", 7),
    ("+misorientation", 9),
    ("+endpoint context", 16),
]


# ---------------------------------------------------------------------------
# MPNN graph features
#
# Three arms per target. LAB arms carry raw lab components (vectors as x,y,z;
# orientation as the six unique entries of M = ccᵀ — complete for ±c).
# INVARIANT arms carry the complete Gram set: pairwise dot products of the
# edge's vectors plus the projections of M_i, M_j onto the edge frame —
# thermal frame (ĝ, û, n̂) with the chirality pseudoscalar det[û, n̂, ĝ];
# energy frame (û, n̂, ŵ = û×n̂) with strain entering through contractions.
# A set of vectors is determined up to O(3) by its Gram matrix, so given a
# non-degenerate frame the invariant arm is information-matched with the lab
# arm at the edge level (frame Gram + M-projections reconstruct M to float
# precision; checked by scripts/stage2_gates_3d.py).
#
# i↔j convention (poly/train.py Batcher): edge columns must be symmetric or
# antisymmetric; û → −û, n̂ → −n̂, M_i ↔ M_j (S = Mi+Mj even, D = Mj−Mi odd),
# ŵ = û×n̂ EVEN. Mirror convention (audit reflection diag(1,1,−1)): every dot
# product is even; the only odd columns are z-components (lab arms) and the
# pseudoscalars det[û,n̂,ĝ] / odd-ŵ-count projections (invariant arms).
# ---------------------------------------------------------------------------


def _m_projections(ci, cj, frames: list[tuple[str, np.ndarray]]):
    """Symmetrized projections of M_i = c_i c_iᵀ, M_j onto an edge frame.

    v·M·w = (c·v)(c·w), so only dot products are needed. Returns
    (cols, names, sign, mirror) for S = M_i+M_j and D = M_j−M_i over all
    frame pairs (v, w), v ≤ w. `frames` entries are (name, (E,3) vectors)
    with per-vector i↔j parity `usign` and mirror parity `umir` appended:
    frames = [(name, vec, usign, umir), ...]."""
    dots_i = {n: (ci * v).sum(axis=1) for n, v, _, _ in frames}
    dots_j = {n: (cj * v).sum(axis=1) for n, v, _, _ in frames}
    sgn = {n: s for n, _, s, _ in frames}
    mir = {n: m for n, _, _, m in frames}
    cols, names, signs, mirrors = [], [], [], []
    keys = [n for n, _, _, _ in frames]
    for a in range(len(keys)):
        for b in range(a, len(keys)):
            va, vb = keys[a], keys[b]
            pi = dots_i[va] * dots_i[vb]
            pj = dots_j[va] * dots_j[vb]
            vec_sign = sgn[va] * sgn[vb]
            vec_mir = mir[va] * mir[vb]
            cols += [pi + pj, pj - pi]
            names += [f"{va}S{vb}", f"{va}D{vb}"]
            signs += [vec_sign, -vec_sign]     # S even, D odd under i↔j
            mirrors += [vec_mir, vec_mir]
    return cols, names, signs, mirrors


def _is_orientation_col_3d(name: str) -> bool:
    """True for every column that carries crystal orientation: the M = ccᵀ
    lab components, the single-grain invariants, the misorientation
    invariant, and the frame projections of M (`{v}S{w}` / `{v}D{w}`)."""
    if name in {"cxx", "cyy", "czz", "cxy", "cxz", "cyz", "log k_gg",
                "(c·ĝ)²", "cεc", "cε²c", "(ci·cj)²"}:
        return True
    return (len(name) == 3 and name[1] in "SD"
            and name[0] in "gunw" and name[2] in "gunw")


def build_graph_features_3d(c: dataio.Cache3D, target: str,
                            canonical: bool = False, labframe: bool = False,
                            ablate_orientation: bool = False):
    """Raw (unstandardized, float64) MPNN input features for `target` on the
    3D dataset — the counterpart of poly/train.py::build_graph_features,
    same return contract (node_raw, glob_raw, edge_raw, edge_sign,
    mirror_sign, deg, names).

    Thermal targets (dissip, edge_dissip): the INVARIANT gradient-anchored
    Gram set is the default; `labframe` switches to raw lab components.
    Energy: the LAB set is the default; `canonical` switches to the
    strain-contraction invariant set. Orientation is a legal input for ALL
    3D targets (anisotropic conduction). `ablate_orientation` drops every
    orientation-carrying column BY NAME (`_is_orientation_col_3d`) — a pure
    orientation test regardless of arm or column order."""
    _require_mesh_features_3d(c)
    geo = Geometry3D(c)
    rep, erep = geo.rep, c.edge_rep_idx()
    i, j = geo.eg[:, 0], geo.eg[:, 1]
    inp = np.asarray(c.inputs)

    logV = geo.logV
    logN = np.log(geo.ng.astype(np.float64))[rep]
    deg = geo.deg
    surf = np.asarray(c.surf, dtype=np.float64)
    logS = np.log(surf)
    bnd_frac = np.asarray(c.bnd_area, dtype=np.float64) / surf
    log_a = np.log(np.asarray(c.iface_area, dtype=np.float64))
    logL = np.log(geo.L)
    cbrtV = np.cbrt(geo.vol)
    log_ratio = np.log(np.minimum(cbrtV[i], cbrtV[j]) / geo.L)
    dlogV = logV[j] - logV[i]

    cax = np.asarray(c.caxis)
    ci, cj = cax[i], cax[j]
    cc2 = ((ci * cj).sum(axis=1)) ** 2
    nvec = np.asarray(c.nvec, dtype=np.float64)
    u = geo.u

    base_node = [logV, geo.relV, deg, logN, logS, bnd_frac]
    base_node_names = ["logV", "relV", "degree", "logN", "logS", "bnd_frac"]

    if target in ("dissip", "edge_dissip"):
        g = inp[:, 7:10]
        gn2 = (g**2).sum(axis=1)
        ghat_r = g / np.maximum(np.sqrt(gn2), EPS)[:, None]
        ghat_e = ghat_r[erep]
        ghat_n = ghat_r[rep]
        if labframe:
            # LAB-FRAME arm: raw components + M = ccᵀ on nodes (complete
            # for ±c); globals keep log|g|² beside the raw g, as in 2D.
            cxx, cyy, czz = cax[:, 0] ** 2, cax[:, 1] ** 2, cax[:, 2] ** 2
            cxy = cax[:, 0] * cax[:, 1]
            cxz = cax[:, 0] * cax[:, 2]
            cyz = cax[:, 1] * cax[:, 2]
            node_raw = np.stack(base_node + [cxx, cyy, czz, cxy, cxz, cyz],
                                axis=1)
            node_names = base_node_names + ["cxx", "cyy", "czz", "cxy",
                                            "cxz", "cyz"]
            node_mirror = np.array([1] * 6 + [1, 1, 1, 1, -1, -1],
                                   dtype=np.float32)
            glob_raw = np.stack([g[:, 0], g[:, 1], g[:, 2], np.log(gn2)],
                                axis=1)
            glob_names = ["gx", "gy", "gz", "log|g|^2"]
            glob_mirror = np.array([1, 1, -1, 1], dtype=np.float32)
            edge_raw = np.stack(
                [u[:, 0], u[:, 1], u[:, 2], logL, log_ratio, dlogV, log_a,
                 nvec[:, 0], nvec[:, 1], nvec[:, 2], cc2], axis=1)
            edge_names = ["ux", "uy", "uz", "logL", "log(min∛V/L)", "ΔlogV",
                          "loga", "nx", "ny", "nz", "(ci·cj)²"]
            edge_sign = np.array([-1, -1, -1, 1, 1, -1, 1, -1, -1, -1, 1],
                                 dtype=np.float32)
            edge_mirror = np.array([1, 1, -1, 1, 1, 1, 1, 1, 1, -1, 1],
                                   dtype=np.float32)
        else:
            # INVARIANT gradient-anchored set. Node-level: (c·ĝ)² is the ONE
            # single-grain invariant vs ĝ; the rest of M flows through the
            # edge projections. det[û,n̂,ĝ] is the chirality pseudoscalar —
            # the single mirror-odd column.
            cg2 = ((cax * ghat_n).sum(axis=1)) ** 2
            node_raw = np.stack(
                base_node + [np.log(K_A + (K_C - K_A) * cg2), cg2], axis=1)
            node_names = base_node_names + ["log k_gg", "(c·ĝ)²"]
            node_mirror = np.ones(8, dtype=np.float32)
            glob_raw = np.log(gn2)[:, None]
            glob_names = ["log|g|^2"]
            glob_mirror = np.ones(1, dtype=np.float32)

            ug = (u * ghat_e).sum(axis=1)
            ng_ = (nvec * ghat_e).sum(axis=1)
            un = (u * nvec).sum(axis=1)
            det = (u * np.cross(nvec, ghat_e)).sum(axis=1)
            frames = [("g", ghat_e, 1.0, 1.0), ("u", u, -1.0, 1.0),
                      ("n", nvec, -1.0, 1.0)]
            pc, pn, ps, pm = _m_projections(ci, cj, frames)
            edge_raw = np.stack(
                [logL, log_ratio, dlogV, log_a, ug, ng_, un, det] + pc
                + [cc2], axis=1)
            edge_names = (["logL", "log(min∛V/L)", "ΔlogV", "loga", "û·ĝ",
                           "n̂·ĝ", "û·n̂", "det[û,n̂,ĝ]"] + pn + ["(ci·cj)²"])
            edge_sign = np.array([1, 1, -1, 1, -1, -1, 1, 1] + ps + [1],
                                 dtype=np.float32)
            edge_mirror = np.array([1, 1, 1, 1, 1, 1, 1, -1] + pm + [1],
                                   dtype=np.float32)
    elif target == "energy":
        if labframe:
            raise ValueError("labframe is thermal-only (the energy default "
                             "already is the lab frame)")
        v = _strain_channels_3d(c)
        tr_r = np.asarray(c.inputs)[:, 0:3].sum(axis=1)
        mag2_r = ((inp[:, 0:3] ** 2).sum(axis=1)
                  + 2 * (inp[:, 3:6] ** 2).sum(axis=1))
        T_r = inp[:, 6]
        if canonical:
            # INVARIANT strain-contraction set. Node: (cεc, cε²c) are the
            # complete joint invariants of ±c with ε. Edge frame (û, n̂,
            # ŵ = û×n̂): ε projections + M projections; ŵ is even under i↔j
            # and mirror-odd, so odd-ŵ-count columns carry the chirality.
            cec, ce2c = _c_strain_contractions(c)
            node_raw = np.stack(
                [logV, geo.relV, deg, cec, ce2c, logS, bnd_frac], axis=1)
            node_names = ["logV", "relV", "degree", "cεc", "cε²c", "logS",
                          "bnd_frac"]
            node_mirror = np.ones(7, dtype=np.float32)
            tr2_r = (mag2_r)  # tr(ε²) for tensor shear = |ε|²
            e3 = np.empty((c.Nr, 3, 3))
            for k, (a, b) in enumerate(((0, 0), (1, 1), (2, 2), (1, 2),
                                        (0, 2), (0, 1))):
                e3[:, a, b] = e3[:, b, a] = inp[:, k]
            tr3_r = np.einsum("nij,njk,nki->n", e3, e3, e3)
            glob_raw = np.stack([tr_r, tr2_r, tr3_r, T_r], axis=1)
            glob_names = ["tr(ε)", "tr(ε²)", "tr(ε³)", "T"]
            glob_mirror = np.ones(4, dtype=np.float32)

            w = np.cross(u, nvec)
            eps_e = e3[erep]
            def _vev(a, b):
                return np.einsum("ni,nij,nj->n", a, eps_e, b)
            un = (u * nvec).sum(axis=1)
            frames = [("u", u, -1.0, 1.0), ("n", nvec, -1.0, 1.0),
                      ("w", w, 1.0, -1.0)]
            pc, pn, ps, pm = _m_projections(ci, cj, frames)
            edge_raw = np.stack(
                [logL, dlogV, log_a,
                 _vev(u, u), _vev(nvec, nvec), _vev(w, w),
                 _vev(u, nvec), _vev(u, w), _vev(nvec, w)]
                + pc + [cc2, un], axis=1)
            edge_names = (["logL", "ΔlogV", "loga", "uεu", "nεn", "wεw",
                           "uεn", "uεw", "nεw"] + pn + ["(ci·cj)²", "û·n̂"])
            edge_sign = np.array(
                [1, -1, 1, 1, 1, 1, 1, -1, -1] + ps + [1, 1],
                dtype=np.float32)
            edge_mirror = np.array(
                [1, 1, 1, 1, 1, 1, 1, -1, -1] + pm + [1, 1],
                dtype=np.float32)
        else:
            # LAB-FRAME default: raw Voigt strain + M = ccᵀ on nodes.
            cxx, cyy, czz = cax[:, 0] ** 2, cax[:, 1] ** 2, cax[:, 2] ** 2
            cxy = cax[:, 0] * cax[:, 1]
            cxz = cax[:, 0] * cax[:, 2]
            cyz = cax[:, 1] * cax[:, 2]
            node_raw = np.stack(
                [logV, geo.relV, deg, cxx, cyy, czz, cxy, cxz, cyz, logS,
                 bnd_frac], axis=1)
            node_names = ["logV", "relV", "degree", "cxx", "cyy", "czz",
                          "cxy", "cxz", "cyz", "logS", "bnd_frac"]
            node_mirror = np.array([1, 1, 1, 1, 1, 1, 1, -1, -1, 1, 1],
                                   dtype=np.float32)
            devmag = np.sqrt(np.maximum(mag2_r - tr_r**2 / 3.0, 0.0))
            glob_raw = np.stack([inp[:, 0], inp[:, 1], inp[:, 2], inp[:, 3],
                                 inp[:, 4], inp[:, 5], T_r, tr_r, devmag],
                                axis=1)
            glob_names = ["exx", "eyy", "ezz", "eyz", "exz", "exy", "T",
                          "tr(ε)", "|dev|"]
            glob_mirror = np.array([1, 1, 1, -1, -1, 1, 1, 1, 1],
                                   dtype=np.float32)
            edge_raw = np.stack(
                [logL, u[:, 0], u[:, 1], u[:, 2], dlogV, cc2, log_a,
                 nvec[:, 0], nvec[:, 1], nvec[:, 2]], axis=1)
            edge_names = ["logL", "ux", "uy", "uz", "ΔlogV", "(ci·cj)²",
                          "loga", "nx", "ny", "nz"]
            edge_sign = np.array([1, -1, -1, -1, -1, 1, 1, -1, -1, -1],
                                 dtype=np.float32)
            edge_mirror = np.array([1, 1, 1, -1, 1, 1, 1, 1, 1, -1],
                                   dtype=np.float32)
    else:
        raise ValueError(target)

    if ablate_orientation:
        nkeep = [k for k, n in enumerate(node_names)
                 if not _is_orientation_col_3d(n)]
        ekeep = [k for k, n in enumerate(edge_names)
                 if not _is_orientation_col_3d(n)]
        node_raw = node_raw[:, nkeep]
        node_names = [node_names[k] for k in nkeep]
        node_mirror = node_mirror[nkeep]
        edge_raw = edge_raw[:, ekeep]
        edge_names = [edge_names[k] for k in ekeep]
        edge_sign = edge_sign[ekeep]
        edge_mirror = edge_mirror[ekeep]

    return {
        "target": target,
        "ablate_orientation": ablate_orientation,
        "ablate_boundary": False,
        "canonical": canonical,
        "labframe": labframe,
        "dataset": "3d",
        "node_raw": node_raw,
        "glob_raw": glob_raw,
        "edge_raw": edge_raw,
        "edge_sign": edge_sign,
        "mirror_sign": {"node": node_mirror, "glob": glob_mirror,
                        "edge": edge_mirror},
        "deg": deg,
        "names": {"node": node_names, "glob": glob_names,
                  "edge": edge_names},
    }


# ---------------------------------------------------------------------------
# e3nn typed features. Same return contract as build_graph_features_3d plus:
#   irrep_blocks: {"node"/"glob"/"edge": [(start, stop, l), ...]} — the l>0
#     component ranges; prepare_graph_data scales each block by ONE shared
#     std and never centres it (per-component stats would break equivariance);
#   layout: constructor metadata for poly/models/e3nn_v3.py (scalar counts
#     and the irreps string of each typed tail).
# Spherical harmonics/CartesianTensor constants are generated under a
# float64 default: float32 constants break equivariance at the ~1e-7 level.
# Mirror signs: under the audit reflection diag(1,1,−1) a real-SH component
# of irrep (l, p) with natural parity p = (−1)^l flips by (−1)^(l+m)
# (diag(1,1,−1) = inversion ∘ R_z(π)); edge reversal flips whole blocks by
# (−1)^l (Y_l(−v) = (−1)^l Y_l(v)).
# ---------------------------------------------------------------------------

def _sh_np(l: int, v: np.ndarray, normalize: bool) -> np.ndarray:
    import torch
    from e3nn import o3

    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        out = o3.spherical_harmonics(
            l, torch.from_numpy(np.ascontiguousarray(v)),
            normalize=normalize, normalization="component").numpy()
    finally:
        torch.set_default_dtype(prev)
    return out


def _mirror_sign_l(l: int) -> list[float]:
    return [(-1.0) ** (l + m) for m in range(-l, l + 1)]


def build_e3nn_features_3d(c: dataio.Cache3D, target: str):
    """Typed inputs for the equivariant e3nn trunk (poly/models/e3nn_v3.py):
    scalars information-matched with the MPNN arms; orientation as
    Y₂(c)⊕Y₄(c) (±c and transverse isotropy — never the raw rotation
    vector); loading typed (thermal 1o gradient, energy 2e deviator);
    edges as Y₁,Y₂ of û AND n̂ plus the scalar block for the radial MLP."""
    _require_mesh_features_3d(c)
    geo = Geometry3D(c)
    rep = geo.rep
    inp = np.asarray(c.inputs)
    i, j = geo.eg[:, 0], geo.eg[:, 1]

    logV = geo.logV
    logN = np.log(geo.ng.astype(np.float64))[rep]
    surf = np.asarray(c.surf, dtype=np.float64)
    bnd_frac = np.asarray(c.bnd_area, dtype=np.float64) / surf
    node_scalars = [logV, geo.relV, geo.deg, np.log(surf), bnd_frac]
    node_scalar_names = ["logV", "relV", "degree", "logS", "bnd_frac"]
    if target in ("dissip", "edge_dissip"):
        node_scalars.insert(3, logN)
        node_scalar_names.insert(3, "logN")

    cax = np.asarray(c.caxis)
    y2c, y4c = _sh_np(2, cax, True), _sh_np(4, cax, True)
    ns = len(node_scalars)
    node_raw = np.concatenate([np.stack(node_scalars, axis=1), y2c, y4c], axis=1)
    node_names = (node_scalar_names + [f"Y2(c)_{m}" for m in range(-2, 3)]
                  + [f"Y4(c)_{m}" for m in range(-4, 5)])
    node_mirror = np.array([1.0] * ns + _mirror_sign_l(2) + _mirror_sign_l(4),
                           dtype=np.float32)
    node_blocks = [(ns, ns + 5, 2), (ns + 5, ns + 14, 4)]

    if target in ("dissip", "edge_dissip"):
        g = inp[:, 7:10]
        gn2 = (g**2).sum(axis=1)
        glob_raw = np.concatenate([np.log(gn2)[:, None],
                                   _sh_np(1, g, False)], axis=1)
        glob_names = ["log|g|^2", "Y1(g)_-1", "Y1(g)_0", "Y1(g)_1"]
        glob_mirror = np.array([1.0] + _mirror_sign_l(1), dtype=np.float32)
        glob_blocks = [(1, 4, 1)]
        gs, glob_irreps = 1, "1x1o"
    elif target == "energy":
        import torch
        from e3nn import io

        e3 = np.empty((c.Nr, 3, 3))
        for k, (a, b) in enumerate(((0, 0), (1, 1), (2, 2), (1, 2),
                                    (0, 2), (0, 1))):
            e3[:, a, b] = e3[:, b, a] = inp[:, k]
        tr = np.einsum("nii->n", e3)
        tr2 = np.einsum("nij,nji->n", e3, e3)
        tr3 = np.einsum("nij,njk,nki->n", e3, e3, e3)
        prev = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        try:
            ct = io.CartesianTensor("ij=ji")
            coeff = ct.from_cartesian(torch.from_numpy(e3)).numpy()
        finally:
            torch.set_default_dtype(prev)
        dev2e = coeff[:, 1:6]  # 0e (trace channel) first, then the 2e part
        glob_raw = np.concatenate(
            [np.stack([tr, tr2, tr3, inp[:, 6]], axis=1), dev2e], axis=1)
        glob_names = (["tr(ε)", "tr(ε²)", "tr(ε³)", "T"]
                      + [f"dev2e_{m}" for m in range(-2, 3)])
        glob_mirror = np.array([1.0] * 4 + _mirror_sign_l(2), dtype=np.float32)
        glob_blocks = [(4, 9, 2)]
        gs, glob_irreps = 4, "1x2e"
    else:
        raise ValueError(target)

    nvec = np.asarray(c.nvec, dtype=np.float64)
    cbrtV = np.cbrt(geo.vol)
    edge_scalars = np.stack(
        [np.log(geo.L), np.log(np.minimum(cbrtV[i], cbrtV[j]) / geo.L),
         logV[j] - logV[i],
         np.log(np.asarray(c.iface_area, dtype=np.float64))], axis=1)
    es = 4
    edge_raw = np.concatenate(
        [edge_scalars, _sh_np(1, geo.u, True), _sh_np(1, nvec, True),
         _sh_np(2, geo.u, True), _sh_np(2, nvec, True)], axis=1)
    edge_names = (["logL", "log(min∛V/L)", "ΔlogV", "loga"]
                  + [f"Y1(u)_{m}" for m in range(-1, 2)]
                  + [f"Y1(n)_{m}" for m in range(-1, 2)]
                  + [f"Y2(u)_{m}" for m in range(-2, 3)]
                  + [f"Y2(n)_{m}" for m in range(-2, 3)])
    edge_sign = np.array([1, 1, -1, 1] + [-1] * 6 + [1] * 10, dtype=np.float32)
    edge_mirror = np.array(
        [1.0] * 4 + _mirror_sign_l(1) * 2 + _mirror_sign_l(2) * 2,
        dtype=np.float32)
    edge_blocks = [(4, 7, 1), (7, 10, 1), (10, 15, 2), (15, 20, 2)]

    return {
        "target": target,
        "ablate_orientation": False,
        "ablate_boundary": False,
        "canonical": False,
        "labframe": False,
        "dataset": "3d",
        "node_raw": node_raw,
        "glob_raw": glob_raw,
        "edge_raw": edge_raw,
        "edge_sign": edge_sign,
        "mirror_sign": {"node": node_mirror, "glob": glob_mirror,
                        "edge": edge_mirror},
        "deg": geo.deg,
        "names": {"node": node_names, "glob": glob_names,
                  "edge": edge_names},
        "irrep_blocks": {"node": node_blocks, "glob": glob_blocks,
                         "edge": edge_blocks},
        "layout": {"node_scalars": ns, "node_irreps": "1x2e+1x4e",
                   "glob_scalars": gs, "glob_irreps": glob_irreps,
                   "edge_scalars": es,
                   "edge_irreps": "2x1o+2x2e",
                   "avg_deg": float(geo.deg.mean())},
    }


def delta_baseline_3d(c: dataio.Cache3D, target: str, fit_gmask: np.ndarray,
                      edge_train_mask: np.ndarray):
    """The delta-learning OLS baseline for `target` on the 3D cache — the
    counterpart of poly/train.py::_delta_baseline, same anchors
    dimension-substituted: dissip on [log V, log|g|²], interface on the
    Kapitza mean-field columns, energy on [V·T·tr(ε), V·|ε|²] with the
    residual expressed as a density. Returns
    (y, baseline, resid, scale, loss_mask)."""
    from .baselines import StandardizedOLS

    loss_mask = None
    if target == "dissip":
        y = np.log(np.asarray(c.dissip))
        rep = c.rep_idx()
        inp = np.asarray(c.inputs)
        Xb = np.stack([np.log(np.asarray(c.vol, dtype=np.float64)),
                       np.log((inp[:, 7:10] ** 2).sum(axis=1))[rep]], axis=1)
        ols = StandardizedOLS().fit(Xb, y, fit_gmask)
        baseline = ols.predict(Xb)
        resid = y - baseline
        scale = np.ones(c.G)
    elif target == "edge_dissip":
        De = np.asarray(c.edge_dissip)
        n_zero = int((De <= 0).sum())
        assert n_zero == 0, f"expected 0 zero interface values, found {n_zero}"
        y = np.log(De)
        Xb = interface_base_features_3d(c, Geometry3D(c))[0][:, :3]
        ols = StandardizedOLS().fit(Xb, y, edge_train_mask)
        baseline = ols.predict(Xb)
        resid = y - baseline
        scale = np.ones(c.E)
        loss_mask = np.ones(c.E, dtype=np.float32)
    else:
        y = np.asarray(c.energy, dtype=np.float64)
        Xb, _ = energy_features_meanfield_3d(c)
        ols = StandardizedOLS().fit(Xb, y, fit_gmask)
        baseline = ols.predict(Xb)
        scale = np.asarray(c.vol, dtype=np.float64)  # density residual
        resid = (y - baseline) / scale
    return y, baseline, resid, scale, loss_mask


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", default=str(dataio.DEFAULT_CACHE))
    args = ap.parse_args()

    c = dataio.load_cache_3d(args.cache)
    fails: list[str] = []

    def gate(tag: str, ok: bool, detail: str):
        print(f"  {'PASS' if ok else 'FAIL'}  {tag}: {detail}")
        if not ok:
            fails.append(tag)

    print(f"verification gates on {args.cache}  "
          f"({c.Nr} realizations, {c.G} grains)")

    # ---- layout gate -------------------------------------------------------
    layout = dataio.verify_cache_3d(c)
    gate("cache layout", not layout, "clean" if not layout else "; ".join(layout))

    rep = c.rep_idx()
    inp = np.asarray(c.inputs)
    V = np.asarray(c.vol)
    E = np.asarray(c.energy)
    rv = np.asarray(c.rotvec)

    # ---- gate 1: thermal slope --------------------------------------------
    x = V * inp[:, 6][rep] * (inp[:, 0] + inp[:, 1] + inp[:, 2])[rep]
    beta_bar = (2 * BETA_A + BETA_C) / 3
    ratio = float(np.dot(x, E) / np.dot(x, x)) / (-beta_bar)
    gate("slope", abs(ratio - REF_SLOPE) <= 0.02,
         f"measured/expected = {ratio:.4f} (reference {REF_SLOPE})")

    # ---- gate 2: orientation uniformity ------------------------------------
    cax = np.asarray(c.caxis)
    indep = caxis_from_rotvec(rv, transpose=True)
    gate("caxis convention", float(np.abs(cax - indep).max()) == 0.0,
         "cache matches the independently recomputed transpose convention")
    gate("caxis unit norm",
         float(np.abs(np.linalg.norm(cax, axis=1) - 1).max()) < 1e-12, "|c| = 1")
    mean_cz = float(cax[:, 2].mean())
    gate("E[c_z]", abs(mean_cz) <= 1e-3, f"{mean_cz:+.6f}")
    diag = (cax**2).mean(0)
    gate("E[c cᵀ] diagonal", float(np.abs(diag - 1 / 3).max()) <= 1e-3,
         f"{np.round(diag, 6).tolist()} vs 1/3")
    dens, _ = np.histogram(cax[:, 2], bins=10, range=(-1, 1), density=True)
    lo, hi = CZ_DENSITY_BAND
    gate("c_z density flat", bool(dens.min() >= lo and dens.max() <= hi),
         f"[{dens.min():.4f}, {dens.max():.4f}] within [{lo}, {hi}]")

    # ---- gate 3: per-grain alignment (fixes the c-axis convention) ---------
    off = np.asarray(c.node_offsets)
    u_act = E / V
    align, sem = per_realization_corr(u_act, voigt_energy_density(c, cax), off)
    gate("alignment", abs(align - REF_ALIGN) <= 0.004,
         f"corr = {align:+.4f} ± {sem:.4f} (reference {REF_ALIGN:+.4f})")

    naive, _ = per_realization_corr(
        u_act, voigt_energy_density(c, caxis_from_rotvec(rv, transpose=False)), off)
    gate("convention discriminator", align - naive >= ALIGN_CONVENTION_GAP,
         f"naive c=Rz gives {naive:+.4f}, transpose wins by {align - naive:.4f}")

    scram, _ = per_realization_corr(
        u_act, scramble_within_realizations(
            voigt_energy_density(c, cax), off, 0), off)
    gate("scramble control", abs(scram) <= ALIGN_SCRAMBLED_MAX,
         f"corr = {scram:+.4f} under within-realization orientation scramble")

    print(f"\n{'ALL GATES PASSED' if not fails else 'FAILED: ' + ', '.join(fails)}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
