"""
polydata3d -- cache builder for the 3D SiC polycrystal thermomechanics set.

The 3D counterpart of data/polydata.py. Deliberately a SEPARATE module: the 2D
caches (data/cache) are built and every result in results/ rests
on them, so the 2D builder is not touched.

    python3 polydata3d.py build training_data cache
    python3 polydata3d.py validate cache

Same CSR layout as 2D -- one contiguous array per field plus offsets -- so the
read side (poly/data3d.py) mirrors poly/data.py. Differences that follow from
the extra dimension:

    inputs      (Nr, 10)  exx eyy ezz eyz exz exy T g1 g2 g3   (Voigt order!)
                          2D is (Nr, 6) and orders shear FIRST: exx exy eyy
    xyz         (G, 3)    volume-weighted centroid [m]   (2D: xy, (G,2))
    vol         (G,)      grain volume [m^3]             (2D: area, [m^2])
    dissip      (G,)      [W]                            (2D: [W/m])

ORDERING -- the one thing that will silently ruin your model
------------------------------------------------------------
The solver writes `mechanical_energies` / `thermal_dissipation` in REGION order;
orientations, centroids and edges are in MATERIAL order. `region_to_material`
bridges them and is resolved here, once, at build time. Every per-grain array in
the cache is in MATERIAL order. Raw region-order values are kept alongside as
`energy_region` / `dissip_region`.

The 3D set ships a second map, `region_to_material_thermal.csv` (the thermal
system runs on its own DG mesh, so agreement is an expectation, not a
guarantee -- the producing driver only WARNS on mismatch). It is checked against
the mechanics map here and not stored.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np

__all__ = ["build_cache_3d", "caxis_from_rotvec"]


def caxis_from_rotvec(rv: np.ndarray) -> np.ndarray:
    """(G,3) unit crystal c-axis in the lab frame from rotation vectors.

    VERBATIM from data/polydata.py -- keep the two identical. The solver applies
    the TRANSPOSE of the standard axis-angle rotation, so the c-axis is the third
    ROW of R(axis, theta):
        c = R^T @ zhat = [R_20, R_21, R_22],
        R_2j = ct*d_2j + st*eps_2kj*a_k + (1-ct)*a_2*a_j

    NOTE: that convention was pinned by the 2D stage-0 per-grain alignment gate.
    It has NOT been re-verified against the 3D solver outputs. `rotvec` is stored
    raw in the cache, so `caxis` can be recomputed either way once a 3D alignment
    check exists.
    """
    theta = np.linalg.norm(rv, axis=1)
    ax = rv / np.maximum(theta, 1e-300)[:, None]
    ct, st = np.cos(theta), np.sin(theta)
    return np.column_stack([
        -st * ax[:, 1] + (1 - ct) * ax[:, 2] * ax[:, 0],
        st * ax[:, 0] + (1 - ct) * ax[:, 2] * ax[:, 1],
        ct + (1 - ct) * ax[:, 2] ** 2,
    ])


# --------------------------------------------------------------------------
# Layout of the raw CSVs
# --------------------------------------------------------------------------

# name -> (filename, values per grain, dtype)
_PER_GRAIN = {
    "energy": ("mechanical_energies.csv",  1, np.float64),
    "dissip": ("thermal_dissipation.csv",  1, np.float64),
    "r2m":    ("region_to_material.csv",   1, np.int32),
    "cent":   ("grain_centroids.csv",      4, np.float64),   # vol, cx, cy, cz
}

_INPUT_COLS = ["exx", "eyy", "ezz", "eyz", "exz", "exy", "T", "g1", "g2", "g3"]

_CHUNK = 64 * 1024 * 1024  # bytes of CSV text held in memory at once


def _parse_flat(path: Path, n_expected: int, dtype) -> np.ndarray:
    """Parse a ragged CSV into one flat 1-D array, in bounded memory."""
    out = np.empty(n_expected, dtype=dtype)
    pos = 0
    with open(path, "rb") as fh:
        while True:
            lines = fh.readlines(_CHUNK)
            if not lines:
                break
            buf = b",".join(ln.strip() for ln in lines if ln.strip())
            if not buf:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                vals = np.fromstring(buf.decode("ascii"), sep=",")
            if pos + vals.size > n_expected:
                raise ValueError(
                    f"{path.name}: more values than expected "
                    f"({pos + vals.size} > {n_expected})"
                )
            out[pos:pos + vals.size] = vals
            pos += vals.size
    if pos != n_expected:
        raise ValueError(f"{path.name}: expected {n_expected} values, got {pos}")
    return out


def _count_cols(path: Path, skip_header: bool = False) -> np.ndarray:
    """Number of comma-separated fields on each non-empty line."""
    counts = []
    with open(path, "rb") as fh:
        if skip_header:
            fh.readline()
        for line in fh:
            line = line.strip()
            if line:
                counts.append(line.count(b",") + 1)
    return np.asarray(counts, dtype=np.int64)


# --------------------------------------------------------------------------
# Cache construction
# --------------------------------------------------------------------------

def build_cache_3d(src_dir, cache_dir, verbose: bool = True) -> dict:
    """Convert the raw 3D CSV directory into a columnar .npy cache."""
    src, dst = Path(src_dir), Path(cache_dir)
    dst.mkdir(parents=True, exist_ok=True)

    def log(*a):
        if verbose:
            print(*a, flush=True)

    # ---- fixed-width tables ------------------------------------------------
    meta = np.loadtxt(src / "realization_metadata.csv", delimiter=",", skiprows=1)
    seed = meta[:, 0].astype(np.int64)
    ngrains = meta[:, 1].astype(np.int32)
    n_real = ngrains.size

    with open(src / "physical_inputs.csv") as fh:
        header = fh.readline().strip().split(",")
    if header != _INPUT_COLS:
        raise ValueError(f"physical_inputs header {header} != {_INPUT_COLS}")
    inputs = np.loadtxt(src / "physical_inputs.csv", delimiter=",", skiprows=1)
    if inputs.shape != (n_real, len(_INPUT_COLS)):
        raise ValueError(
            f"physical_inputs shape {inputs.shape} != ({n_real}, {len(_INPUT_COLS)})"
        )

    node_off = np.zeros(n_real + 1, dtype=np.int64)
    np.cumsum(ngrains, out=node_off[1:])
    n_nodes = int(node_off[-1])
    log(f"{n_real} realizations, {n_nodes} grains")

    # ---- per-grain fields --------------------------------------------------
    raw = {}
    for key, (fname, per, dtype) in _PER_GRAIN.items():
        cols = _count_cols(src / fname)
        if cols.size != n_real:
            raise ValueError(f"{fname}: {cols.size} rows, expected {n_real}")
        bad = np.flatnonzero(cols != per * ngrains)
        if bad.size:
            raise ValueError(
                f"{fname}: {bad.size} rows disagree with ngrains, first at {bad[0]}"
            )
        raw[key] = _parse_flat(src / fname, per * n_nodes, dtype)
        log(f"  parsed {fname}")

    # ---- orientations: rotation vectors, 3/grain ---------------------------
    ocols = _count_cols(src / "grain_orientations.csv")
    if ocols.size != n_real:
        raise ValueError(f"grain_orientations.csv: {ocols.size} rows, expected {n_real}")
    if not np.array_equal(ocols, 3 * ngrains):
        raise ValueError(
            "grain_orientations.csv: expected 3 values/grain (rotation vectors); "
            "the legacy scalar-theta schema is 2D-only"
        )
    rv = _parse_flat(src / "grain_orientations.csv", 3 * n_nodes,
                     np.float64).reshape(-1, 3)
    raw["rotvec"] = rv
    raw["caxis"] = caxis_from_rotvec(rv)
    raw["theta"] = np.linalg.norm(rv, axis=1)   # rotation ANGLE in [0, pi]
    log("  parsed grain_orientations.csv (rotation vectors, 3/grain; caxis = R^T z)")

    # ---- edges -------------------------------------------------------------
    ecols = _count_cols(src / "edges.csv")
    if ecols.size != n_real:
        raise ValueError(f"edges.csv: {ecols.size} rows, expected {n_real}")
    if np.any(ecols % 2):
        raise ValueError("edges.csv: odd field count on some rows")
    nedges = (ecols // 2).astype(np.int32)
    edge_off = np.zeros(n_real + 1, dtype=np.int64)
    np.cumsum(nedges, out=edge_off[1:])
    n_edges = int(edge_off[-1])
    edges = _parse_flat(src / "edges.csv", 2 * n_edges, np.int32).reshape(-1, 2)
    log(f"  parsed edges.csv ({n_edges} undirected edges)")

    # ---- interface dissipation (per-edge, triples mat_i, mat_j, D) ---------
    icols = _count_cols(src / "interface_dissipation.csv")
    if icols.size != n_real:
        raise ValueError(
            f"interface_dissipation.csv: {icols.size} rows, expected {n_real}"
        )
    bad = np.flatnonzero(icols != 3 * nedges)
    if bad.size:
        raise ValueError(
            f"interface_dissipation.csv: {bad.size} rows disagree with "
            f"edges.csv, first at {bad[0]}"
        )
    triples = _parse_flat(
        src / "interface_dissipation.csv", 3 * n_edges, np.float64
    ).reshape(-1, 3)
    # pair indices are 1-BASED (unlike edges.csv); after the shift they must
    # reproduce edges.csv exactly, edge for edge
    pairs = triples[:, :2].astype(np.int32) - 1
    if not np.array_equal(pairs, edges):
        raise ValueError(
            "interface_dissipation.csv: edge pairs (1-based) do not match edges.csv"
        )
    edge_dissip = np.ascontiguousarray(triples[:, 2])
    if not np.isfinite(edge_dissip).all():
        raise ValueError("interface_dissipation.csv: non-finite values")
    if edge_dissip.min() < 0.0:
        raise ValueError("interface_dissipation.csv: negative values")
    log("  parsed interface_dissipation.csv (pairs match edges.csv)")

    # ---- the thermal region->material map must agree with the mechanics one -
    # Both systems solve on their own mesh copy (Tet2CG vs Tet2DG); the driver
    # only warns on mismatch, so the assumption is verified here instead.
    therm_path = src / "region_to_material_thermal.csv"
    if therm_path.exists():
        r2m_therm = _parse_flat(therm_path, n_nodes, np.int32)
        n_bad = int(np.count_nonzero(r2m_therm != raw["r2m"]))
        if n_bad:
            raise ValueError(
                f"region_to_material_thermal.csv differs from the mechanics map "
                f"in {n_bad} of {n_nodes} entries -- energies and dissipation do "
                f"NOT share one per-grain ordering"
            )
        log("  region_to_material_thermal.csv agrees with the mechanics map")

    # ---- resolve region -> material ---------------------------------------
    # gather[k] is the flat position of the region holding material-order grain k
    r2m = raw["r2m"]
    gather = np.empty(n_nodes, dtype=np.int64)
    for i in range(n_real):
        s, e = node_off[i], node_off[i + 1]
        block = r2m[s:e]
        if block.min() != 0 or block.max() != e - s - 1 or \
                np.unique(block).size != e - s:
            raise ValueError(f"region_to_material row {i} is not a permutation")
        gather[s + block] = np.arange(s, e)
    log("  resolved region->material permutation")

    # ---- write -------------------------------------------------------------
    cent = raw["cent"].reshape(-1, 4)
    arrays = {
        "seed": seed,
        "ngrains": ngrains,
        "nedges": nedges,
        "inputs": inputs,
        "node_offsets": node_off,
        "edge_offsets": edge_off,
        "theta": raw["theta"],
        "rotvec": raw["rotvec"],
        "caxis": raw["caxis"],
        "vol": np.ascontiguousarray(cent[:, 0]),
        "xyz": np.ascontiguousarray(cent[:, 1:4]),
        "edges": edges,
        "edge_dissip": edge_dissip,
        "region_to_material": r2m,
        # solver outputs, stored BOTH ways
        "energy_region": raw["energy"],
        "dissip_region": raw["dissip"],
        "energy": raw["energy"][gather],
        "dissip": raw["dissip"][gather],
    }
    for name, arr in arrays.items():
        np.save(dst / f"{name}.npy", arr)

    manifest = {
        "dim": 3,
        "n_realizations": n_real,
        "n_nodes": n_nodes,
        "n_edges": n_edges,
        "input_columns": _INPUT_COLS,
        "ngrains_min": int(ngrains.min()),
        "ngrains_max": int(ngrains.max()),
        "node_order": "material",
        "orientation_mode": "rotvec",
        "domain_extent_m": float(np.max(arrays["xyz"])),
        "vol_sum_per_realization_m3": float(
            np.add.reduceat(arrays["vol"], node_off[:-1]).mean()
        ),
    }
    (dst / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log(f"cache written to {dst}")
    return manifest


# --------------------------------------------------------------------------
# Mesh-derived features (regenerated meshes -> cache arrays)
# --------------------------------------------------------------------------
#
# The 3D counterpart of data/polydata.py's mesh-features step, with one
# structural difference: the 2D pipeline STORED its meshes, this one deletes
# them (`cleanup()` strips `_build/`). So each worker regenerates its
# realization's mesh from the stored (seed, ngrains), measures it, and throws
# the mesh away — 9987 tet meshes are not worth keeping on disk.
#
#   iface_area.npy (E,)  shared interface area [m^2]        (2D: edge_blen [m])
#   nfacet.npy     (E,)  triangles resolving the interface  (2D: edge_nseg)
#   nvec.npy       (E,3) unit interface normal, i -> j      (2D: edge_nvec (E,2))
#   surf.npy       (G,)  grain surface area incl. domain    (2D: perim [m])
#   bnd_area.npy   (G,)  contact area with the domain face  (2D: bnd_len [m])
#
# Per-edge arrays follow edges.npy order exactly; per-grain arrays are in
# material order like every other node field. Each realization's measured grain
# pairs are checked against the cached edge list before anything is written —
# that is also the mesh-vs-CSV reproduction check, run over the whole set.

_MF_CFG = {}


def measure_mesh_3d(nodes, elems, n_grains):
    """Measure one tet mesh. Returns (pairs, area, nfacet, nvec, surf, bnd, diag).

    Classifies every tetrahedron face by its owning materials:
      2 owners            -> grain-boundary interface facet
      1 owner, 1 tet      -> domain-boundary facet
      1 owner, 2 tets     -> grain-interior facet (ignored)
    the 3D analogue of the element-edge classification in data/polydata.py.
    """
    tets = elems[:, :4] - 1
    mat = elems[:, 4] - 1
    # the four triangular faces of each tet, one opposite each vertex
    F = np.stack([tets[:, [1, 2, 3]], tets[:, [0, 2, 3]],
                  tets[:, [0, 1, 3]], tets[:, [0, 1, 2]]], axis=1).reshape(-1, 3)
    owner = np.repeat(mat, 4)
    tet_of = np.repeat(np.arange(len(tets)), 4)

    key = np.sort(F, axis=1)
    order = np.lexsort((key[:, 2], key[:, 1], key[:, 0]))
    k, ow, tf, Fo = key[order], owner[order], tet_of[order], F[order]
    new = np.ones(len(k), bool)
    new[1:] = np.any(k[1:] != k[:-1], axis=1)
    start = np.flatnonzero(new)
    cnt = np.diff(np.append(start, len(k)))
    if cnt.max() > 2:
        raise ValueError(f"face shared by {cnt.max()} tetrahedra (non-manifold)")

    p = nodes[Fo]
    cr = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    a_all = 0.5 * np.linalg.norm(cr, axis=1)
    ctet = nodes[tets].mean(axis=1)

    surf = np.zeros(n_grains)
    bnd = np.zeros(n_grains)

    b = start[cnt == 1]                      # domain boundary
    np.add.at(surf, ow[b], a_all[b])
    np.add.at(bnd, ow[b], a_all[b])

    i0 = start[cnt == 2]
    i1 = i0 + 1
    m0, m1 = ow[i0], ow[i1]
    keep = m0 != m1                          # drop grain-interior faces
    i0, i1, m0, m1 = i0[keep], i1[keep], m0[keep], m1[keep]
    a = a_all[i0]
    lo, hi = np.minimum(m0, m1), np.maximum(m0, m1)
    np.add.at(surf, lo, a)
    np.add.at(surf, hi, a)

    # orient the normal lo -> hi using the two incident tet centroids
    n = cr[i0] / np.linalg.norm(cr[i0], axis=1)[:, None]
    first_is_lo = (m0 == lo)[:, None]
    c_lo = np.where(first_is_lo, ctet[tf[i0]], ctet[tf[i1]])
    c_hi = np.where(first_is_lo, ctet[tf[i1]], ctet[tf[i0]])
    n *= np.sign(np.einsum("ij,ij->i", n, c_hi - c_lo))[:, None]

    pkey = lo.astype(np.int64) * n_grains + hi
    pairs_key, inv = np.unique(pkey, return_inverse=True)
    E = len(pairs_key)
    pairs = np.stack([pairs_key // n_grains, pairs_key % n_grains],
                     axis=1).astype(np.int32)
    area = np.bincount(inv, weights=a, minlength=E)
    nfacet = np.bincount(inv, minlength=E).astype(np.int32)
    nsum = np.stack([np.bincount(inv, weights=n[:, d] * a, minlength=E)
                     for d in range(3)], axis=1)
    nlen = np.linalg.norm(nsum, axis=1)
    nvec = nsum / np.maximum(nlen, 1e-300)[:, None]
    # 0 = every facet of the interface shares one normal (a flat Voronoi face)
    flatness = 1.0 - nlen / area
    diag = (len(tets), float(flatness.max()), float(bnd.sum()))
    return pairs, area, nfacet, nvec, surf, bnd, diag


def _mf_init(cfg):
    """Pool initializer: pin BLAS/OpenMP to one thread (neper and gmsh each
    grab every core otherwise, which thrashes with N workers) and silence the
    chatty meshing tools."""
    import os
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    _MF_CFG.update(cfg)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)
    os.close(devnull)


def _mf_worker(task):
    """Regenerate one realization's mesh, measure it, discard it."""
    import tempfile
    r, ngrains, seed = task
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import mesh_analysis
        import summit_driver as sd

        with tempfile.TemporaryDirectory(dir=_MF_CFG.get("tmp")) as td:
            td = Path(td)
            msh = td / "poly_reg.msh"
            if _MF_CFG.get("meshes_dir"):
                # stored mesh (meshes/<r//1000>/r<r>.msh.gz, as released)
                import gzip
                import shutil
                src = (Path(_MF_CFG["meshes_dir"]) / "meshes" / f"{r // 1000:03d}"
                       / f"r{r:06d}.msh.gz")
                with gzip.open(src, "rb") as g, open(msh, "wb") as f:
                    shutil.copyfileobj(g, f)
            else:
                dom = sd.build_domain_string("cube", _MF_CFG["size"])
                tess = sd.generate_tessellation(_MF_CFG["neper"], td, int(ngrains),
                                                int(seed), dom, _MF_CFG["morpho"])
                geo = sd.regularize_and_export_geo(_MF_CFG["neper"], td, tess,
                                                   _MF_CFG["rsel"], True)
                _, clmax = sd.auto_element_size(int(ngrains), "cube",
                                                _MF_CFG["size"], _MF_CFG["size_factor"])
                sd.run_gmsh(_MF_CFG["gmsh"], geo, msh, rcl=_MF_CFG["rcl"],
                            clmin=clmax / sd.CLMIN_DIVISOR, clmax=clmax)
            yaml_mesh = td / "poly.mesh.yaml"
            sd.convert_msh_to_yaml(Path(_MF_CFG["converter"]), msh, yaml_mesh)
            _, nodes, elems, n_reg = mesh_analysis.read_polycrystal_mesh(yaml_mesh)
        if n_reg != ngrains:
            raise ValueError(f"mesh has {n_reg} grains, cache says {ngrains}")
        return (r, *measure_mesh_3d(nodes, elems, int(ngrains)), None)
    except Exception as exc:                       # noqa: BLE001
        # same arity as the success path: (r, pairs, area, nfacet, nvec, surf,
        # bnd, diag, err)
        return (r, None, None, None, None, None, None, None,
                f"{type(exc).__name__}: {exc}")


def build_mesh_features_3d(cache_dir="cache", neper=None, gmsh="gmsh",
                           converter=None, workers=56, tmp=None,
                           morpho="voronoi", rsel=0.5, rcl=1.0,
                           size="1e-5,1e-5,1e-5", size_factor=0.55,
                           limit=None, verbose=True, meshes_dir=None):
    """Measure every mesh and append the arrays to the cache.

    With `meshes_dir` the released meshes are read (data/3D/meshes/); without
    it every mesh is regenerated from (seed, ngrains) with Neper and Gmsh.

    Refuses to write unless EVERY realization succeeded and reproduced its
    cached edge list exactly — a partial set of mesh features silently
    misaligned with the edges would be worse than none.
    """
    import multiprocessing as mp
    import time

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from poly.data3d import load_cache_3d

    dst = Path(cache_dir)
    c = load_cache_3d(dst)
    n_real = c.Nr if limit is None else min(limit, c.Nr)
    tasks = [(r, int(c.ngrains[r]), int(c.seed[r])) for r in range(n_real)]

    cfg = dict(neper=neper, gmsh=gmsh, converter=str(converter), tmp=tmp,
               morpho=morpho, rsel=rsel, rcl=rcl, size=size,
               size_factor=size_factor, meshes_dir=meshes_dir)

    E = int(c.edge_offsets[n_real])
    G = int(c.node_offsets[n_real])
    iface_area = np.zeros(E)
    nfacet = np.zeros(E, dtype=np.int32)
    nvec = np.zeros((E, 3))
    surf = np.zeros(G)
    bnd_area = np.zeros(G)

    errors, mismatches = [], []
    n_tets_total = 0
    flatness_max = 0.0
    bnd_rel_max = 0.0
    t0 = time.time()
    done = 0
    with mp.Pool(workers, initializer=_mf_init, initargs=(cfg,)) as pool:
        for (r, pairs, area, nf, nv, sf, bd, diag, err) in pool.imap_unordered(
                _mf_worker, tasks, chunksize=4):
            done += 1
            if err is not None:
                errors.append((r, err))
                continue
            s, e = int(c.node_offsets[r]), int(c.node_offsets[r + 1])
            es, ee = int(c.edge_offsets[r]), int(c.edge_offsets[r + 1])
            if pairs.shape != (ee - es, 2) or not np.array_equal(
                    pairs, np.asarray(c.edges[es:ee])):
                mismatches.append(r)
                continue
            iface_area[es:ee] = area
            nfacet[es:ee] = nf
            nvec[es:ee] = nv
            surf[s:e] = sf
            bnd_area[s:e] = bd
            n_tets, flat, bnd_sum = diag
            n_tets_total += n_tets
            flatness_max = max(flatness_max, flat)
            bnd_rel_max = max(bnd_rel_max, abs(bnd_sum / _domain_area(size) - 1.0))
            if verbose and done % 250 == 0:
                rate = done / (time.time() - t0)
                print(f"  {done}/{n_real}  {rate:.1f}/s  "
                      f"eta {(n_real - done) / rate / 60:.1f} min", flush=True)

    if errors or mismatches:
        raise RuntimeError(
            f"{len(errors)} realizations failed, {len(mismatches)} disagreed with "
            f"the cached edge list (first errors: {errors[:3]}, "
            f"first mismatches: {mismatches[:5]}) — nothing written"
        )

    for name, arr in (("iface_area", iface_area), ("nfacet", nfacet),
                      ("nvec", nvec), ("surf", surf), ("bnd_area", bnd_area)):
        np.save(dst / f"{name}.npy", arr)

    stats = {
        "n_realizations": n_real,
        "n_tets_total": int(n_tets_total),
        "iface_area_min_m2": float(iface_area.min()),
        "iface_area_max_m2": float(iface_area.max()),
        "nfacet_min": int(nfacet.min()),
        "surf_mean_m2": float(surf.mean()),
        "boundary_grain_fraction": float((bnd_area > 0).mean()),
        "interface_flatness_max": flatness_max,
        "domain_area_rel_err_max": bnd_rel_max,
        "source": ("released meshes" if meshes_dir else "meshes regenerated from (seed, ngrains)"),
    }
    (dst / "mesh_features_stats.json").write_text(json.dumps(stats, indent=2))
    if verbose:
        print(json.dumps(stats, indent=2))
        print(f"mesh features written to {dst} "
              f"in {(time.time() - t0) / 60:.1f} min")
    return stats


def _domain_area(size: str) -> float:
    """Total surface area of the cube domain [m^2]."""
    lx, ly, lz = (float(v) for v in size.split(","))
    return 2 * (lx * ly + lx * lz + ly * lz)


if __name__ == "__main__":
    import argparse
    import sys

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build", help="CSVs -> base cache arrays")
    b.add_argument("src_dir", nargs="?", default="training_data")
    b.add_argument("cache_dir", nargs="?", default="cache")
    mf = sp.add_parser("mesh-features",
                       help="meshes -> boundary-geometry arrays")
    mf.add_argument("cache_dir", nargs="?", default="cache")
    mf.add_argument("--neper", default=None,
                    help="Neper binary; needed only without --meshes-dir")
    mf.add_argument("--meshes-dir", default=None,
                    help="read the released meshes from this directory "
                         "(data/3D/meshes) instead of regenerating them")
    mf.add_argument("--gmsh", default="gmsh")
    mf.add_argument("--mesh-converter", required=True)
    mf.add_argument("--workers", type=int, default=56)
    mf.add_argument("--tmp", default=None, help="scratch dir for the meshes")
    mf.add_argument("--limit", type=int, default=None,
                    help="only the first N realizations (smoke test)")
    v = sp.add_parser("validate", help="run the read-side gate on a cache")
    v.add_argument("cache_dir", nargs="?", default="cache")
    args = ap.parse_args()

    if args.cmd == "build":
        print(json.dumps(build_cache_3d(args.src_dir, args.cache_dir), indent=2))
    elif args.cmd == "mesh-features":
        build_mesh_features_3d(args.cache_dir, neper=args.neper, gmsh=args.gmsh,
                               meshes_dir=args.meshes_dir,
                               converter=args.mesh_converter,
                               workers=args.workers, tmp=args.tmp,
                               limit=args.limit)
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from poly.data3d import load_cache_3d, verify_cache_3d

        c = load_cache_3d(args.cache_dir)
        fails = verify_cache_3d(c)
        print(json.dumps(c.manifest, indent=2))
        print("\n".join(f"  FAIL  {f}" for f in fails) if fails
              else "\nGATE PASSED")
        sys.exit(1 if fails else 0)
