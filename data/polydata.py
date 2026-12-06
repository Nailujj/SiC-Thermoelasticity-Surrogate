"""
polydata -- loader for the SiC polycrystal thermomechanics training set.

The raw data ships as nine ragged CSVs (~1.3 GB, 49k realizations, 7.6M grains).
Reading them row-by-row is O(file) per realization, so this module converts them
once into a flat columnar cache ("CSR" layout: one contiguous array per field plus
an offsets array) and then serves realizations by slicing.

    build_cache("training_data", "cache")          # one time, ~60 s
    build_mesh_features("cache")                   # once, needs meshes/ (~12 min)
    ds = PolyDataset("cache")                      # instant, memory-mapped
    r  = ds[0]                                     # microseconds

ORDERING -- the one thing that will silently ruin your model
------------------------------------------------------------
The solver writes `mechanical_energies` / `thermal_dissipation` in REGION order.
Everything else (orientations, centroids, edges) is in MATERIAL order. The bridge
is `region_to_material`: r2m[j] is the material index of the grain whose energy
sits in column j.

This module resolves that once, at build time. Every array you get back from
`PolyDataset` is in MATERIAL order, so node k of the graph consistently means the
same grain across all fields. Raw region-order values remain available via
`order="region"` if you need to cross-check against the solver.

(The reference `data_loader.py` shipped with the dataset does NOT do this -- its
`to_graph_dict` pairs material-order positions with region-order energies. The
resulting node/target correlation is 0.0003.)
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["build_cache", "build_mesh_features", "PolyDataset", "Realization"]


# --------------------------------------------------------------------------
# Layout of the raw CSVs
# --------------------------------------------------------------------------

# name -> (filename, values per grain, dtype)
# grain_orientations.csv is handled separately in build_cache (1 value/grain,
# the in-plane angle theta).
_PER_GRAIN = {
    "energy": ("mechanical_energies.csv",  1, np.float64),
    "dissip": ("thermal_dissipation.csv",  1, np.float64),
    "r2m":    ("region_to_material.csv",   1, np.int32),
    "cent":   ("grain_centroids.csv",      3, np.float64),
}

_INPUT_COLS = ["exx", "exy", "eyy", "T", "g1", "g2"]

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

def build_cache(src_dir, cache_dir, verbose: bool = True) -> dict:
    """Convert the raw CSV directory into a columnar .npy cache.

    Parameters
    ----------
    src_dir : path to the directory holding the eight CSVs.
    cache_dir : output directory (created if absent).

    Returns
    -------
    manifest : dict of dataset-level metadata (also written as manifest.json).
    """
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

    inputs = np.loadtxt(src / "physical_inputs.csv", delimiter=",", skiprows=1)
    if inputs.shape != (n_real, 6):
        raise ValueError(f"physical_inputs shape {inputs.shape} != ({n_real}, 6)")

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

    # ---- orientations: theta (1/grain, cubic) or rotation vector (3/grain) --
    ocols = _count_cols(src / "grain_orientations.csv")
    if ocols.size != n_real:
        raise ValueError(f"grain_orientations.csv: {ocols.size} rows, expected {n_real}")
    if not np.array_equal(ocols, ngrains):
        raise ValueError("grain_orientations.csv width does not match ngrains")
    orient_mode = "theta"
    raw["theta"] = _parse_flat(src / "grain_orientations.csv", n_nodes, np.float64)
    log("  parsed grain_orientations.csv (theta, 1/grain)")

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
    arrays = {
        "seed": seed,
        "ngrains": ngrains,
        "nedges": nedges,
        "inputs": inputs,
        "node_offsets": node_off,
        "edge_offsets": edge_off,
        "theta": raw["theta"],
        "area": np.ascontiguousarray(raw["cent"].reshape(-1, 3)[:, 0]),
        "xy": np.ascontiguousarray(raw["cent"].reshape(-1, 3)[:, 1:3]),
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
        "n_realizations": n_real,
        "n_nodes": n_nodes,
        "n_edges": n_edges,
        "input_columns": _INPUT_COLS,
        "ngrains_min": int(ngrains.min()),
        "ngrains_max": int(ngrains.max()),
        "node_order": "material",
        "orientation_mode": orient_mode,
        "domain_extent_m": float(np.max(arrays["xy"])),
        "area_sum_per_realization_m2": float(
            np.add.reduceat(arrays["area"], node_off[:-1]).mean()
        ),
    }
    (dst / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log(f"cache written to {dst}")
    return manifest


# --------------------------------------------------------------------------
# Mesh-derived features (regenerated meshes -> cache arrays)
# --------------------------------------------------------------------------
#
# The regenerated FEM meshes (meshes/, see README "Mesh artifacts") carry
# geometry the CSVs never had: how much boundary two grains share, its
# orientation, grain perimeters, and domain-edge contact. This build step
# measures them once and stores them as additional cache arrays, aligned
# with the existing CSR layout:
#
#   edge_blen.npy  (E,)  float64  exact shared-boundary length [m]
#   edge_nseg.npy  (E,)  int32    element edges resolving the interface
#   edge_nvec.npy  (E,2) float64  unit interface normal, pointing i -> j
#   perim.npy      (G,)  float64  grain perimeter incl. domain contact [m]
#   bnd_len.npy    (G,)  float64  contact length with the domain edge [m]
#
# Per-edge arrays follow edges.npy order exactly; per-grain arrays are in
# material order like every other node field.

_MESHGEN_ENV_READY = False


def _meshgen_modules():
    """Import the meshgen reference readers (lazy; adjusts PATH once so the
    yaml converter subprocess resolves to this interpreter, which has PyYAML)."""
    global _MESHGEN_ENV_READY
    import os
    import sys
    meshgen = Path(__file__).resolve().parent / "meshgen"
    if str(meshgen) not in sys.path:
        sys.path.insert(0, str(meshgen))
    if not _MESHGEN_ENV_READY:
        os.environ["PATH"] = (
            os.path.dirname(sys.executable) + os.pathsep + os.environ["PATH"]
        )
        _MESHGEN_ENV_READY = True
    import mesh_analysis
    import summit_driver
    return mesh_analysis, summit_driver


_MF_CFG = {}


def _mf_init(meshes_dir, tmp_dir):
    """Pool initializer: silence the chatty converter, stash config."""
    import os
    _MF_CFG.update(meshes=Path(meshes_dir), tmp=Path(tmp_dir))
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)
    os.close(devnull)


def _mf_worker(task):
    """Measure one realization's mesh. Returns
    (r, pairs (E_r,2), blen, nseg, tvec (E_r,2), perim (N_r,), bnd (N_r,))."""
    import gzip
    import shutil
    import tempfile

    r, n_grains = task
    mesh_analysis, summit_driver = _meshgen_modules()

    msh_gz = _MF_CFG["meshes"] / f"{r // 1000:03d}" / f"r{r:06d}.msh.gz"
    with tempfile.TemporaryDirectory(dir=_MF_CFG["tmp"]) as td:
        msh = Path(td) / "poly.msh"
        with gzip.open(msh_gz, "rb") as fin, open(msh, "wb") as fout:
            shutil.copyfileobj(fin, fout)
        yaml_mesh = Path(td) / "poly.mesh.yaml"
        converter = Path(__file__).resolve().parent / "meshgen" / "mesh_converters.py"
        summit_driver.convert_msh_to_yaml(converter, msh, yaml_mesh)
        _, nodes, elems, n_regions = mesh_analysis.read_polycrystal_mesh(yaml_mesh)
    if n_regions != n_grains:
        raise ValueError(f"r{r}: mesh has {n_regions} grains, cache says {n_grains}")

    # Classify every element edge by (owning materials, incidence count):
    #   2 owners           -> grain-boundary interface segment
    #   1 owner, 1 triangle -> domain-boundary segment
    #   1 owner, 2 triangles-> grain-interior segment (ignored)
    owners = {}
    for n1, n2, n3, mat in elems:
        for a, b in ((n1, n2), (n2, n3), (n1, n3)):
            key = (a, b) if a < b else (b, a)
            rec = owners.get(key)
            if rec is None:
                owners[key] = [mat, 0, 1]      # [mat_a, mat_b(0=none), count]
            else:
                if rec[0] != mat and rec[1] == 0:
                    rec[1] = mat
                rec[2] += 1

    seg_len = {}   # (mi, mj) 0-based, mi<mj -> [length, nseg, tx, ty]
    perim = np.zeros(n_grains)
    bnd = np.zeros(n_grains)
    for (a, b), (m1, m2, cnt) in owners.items():
        p, q = nodes[a - 1], nodes[b - 1]
        d = q - p
        ln = float(np.hypot(d[0], d[1]))
        if m2:  # interface between two grains
            key = (m1 - 1, m2 - 1) if m1 < m2 else (m2 - 1, m1 - 1)
            rec = seg_len.get(key)
            if rec is None:
                seg_len[key] = [ln, 1, d[0], d[1]]
            else:
                rec[0] += ln
                rec[1] += 1
                # face is straight: orient chords consistently before summing
                sgn = 1.0 if d[0] * rec[2] + d[1] * rec[3] >= 0 else -1.0
                rec[2] += sgn * d[0]
                rec[3] += sgn * d[1]
            perim[m1 - 1] += ln
            perim[m2 - 1] += ln
        elif cnt == 1:  # domain boundary
            perim[m1 - 1] += ln
            bnd[m1 - 1] += ln

    pairs = np.array(sorted(seg_len), dtype=np.int32).reshape(-1, 2)
    blen = np.array([seg_len[tuple(p)][0] for p in pairs])
    nseg = np.array([seg_len[tuple(p)][1] for p in pairs], dtype=np.int32)
    tvec = np.array([seg_len[tuple(p)][2:4] for p in pairs])
    return r, pairs, blen, nseg, tvec, perim, bnd


def build_mesh_features(cache_dir="cache", meshes_dir=None, workers=56,
                        verbose: bool = True) -> dict:
    """Measure boundary geometry from the regenerated meshes into the cache.

    Requires the mesh artifacts (meshes/<shard>/r<idx>.msh.gz, see README).
    Appends five arrays to the cache (edge_blen, edge_nseg, edge_nvec,
    perim, bnd_len); existing cache files are not touched.
    """
    from multiprocessing import Pool

    dst = Path(cache_dir)
    here = Path(__file__).resolve().parent
    meshes = Path(meshes_dir) if meshes_dir else here / "meshes"
    if (meshes / "meshes").is_dir():  # store root given; shards live in meshes/
        meshes = meshes / "meshes"
    if not meshes.exists():
        raise FileNotFoundError(f"mesh store not found: {meshes}")

    node_off = np.load(dst / "node_offsets.npy")
    edge_off = np.load(dst / "edge_offsets.npy")
    edges = np.load(dst / "edges.npy", mmap_mode="r")
    xy = np.load(dst / "xy.npy", mmap_mode="r")
    ngrains = np.load(dst / "ngrains.npy")
    n_real = ngrains.size
    G, E = int(node_off[-1]), int(edge_off[-1])

    def log(*a):
        if verbose:
            print(*a, flush=True)

    # per-realization workdirs on the mesh store's disk (the root fs is tiny)
    tmp = meshes.resolve().parent.parent / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)

    edge_blen = np.zeros(E)
    edge_nseg = np.zeros(E, dtype=np.int32)
    tvec_all = np.zeros((E, 2))
    perim = np.zeros(G)
    bnd_len = np.zeros(G)

    tasks = [(r, int(ngrains[r])) for r in range(n_real)]
    log(f"measuring {n_real} meshes with {workers} workers ...")
    with Pool(workers, initializer=_mf_init, initargs=(meshes, tmp)) as pool:
        for k, (r, pairs, blen, nseg, tvec, per, bnd) in enumerate(
                pool.imap_unordered(_mf_worker, tasks, chunksize=8)):
            es, ee = edge_off[r], edge_off[r + 1]
            if not np.array_equal(pairs, edges[es:ee]):
                raise ValueError(f"r{r}: mesh pair set != edges.npy slice")
            edge_blen[es:ee] = blen
            edge_nseg[es:ee] = nseg
            tvec_all[es:ee] = tvec
            s, e = node_off[r], node_off[r + 1]
            perim[s:e] = per
            bnd_len[s:e] = bnd
            if verbose and (k + 1) % 5000 == 0:
                log(f"  {k + 1}/{n_real}")

    # tangent -> unit normal, signed to point from grain i toward grain j
    tnorm = np.hypot(tvec_all[:, 0], tvec_all[:, 1])
    if (tnorm == 0).any():
        raise ValueError("zero-length face tangent")
    nvec = np.stack([-tvec_all[:, 1], tvec_all[:, 0]], axis=1) / tnorm[:, None]
    ecent = np.repeat(node_off[:-1], np.diff(edge_off).astype(np.int64))
    gi, gj = edges[:, 0] + ecent, edges[:, 1] + ecent
    dcent = np.asarray(xy)[gj] - np.asarray(xy)[gi]
    flip = np.einsum("ij,ij->i", nvec, dcent) < 0
    nvec[flip] *= -1.0

    # sanity: exact lengths are strictly positive; domain contact sums to the
    # square's perimeter; every perimeter bounds its largest incident face
    if not (edge_blen > 0).all():
        raise ValueError("non-positive boundary length")
    bnd_sum = np.add.reduceat(bnd_len, node_off[:-1])
    area = np.load(dst / "area.npy", mmap_mode="r")
    area_sum = np.add.reduceat(np.asarray(area), node_off[:-1])
    domain_edge = 4 * float(np.sqrt(area_sum.mean()))
    if not np.allclose(bnd_sum, domain_edge, rtol=1e-3):
        raise ValueError("sum of domain contact != 4 * domain edge")

    for name, arr in [("edge_blen", edge_blen), ("edge_nseg", edge_nseg),
                      ("edge_nvec", nvec), ("perim", perim),
                      ("bnd_len", bnd_len)]:
        np.save(dst / f"{name}.npy", arr)

    stats = {
        "n_realizations": n_real,
        "blen_min_m": float(edge_blen.min()),
        "blen_max_m": float(edge_blen.max()),
        "nseg_min": int(edge_nseg.min()),
        "perim_mean_m": float(perim.mean()),
        "boundary_grain_fraction": float((bnd_len > 0).mean()),
        "bnd_sum_rel_spread": float(bnd_sum.std() / bnd_sum.mean()),
        "source": "regenerated meshes (see README, Meshes)",
    }
    (dst / "mesh_features_stats.json").write_text(json.dumps(stats, indent=2))
    log("mesh features written:", json.dumps(stats, indent=2))
    return stats


# --------------------------------------------------------------------------
# Access
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Realization:
    """One microstructure + loading + solution. All node arrays in MATERIAL order."""

    index: int
    seed: int
    n_grains: int
    n_edges: int
    inputs: np.ndarray      # (6,)  exx exy eyy T g1 g2
    theta: np.ndarray       # (N,)  rad, [0, pi]
    area: np.ndarray        # (N,)  m^2
    xy: np.ndarray          # (N,2) m
    edges: np.ndarray       # (E,2) 0-based material ids, i < j
    energy: np.ndarray      # (N,)  J, integrated Helmholtz free energy
    dissip: np.ndarray      # (N,)  W/m, integrated dissipation
    edge_dissip: np.ndarray  # (E,)  W/m, Kapitza interface dissipation per edge
    region_to_material: np.ndarray  # (N,)

    # -- convenience views --------------------------------------------------
    @property
    def strain(self) -> np.ndarray:
        return self.inputs[:3]

    @property
    def temperature(self) -> float:
        return float(self.inputs[3])

    @property
    def grad(self) -> np.ndarray:
        return self.inputs[4:6]

    @property
    def energy_density(self) -> np.ndarray:
        return self.energy / self.area

    @property
    def dissip_density(self) -> np.ndarray:
        return self.dissip / self.area

    @property
    def degree(self) -> np.ndarray:
        return np.bincount(self.edges.ravel(), minlength=self.n_grains)

    def misorientation(self) -> np.ndarray:
        """|dtheta| across each edge, wrapped into [0, pi/2]."""
        d = np.abs(self.theta[self.edges[:, 0]] - self.theta[self.edges[:, 1]])
        return np.minimum(d, np.pi - d)

    def to_graph_dict(self, orientation_harmonic: int = 2) -> dict:
        """psaap-ml style graph dict. Lengths in um, areas in um^2.

        orientation_harmonic : encode theta as (cos m*theta, sin m*theta).
            m=1 reproduces the reference loader. m=2 or 4 respect the pi/2
            symmetry of a cubic crystal rotated about [001].
        """
        m = orientation_harmonic
        return {
            "n_node": self.n_grains,
            "n_edge": self.n_edges,
            "senders": np.concatenate([self.edges[:, 0], self.edges[:, 1]]),
            "receivers": np.concatenate([self.edges[:, 1], self.edges[:, 0]]),
            "positions": self.xy * 1e6,
            "orientations": np.stack(
                [np.cos(m * self.theta), np.sin(m * self.theta)], axis=1
            ),
            "area": self.area * 1e12,
            "energies": self.energy,
            "dissipation": self.dissip,
            "interface_dissipation": self.edge_dissip,
            "strain": self.strain,
            "temperature": self.temperature,
            "grad": self.grad,
            "edges": self.edges,
        }


class PolyDataset:
    """Memory-mapped access to the cached dataset.

    Whole-dataset flat arrays are exposed as attributes (``ds.theta``,
    ``ds.energy``, ...) for vectorized work; ``ds[i]`` returns a single
    :class:`Realization`.
    """

    _FIELDS = ("seed", "ngrains", "nedges", "inputs", "node_offsets",
               "edge_offsets", "theta", "area", "xy", "edges", "edge_dissip",
               "region_to_material", "energy", "dissip",
               "energy_region", "dissip_region")

    # mesh-derived arrays (build_mesh_features); optional -- None if not built
    _MESH_FIELDS = ("edge_blen", "edge_nseg", "edge_nvec", "perim", "bnd_len")

    def __init__(self, cache_dir, mmap: bool = True):
        self.dir = Path(cache_dir)
        if not (self.dir / "manifest.json").exists():
            raise FileNotFoundError(
                f"no cache in {self.dir}; run build_cache() first"
            )
        self.manifest = json.loads((self.dir / "manifest.json").read_text())
        mode = "r" if mmap else None
        for f in self._FIELDS:
            setattr(self, f, np.load(self.dir / f"{f}.npy", mmap_mode=mode))
        for f in self._MESH_FIELDS:
            p = self.dir / f"{f}.npy"
            setattr(self, f, np.load(p, mmap_mode=mode) if p.exists() else None)
        self.input_columns = self.manifest["input_columns"]

    # -- basics -------------------------------------------------------------
    def __len__(self) -> int:
        return int(self.manifest["n_realizations"])

    def __repr__(self) -> str:
        m = self.manifest
        return (f"PolyDataset({len(self)} realizations, {m['n_nodes']} grains, "
                f"{m['n_edges']} edges, N in [{m['ngrains_min']}, "
                f"{m['ngrains_max']}])")

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[k] for k in range(*i.indices(len(self)))]
        i = int(i)
        s, e = self.node_offsets[i], self.node_offsets[i + 1]
        es, ee = self.edge_offsets[i], self.edge_offsets[i + 1]
        return Realization(
            index=i,
            seed=int(self.seed[i]),
            n_grains=int(self.ngrains[i]),
            n_edges=int(self.nedges[i]),
            inputs=np.asarray(self.inputs[i]),
            theta=np.asarray(self.theta[s:e]),
            area=np.asarray(self.area[s:e]),
            xy=np.asarray(self.xy[s:e]),
            edges=np.asarray(self.edges[es:ee]),
            energy=np.asarray(self.energy[s:e]),
            dissip=np.asarray(self.dissip[s:e]),
            edge_dissip=np.asarray(self.edge_dissip[es:ee]),
            region_to_material=np.asarray(self.region_to_material[s:e]),
        )

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    # -- vectorized helpers -------------------------------------------------
    @property
    def node_realization(self) -> np.ndarray:
        """(n_nodes,) realization index for every grain -- for groupby ops."""
        if not hasattr(self, "_nr"):
            self._nr = np.repeat(np.arange(len(self)), self.ngrains)
        return self._nr

    @property
    def edge_realization(self) -> np.ndarray:
        if not hasattr(self, "_er"):
            self._er = np.repeat(np.arange(len(self)), self.nedges)
        return self._er

    def group_sum(self, node_values: np.ndarray) -> np.ndarray:
        """Sum a per-grain array within each realization -> (n_realizations,)."""
        return np.add.reduceat(np.asarray(node_values), self.node_offsets[:-1])

    def group_mean(self, node_values: np.ndarray) -> np.ndarray:
        return self.group_sum(node_values) / self.ngrains

    def group_std(self, node_values: np.ndarray) -> np.ndarray:
        v = np.asarray(node_values)
        mu = np.repeat(self.group_mean(v), self.ngrains)
        return np.sqrt(self.group_sum((v - mu) ** 2) / self.ngrains)

    # -- tabular summary ----------------------------------------------------
    def summary_frame(self):
        """Per-realization summary table (pandas) -- the EDA workhorse."""
        import pandas as pd

        area = np.asarray(self.area)
        eng, dis = np.asarray(self.energy), np.asarray(self.dissip)
        ed, dd = eng / area, dis / area
        cols = {"seed": self.seed, "n_grains": self.ngrains, "n_edges": self.nedges}
        cols.update({c: self.inputs[:, k] for k, c in enumerate(self.input_columns)})
        cols.update({
            "energy_sum": self.group_sum(eng),
            "energy_mean": self.group_mean(eng),
            "energy_std": self.group_std(eng),
            "energy_density_mean": self.group_mean(ed),
            "energy_density_std": self.group_std(ed),
            "dissip_sum": self.group_sum(dis),
            "dissip_mean": self.group_mean(dis),
            "dissip_std": self.group_std(dis),
            "dissip_density_mean": self.group_mean(dd),
            "dissip_density_std": self.group_std(dd),
            "area_mean": self.group_mean(area),
            "area_std": self.group_std(area),
            "theta_mean": self.group_mean(np.asarray(self.theta)),
        })
        return pd.DataFrame(cols)

    # -- integrity ----------------------------------------------------------
    def validate(self, n_sample: int = 500, rng_seed: int = 0) -> dict:
        """Re-check the invariants the cache is supposed to guarantee."""
        rng = np.random.default_rng(rng_seed)
        idx = rng.choice(len(self), min(n_sample, len(self)), replace=False)
        report = {}

        report["finite_energy"] = bool(np.isfinite(self.energy).all())
        report["finite_dissip"] = bool(np.isfinite(self.dissip).all())
        report["dissip_positive"] = bool((np.asarray(self.dissip) > 0).all())
        report["finite_edge_dissip"] = bool(np.isfinite(self.edge_dissip).all())
        report["edge_dissip_nonnegative"] = bool(
            (np.asarray(self.edge_dissip) >= 0).all()
        )
        report["theta_in_range"] = bool(
            (np.asarray(self.theta) >= 0).all()
            and (np.asarray(self.theta) <= np.pi + 1e-9).all()
        )
        report["duplicate_seeds"] = int(len(self) - np.unique(self.seed).size)

        edge_ok = degree_ok = True
        for i in idx:
            r = self[i]
            if r.edges.size:
                if r.edges.min() < 0 or r.edges.max() >= r.n_grains:
                    edge_ok = False
                if (r.edges[:, 0] >= r.edges[:, 1]).any():
                    edge_ok = False
            if (r.degree == 0).any():
                degree_ok = False
        report["edges_in_range_and_sorted"] = edge_ok
        report["no_isolated_nodes"] = degree_ok

        # alignment: integrated energy must track grain area
        c_ok, c_bad = [], []
        for i in idx[:200]:
            r = self[i]
            c_ok.append(np.corrcoef(np.abs(r.energy), r.area)[0, 1])
            shuf = r.energy[r.region_to_material]  # deliberately wrong
            c_bad.append(np.corrcoef(np.abs(shuf), r.area)[0, 1])
        report["corr_absenergy_area_aligned"] = float(np.nanmean(c_ok))
        report["corr_absenergy_area_misaligned"] = float(np.nanmean(c_bad))
        report["alignment_ok"] = bool(np.nanmean(c_ok) > 0.5)

        area_sum = self.group_sum(np.asarray(self.area))
        report["area_sum_mean_m2"] = float(area_sum.mean())
        report["area_sum_rel_spread"] = float(area_sum.std() / area_sum.mean())
        return report


# --------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sp = ap.add_subparsers(dest="cmd", required=False)
    b = sp.add_parser("build", help="CSVs -> base cache arrays")
    b.add_argument("src_dir")
    b.add_argument("cache_dir", nargs="?", default="cache")
    mf = sp.add_parser("mesh-features", help="meshes -> boundary-geometry arrays")
    mf.add_argument("cache_dir", nargs="?", default="cache")
    mf.add_argument("meshes_dir", nargs="?", default=None)
    mf.add_argument("--workers", type=int, default=56)
    v = sp.add_parser("validate", help="inspect + revalidate a cache")
    v.add_argument("cache_dir", nargs="?", default="cache")
    args, extra = ap.parse_known_args()

    if args.cmd == "build":
        build_cache(args.src_dir, args.cache_dir)
    elif args.cmd == "mesh-features":
        build_mesh_features(args.cache_dir, meshes_dir=args.meshes_dir,
                            workers=args.workers)
    else:
        cache_dir = getattr(args, "cache_dir", None) or (extra[0] if extra else "cache")
        ds = PolyDataset(cache_dir)
        print(ds)
        print(json.dumps(ds.validate(), indent=2, default=str))
