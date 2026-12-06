"""Cache loading and verification gate for the 3D dataset.

The 3D counterpart of poly/data.py, kept separate from the 2D read path.
Built by data/3D/polydata3d.py; same CSR layout, all per-grain arrays in
MATERIAL order.

What differs from the 2D Cache:
    inputs   (Nr, 10)  exx eyy ezz eyz exz exy T g1 g2 g3  -- Voigt order,
                       where 2D is (Nr, 6) with shear FIRST: exx exy eyy
    xyz      (G, 3)    centroid [m]        (2D: xy, (G, 2))
    vol      (G,)      grain volume [m^3]  (2D: area, [m^2])
    dissip   (G,)      [W]                 (2D: [W/m])
    nvec     (E, 3)    interface normal    (2D: (E, 2))
    surf/bnd_area      grain surface area and domain-face contact [m^2]
                       (2D: perim/bnd_len, [m])

The split protocol is not duplicated -- make_split, grain_mask and subset_sizes
are imported from poly.data so 2D and 3D split identically.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from poly.data import grain_mask, make_split, subset_sizes  # noqa: F401  (re-export)

DEFAULT_CACHE = Path(__file__).resolve().parents[1] / "data" / "3D" / "cache"

N_INPUTS = 10
DIM = 3


@dataclass
class Cache3D:
    root: Path
    manifest: dict
    # per-realization
    ngrains: np.ndarray      # (Nr,) int32
    nedges: np.ndarray       # (Nr,) int32
    seed: np.ndarray         # (Nr,) int64
    inputs: np.ndarray       # (Nr,10) float64 [exx eyy ezz eyz exz exy T g1 g2 g3]
    node_offsets: np.ndarray  # (Nr+1,) int64
    edge_offsets: np.ndarray  # (Nr+1,) int64
    # per-grain
    theta: np.ndarray        # (G,) float64  rotation ANGLE |rv| in [0, pi]
    vol: np.ndarray          # (G,) float64  grain volume [m^3]
    xyz: np.ndarray          # (G, 3) float64  volume-weighted centroid [m]
    energy: np.ndarray       # (G,) float64  signed Joules
    dissip: np.ndarray       # (G,) float64  strictly positive W
    rotvec: np.ndarray       # (G, 3) float64  raw rotation vector theta*axis
    caxis: np.ndarray        # (G, 3) float64  unit c-axis, lab frame, c = R^T z
                             #  (third row of R; see polydata3d.caxis_from_rotvec)
    # per-edge
    edges: np.ndarray        # (E, 2) int32, LOCAL ids, undirected, i<j
    edge_dissip: np.ndarray  # (E,) float64  Kapitza interface dissipation [W], >= 0
    # lazily built derived indices
    _rep_idx: np.ndarray | None = field(default=None, repr=False)
    _edge_rep_idx: np.ndarray | None = field(default=None, repr=False)
    # mesh-derived arrays (None if absent)
    # Names differ from the 2D cache because the quantities do: a shared
    # boundary is an AREA here, not a length. 2D -> 3D mapping:
    #   edge_blen -> iface_area,  edge_nseg -> nfacet,  perim -> surf,
    #   bnd_len   -> bnd_area,    edge_nvec -> nvec (3 components)
    iface_area: np.ndarray | None = None  # (E,) shared interface area [m^2]
    nfacet: np.ndarray | None = None      # (E,) int32 triangles resolving it
    nvec: np.ndarray | None = None        # (E,3) unit interface normal, i -> j
    surf: np.ndarray | None = None        # (G,) grain surface area incl. domain [m^2]
    bnd_area: np.ndarray | None = None    # (G,) contact area with the domain [m^2]

    @property
    def area(self) -> np.ndarray:
        """2D-name alias for the grain VOLUME, so shared harness code
        (poly/evaluate.py's density view, diagnostics) duck-types across
        dimensions. The energy density target in 3D is energy/vol [J/m³]."""
        return self.vol

    @property
    def Nr(self) -> int:
        return len(self.ngrains)

    @property
    def G(self) -> int:
        return int(self.node_offsets[-1])

    @property
    def E(self) -> int:
        return int(self.edge_offsets[-1])

    def rep_idx(self) -> np.ndarray:
        """(G,) int32: realization index of every grain."""
        if self._rep_idx is None:
            self._rep_idx = np.repeat(
                np.arange(self.Nr, dtype=np.int32), self.ngrains
            )
        return self._rep_idx

    def edge_rep_idx(self) -> np.ndarray:
        """(E,) int32: realization index of every edge."""
        if self._edge_rep_idx is None:
            self._edge_rep_idx = np.repeat(
                np.arange(self.Nr, dtype=np.int32), self.nedges
            )
        return self._edge_rep_idx

    def edges_global(self) -> np.ndarray:
        """(E, 2) int64: edges with GLOBAL node ids."""
        base = np.asarray(self.node_offsets[:-1])[self.edge_rep_idx()]
        return self.edges.astype(np.int64) + base[:, None]

    def degree(self) -> np.ndarray:
        """(G,) int64: undirected degree of every grain."""
        eg = self.edges_global()
        return np.bincount(eg.ravel(), minlength=self.G)


def load_cache_3d(cache_dir: str | Path = DEFAULT_CACHE) -> Cache3D:
    root = Path(cache_dir)
    with open(root / "manifest.json") as f:
        manifest = json.load(f)
    if int(manifest.get("dim", 0)) != DIM:
        raise ValueError(
            f"{root}: manifest dim={manifest.get('dim')} -- not a 3D cache "
            f"(use poly.data.load_cache for the 2D ones)"
        )

    def mm(name):
        return np.load(root / f"{name}.npy", mmap_mode="r")

    def mm_opt(name):
        p = root / f"{name}.npy"
        return np.load(p, mmap_mode="r") if p.exists() else None

    return Cache3D(
        root=root,
        manifest=manifest,
        ngrains=mm("ngrains"),
        nedges=mm("nedges"),
        seed=mm("seed"),
        inputs=mm("inputs"),
        node_offsets=mm("node_offsets"),
        edge_offsets=mm("edge_offsets"),
        theta=mm("theta"),
        vol=mm("vol"),
        xyz=mm("xyz"),
        energy=mm("energy"),
        dissip=mm("dissip"),
        rotvec=mm("rotvec"),
        caxis=mm("caxis"),
        edges=mm("edges"),
        edge_dissip=mm("edge_dissip"),
        iface_area=mm_opt("iface_area"),
        nfacet=mm_opt("nfacet"),
        nvec=mm_opt("nvec"),
        surf=mm_opt("surf"),
        bnd_area=mm_opt("bnd_area"),
    )


def verify_cache_3d(c: Cache3D) -> list[str]:
    """Verification gate for the 3D cache layout. Empty list = pass."""
    fails: list[str] = []

    def check(cond: bool, msg: str):
        if not cond:
            fails.append(msg)

    nr_exp = int(c.manifest["n_realizations"])
    g_exp = int(c.manifest["n_nodes"])
    e_exp = int(c.manifest["n_edges"])
    check(c.Nr == nr_exp, f"Nr={c.Nr} != {nr_exp}")
    check(c.G == g_exp, f"node_offsets[-1]={c.G} != {g_exp}")
    check(c.E == e_exp, f"edge_offsets[-1]={c.E} != {e_exp}")
    check(c.inputs.shape == (c.Nr, N_INPUTS), f"inputs shape {c.inputs.shape}")
    check(c.node_offsets.shape == (c.Nr + 1,), "node_offsets shape")
    check(c.edge_offsets.shape == (c.Nr + 1,), "edge_offsets shape")
    for name in ("theta", "vol", "energy", "dissip"):
        arr = getattr(c, name)
        check(arr.shape == (c.G,), f"{name} shape {arr.shape}")
    for name in ("xyz", "rotvec", "caxis"):
        arr = getattr(c, name)
        check(arr.shape == (c.G, 3), f"{name} shape {arr.shape}")
    check(c.edges.shape == (c.E, 2), f"edges shape {c.edges.shape}")
    check(
        np.array_equal(np.diff(c.node_offsets), c.ngrains),
        "node_offsets diffs != ngrains",
    )
    check(
        np.array_equal(np.diff(c.edge_offsets), c.nedges),
        "edge_offsets diffs != nedges",
    )

    # ordering sanity anchor: a bigger grain carries more energy, so the
    # correlation collapses to ~0 if the region->material permutation is lost.
    v = np.asarray(c.vol, dtype=np.float64)
    e_abs = np.abs(np.asarray(c.energy, dtype=np.float64))
    corr = np.corrcoef(e_abs, v)[0, 1]
    check(corr > 0.5, f"corr(|energy|, vol)={corr:.4f} <= 0.5")

    d = np.asarray(c.dissip)
    check(float(d.min()) > 0.0, f"dissip min={d.min()} not > 0")

    ed_d = np.asarray(c.edge_dissip)
    check(ed_d.shape == (c.E,), f"edge_dissip shape {ed_d.shape}")
    check(bool(np.isfinite(ed_d).all()), "edge_dissip has non-finite values")
    check(float(ed_d.min()) >= 0.0, f"edge_dissip min={ed_d.min()} < 0")

    th = np.asarray(c.theta)
    check(
        float(th.min()) >= 0.0 and float(th.max()) <= np.pi + 1e-12,
        f"theta range [{th.min()}, {th.max()}] outside [0, pi]",
    )
    cn = np.abs(np.einsum("ij,ij->i", np.asarray(c.caxis), np.asarray(c.caxis)) - 1.0)
    check(float(cn.max()) < 1e-12, "caxis not unit-norm")

    # Volumes fill the cube (1e-15 m^3), one realization at a time. The 1e-4
    # relative tolerance catches a dropped or duplicated grain (>= 1/400 =
    # 2.5e-3 relative) with a wide margin while admitting the ~1e-5 relative
    # volume deficit of the tetrahedral meshing.
    vsum = np.add.reduceat(v, np.asarray(c.node_offsets[:-1]))
    off_by = np.abs(vsum / 1e-15 - 1.0)
    check(float(off_by.max()) < 1e-4,
          f"{int((off_by >= 1e-4).sum())} realizations' grain volumes do not sum "
          f"to the domain volume (worst {off_by.max():.2e} relative)")

    # edges within each realization's node range, i<j
    ed = np.asarray(c.edges)
    ng_per_edge = np.asarray(c.ngrains)[c.edge_rep_idx()]
    check(int(ed.min()) >= 0, "negative edge index")
    check(bool((ed.max(axis=1) < ng_per_edge).all()),
          "edge index >= ngrains of its realization")
    check(bool((ed[:, 0] < ed[:, 1]).all()), "edges not strictly i<j")

    return fails


def verify_mesh_features_3d(c: Cache3D) -> list[str]:
    """Gate for the optional mesh-derived arrays. Empty = pass.

    Fails if the arrays are absent — callers that need them must not fall back
    silently to the centroid-distance proxies."""
    fails: list[str] = []

    def check(cond: bool, msg: str):
        if not cond:
            fails.append(msg)

    names = ("iface_area", "nfacet", "nvec", "surf", "bnd_area")
    if any(getattr(c, n) is None for n in names):
        return ["mesh-derived arrays missing — run polydata3d.py mesh-features"]
    check(c.iface_area.shape == (c.E,), f"iface_area shape {c.iface_area.shape}")
    check(c.nfacet.shape == (c.E,), f"nfacet shape {c.nfacet.shape}")
    check(c.nvec.shape == (c.E, 3), f"nvec shape {c.nvec.shape}")
    check(c.surf.shape == (c.G,), f"surf shape {c.surf.shape}")
    check(c.bnd_area.shape == (c.G,), f"bnd_area shape {c.bnd_area.shape}")
    check(float(np.asarray(c.iface_area).min()) > 0.0,
          "iface_area not strictly positive")
    check(int(np.asarray(c.nfacet).min()) >= 1, "nfacet < 1")
    check(float(np.asarray(c.surf).min()) > 0.0, "surf not strictly positive")
    check(float(np.asarray(c.bnd_area).min()) >= 0.0, "negative bnd_area")
    nrm = np.abs(np.einsum("ij,ij->i", np.asarray(c.nvec), np.asarray(c.nvec)) - 1.0)
    check(float(nrm.max()) < 1e-9, "nvec not unit-norm")
    return fails
