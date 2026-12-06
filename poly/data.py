"""Cache loading, verification gate, and realization-level splitting.

Cache spec (data/README.md, "Cache"): flat CSR-style .npy arrays,
all per-grain arrays in MATERIAL order and mutually aligned. Loaded with
mmap_mode="r" so nothing is pulled into RAM until touched.

Split protocol (FIXED — never deviate):
    test = np.random.default_rng(0).random(Nr) < 0.20
    val  = 10% of the remaining train realizations, rng seed 1
Splits are always BY REALIZATION, never by grain.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DEFAULT_CACHE = Path(__file__).resolve().parents[1] / "data" / "cache"


@dataclass
class Cache:
    root: Path
    manifest: dict
    # per-realization
    ngrains: np.ndarray      # (Nr,) int32
    nedges: np.ndarray       # (Nr,) int32
    seed: np.ndarray         # (Nr,) int64
    inputs: np.ndarray       # (Nr, 6) float64 [exx, exy, eyy, T, g1, g2]
    node_offsets: np.ndarray  # (Nr+1,) int64
    edge_offsets: np.ndarray  # (Nr+1,) int64
    # per-grain
    theta: np.ndarray        # (G,) float64 in-plane crystal angle
    area: np.ndarray         # (G,) float64
    xy: np.ndarray           # (G, 2) float64
    energy: np.ndarray       # (G,) float64  signed Joules
    dissip: np.ndarray       # (G,) float64  strictly positive W/m
    # per-edge
    edges: np.ndarray        # (E, 2) int32, LOCAL ids, undirected, i<j
    edge_dissip: np.ndarray  # (E,) float64  Kapitza interface dissipation [W/m], >= 0
    # lazily built derived indices
    _rep_idx: np.ndarray | None = field(default=None, repr=False)
    _edge_rep_idx: np.ndarray | None = field(default=None, repr=False)
    # mesh-derived arrays (built by data/polydata.py mesh-features
    # from the regenerated meshes; None if absent)
    blen: np.ndarray | None = None      # (E,) exact shared-boundary length [m]
    nseg: np.ndarray | None = None      # (E,) int32 element edges per interface
    nvec: np.ndarray | None = None      # (E,2) unit interface normal, i -> j
    perim: np.ndarray | None = None     # (G,) perimeter incl. domain contact [m]
    bnd_len: np.ndarray | None = None   # (G,) domain-edge contact length [m]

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


def load_cache(cache_dir: str | Path = DEFAULT_CACHE) -> Cache:
    root = Path(cache_dir)
    with open(root / "manifest.json") as f:
        manifest = json.load(f)

    def mm(name):
        return np.load(root / f"{name}.npy", mmap_mode="r")

    def mm_opt(name):
        p = root / f"{name}.npy"
        return np.load(p, mmap_mode="r") if p.exists() else None

    return Cache(
        root=root,
        manifest=manifest,
        ngrains=mm("ngrains"),
        nedges=mm("nedges"),
        seed=mm("seed"),
        inputs=mm("inputs"),
        node_offsets=mm("node_offsets"),
        edge_offsets=mm("edge_offsets"),
        theta=mm("theta"),
        area=mm("area"),
        xy=mm("xy"),
        energy=mm("energy"),
        dissip=mm("dissip"),
        edges=mm("edges"),
        edge_dissip=mm("edge_dissip"),
        blen=mm_opt("edge_blen"),
        nseg=mm_opt("edge_nseg"),
        nvec=mm_opt("edge_nvec"),
        perim=mm_opt("perim"),
        bnd_len=mm_opt("bnd_len"),
    )


def verify_cache(c: Cache) -> list[str]:
    """Verification gate for the cache layout. Returns a list of failure strings (empty = pass)."""
    fails: list[str] = []

    def check(cond: bool, msg: str):
        if not cond:
            fails.append(msg)

    # expected counts come from the cache manifest (written at build time)
    nr_exp = int(c.manifest["n_realizations"])
    g_exp = int(c.manifest["n_nodes"])
    e_exp = int(c.manifest["n_edges"])
    check(c.Nr == nr_exp, f"Nr={c.Nr} != {nr_exp}")
    check(c.G == g_exp, f"node_offsets[-1]={c.G} != {g_exp}")
    check(c.E == e_exp, f"edge_offsets[-1]={c.E} != {e_exp}")
    check(c.inputs.shape == (c.Nr, 6), f"inputs shape {c.inputs.shape}")
    check(c.node_offsets.shape == (c.Nr + 1,), "node_offsets shape")
    check(c.edge_offsets.shape == (c.Nr + 1,), "edge_offsets shape")
    for name in ("theta", "area", "energy", "dissip"):
        arr = getattr(c, name)
        check(arr.shape == (c.G,), f"{name} shape {arr.shape}")
    check(c.xy.shape == (c.G, 2), f"xy shape {c.xy.shape}")
    check(c.edges.shape == (c.E, 2), f"edges shape {c.edges.shape}")
    check(
        np.array_equal(np.diff(c.node_offsets), c.ngrains),
        "node_offsets diffs != ngrains",
    )
    check(
        np.array_equal(np.diff(c.edge_offsets), c.nedges),
        "edge_offsets diffs != nedges",
    )

    # ordering sanity anchor
    a = np.asarray(c.area, dtype=np.float64)
    e_abs = np.abs(np.asarray(c.energy, dtype=np.float64))
    corr = np.corrcoef(e_abs, a)[0, 1]
    check(corr > 0.5, f"corr(|energy|, area)={corr:.4f} <= 0.5")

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

    # edges within each realization's node range, i<j
    ed = np.asarray(c.edges)
    ng_per_edge = np.asarray(c.ngrains)[c.edge_rep_idx()]
    check(int(ed.min()) >= 0, "negative edge index")
    check(bool((ed.max(axis=1) < ng_per_edge).all()), "edge index >= ngrains of its realization")
    check(bool((ed[:, 0] < ed[:, 1]).all()), "edges not strictly i<j")

    return fails


def verify_mesh_features(c: Cache) -> list[str]:
    """Gate for the optional mesh-derived arrays. Empty = pass.

    Fails if the arrays are absent — callers that need them must not fall
    back silently to the centroid-distance proxies."""
    fails: list[str] = []

    def check(cond: bool, msg: str):
        if not cond:
            fails.append(msg)

    if any(getattr(c, n) is None for n in ("blen", "nseg", "nvec", "perim", "bnd_len")):
        return ["mesh-derived arrays missing — run polydata.py mesh-features"]
    check(c.blen.shape == (c.E,), f"blen shape {c.blen.shape}")
    check(c.nseg.shape == (c.E,), f"nseg shape {c.nseg.shape}")
    check(c.nvec.shape == (c.E, 2), f"nvec shape {c.nvec.shape}")
    check(c.perim.shape == (c.G,), f"perim shape {c.perim.shape}")
    check(c.bnd_len.shape == (c.G,), f"bnd_len shape {c.bnd_len.shape}")
    check(float(np.asarray(c.blen).min()) > 0.0, "blen not strictly positive")
    check(int(np.asarray(c.nseg).min()) >= 1, "nseg < 1")
    check(float(np.asarray(c.perim).min()) > 0.0, "perim not strictly positive")
    check(float(np.asarray(c.bnd_len).min()) >= 0.0, "negative bnd_len")
    nrm = np.abs(np.einsum("ij,ij->i", np.asarray(c.nvec), np.asarray(c.nvec)) - 1.0)
    check(float(nrm.max()) < 1e-9, "nvec not unit-norm")
    return fails


def make_split(Nr: int):
    """Fixed split. Returns boolean masks (train, val, test) over realizations.

    train excludes val; train|val has 39,532 realizations, test 9,886.
    """
    test = np.random.default_rng(0).random(Nr) < 0.20
    train_ids = np.where(~test)[0]
    val_pick = np.random.default_rng(1).random(train_ids.size) < 0.10
    val = np.zeros(Nr, dtype=bool)
    val[train_ids[val_pick]] = True
    train = ~test & ~val
    return train, val, test


def grain_mask(c: Cache, real_mask: np.ndarray) -> np.ndarray:
    """(G,) bool mask of grains belonging to the masked realizations."""
    return real_mask[c.rep_idx()]


def subset_sizes(c: Cache, real_mask: np.ndarray) -> np.ndarray:
    """Grain counts of the masked realizations, in order (for reduceat)."""
    return np.asarray(c.ngrains)[real_mask].astype(np.int64)
