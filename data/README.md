# SiC polycrystal thermomechanics dataset

Per-grain thermomechanical response of polycrystalline SiC under random loading:
**49,418 realizations, 7,633,166 grains, 20,798,589 adjacency edges.** Each
realization is a random 2D Voronoi microstructure (10–300 grains) on a
**10 μm × 10 μm** domain, solved as two uncoupled FEM problems on the same mesh
(homogenization split per Temizer & Wriggers, JMPS 2011). Targets: per-grain
integrated Helmholtz free energy (mechanical) and integrated dissipation (thermal).

## Physics

**Microstructure.** 2D Voronoi tessellation (Neper) on `square(1e-5, 1e-5)` [m];
every grain carries a random crystal orientation θ ∈ [0, π] (rotation about [001]).
Triangulated by Gmsh with element sizes `clmin = d/30`, `clmax = d/3` where
`d = 1e-4/√ngrains` — i.e. the size scale is 10× the mean grain diameter, so grains
are coarsely resolved (small grains by only a few elements).

**Mechanical problem.** Plane-strain anisotropic elasticity with thermal
expansion. Cubic SiC in every grain — C₁₁ = 395 GPa, C₁₂ = 57.8 GPa,
C₄₄ = 236 GPa — rotated by the grain orientation; isotropic CTE α = 4×10⁻⁶ K⁻¹;
reference temperature T₀ = 0. Affine Dirichlet BCs on all four edges
(u = ε·x for the prescribed macroscopic strain); uniform T enters as a material
parameter. Per-grain target: q = ½ ε:C:ε − ε:C:α·(T − T₀) integrated over the
grain [J].

**Thermal problem.** Steady-state heat conduction, κ = 320 W/(m·K),
ρ = 3220 kg/m³, Cv = 750 J/(kg·K). Affine Dirichlet BCs θ = g₁·x + g₂·y on all
four edges. Grain boundaries carry Kapitza resistance (thermal interface
conductance): a temperature jump across each boundary proportional to the heat
flux. Per-grain target: D = ½ κ |∇θ|² integrated over the grain [W/m].

## Directory layout

| Path | Content |
|---|---|
| `*.csv` | 9 raw per-realization tables (formats below) + `mesh_validation.csv` |
| `cache/` | flat columnar `.npy` cache built by `polydata.py` (build steps below) |
| `meshes/` | symlink → `/data/NFS/potato/juschmid/psaap-iv/thermo_elasticity_meshes` — all 49,418 FEM meshes (gitignored; 3.8 GB) |
| `meshgen/` | mesh generation: producer meshing scripts (`summit_driver.py`, `mesh_analysis.py`, `mesh_converters.py`, verbatim) + `generate_meshes.py` |
| `mesh_validation.csv` | one row per realization: mesh-vs-CSV validation status and diffs |
| `polydata.py` | cache builder + `PolyDataset` loader |

## Raw CSV files

One row per realization; the row index is the realization index in every file.

| File | Header | Columns | Per-row format |
|------|--------|---------|----------------|
| `physical_inputs.csv` | `exx,exy,eyy,T,g1,g2` | 6 | loading parameters |
| `realization_metadata.csv` | `seed,ngrains` | 2 | Neper seed, grain count |
| `grain_orientations.csv` | none | N | θ₁ … θ_N |
| `grain_centroids.csv` | none | 3N | area₁,cx₁,cy₁, … |
| `edges.csv` | none | 2E | mat_i₁,mat_j₁, … |
| `mechanical_energies.csv` | none | N | energy₁ … energy_N |
| `thermal_dissipation.csv` | none | N | dissipation₁ … dissipation_N |
| `interface_dissipation.csv` | none | 3E | mat_i₁,mat_j₁,D₁, … (**1-based** ids) |
| `region_to_material.csv` | none | N | mat_idx₁ … mat_idx_N |

N = grains, E = undirected adjacency edges of that realization (both vary by row).

**Two grain orderings.** Orientations, centroids and edges are in **material
order** (Neper grain ids, 0-based in `edges.csv`). The solver outputs —
energies, dissipation — are in **region order** (the order the sumMIT solver
iterates mesh element groups). `region_to_material[j] = K` means: the energy in
column `j` belongs to the grain whose orientation is in column `K`. The cache
resolves this permutation once at build time; every cache array is in material
order.

**Physical units and ranges** (ranges are those of the stored data):

| Quantity | Unit | Range / notes |
|----------|------|---------------|
| Strain exx, exy, eyy | — | ±1e-4 |
| Temperature T | K | ±50, offset from T₀ = 0 |
| Gradient g1, g2 | K/m | ±1, applied as θ = g₁·x + g₂·y |
| Grain area | m² | 6.1e-16 – 3.9e-11; sums to 1.0e-10 per realization |
| Centroid cx, cy | m | [0, 1e-5]², area-weighted |
| Orientation θ | rad | [0, π], about [001] |
| Energy | J | signed; integrated Helmholtz free energy |
| Dissipation | W/m | strictly positive; spans ~9 decades |
| Interface dissipation | W/m | per edge, ≥ 0; per realization sums to ≈0.93× the grain total |
| Edge indices | — | 0-based material ids, undirected, deduplicated, i<j (`interface_dissipation.csv` alone is 1-based; same pairs, same order) |

## Meshes

Every realization's mesh, gzipped, sharded 1,000 per directory:

```
<store>/meshes/<idx//1000:03d>/r<idx:06d>.tess.gz   Neper tessellation (exact grain polygons)
                              r<idx:06d>.geo.gz    Gmsh input geometry
                              r<idx:06d>.msh.gz    triangulated FEM mesh (msh 4.1)
<store>/mesh_manifest.csv                           per-realization generation/validation log
```

The `meshes/` symlink here points at the store root; shard directories live
under its `meshes/` subdirectory.

The generation is deterministic in the stored `(seed, ngrains)`:

```
neper -T -n <ngrains> -dim 2 -format geo,tess -id <seed> -o poly \
      -domain "square(1e-5,1e-5)"
gmsh poly.geo -2 -format msh -o poly.msh -v 1 -clmin <d/30> -clmax <d/3>
      # d = 1e-4/sqrt(ngrains)
```

Tool versions: neper 4.10.1 (source build), gmsh 4.15.2 (official binary) — full
build recipe in `meshgen/TOOLS.txt`. `meshgen/generate_meshes.py` regenerates any
subset (parallel, resumable, byte-deterministic output) and validates each mesh
against the CSVs:

```bash
python meshgen/generate_meshes.py --store <dir> \
    [--start I --count N | --indices i,j,k] \
    [--neper PATH] [--gmsh PATH] [--workers 56]
```

The `--store`, `--neper` and `--gmsh` defaults are absolute paths on this
machine (the live store above and the tool builds under
`/data/NFS/potato/juschmid/psaap-iv/tools`); on any other setup, or to produce
a separate store, pass them explicitly. Validation status per realization is
in `mesh_validation.csv`: every mesh reproduces `edges.csv` exactly and
`grain_centroids.csv` with max abs diff 0.0.

Adjacency is defined on the mesh: two grains are adjacent iff they share an
element edge (`meshgen/mesh_analysis.py`); each pair appears once as
`(mat_i, mat_j)`, `mat_i < mat_j`, 0-based.

The solver-ready YAML mesh is derived from the `.msh` by
`meshgen/mesh_converters.py` plus the post-edits in
`summit_driver.convert_msh_to_yaml()` (CG→DG rename, z-strip, line/point group
removal).

## Cache

Built from this directory in two build steps plus a revalidation pass (run
from `data/`):

```bash
# 1. CSVs -> base arrays (~60 s)
python polydata.py build . cache

# 2. meshes -> boundary-geometry arrays (~12 min, 56 workers)
#    reads the mesh store via the meshes/ symlink; create it first if absent:
#    ln -s <store-dir> meshes   (or pass the store as a second argument)
python polydata.py mesh-features cache [meshes_dir]

# 3. inspect + revalidate invariants
python polydata.py validate cache
```

Flat CSR layout: one contiguous array per field plus `node_offsets` /
`edge_offsets` (realization i = `slice(off[i], off[i+1])`). All per-grain arrays
in material order.

| Arrays (step 1) | Shape | Content |
|---|---|---|
| `seed, ngrains, nedges` | (Nr,) | per-realization metadata |
| `inputs` | (Nr, 6) | exx, exy, eyy, T, g1, g2 |
| `node_offsets, edge_offsets` | (Nr+1,) | CSR offsets |
| `theta, area, energy, dissip` | (G,) | per-grain fields |
| `xy` | (G, 2) | centroids [m] |
| `edges` | (E, 2) | local 0-based pairs, i<j |
| `edge_dissip` | (E,) | Kapitza interface dissipation [W/m], ≥ 0, `edges` order |
| `region_to_material, energy_region, dissip_region` | — | provenance only |

| Arrays (step 2, mesh-derived) | Shape | Content |
|---|---|---|
| `edge_blen` | (E,) | exact shared-boundary length [m], > 0 |
| `edge_nseg` | (E,) | element edges resolving the interface |
| `edge_nvec` | (E, 2) | unit interface normal, grain i → j |
| `perim` | (G,) | exact grain perimeter incl. domain contact [m] |
| `bnd_len` | (G,) | domain-edge contact length [m] (0 for the ~74% interior grains) |

The modeling-side gates for these arrays are
`poly/data.py::verify_cache` and `verify_mesh_features`.

## Loading

```python
from polydata import PolyDataset

ds = PolyDataset("cache")        # memory-mapped, instant
r = ds[0]                        # one Realization, all arrays material-order
r.theta, r.area, r.edges         # (N,), (N,), (E,2)
r.energy, r.dissip               # solver outputs, already material-order
r.degree, r.misorientation()     # derived per-grain / per-edge quantities
g = r.to_graph_dict()            # senders/receivers graph dict (μm, μm²)

ds.theta, ds.energy              # whole-dataset flat arrays (vectorized work)
ds.group_mean(ds.dissip)         # per-realization aggregation
ds.validate()                    # invariant report
```

## Visualization

```bash
cd ..
python scripts/plot_mesh.py 5                          # grains by orientation
python scripts/plot_mesh.py 5 --color-by dissipation   # log10 D on the mesh
python scripts/plot_mesh.py 446 --color-by grain --no-elements
```

## Provenance

Generated by the sumMIT pipeline (`meshgen/summit_driver.py`, producer script kept
verbatim): Neper tessellation → Gmsh mesh → YAML conversion → per-grain material
files (random θ; Kapitza interfaces) → C++ `polycrystal` solver → CSV rows. The
solver is not part of this repository; everything up to and including the mesh is
reproducible here with `meshgen/generate_meshes.py`.
