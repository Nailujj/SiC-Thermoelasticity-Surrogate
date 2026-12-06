# AGENTS.md — Thermomechanics Polycrystal Driver

## What This Driver Does

Two uncoupled problems on the same polycrystal microstructure:
1. **General 3D elasticity** with a uniform temperature (thermal expansion)
2. **Steady-state heat conduction** with an affine temperature gradient

The uniform temperature for mechanics is set via CLI argument. The temperature gradient for heat transfer is also set via CLI. Both problems share the same polycrystal microstructure: the pipeline emits two YAML mesh copies from one Gmsh `.msh` — a continuous Galerkin (Tet2CG) copy for mechanics and a discontinuous Galerkin (Tet2DG) copy for heat transfer.

This setup is inspired by the homogenization framework for finite thermoelasticity in
Temizer & Wriggers, "Homogenization in finite thermoelasticity", J. Mech. Phys. Solids, 2011,
which splits the homogenization problem into two stages to avoid spurious dependence of the
homogenized free energy on the macroscopic temperature gradient (a violation of thermodynamic
consistency).

## Build & Run

### Build
```bash
python3 ~/dv/mm/mm.py
```
Run from within this directory. Produces the `polycrystal` executable.

### Run
```bash
./polycrystal <exx> <eyy> <ezz> <eyz> <exz> <exy> <T> <g1> <g2> <g3>
```
Positional arguments:
- `exx, eyy, ezz, eyz, exz, exy`: macroscopic strain components (Voigt order 11,22,33,23,13,12)
- `T`: uniform temperature for the mechanics problem (relative to T0 = 0)
- `g1 = dθ/dx, g2 = dθ/dy, g3 = dθ/dz`: temperature gradients for the heat transfer problem

Defaults: `exx=1e-5, eyy=ezz=eyz=exz=exy=0, T=0, g1=1, g2=g3=0`

### YAML Overrides
The `YAMLInputFile` supports `--key=value` overrides:
```bash
./polycrystal 1e-5 0 0 0 0 0 300 1 0 0 --"Mesh file"=poly126.summit
./polycrystal 1e-5 0 0 0 0 0 0 1 0 0 --"Mechanical Mesh file"=other_mech.mesh.yaml
./polycrystal 1e-5 0 0 0 0 0 0 1 0 0 --"Mechanical File"=other_mech.dat
./polycrystal 1e-5 0 0 0 0 0 0 1 0 0 --"Thermal File"=other_therm.dat
```
- `"Mechanical Mesh file"` (falls back to `"Mesh file"`): CG mesh for mechanics
- `"Mesh file"` (required): DG mesh for heat transfer

### Smoke Test
```bash
./polycrystal --input test/smoke/input.yaml
```

## Data Generation Pipeline (Python)

`summit_driver.py` orchestrates realization generation → solve → CSV logging for ML
training data (batch generation, replacing one-shot manual runs).

### Mesh generation (3D, robust Neper + Gmsh)

Each realization is generated with the robust sequence ported from `mesh_3d_pipeline.sh`
(do not shell-call that script; its paths are stale):

1. `neper -T -n <N> -dim 3 -domain "<cube(Lx,Ly,Lz)|cylinder(h,d)>" -morpho voronoi -id <seed> -o poly -format tess`
2. `neper -T -loadtess poly.tess -reg 1 -rsel <rsel> -o poly_reg -format tess,geo`
3. `gmsh poly_reg.geo -3 -algo hxt -format msh2 -clscale <rcl> [-clmin .. -clmax ..] -smooth 50 -optimize -optimize_threshold 0.5 -o poly_reg.msh`

`mesh_converters.py` then converts `.msh` → YAML. The driver validates that the tet grain
IDs are exactly `{1..N}` (materials and orientations are keyed to grain IDs 1..N) and
aborts the realization on any degenerate (near-zero-volume) tetrahedron; on mismatch it
fails fast with the realization/seed and ID sets.

Notes:
- Regularization never deletes cells (`net_reg_merge_del1.c`), so the requested grain
  count is preserved.
- The Neper `.geo` encodes `Physical Volume (i) = {i}`, so `material_id == grain id`.
- `-id <seed>` seeds the tessellation RNG, making realizations reproducible.
- New CLI flags (defaults): `--morpho voronoi`, `--rsel 0.5`, `--no-reg`, `--rcl 1.0`,
  `--domain cube`, `--size 1e-5,1e-5,1e-5`, `--clmin/--clmax` (None), `--optimize` (off).
- `--optimize` tries `GMSH_STRATEGIES` (netgen/smooth/double/hxt/hxt2), scores each by
  minimum tet radius ratio via `mesh_quality_check.py`, copies the winner to `poly_reg.msh`,
  and writes `_build/poly_quality_report.txt`. Recipes that fail (e.g. Gmsh built without
  the Netgen optimizer) are skipped.
- `cleanup()` removes all `poly*` intermediates from `_build/` after each realization.
- Batch submission (`submit_batch.sh`) requests `--mem-per-cpu=8G`, which caps
  packing to ~31 tasks/node on the 250 GB nodes (8 GB/task cgroup). Pair this
  with the low `matrix_bandwidth` values (see DG Thermal Matrix Memory) so large
  realizations do not OOM.

## Architecture

### File Layout
```
thermomechanics/
├── polycrystal.cc              # Main driver (single file, ~300 lines)
├── input.yaml                  # YAML config (Mechanical File, Thermal File, Mesh file)
├── materials_mech_aniso.dat    # Anisotropic elasticity material file
├── SiC.dat                     # Nonlinear conduction material file
├── poly126.summit              # Neper-generated polycrystal mesh (legacy binary)
├── poly126.mesh.yaml           # Same mesh in YAML format
├── test_manifest.yaml          # Test definitions
├── test/smoke/input.yaml       # Minimal smoke test config
├── mechanical_energies.csv     # Output: per-grain energies
├── thermal_dissipation.csv     # Output: per-grain dissipation
├── region_to_material.csv      # Output: per-mechanics-region material index
├── region_to_material_thermal.csv  # Output: per-thermal-region material index
└── interface_dissipation.csv   # Output: per-interface (L,R,value) dissipation
```
Generated per realization by the pipeline (`_build/`):
```
├── poly_mech.mesh.yaml         # Tet2CG mesh for mechanics (bulk only)
├── poly.mesh.yaml              # Tet2DG mesh for heat transfer (with interfaces)
├── mech_materials.dat          # Bulk-only mech material file (ngrains lines)
└── driver_input.yaml           # Wire "Mechanical Mesh file" and "Mesh file"
```

### Driver Flow
```
1. Parse YAML + CLI args
2. Load two Mesh objects (mechMesh, thermMesh)
3. Load two MaterialLibrary objects (mechMatLib, thermMatLib)
4. Create two FunctionSpace objects from their respective meshes, each discretized with its own material lib
5. MECHANICS:
   a. Create StaticsSystem(mechFS, mechMatLib)
   b. SetMaterialParameters("Temperature", ConstantFunctor(T)) on mechanics system
   c. NewtonSolver with PETSc iterative (cg + jacobi)
   d. Affine displacement BCs on all 6 boundaries (using mechFS coordinates)
   e. Solve → Update → ComputeInternalWork → write mechanical_energies.csv
6. HEAT TRANSFER:
   a. Create ReactionDiffusionSystem(thermFS, thermMatLib)
   b. ImplicitReactionIntegrator with PETSc iterative (cg + jacobi)
   c. Affine temperature BCs on all 6 boundaries (using thermFS coordinates)
   d. Predictor/Corrector/Corrector/Update with dt=1.0 (steady state)
   e. ComputeDissipation → write thermal_dissipation.csv
   f. Extract bulk region→material map, write region_to_material_thermal.csv,
      and warn if it differs from the mechanics map
   g. ComputeInterfaceDissipation → write interface_dissipation.csv
7. Write VTK output to output/mechanical/ and output/thermal/
```

### Key Library Types
- `summit::StaticsSystem` — mechanics system (inherits from `NonlinearSystem` → `System`)
- `summit::ReactionDiffusionSystem` — thermal system (inherits from `System` directly)
- `summit::NewtonSolver` — for mechanics (static nonlinear)
- `summit::ImplicitReactionIntegrator` — for thermal (time integration)
- `summit::ConstantFunctor<real>` — wraps a constant vector for `SetMaterialParameters`
- `summit::SystemWriter` — VTK output (one per system)

## Key APIs

### SetMaterialParameters
Sets internal variable values at all quadrature points before solving:
```cpp
const std::vector<real> temperature(1, T);
summit::ConstantFunctor<real> temperatureFunctor(temperature);
mechSystem.SetMaterialParameters("Temperature", temperatureFunctor, comManMech);
```
- The name `"Temperature"` (capital T) must match the material's `SetLocationInInternalTable()` registration exactly
- For `Anisotropic` material: registers `"Temperature"` at index 1, size 1
- Must be called after system construction but before `AllocStiffness`/`Solve`
- The `CommunicationManager` can be empty (serial) — only used for parallel reduction

### ComputeInternalWork
Returns `std::vector<double>` — one integrated energy value per grain:
```cpp
auto energies = mechSystem.ComputeInternalWork(comManMech);
```
- This is an **integrated** quantity (energy per grain), NOT point-wise
- Values differ per grain because grains have different areas/volumes (different number of elements)
- Must be called after `Solve()` + `Update()`

### ComputeDissipation
Returns `std::vector<double>` — one dissipation value per grain:
```cpp
auto dissipations = thermSystem.ComputeDissipation(dt, comManTherm);
```
- Implements: D = 0.5 * flux · gradient * jac, summed over all elements in the region
- For linear heat conduction: D = 0.5 * κ * |∇θ|², integrated over the grain's domain
- `dt` parameter is passed to the constitutive law (used for time-dependent materials)
- Values differ per grain because grain volumes differ (same reason as above)
- Must be called after `Update(dt)`

### ComputeInterfaceDissipation
Returns `std::map<int, std::map<int, real>>` — one integrated Kapitza dissipation value per cross-grain interface pair:
```cpp
auto interfaceDiss = thermSystem.ComputeInterfaceDissipation();
```
- Iterates interface regions in the weak form; keys are canonicalized material pairs `(min, max)` (1-based grain labels), same-material pairs skipped
- Value: 0.5 * C * [θ]² integrated over the interface (C = Kapitza conductance from `upwind_interface_dg` material)
- No `dt` or `CommunicationManager` arguments needed
- Must be called after `Update(dt)`
- Map iteration order (sorted by `(L,R)` ascending) matches `edges.csv` order (0-based sorted pairs): map key `(L,R)` corresponds to `edges.csv` pair `(L-1, R-1)`

### Bulk Region→Material Ordering
`GetRegionToMaterialMap()` is a `NonlinearSystem` method (mechanics side):
```cpp
auto regionToMaterial = mechSystem.GetRegionToMaterialMap();  // std::vector<int>
```
It iterates the weak form's **bulk** regions and pushes each region's
`material()->GetMaterialIndex()`. This is the per-grain ordering of the
comma-separated `mechanical_energies.csv` row and is written to
`region_to_material.csv`.

`ReactionDiffusionSystem` inherits `System` directly and does **not** expose
`GetRegionToMaterialMap()`. The thermal map is therefore extracted inline in the
driver from the same public machinery:
```cpp
std::vector<int> thermRegionToMaterial;
for (auto it = thermSystem.weak_form()->beginBulk();
     it != thermSystem.weak_form()->endBulk(); ++it) {
    thermRegionToMaterial.push_back((*it)->material()->GetMaterialIndex());
}
```
It is written to `region_to_material_thermal.csv` and compared against the
mechanics map; a mismatch only triggers a warning (both maps are still written).
This keeps the per-grain columns of `mechanical_energies.csv` and
`thermal_dissipation.csv` verifiable. Requires
`#include <summit/weakforms/weak_form.h>`.

### WriteGrainDataCSV
Appends comma-separated values to a CSV file:
```cpp
WriteGrainDataCSV("mechanical_energies.csv", energies);
```
Opens in append mode (`std::ios::app`), so multiple runs accumulate rows.

## Known Gotchas

### Separate Coordinates per Function Space
The CG and DG meshes have different node counts, so the two function spaces
expose different `coordinates()` fields. Mach each boundary-condition loop to
its own space:
```cpp
// mechanics BCs: iterate mechFS.coordinates()
// thermal BCs/IC: iterate thermFS.coordinates()
```
Using `mechFS.coordinates()` for the thermal BC loops would silently size the
fields wrong (mismatched node counts) and pin the wrong coordinates.

### Temperature Casing
The `Anisotropic` material registers `"Temperature"` (capital T) in `SetInternalVariableMap()` at `src/materials/elastic/anisotropic.cc:515`. You MUST use capital T:
```cpp
mechSystem.SetMaterialParameters("Temperature", ...);  // CORRECT
mechSystem.SetMaterialParameters("temperature", ...);  // WRONG — will silently do nothing
```

### T0 = 0.0 Hardcoded
The `Anisotropic` material has `T0 = 0.0` hardcoded (not loaded from material file). So the CLI `T` argument is `dT = T - T0 = T`. If you change `T0`, the thermal expansion formula changes.

### Never Call CleanUp()
The `ImplicitReactionIntegrator` has a bug at `src/solvers/implicit_reaction_integration.cc:159`:
`CleanUp()` calls `VecDestroy` on `_mass_petsc`, which is never initialized (garbage pointer).
This segfaults. **Do not call `rdSolver.CleanUp()` or `thermSolver.CleanUp()`.**

### PETSc Must Be Initialized
`AssembleLinearSystem()` in `ImplicitReactionIntegrator` is guarded by `#ifdef WITH_PETSC`.
PETSc and MPI must be initialized before solver construction. The current driver relies on
`PetscOptions::create()` to handle this implicitly. If you add `MPI_Init`/`PetscFinalize`
manually, be aware that `StiffnessPETSc` destructor at `src/solvers/stiffness/stiffnessPETSc.cc:110`
conditionally calls `PetscFinalize`/`MPI_Finalize`.

### Separate SystemWriter Per System
Each system needs its own `SystemWriter` because they have different field sets:
- Mechanics: displacement, boundary, stress, strain, internal
- Thermal: Primal, Primal Rate, internal, boundary, forces

Output directories must differ: `output/mechanical/` and `output/thermal/`.

### ReactionDiffusionSystem vs NonlinearSystem
`ReactionDiffusionSystem` inherits from `System` directly (NOT `NonlinearSystem`). This means:
- It does NOT have `AssembleLinearSystem()` in the same way as `StaticsSystem`
- It does NOT have `GetRegionToMaterialMap()`; the driver extracts the thermal
  bulk region→material map inline via `weak_form()->beginBulk()` (see Bulk
  Region→Material Ordering) and writes it to `region_to_material_thermal.csv`
- It requires `ImplicitReactionIntegrator`, NOT `NewtonSolver`
- It requires explicit `AllocateFields()` after construction (mechanics allocates in constructor)

### DG Thermal Matrix Memory (Keep `matrix_bandwidth` Low)
`ReactionDiffusionSystem` is an element-local (DG) discretization: its equation
count scales with `nodes_per_element × num_elements`, not the shared mesh node
count. Both solvers preallocate the PETSc matrix at `matrix_bandwidth`
nonzeros/row (library default 1500), so the default over-allocates ~50× and can
OOM large meshes (e.g. a 238-grain realization needs ~6–15 GB at 1500).
- `polycrystal.cc` passes `matrix_bandwidth=128` to `ImplicitReactionIntegrator`
  (thermal) and `1024` to `NewtonSolver` (mechanics).
- Element-local DG rows have ≲32 nonzeros, so thermal `128` is generous.
- The mechanics (Tet2CG) operator is NOT element-local: a row couples every node
  sharing a tetrahedron, so the max nnz/row grows with grain count (measured
  ~432 for 10 grains; >512 at 238 grains). Bandwidth `1024` covers it.
- Do NOT under-allocate the mechanics matrix: `stiffnessPETSc.cc` sets
  `MAT_NEW_NONZERO_ALLOCATION_ERR=PETSC_FALSE` *before*
  `MatSeqAIJSetPreallocation`, which resets the flag, so an unbudgeted entry
  errors and is silently dropped (`_addValueToMatrix` ignores the return code).
- Do not revert these to the default 1500 for production batch generation.

## Material File Format (`.dat`)

### Structure
Line 1: total entry count (bulk materials + interface entries)
Lines 2..N+1: one material per line

### Mechanical (`materials_mech_aniso.dat`)
- `ngrains` bulk entries: `6000 anisotropic <rho> <C11..C66> <axis angle> <mode> <alpha1..alpha6>`
  - `6000` = Anisotropic material ID
  - 21 elastic constants (Voigt notation, upper triangle)
  - Crystal orientation: axis (3) + angle (1) + mode (2: general 3D)
  - 6 thermal expansion coefficients (Voigt order; nonzero in current file → thermal expansion)
- **No interface entries**: the mechanics mesh is continuous Galerkin (no interface regions),
  so the file contains only bulk materials. Header line = `ngrains`.

### Thermal (`SiC.dat`)
- 126 bulk entries: `1055 AnisotropicConduction <rho> <Cv> <k11> <k22> <k33>`
  - `1055` = AnisotropicConduction material ID
  - Full 3×3 conductivity tensor (hexagonal, k11=k22 = basal, k33 = c-axis)
  - All grains identical: ρ=3220, Cv=750, k11=k22=390, k33=273
- Interface entries: `247 upwind_interface_dg <left> <right> <nSpecies> <stabilization> <penalty> <maxK>`
  - Kapitza resistance along grain boundaries

### Grain Count
The mechanical file has `ngrains` bulk entries (no interfaces). The thermal file has
126 bulk grains + interface entries for the 126-grain polycrystal: all unique pairs
N*(N+1)/2 = 126*127/2 = 8001. Total = 8127.

## Sibling Apps

### `../elasticity/`
Mechanics only. Uses `StaticsSystem` + `NewtonSolver`. Same material file (`materials_mech_aniso.dat`). Produces `polycrystal_output.csv` with energies AND inter-grain forces.

### `../heat_transfer/`
Thermal only. Uses `ReactionDiffusionSystem` + `ImplicitReactionIntegrator`. Same material file (`SiC.dat`). Produces `polycrystal_output.csv` with dissipation values.

### `~/dv/sumMITApps/electro_elastic/LP_demo/`
Reference for multi-physics with separate material libraries. Uses MPI + Metis partitioning (this driver is serial). Key pattern: two `MaterialLibrary` objects, two `FunctionSpace` objects (one per mesh in this driver), two systems solved sequentially.

### `~/dv/sumMITApps/grainboundarySMA/smc_shocks/`
Example of `SetMaterialParameters("temperature", ...)` with SMC material (lowercase "temperature").

## Output Files

### CSV
- `mechanical_energies.csv` — one row, comma-separated per-grain integrated elastic+thermal energies
- `thermal_dissipation.csv` — one row, comma-separated per-grain integrated dissipation values
- `region_to_material.csv` — one row, comma-separated per-mechanics-region material index
- `region_to_material_thermal.csv` — one row, comma-separated per-thermal-region material index
- `interface_dissipation.csv` — one row, comma-separated triples (L,R,value) per grain-boundary interface
- All use append mode, so re-running accumulates rows

### VTK
- `output/mechanical/output-0000-00000001.vtu` — displacement, boundary, stress, strain, internal energy, Temperature
- `output/thermal/output-0000-00000001.vtu` — Primal (temperature field), Primal Rate, boundary, forces, internal fields

### Verification
To compare VTU outputs against sibling drivers:
```python
import pyvista as pv
import numpy as np
e = pv.read('elasticity/output-old/output-0000-00000001.vtu')
t = pv.read('thermomechanics/output/mechanical/output-0000-00000001.vtu')
for name in set(e.point_data.keys()) & set(t.point_data.keys()):
    diff = np.abs(e.point_data[name] - t.point_data[name])
    print(f'{name}: max_diff={diff.max():.6e}')
```
With T=0, all fields should match to machine precision (< 1e-13).

## Testing

### Run Tests
```bash
bash -l -c "module load cmake/gcc-rel && python3 ~/dv/sumMITApps/tools/testing/run_tests.py --app thermomechanics --tier 1 --verbose"
```

### Test Manifest
`test_manifest.yaml` checks:
- Exit code = 0
- VTK files exist in both `output/mechanical/` and `output/thermal/`
- No ERROR/FATAL/Segmentation in log

### Smoke Test Config
`test/smoke/input.yaml` uses default parameters (exx=1e-5, T=0, g1=1).
