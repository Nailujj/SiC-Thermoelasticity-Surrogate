#!/usr/bin/env python3
"""
Validate that the data logged by summit_driver.py is reproducible.

Replays the full pipeline (Neper -> Gmsh -> mesh_converters -> mesh_analysis
-> material gen -> solver) for a given realization index in a temporary
directory, then compares all outputs against the stored CSV reference values.

Usage:
    python3 validate_logger.py 0 --neper /path/to/neper --mesh-converter /path/to/mesh_converters.py --solver /path/to/polycrystal
    python3 validate_logger.py 0 --training-dir training_data --neper /path/to/neper
"""

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

# Import pipeline functions from the driver
sys.path.insert(0, str(Path(__file__).parent))
from summit_driver import (
    build_domain_string,
    generate_tessellation,
    regularize_and_export_geo,
    run_gmsh,
    run_gmsh_optimized,
    convert_msh_to_yaml,
    generate_mechanical_dat,
    generate_thermal_dat,
    write_driver_input,
    run_solver,
    run_command,
    auto_element_size,
    SIZE_FACTOR,
    CLMIN_DIVISOR,
)
from data_loader import load_realization, load_mesh, _read_csv_rows


# ------------------------------------------------------------
# Orientation replay: write material files from exact stored orientations
# ------------------------------------------------------------

def _orientation_components(row_vals, ngrains):
    """Return (thetas, axes) from a stored grain_orientations.csv row.

    New schema: 3N rotation vectors rv = theta * axis
        -> theta = |rv|, axis = rv / |rv|  (fallback [0,1,0] if |rv| ~ 0)
    Legacy schema: N scalar thetas, fixed rotation axis [0,1,0] (rotation about
        [010], the previous fiber-texture encoding).
    """
    row_vals = np.asarray(row_vals, dtype=np.float64)
    if row_vals.size == 3 * ngrains:
        rv = row_vals.reshape(ngrains, 3)
        norms = np.linalg.norm(rv, axis=1)
        thetas = norms
        axes = np.zeros_like(rv)
        nz = norms > 1e-12
        axes[nz] = rv[nz] / norms[nz, None]
        axes[~nz] = [0.0, 1.0, 0.0]
        return thetas, axes
    elif row_vals.size == ngrains:
        axes = np.tile([0.0, 1.0, 0.0], (ngrains, 1))
        return row_vals, axes
    else:
        raise ValueError(
            f"grain_orientations row has {row_vals.size} values, "
            f"expected {3 * ngrains} (rotation vectors) or {ngrains} (legacy θ), "
            f"ngrains={ngrains}"
        )


def _to_rotation_vector_flat(theta_axis_row, ngrains):
    """Return a flat 3N array of rotation vectors rv = theta * axis for a stored row.

    New schema rows (3N) are returned unchanged; legacy scalar-θ rows (N) are
    expanded to rv = [0, theta, 0] (about the fixed axis [0,1,0]).
    """
    vals = np.asarray(theta_axis_row, dtype=np.float64)
    if vals.size == 3 * ngrains:
        return vals
    rv = np.zeros((ngrains, 3))
    rv[:, 1] = vals
    return rv.ravel()


def _mech_material_rotation_vectors(mech_dat, ngrains):
    """Parse a generated mech_materials.dat and return per-grain rv = theta*axis."""
    rvs = np.zeros((ngrains, 3))
    with open(mech_dat) as f:
        next(f)
        for i in range(ngrains):
            toks = next(f).split()
            axis = np.array([float(toks[24]), float(toks[25]), float(toks[26])])
            theta = float(toks[27])
            rvs[i] = theta * axis
    return rvs


# ------------------------------------------------------------
# Comparison helpers
# ------------------------------------------------------------

def check_exact(name, ref, new):
    if np.array_equal(ref, new):
        print(f"  PASS  {name}: exact match ({len(ref)} values)")
        return True
    else:
        diff = ~np.equal(ref, new)
        n_diff = np.sum(diff)
        print(f"  FAIL  {name}: {n_diff}/{len(ref)} values differ")
        return False


def check_close(name, ref, new, rtol=1e-6, atol=0.0):
    if np.allclose(ref, new, rtol=rtol, atol=atol):
        max_diff = np.max(np.abs(ref - new))
        max_rel = np.max(np.abs(ref - new) / (np.abs(ref) + 1e-30))
        print(f"  PASS  {name}: max_abs_diff={max_diff:.2e}, max_rel_diff={max_rel:.2e}")
        return True
    else:
        max_diff = np.max(np.abs(ref - new))
        max_rel = np.max(np.abs(ref - new) / (np.abs(ref) + 1e-30))
        print(f"  FAIL  {name}: max_abs_diff={max_diff:.2e}, max_rel_diff={max_rel:.2e}")
        return False


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    script_dir = Path(__file__).parent.resolve()

    parser = argparse.ArgumentParser(
        description="Validate that logged training data is reproducible"
    )
    parser.add_argument("index", type=int, help="Realization index to validate")
    parser.add_argument(
        "--training-dir", default="training_data",
        help="Path to training_data directory (default: training_data)",
    )
    parser.add_argument(
        "--neper", required=True,
        help="Path to neper executable",
    )
    parser.add_argument(
        "--gmsh", default="gmsh",
        help="Path to gmsh executable (default: gmsh on PATH)",
    )

    # Mesh-generation options (must match how the dataset was generated)
    parser.add_argument(
        "--morpho", default="voronoi",
        help="Neper cell morphology (default: voronoi; 'gg' = grain growth)",
    )
    parser.add_argument(
        "--rsel", type=float, default=0.5,
        help="Neper regularization threshold (default: 0.5)",
    )
    parser.add_argument(
        "--no-reg", action="store_true",
        help="Disable tessellation regularization",
    )
    parser.add_argument(
        "--rcl", type=float, default=1.0,
        help="Gmsh relative element size factor (-clscale, default: 1.0)",
    )
    parser.add_argument(
        "--size-factor", type=float, default=SIZE_FACTOR,
        help=f"Gmsh element-size factor (default: {SIZE_FACTOR})",
    )
    parser.add_argument(
        "--optimize", action="store_true",
        help="Try multiple Gmsh recipes and keep the best-quality mesh",
    )
    parser.add_argument(
        "--domain", default="cube", choices=["cube", "cylinder"],
        help="Domain shape (default: cube)",
    )
    parser.add_argument(
        "--size", default="1e-5,1e-5,1e-5",
        help="Domain size: cube Lx,Ly,Lz or cylinder height,diameter",
    )
    parser.add_argument(
        "--clmin", type=float, default=None,
        help="Gmsh minimum element size (default: none)",
    )
    parser.add_argument(
        "--clmax", type=float, default=None,
        help="Gmsh maximum element size (default: none)",
    )
    parser.add_argument(
        "--mesh-converter",
        default=str(Path.home() / "dv/sumMIT/etc/meshing-tools/mesh_converters.py"),
        help="Path to mesh_converters.py (msh -> yaml)",
    )
    parser.add_argument(
        "--solver",
        default=str(script_dir / "polycrystal"),
        help="Path to polycrystal solver executable",
    )
    args = parser.parse_args()

    training_dir = Path(args.training_dir).resolve()
    idx = args.index

    neper = args.neper
    gmsh = args.gmsh
    mesh_converter = Path(args.mesh_converter)
    solver = Path(args.solver)
    mesh_analysis = script_dir / "mesh_analysis.py"

    # ---- 1. Load reference data ----
    print(f"\n{'='*60}")
    print(f"Loading reference data for realization {idx}")
    print(f"{'='*60}")

    raw = load_realization(training_dir, idx)
    ref_centroids = raw["centroids"]     # (N, 3): area, cx, cy
    ref_edges = raw["edges"]             # (E, 2): grain_i, grain_j
    ref_energies = raw["energies"]
    ref_dissipation = raw["dissipation"]
    ref_region_to_material = raw["region_to_material"]
    ref_interface_pairs = raw["interface_pairs"]
    ref_interface_dissipation = raw["interface_dissipation"]
    ngrains = raw["ngrains"]
    seed = raw["seed"]

    print(f"  seed={seed}, ngrains={ngrains}")
    print(f"  exx={raw['exx']:.4e}, eyy={raw['eyy']:.4e}, T={raw['T']:.2f}")

    # ---- 2. Create temp directory ----
    base_tmp = Path.cwd() / "_validate_tmp"
    base_tmp.mkdir(exist_ok=True)
    tmpdir = Path(tempfile.mkdtemp(prefix="validate_", dir=base_tmp))
    print(f"\n  Temp directory: {tmpdir}")

    passed = 0
    failed = 0
    try:
        # ---- 3. Regenerate mesh ----
        print(f"\n{'='*60}")
        print("Regenerating mesh")
        print(f"{'='*60}")

        domain_str = build_domain_string(args.domain, args.size)
        tess = generate_tessellation(
            neper, tmpdir, ngrains, seed, domain_str, args.morpho
        )
        geo = regularize_and_export_geo(
            neper, tmpdir, tess, args.rsel, not args.no_reg
        )

        msh = tmpdir / "poly_reg.msh"
        auto_clmin, auto_clmax = auto_element_size(
            ngrains, args.domain, args.size, args.size_factor
        )
        clmax = args.clmax if args.clmax is not None else auto_clmax
        clmin = args.clmin if args.clmin is not None else clmax / CLMIN_DIVISOR
        if args.clmin is None or args.clmax is None:
            print(f"  auto element size: clmin={clmin:.3e} clmax={clmax:.3e}")
        if args.optimize:
            run_gmsh_optimized(
                gmsh, geo, msh, tmpdir / "poly_quality_report.txt",
                rcl=args.rcl, clmin=clmin, clmax=clmax,
            )
        else:
            run_gmsh(
                gmsh, geo, msh,
                rcl=args.rcl, clmin=clmin, clmax=clmax,
            )

        yaml_mesh = tmpdir / "poly.mesh.yaml"
        mech_mesh = convert_msh_to_yaml(mesh_converter, msh, yaml_mesh)

        # ---- 4. Mesh analysis ----
        print(f"\n{'='*60}")
        print("Running mesh analysis")
        print(f"{'='*60}")

        tmp_centroids_csv = tmpdir / "centroids.csv"
        tmp_edges_csv = tmpdir / "edges.csv"

        run_command([
            "python3", str(mesh_analysis),
            str(yaml_mesh),
            "--realization", "0",
            "--centroids", str(tmp_centroids_csv),
            "--edges", str(tmp_edges_csv),
        ])

        # Load regenerated mesh analysis results
        new_nodes, new_elems, new_regions = load_mesh(yaml_mesh)
        new_n_grains = len(set(new_regions))

        # Parse centroids and edges from mesh_analysis output
        centroid_rows = _read_csv_rows(tmp_centroids_csv)
        flat = np.array([float(v) for v in centroid_rows[0].split(",")])
        new_centroids = flat.reshape(-1, flat.size // ngrains)

        edge_rows = _read_csv_rows(tmp_edges_csv)
        flat = np.array([int(v) for v in edge_rows[0].split(",")])
        new_edges = flat.reshape(-1, 2)

        # Parse orientations from CSV: rotation vectors (new schema) or scalar
        # theta about [010] (legacy schema) -> exact (thetas, axes) for replay.
        orient_rows = _read_csv_rows(training_dir / "grain_orientations.csv")
        orient_vals = [float(v) for v in orient_rows[idx].split(",")]
        ref_thetas, ref_axes = _orientation_components(orient_vals, ngrains)
        ref_orient_flat = _to_rotation_vector_flat(orient_vals, ngrains)

        # ---- 5. Generate material files ----
        print(f"\n{'='*60}")
        print("Generating material files")
        print(f"{'='*60}")

        mech_dat = tmpdir / "mech_materials.dat"
        generate_mechanical_dat(mech_dat, ngrains, None, axes=ref_axes, thetas=ref_thetas)

        therm_dat = tmpdir / "thermal_materials.dat"
        generate_thermal_dat(therm_dat, ngrains, ref_axes, ref_thetas)

        # ---- 6. Run solver ----
        print(f"\n{'='*60}")
        print("Running solver")
        print(f"{'='*60}")

        output_subdir = tmpdir / "output"
        output_subdir.mkdir()

        driver_input = tmpdir / "driver_input.yaml"
        write_driver_input(
            driver_input,
            str(yaml_mesh.resolve()),
            str(mech_dat.resolve()),
            str(therm_dat.resolve()),
            str(output_subdir.resolve()),
            mech_mesh_file=str(mech_mesh.resolve()),
        )

        run_solver(
            solver, driver_input.resolve(), tmpdir,
            raw["exx"], raw["eyy"], raw["ezz"], raw["eyz"], raw["exz"], raw["exy"],
            raw["T"], raw["g1"], raw["g2"], raw["g3"],
        )

        # Load solver outputs — try CWD first, then Output_directory
        for search_dir in [tmpdir, output_subdir]:
            if (search_dir / "mechanical_energies.csv").exists():
                break
        energy_rows = _read_csv_rows(search_dir / "mechanical_energies.csv")
        new_energies = np.array([float(v) for v in energy_rows[0].split(",")])

        diss_rows = _read_csv_rows(search_dir / "thermal_dissipation.csv")
        new_dissipation = np.array([float(v) for v in diss_rows[0].split(",")])

        r2m_rows = _read_csv_rows(search_dir / "region_to_material.csv")
        new_region_to_material = np.array([int(float(v)) for v in r2m_rows[0].split(",")])

        iface_rows = _read_csv_rows(search_dir / "interface_dissipation.csv")
        flat = np.array([float(v) for v in iface_rows[0].split(",")])
        iface_triples = flat.reshape(-1, 3)
        new_interface_pairs = iface_triples[:, :2].astype(int) - 1
        new_interface_dissipation = iface_triples[:, 2]

        # ---- 7. Compare ----
        print(f"\n{'='*60}")
        print("Comparison")
        print(f"{'='*60}")

        results = []

        results.append(check_exact("ngrains", np.array([ngrains]), np.array([new_n_grains])))
        results.append(check_exact("edges", ref_edges.flatten(), new_edges.flatten()))
        rv_from_material = _mech_material_rotation_vectors(mech_dat, ngrains).ravel()
        results.append(check_close("orientations", ref_orient_flat, rv_from_material, rtol=1e-5, atol=1e-5))
        results.append(check_close("centroids.area", ref_centroids[:, 0], new_centroids[:, 0], rtol=1e-10))
        results.append(check_close("centroids.cx", ref_centroids[:, 1], new_centroids[:, 1], rtol=1e-10))
        results.append(check_close("centroids.cy", ref_centroids[:, 2], new_centroids[:, 2], rtol=1e-10))
        if ref_centroids.shape[1] > 3:
            results.append(check_close("centroids.cz", ref_centroids[:, 3], new_centroids[:, 3], rtol=1e-10))
        results.append(check_close("energies", ref_energies, new_energies, rtol=1e-6))
        results.append(check_close("dissipation", ref_dissipation, new_dissipation, rtol=1e-6))
        if len(ref_region_to_material) > 0:
            results.append(check_exact("region_to_material", ref_region_to_material, new_region_to_material))
        if len(ref_interface_dissipation) > 0:
            results.append(check_exact("interface_pairs", ref_interface_pairs.flatten(), new_interface_pairs.flatten()))
            results.append(check_close("interface_dissipation", ref_interface_dissipation, new_interface_dissipation, rtol=1e-6))

        passed = sum(results)
        failed = len(results) - passed

    finally:
        # ---- 8. Cleanup ----
        shutil.rmtree(tmpdir, ignore_errors=True)
        print(f"\n  Cleaned up {tmpdir}")

    # ---- Summary ----
    print(f"\n{'='*60}")
    if failed == 0:
        print(f"ALL PASSED ({passed}/{passed + failed})")
    else:
        print(f"FAILED {failed}/{passed + failed} checks")
    print(f"{'='*60}")

    return 1 if failed > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
