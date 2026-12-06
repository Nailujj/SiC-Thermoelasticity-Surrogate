#!/usr/bin/env python3

import argparse
import csv
import math
import random
import shutil
import subprocess
from pathlib import Path


# ------------------------------------------------------------
# Utilities
# ------------------------------------------------------------

def run_command(cmd):
    """Run a command and stop if it fails."""
    print("\nRunning:")
    print(" ".join(str(c) for c in cmd))

    subprocess.run(cmd, check=True)


# ------------------------------------------------------------
# Neper
# ------------------------------------------------------------

def generate_neper(neper, workdir, ngrains, seed):
    """
    Generate Neper geometry.

    Produces:
        workdir/poly.geo
        workdir/poly.tess
    """

    output = workdir / "poly"

    cmd = [
        neper,
        "-T",
        "-n", str(ngrains),
        "-dim", "2",
        "-format", "geo,tess",
        "-id", str(seed),
        "-o", str(output),
        "-domain",
        "square(1e-5,1e-5)",
    ]

    run_command(cmd)

    return output.with_suffix(".geo")


# ------------------------------------------------------------
# Gmsh
# ------------------------------------------------------------

def run_gmsh(gmsh, geo_file, clmin=None, clmax=None):
    """
    Convert geo -> msh, with optional mesh size constraints.
    """

    msh_file = geo_file.with_suffix(".msh")

    cmd = [
        gmsh,
        str(geo_file),
        "-2",
        "-format",
        "msh",
        "-o",
        str(msh_file),
        "-v",
        "1",
    ]

    if clmin is not None:
        cmd += ["-clmin", str(clmin)]
    if clmax is not None:
        cmd += ["-clmax", str(clmax)]

    run_command(cmd)

    return msh_file


# ------------------------------------------------------------
# Mesh conversion (.msh -> .yaml)
# ------------------------------------------------------------

def convert_msh_to_yaml(converter, msh_file, yaml_file):
    """
    Convert Gmsh .msh to .yaml using mesh_converters.py,
    then clean up for the polycrystal solver:
    - Replace CG element types with DG (Tri1CG -> Tri2DG)
    - Remove non-surface element groups (lines, points)
    """

    cmd = [
        "python3",
        str(converter),
        str(msh_file),
        str(yaml_file),
    ]

    run_command(cmd)

    import re

    text = yaml_file.read_text()
    text = text.replace("Tri1CG", "Tri2DG")
    text = text.replace("Tri2CG", "Tri2DG")

    # Strip z-coordinates from node data.
    # The solver reads `dim` (2) values per node from the stream; a leftover
    # z-column desynchronises the parser and causes a crash.
    lines = text.split("\n")
    in_node_data = False
    new_lines = []
    for line in lines:
        if "    format: id x y z" in line:
            in_node_data = True
            new_lines.append(line)
            continue
        if in_node_data and line.strip() == "data: |-":
            new_lines.append(line)
            continue
        if in_node_data and line.startswith("      ") and line.strip():
            parts = line.split()
            if len(parts) == 4 and parts[0].isdigit():
                line = f"      {parts[0]} {parts[1]} {parts[2]}"
            new_lines.append(line)
            continue
        if in_node_data:
            in_node_data = False
        new_lines.append(line)
    text = "\n".join(new_lines)

    # Now fix the format string
    text = text.replace("format: id x y z", "format: id x y", 1)

    # Remove all non-surface element group blocks (Line, Point)
    text = re.sub(r'  - type: (?:Line|Point)\w*\n(?:    .*\n)*', '', text)

    # Fix num_elements to match remaining Tri2DG elements
    tri_count = sum(int(c) for c in re.findall(r'  - type: Tri\w+\n    count: (\d+)', text))
    text = re.sub(r'(  num_elements: )\d+', rf'\g<1>{tri_count}', text)

    yaml_file.write_text(text)


# ------------------------------------------------------------
# Material file generation
# ------------------------------------------------------------

def generate_mechanical_dat(path, ngrains, rng):
    """
    Write mech_materials.dat with random crystal orientations.

    Cubic SiC elastic constants, rotation about [001].
    Follows elasticity/generate_matfile.py exactly.
    """

    rho = 1000.0
    C11 = 3.95e11
    C12 = 5.78e10
    C44 = 2.36e11
    axis = [0.0, 0.0, 1.0]
    mode = 1

    thetas = [rng.uniform(0.0, 3.141592653589793) for _ in range(ngrains)]

    n_interfaces = ngrains * (ngrains + 1) // 2
    total_entries = ngrains + n_interfaces

    with open(path, "w") as f:
        f.write(f"{total_entries}\n")

        for i in range(ngrains):
            theta = thetas[i]
            line = (
                f"6000 anisotropic "
                f"{rho:.1f} "
                f"{C11:.6e} {C12:.6e} {C12:.6e} 0.0 0.0 0.0 "
                f"{C11:.6e} {C12:.6e} 0.0 0.0 0.0 "
                f"{C11:.6e} 0.0 0.0 0.0 "
                f"{C44:.6e} 0.0 0.0 "
                f"{C44:.6e} 0.0 "
                f"{C44:.6e} "
                f"{axis[0]:.6f} {axis[1]:.6f} {axis[2]:.6f} "
                f"{theta:.6f} {mode}"
                f" 4e-6 4e-6 4e-6 0.0 0.0 0.0\n"
            )
            f.write(line)

        for i in range(ngrains):
            for j in range(i, ngrains):
                f.write(f"100 interfaceDG {i+1} {j+1} 10\n")

    return thetas


def generate_thermal_dat(path, ngrains):
    """
    Write thermal_materials.dat with identical NonlinearConduction grains.
    """

    n_interfaces = ngrains * (ngrains + 1) // 2
    total_entries = ngrains + n_interfaces

    with open(path, "w") as f:
        f.write(f"{total_entries}\n")

        for _ in range(ngrains):
            f.write("1023 NonlinearConduction 3220.0 750.0 0.0 0.0 0.0 320.0 0.0 0.0 0.0\n")

        for i in range(ngrains):
            for j in range(i, ngrains):
                f.write(f"247 upwind_interface_dg {i+1} {j+1} 1 1e1 0 2.5e8\n")


# ------------------------------------------------------------
# Solver input / execution / output collection
# ------------------------------------------------------------

def write_driver_input(path, mesh_file, mech_file, therm_file, output_dir):
    """
    Write driver_input.yaml for the polycrystal solver.
    """

    with open(path, "w") as f:
        f.write(f"description: Thermomechanics of polycrystal (coupled elasticity + heat transfer)\n")
        f.write(f"\n")
        f.write(f'Mechanical File: "{mech_file}"\n')
        f.write(f'Thermal File: "{therm_file}"\n')
        f.write(f'Mesh file: "{mesh_file}"\n')
        f.write(f'Output_directory: "{output_dir}"\n')


def run_solver(solver, input_yaml, cwd, exx, exy, eyy, T, g1, g2):
    """
    Run the polycrystal solver with --input.
    """

    cmd = [
        str(solver),
        "--input", str(input_yaml),
        str(exx), str(exy), str(eyy),
        str(T),
        str(g1), str(g2),
    ]

    print("\nRunning:")
    print(" ".join(cmd))

    subprocess.run(cmd, check=True, cwd=str(cwd))


# ------------------------------------------------------------
# CSV helpers
# ------------------------------------------------------------

def init_csv(path, header):
    if not path.exists():
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow(header)


def append_csv(path, row):
    with open(path, "a", newline="") as f:
        csv.writer(f).writerow(row)


# ------------------------------------------------------------
# Cleanup
# ------------------------------------------------------------

def cleanup(workdir):

    for ext in [
        ".geo",
        ".msh",
        ".tess",
    ]:

        file = workdir / f"poly{ext}"

        if file.exists():
            file.unlink()


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Generate random Neper polycrystals and run thermomechanics solver"
    )

    # Tool paths
    parser.add_argument(
        "--neper",
        required=True,
        help="Path to neper executable",
    )

    parser.add_argument(
        "--mesh-converter",
        required=True,
        help="Path to mesh_converters.py (msh -> yaml)",
    )

    parser.add_argument(
        "--mesh-analysis",
        required=True,
        help="Path to mesh_analysis.py (grain properties + adjacency)",
    )

    parser.add_argument(
        "--solver",
        required=True,
        help="Path to polycrystal solver executable",
    )

    parser.add_argument(
        "--gmsh",
        default="gmsh",
        help="Path to gmsh executable (default: gmsh on PATH)",
    )

    # Realization parameters
    parser.add_argument(
        "--nrealizations",
        type=int,
        default=1000,
        help="Number of microstructures",
    )

    parser.add_argument(
        "--min-grains",
        type=int,
        default=50,
        help="Minimum number of grains",
    )

    parser.add_argument(
        "--max-grains",
        type=int,
        default=500,
        help="Maximum number of grains",
    )

    parser.add_argument(
        "--master-seed",
        type=int,
        default=12345,
        help="Seed controlling the ensemble",
    )

    # Loading parameter ranges
    parser.add_argument(
        "--min-strain",
        type=float,
        default=-1e-4,
        help="Minimum strain component value",
    )

    parser.add_argument(
        "--max-strain",
        type=float,
        default=1e-4,
        help="Maximum strain component value",
    )

    parser.add_argument(
        "--min-temp",
        type=float,
        default=-50.0,
        help="Minimum temperature",
    )

    parser.add_argument(
        "--max-temp",
        type=float,
        default=50.0,
        help="Maximum temperature",
    )

    parser.add_argument(
        "--min-gradient",
        type=float,
        default=0.0,
        help="Minimum temperature gradient component",
    )

    parser.add_argument(
        "--max-gradient",
        type=float,
        default=1.0,
        help="Maximum temperature gradient component",
    )

    # Mesh size constraints
    parser.add_argument(
        "--clmin",
        type=float,
        default=None,
        help="Minimum mesh element size (auto-computed from ngrains if not set)",
    )

    parser.add_argument(
        "--clmax",
        type=float,
        default=None,
        help="Maximum mesh element size (auto-computed from ngrains if not set)",
    )

    # Directories
    parser.add_argument(
        "--output",
        default="training_data",
        help="Output directory for training data",
    )

    # Batch mode (for SLURM array jobs)
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="First realization index for this task (default: 0)",
    )

    parser.add_argument(
        "--count",
        type=int,
        default=None,
        help="Number of realizations for this task (default: nrealizations - start-index)",
    )

    args = parser.parse_args()

    output_dir = Path(args.output)
    build_dir = output_dir / "_build"
    solver = Path(args.solver).resolve()

    build_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(exist_ok=True)

    # Determine realization range
    start_index = args.start_index
    count = args.count if args.count is not None else args.nrealizations - start_index

    if count <= 0:
        parser.error(
            f"--start-index {start_index} with --nrealizations {args.nrealizations} "
            f"leaves no realizations to process (count={count})"
        )

    if args.count is not None and start_index + count > args.nrealizations:
        parser.error(
            f"--start-index {start_index} + --count {args.count} = "
            f"{start_index + count} exceeds --nrealizations {args.nrealizations}"
        )

    end_index = start_index + count

    # Master CSV paths
    physical_inputs_csv = output_dir / "physical_inputs.csv"
    realization_metadata_csv = output_dir / "realization_metadata.csv"
    centroids_csv = output_dir / "grain_centroids.csv"
    edges_csv = output_dir / "edges.csv"
    orientations_csv = output_dir / "grain_orientations.csv"

    # Initialize headers
    init_csv(physical_inputs_csv, ["exx", "exy", "eyy", "T", "g1", "g2"])
    init_csv(realization_metadata_csv, ["seed", "ngrains"])

    rng = random.Random(args.master_seed)

    # Advance RNG to start_index so batch mode produces the same realizations
    # as serial mode for the same (master_seed, realization_index) pairs.
    # Each realization consumes: seed(1) + ngrains(1) + loading(6) + thetas(ngrains) calls.
    for _ in range(start_index):
        rng.randint(0, 10**9)
        skip_ngrains = rng.randint(args.min_grains, args.max_grains)
        rng.uniform(args.min_strain, args.max_strain)
        rng.uniform(args.min_strain, args.max_strain)
        rng.uniform(args.min_strain, args.max_strain)
        rng.uniform(args.min_temp, args.max_temp)
        rng.uniform(args.min_gradient, args.max_gradient)
        rng.uniform(args.min_gradient, args.max_gradient)
        for _ in range(skip_ngrains):
            rng.uniform(0.0, 3.141592653589793)

    for realization in range(start_index, end_index):

        # Reproducible random choices
        seed = rng.randint(0, 10**9)
        ngrains = rng.randint(
            args.min_grains,
            args.max_grains,
        )

        # Random loading parameters
        exx = rng.uniform(args.min_strain, args.max_strain)
        exy = rng.uniform(args.min_strain, args.max_strain)
        eyy = rng.uniform(args.min_strain, args.max_strain)
        T = rng.uniform(args.min_temp, args.max_temp)
        g1 = rng.uniform(args.min_gradient, args.max_gradient)
        g2 = rng.uniform(args.min_gradient, args.max_gradient)

        print("\n" + "=" * 60)
        print(
            f"Realization {realization}: "
            f"{ngrains} grains, seed {seed}"
        )
        print("=" * 60)

        # 1. Neper
        geo = generate_neper(
            args.neper,
            build_dir,
            ngrains,
            seed,
        )

        # 2. Gmsh (with mesh size constraints)
        avg_diameter = 1e-4 / math.sqrt(ngrains)
        clmin = args.clmin if args.clmin is not None else avg_diameter / 30
        clmax = args.clmax if args.clmax is not None else avg_diameter / 3
        msh = run_gmsh(args.gmsh, geo, clmin=clmin, clmax=clmax)

        # 3. Convert .msh -> .yaml
        yaml_mesh = build_dir / "poly.mesh.yaml"
        convert_msh_to_yaml(
            args.mesh_converter,
            msh,
            yaml_mesh,
        )

        # 4. Mesh analysis (grain centroids + adjacency) → append to master CSVs
        run_command([
            "python3",
            str(args.mesh_analysis),
            str(yaml_mesh),
            "--realization", str(realization),
            "--centroids", str(centroids_csv),
            "--edges", str(edges_csv),
        ])

        # 5. Generate material files in _build
        mech_dat = build_dir / "mech_materials.dat"
        thetas = generate_mechanical_dat(mech_dat, ngrains, rng)

        # Append orientations to master CSV (one row per realization, no header)
        with open(orientations_csv, "a") as f:
            f.write(",".join(f"{t:.6f}" for t in thetas) + "\n")

        therm_dat = build_dir / "thermal_materials.dat"
        generate_thermal_dat(therm_dat, ngrains)

        # 6. Write driver_input.yaml with absolute paths
        driver_input = output_dir / "driver_input.yaml"
        write_driver_input(
            driver_input,
            str(yaml_mesh.resolve()),
            str(mech_dat.resolve()),
            str(therm_dat.resolve()),
            str((output_dir / "output").resolve()),
        )

        # 7. Run solver (CWD = output_dir, so solver writes CSVs there directly)
        run_solver(solver, driver_input.resolve(), output_dir, exx, exy, eyy, T, g1, g2)

        # 8. Log metadata
        append_csv(physical_inputs_csv, [exx, exy, eyy, T, g1, g2])
        append_csv(realization_metadata_csv, [seed, ngrains])

        # 9. Cleanup build intermediates
        cleanup(build_dir)


if __name__ == "__main__":
    main()