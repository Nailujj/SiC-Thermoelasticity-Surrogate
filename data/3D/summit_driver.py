#!/usr/bin/env python3

import argparse
import csv
import math
import random
import shutil
import subprocess
from pathlib import Path

import numpy as np
import yaml

from mesh_analysis import read_polycrystal_mesh

try:
    import mesh_quality_check as _mqc
    HAS_MESH_QUALITY = _mqc.HAS_GMSH
except ImportError:
    _mqc = None
    HAS_MESH_QUALITY = False


# ------------------------------------------------------------
# Utilities
# ------------------------------------------------------------

def run_command(cmd):
    """Run a command and stop if it fails."""
    print("\nRunning:")
    print(" ".join(str(c) for c in cmd))

    subprocess.run(cmd, check=True)


# ------------------------------------------------------------
# Neper + Gmsh (robust 3D microstructure generation)
# ------------------------------------------------------------

# Gmsh meshing recipes tried by the optional --optimize path. Each entry is
# (name, option tokens) appended to: gmsh <geo> -3 -format msh2 <tokens> -o ...
# These mirror mesh_3d_pipeline.sh stage 5.
GMSH_STRATEGIES = [
    ("netgen", ["-optimize_netgen"]),
    ("smooth", ["-smooth", "50"]),
    ("hxt", ["-algo", "hxt", "-smooth", "50"]),
]

# Auto element-size calibration (see _resolution_calib/results_{gg,voronoi}.csv).
# Gmsh element size is set to SIZE_FACTOR * (V/ngrains)^(1/3), i.e. a fixed
# fraction of the mean grain diameter. Empirically (gg and voronoi morphologies,
# cube 1e-5, N=100..500) SIZE_FACTOR ~ 0.55 yields ~145 tets/grain (vs ~108 at
# 0.68), roughly independent of N. CLMIN_DIVISOR sets clmin = clmax / CLMIN_DIVISOR.
SIZE_FACTOR = 0.55
CLMIN_DIVISOR = 4.0


def build_domain_string(domain_type, domain_size):
    """Convert --domain/--size into a Neper domain string.

    cube:     Lx,Ly,Lz        -> "cube(Lx,Ly,Lz)"
    cylinder: height,diameter  -> "cylinder(height,diameter)"
    """
    try:
        parts = [float(x) for x in str(domain_size).split(",")]
    except ValueError:
        raise ValueError(f"--size must be comma-separated numbers, got {domain_size!r}")

    if domain_type == "cube":
        if len(parts) != 3:
            raise ValueError(f"cube domain requires 3 sizes Lx,Ly,Lz, got {domain_size!r}")
        return f"cube({parts[0]},{parts[1]},{parts[2]})"
    if domain_type == "cylinder":
        if len(parts) != 2:
            raise ValueError(f"cylinder domain requires 2 sizes height,diameter, got {domain_size!r}")
        return f"cylinder({parts[0]},{parts[1]})"
    raise ValueError(f"unknown domain type {domain_type!r}")


def domain_volume(domain_type, domain_size):
    """Physical volume of the Neper domain (cube: Lx*Ly*Lz, cylinder: pi*r^2*h)."""
    parts = [float(x) for x in str(domain_size).split(",")]
    if domain_type == "cube":
        return parts[0] * parts[1] * parts[2]
    if domain_type == "cylinder":
        height, diameter = parts[0], parts[1]
        return math.pi * (diameter / 2.0) ** 2 * height
    raise ValueError(f"unknown domain type {domain_type!r}")


def auto_element_size(ngrains, domain_type, domain_size, size_factor):
    """Return (clmin, clmax) targeting ~constant tets/grain for any ngrains.

    clmax = size_factor * (V / ngrains)^(1/3)  (fraction of the mean grain
    diameter); clmin = clmax / CLMIN_DIVISOR.
    """
    h = size_factor * (domain_volume(domain_type, domain_size) / ngrains) ** (1.0 / 3.0)
    return h / CLMIN_DIVISOR, h


def generate_tessellation(neper, workdir, ngrains, seed, domain_str, morpho):
    """Generate a 3D tessellation with Neper (voronoi morphology by default).

    Produces workdir/poly.tess. `-id seed` makes the tessellation reproducible.
    """
    output = workdir / "poly"

    cmd = [
        neper,
        "-T",
        "-n", str(ngrains),
        "-dim", "3",
        "-domain", domain_str,
        "-morpho", morpho,
        "-id", str(seed),
        "-o", str(output),
        "-format", "tess",
    ]

    run_command(cmd)

    tess_file = output.with_suffix(".tess")
    if not tess_file.exists():
        raise RuntimeError(f"Neper tessellation failed: {tess_file} not created")
    return tess_file


def regularize_and_export_geo(neper, workdir, tess_file, rsel, do_regularize):
    """Regularize the tessellation (removes small edges/faces) and export .geo.

    Neper applies regularization before writing outputs, so a single call
    produces both the regularized .tess and the .geo. Regularization never
    deletes cells, so the grain count is preserved.
    """
    output = workdir / "poly_reg"

    cmd = [neper, "-T", "-loadtess", str(tess_file)]
    if do_regularize:
        cmd += ["-reg", "1", "-rsel", str(rsel)]
    cmd += ["-o", str(output), "-format", "tess,geo"]
    run_command(cmd)

    geo_file = output.with_suffix(".geo")
    if not geo_file.exists():
        raise RuntimeError(f"Neper .geo export failed: {geo_file} not created")
    return geo_file


def run_gmsh(gmsh, geo_file, msh_file, rcl=1.0, clmin=None, clmax=None):
    """Mesh a .geo with Gmsh using the robust HXT + smoothing + optimization recipe."""

    cmd = [
        gmsh,
        str(geo_file),
        "-3",
        "-algo", "hxt",
        "-format", "msh2",
        "-clscale", str(rcl),
    ]
    if clmin is not None:
        cmd += ["-clmin", str(clmin)]
    if clmax is not None:
        cmd += ["-clmax", str(clmax)]
    cmd += [
        "-smooth", "50",
        "-o", str(msh_file),
        "-v", "1",
    ]

    run_command(cmd)

    if not msh_file.exists():
        raise RuntimeError(f"Gmsh meshing failed: {msh_file} not created")
    return msh_file


def _score_msh_min_radius_ratio(msh_file):
    """Return the minimum tet radius ratio of a .msh (or None if unavailable)."""
    if _mqc is None or not HAS_MESH_QUALITY:
        return None
    nodes, elements = _mqc.read_msh_gmshapi(str(msh_file))
    if not elements:
        return None
    radius_ratios = [_mqc.compute_tet_radius_ratio(nodes[e["node_indices"]]) for e in elements]
    return float(min(radius_ratios))


def run_gmsh_optimized(gmsh, geo_file, msh_file, report_file,
                       rcl=1.0, clmin=None, clmax=None):
    """Try several Gmsh recipes and keep the one with the best worst element.

    Mirrors mesh_3d_pipeline.sh stages 4-5: each candidate is meshed, scored by
    minimum tet radius ratio, and the winner is copied to `msh_file`. A quality
    report for the winner is written to `report_file`.
    """
    workdir = msh_file.parent

    candidates = {}
    candidate_paths = []
    for name, tokens in GMSH_STRATEGIES:
        cand = workdir / f"poly_opt_{name}.msh"
        candidate_paths.append(cand)
        cmd = [gmsh, str(geo_file), "-3", "-format", "msh2", "-clscale", str(rcl)]
        if clmin is not None:
            cmd += ["-clmin", str(clmin)]
        if clmax is not None:
            cmd += ["-clmax", str(clmax)]
        cmd += tokens + ["-o", str(cand), "-v", "1"]

        print(f"\nRunning gmsh strategy '{name}':")
        print(" ".join(str(c) for c in cmd))
        result = subprocess.run(cmd, check=False)
        if result.returncode == 0 and cand.exists():
            score = _score_msh_min_radius_ratio(cand)
            candidates[name] = (cand, score)
            print(f"  strategy '{name}' min radius ratio: {score}")
        else:
            print(f"  strategy '{name}' failed, skipping")

    best_name = None
    best_score = -1.0
    for name, (_, score) in candidates.items():
        if score is not None and score > best_score:
            best_name, best_score = name, score

    if best_name is None and candidates:
        # Scoring unavailable: fall back to the default robust recipe.
        best_name = "hxt" if "hxt" in candidates else next(iter(candidates))
        print(f"\nCould not score candidates; falling back to '{best_name}'")

    if best_name is None:
        # Every strategy failed: fall back to the default recipe.
        print("\nAll meshing strategies failed; using default recipe")
        run_gmsh(gmsh, geo_file, msh_file, rcl=rcl, clmin=clmin, clmax=clmax)
    else:
        print(f"\nSelected meshing strategy: {best_name}")
        shutil.copyfile(candidates[best_name][0], msh_file)

    # Clean up candidate meshes (including recipes that failed)
    for cand in candidate_paths:
        if cand.exists():
            cand.unlink()

    if _mqc is not None and HAS_MESH_QUALITY:
        _mqc.analyze_mesh(str(msh_file), str(report_file))

    if not msh_file.exists():
        raise RuntimeError(f"Gmsh meshing failed: {msh_file} not created")
    return msh_file


# ------------------------------------------------------------
# Mesh conversion (.msh -> .yaml)
# ------------------------------------------------------------

def convert_msh_to_yaml(converter, msh_file, yaml_file):
    """
    Convert Gmsh .msh to .yaml using mesh_converters.py,
    then clean up for the polycrystal solver:
    - Remove non-volume element groups (Tri, Line, Point)
    - Write two meshes from the same connectivity:
        * mechanics:  Tet2CG  (continuous Galerkin, elastic bulk only)
        * thermal:    Tet2DG  (discontinuous Galerkin, needs interface terms)
    Both keep the 4-corner-node YAML format; mid-edge nodes are generated
    internally by the discretization (CG and DG share the same connectivity).

    Returns the mechanics mesh path (Tet2CG).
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
    text = re.sub(r'  - type: (?:Tri|Line|Point)\w*\n(?:    .*\n)*', '', text)

    # Fix num_elements to match remaining Tet elements
    tet_count = sum(int(c) for c in re.findall(r'  - type: Tet\w+\n    count: (\d+)', text))
    if tet_count > 0:
        text = re.sub(r'(  num_elements: )\d+', rf'\g<1>{tet_count}', text)

    # Mechanics mesh: second-order continuous Galerkin (bulk, no interfaces).
    # Converter emits Tet1CG for linear tets and Tet2CG for quadratic tets.
    mech_text = text.replace("Tet1CG", "Tet2CG")
    mech_path = yaml_file.with_name("poly_mech.mesh.yaml")
    mech_path.write_text(mech_text)
    print(f"Wrote mechanics mesh (continuous Galerkin): {mech_path.resolve()}")

    # Thermal mesh: second-order discontinuous Galerkin (Kapitza interfaces).
    therm_text = text.replace("Tet1CG", "Tet2DG").replace("Tet2CG", "Tet2DG")
    yaml_file.write_text(therm_text)

    return mech_path


# ------------------------------------------------------------
# Mesh validation
# ------------------------------------------------------------

def validate_mesh_grain_count(yaml_file, ngrains, realization, seed):
    """Ensure the meshed grain ids are exactly {1..ngrains} (fail fast).

    Materials and orientations are keyed to grain ids 1..N, so a mismatch here
    would silently corrupt the training data.
    """
    with open(yaml_file, "r") as f:
        data = yaml.safe_load(f)["mesh"]

    ids = set()
    for group in data.get("element_groups", []):
        if str(group.get("type", "")).startswith("Tet"):
            ids.add(int(group["material_id"]))

    expected = set(range(1, ngrains + 1))
    if ids != expected:
        missing = sorted(expected - ids)
        extra = sorted(ids - expected)
        raise RuntimeError(
            f"Realization {realization} (seed {seed}): mesh grain ids do not "
            f"match requested ngrains={ngrains}. missing={missing} extra={extra}"
        )


def validate_mesh_tets(yaml_file, realization):
    """Fail if any degenerate (near-zero-volume) tetrahedra are present.

    Raises RuntimeError (aborts the realization) so no invalid mesh can reach
    the training data. Voronoi/gg morphologies at the calibrated resolutions
    produce zero degenerate tets; this guard is the requirement guarantee.
    """
    dim, nodes, elems, _ = read_polycrystal_mesh(str(yaml_file))
    if dim != 3:
        raise RuntimeError(f"Realization {realization}: expected a 3D mesh, got dim={dim}")
    if len(elems) == 0:
        raise RuntimeError(f"Realization {realization}: mesh has no elements")

    p1 = nodes[elems[:, 0] - 1]
    p2 = nodes[elems[:, 1] - 1]
    p3 = nodes[elems[:, 2] - 1]
    p4 = nodes[elems[:, 3] - 1]
    volumes = np.abs(np.einsum("ij,ij->i", np.cross(p2 - p1, p3 - p1), p4 - p1)) / 6.0

    median = float(np.median(volumes))
    if median > 0:
        degenerate = int(np.sum(volumes < 1e-12 * median))
    else:
        degenerate = int(np.sum(volumes <= 0.0))

    if degenerate > 0:
        raise RuntimeError(
            f"Realization {realization}: {degenerate} degenerate tets "
            f"(of {len(volumes)}) — aborting so invalid samples never enter "
            f"training data"
        )
    return degenerate


# ------------------------------------------------------------
# Material file generation
# ------------------------------------------------------------

def _random_unit_axis(rng):
    """Sample a uniformly random unit vector on the 2-sphere.

    Uses three iid standard-normal draws normalized to unit length
    (Gaussian + normalize gives the uniform distribution on S^2).
    """
    while True:
        v = [rng.gauss(0.0, 1.0) for _ in range(3)]
        norm = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
        if norm > 1e-12:
            return [x / norm for x in v]


def _haar_rotation_axis_angle(rng):
    """Sample a Haar-uniform random rotation, returned as (axis, theta).

    Uses a random unit quaternion: four iid standard-normal draws normalized
    to unit length are uniform on S^3 (the same Gaussian+normalize trick as
    _random_unit_axis, one dimension up), and the quaternion -> rotation map
    is volume-preserving, so the rotation is uniform over orientations. The
    naive uniform-axis x uniform-angle scheme is NOT uniform: it overweights
    small rotations (Haar requires angle density (1-cos theta)/pi) and left
    the c-axes clustered around +z (measured E[c_z] = +0.33 on the first
    delivery; uniform requires 0).

    The sign flip keeps theta in [0, pi]. When w ~ 1 (near-identity) the axis
    is numerically arbitrary, but theta ~ 0 so the rotation is unaffected.
    """
    while True:
        q = [rng.gauss(0.0, 1.0) for _ in range(4)]
        n = math.sqrt(sum(c * c for c in q))
        if n > 1e-12:
            break
    w, x, y, z = (c / n for c in q)
    if w < 0.0:
        w, x, y, z = -w, -x, -y, -z
    theta = 2.0 * math.acos(min(w, 1.0))
    s = math.sqrt(max(1.0 - w * w, 1e-300))
    return [x / s, y / s, z / s], theta


def generate_mechanical_dat(path, ngrains, rng, orient_rng=None, axes=None, thetas=None):
    """
    Write mech_materials.dat with random crystal orientations.

    Hexagonal close-packed (HCP) 6H-SiC elastic constants. Each grain is rotated
    about its own random unit axis by an independent angle theta, sending the
    grain's c-axis to a general 3D direction (a general texture, not a fiber).
    The heat-conduction problem uses the exact same per-grain (axis, theta), so
    both problems share one crystal orientation per grain.

    RNG stream contract:
      - The MAIN stream `rng` consumes exactly ngrains x uniform(0, pi) draws
        past the loading draws. These orientation theta-draws are burned (not
        used for orientations) purely to keep stream bookkeeping simple.
      - The per-grain orientations come from `orient_rng`, a SEPARATE RNG
        seeded per realization (from that realization's Neper seed), via
        Haar-uniform rotations (_haar_rotation_axis_angle). This makes the
        orientation distribution uniform over 3D orientations (no preferred
        c-axis direction) and keeps batch/start_index bookkeeping trivial.

    When `axes`/`thetas` are provided (validation replay), neither RNG is
    consumed and the exact stored values are written to the material file.

    Elastic constants (C11, C12, C13, C33, C44, C66; all in GPa):
        Kamitani, Grimsditch, Nipko, Loong, Okada, Kimura, Shionoya,
        "Elastic constants of silicon carbide: A Brillouin-scattering study
        of 4H and 6H SiC single crystals", J. Appl. Phys. 82 (1997) 3152.
        C11 = 501, C12 = 111, C13 = 52, C33 = 553, C44 = 163,
        with C66 = (C11 - C12)/2 = 195.

    Thermal expansion (hexagonal, transversely isotropic about the c-axis):
        alpha_perp = alpha11 = alpha22 (basal plane) = 3.27e-6 K^-1,
        alpha_par  = alpha33 (along c-axis)          = 3.18e-6 K^-1.
        Li and Bradt, "Thermal expansion of the hexagonal (4H and 6H)
        polytype of silicon carbide", J. Am. Ceram. Soc. 69 (1986) 863.
    """

    rho = 1000.0
    C11 = 5.01e11
    C12 = 1.11e11
    C13 = 5.20e10
    C33 = 5.53e11
    C44 = 1.63e11
    C66 = (C11 - C12) / 2.0  # = 195e9
    mode = 2

    # hexagonal CTE (Voigt-alpha order: 11, 22, 33, 23, 13, 12)
    alphas = [3.27e-6, 3.27e-6, 3.18e-6, 0.0, 0.0, 0.0]

    if thetas is None and axes is None:
        if orient_rng is None:
            raise ValueError("orient_rng is required when drawing orientations")
        # burn the driver's per-grain theta draws to keep the master stream aligned
        for _ in range(ngrains):
            rng.uniform(0.0, 3.141592653589793)
        axes, thetas = [], []
        for _ in range(ngrains):
            a, t = _haar_rotation_axis_angle(orient_rng)
            axes.append(a)
            thetas.append(t)
    elif thetas is not None and axes is not None:
        thetas = list(thetas)
        axes = [list(a) for a in axes]
    else:
        raise ValueError("provide both axes and thetas (replay) or neither")

    rotation_vectors = [
        [theta * a[0], theta * a[1], theta * a[2]]
        for theta, a in zip(thetas, axes)
    ]

    # Mechanics uses a continuous-Galerkin discretization (Tet2CG), so the
    # mechanical material file needs NO interfaceDG entries — only the bulk
    # anisotropic grains.
    total_entries = ngrains

    with open(path, "w") as f:
        f.write(f"{total_entries}\n")

        for i in range(ngrains):
            theta = thetas[i]
            axis = axes[i]
            line = (
                f"6000 anisotropic "
                f"{rho:.1f} "
                f"{C11:.6e} {C12:.6e} {C13:.6e} 0.0 0.0 0.0 "
                f"{C11:.6e} {C13:.6e} 0.0 0.0 0.0 "
                f"{C33:.6e} 0.0 0.0 0.0 "
                f"{C44:.6e} 0.0 0.0 "
                f"{C44:.6e} 0.0 "
                f"{C66:.6e} "
                f"{axis[0]:.17g} {axis[1]:.17g} {axis[2]:.17g} "
                f"{theta:.17g} {mode}"
                f" {alphas[0]:.3e} {alphas[1]:.3e} {alphas[2]:.3e} 0.0 0.0 0.0\n"
            )
            f.write(line)

    return {"thetas": thetas, "axes": axes, "rotation_vectors": rotation_vectors}


def generate_thermal_dat(path, ngrains, axes, thetas):
    """
    Write thermal_materials.dat with AnisotropicConduction grains.

    Hexagonal 6H-SiC with conductivity ka = k11 = k22 in the basal plane and
    kc = k33 along the c-axis. Each grain is assigned the same Haar-uniform
    random orientation (rotation vector rv = theta * a, drawn by
    _haar_rotation_axis_angle) used in the mechanics problem, so both problems
    share one exact per-grain crystal orientation.

    Conductivity (W/(m*K)):
        ka ~ 390 (basal plane, in-plane, k11 = k22)
        kc ~ 273 (c-axis, out-of-plane, k33), with kc = 0.7 * ka
    Density (kg/m^3) and heat capacity (J/(kg*K)):
        rho ~ 3220, Cv ~ 750
    """

    rho = 3220.0
    Cv = 750.0
    ka = 390.0
    kc = 0.7 * ka  # 273.0

    n_interfaces = ngrains * (ngrains + 1) // 2
    total_entries = ngrains + n_interfaces

    with open(path, "w") as f:
        f.write(f"{total_entries}\n")

        for i in range(ngrains):
            theta = thetas[i]
            axis = axes[i]
            f.write(
                f"1055 AnisotropicConduction "
                f"{rho:.1f} {Cv:.1f} "
                f"{ka:.6e} {ka:.6e} {kc:.6e} 0.0 0.0 0.0 "
                f"{axis[0]:.17g} {axis[1]:.17g} {axis[2]:.17g} {theta:.17g}\n"
            )

        for i in range(ngrains):
            for j in range(i, ngrains):
                f.write(f"247 upwind_interface_dg {i+1} {j+1} 1 1e1 0 2.5e8\n")


# ------------------------------------------------------------
# Solver input / execution / output collection
# ------------------------------------------------------------

def write_driver_input(path, mesh_file, mech_file, therm_file, output_dir,
                       mech_mesh_file=None):
    """
    Write driver_input.yaml for the polycrystal solver.

    The mechanics problem uses a continuous-Galerkin (Tet2CG) copy of the
    mesh and a bulk-only (interface-free) material file; the heat transfer
    problem uses the discontinuous-Galerkin (Tet2DG) mesh with the upwind
    interface material. Both share the same geometry/connectivity.
    """

    with open(path, "w") as f:
        f.write(f"description: Thermomechanics of polycrystal (coupled elasticity + heat transfer)\n")
        f.write(f"\n")
        f.write(f'Mechanical File: "{mech_file}"\n')
        f.write(f'Thermal File: "{therm_file}"\n')
        f.write(f'Mesh file: "{mesh_file}"\n')
        if mech_mesh_file:
            f.write(f'Mechanical Mesh file: "{mech_mesh_file}"\n')
        f.write(f'Output_directory: "{output_dir}"\n')


def run_solver(solver, input_yaml, cwd, exx, eyy, ezz, eyz, exz, exy, T, g1, g2, g3):
    """
    Run the polycrystal solver with --input.
    """

    cmd = [
        str(solver),
        "--input", str(input_yaml),
        str(exx), str(eyy), str(ezz), str(eyz), str(exz), str(exy),
        str(T),
        str(g1), str(g2), str(g3),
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
    """Remove per-realization mesh intermediates from the build directory."""
    for file in sorted(workdir.glob("poly*")):
        if file.is_file():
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

    # Mesh generation (Neper + Gmsh robust pipeline)
    parser.add_argument(
        "--morpho",
        default="voronoi",
        help="Neper cell morphology (default: voronoi; 'gg' = grain growth, much slower)",
    )

    parser.add_argument(
        "--rsel",
        type=float,
        default=0.5,
        help="Neper relative small-edge threshold for regularization (default: 0.5)",
    )

    parser.add_argument(
        "--no-reg",
        action="store_true",
        help="Disable tessellation regularization",
    )

    parser.add_argument(
        "--rcl",
        type=float,
        default=1.0,
        help="Gmsh relative element size factor (-clscale, default: 1.0)",
    )

    parser.add_argument(
        "--optimize",
        action="store_true",
        help="Try multiple Gmsh recipes and keep the best-quality mesh",
    )

    parser.add_argument(
        "--domain",
        default="cube",
        choices=["cube", "cylinder"],
        help="Domain shape (default: cube)",
    )

    parser.add_argument(
        "--size",
        default="1e-5,1e-5,1e-5",
        help="Domain size: cube Lx,Ly,Lz or cylinder height,diameter",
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
        default=100,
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
        "--size-factor",
        type=float,
        default=SIZE_FACTOR,
        help=(
            "Auto element size = size_factor * (V/ngrains)^(1/3), a fraction of "
            f"the mean grain diameter (default: {SIZE_FACTOR}; ~145 tets/grain)"
        ),
    )

    parser.add_argument(
        "--clmin",
        type=float,
        default=None,
        help="Minimum mesh element size (default: auto = clmax/4 from --size-factor)",
    )

    parser.add_argument(
        "--clmax",
        type=float,
        default=None,
        help="Maximum mesh element size (default: auto from --size-factor)",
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

    try:
        domain_str = build_domain_string(args.domain, args.size)
    except ValueError as exc:
        parser.error(str(exc))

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
    init_csv(physical_inputs_csv, ["exx", "eyy", "ezz", "eyz", "exz", "exy", "T", "g1", "g2", "g3"])
    init_csv(realization_metadata_csv, ["seed", "ngrains"])

    rng = random.Random(args.master_seed)

    # Advance RNG to start_index so batch mode produces the same realizations
    # as serial mode for the same (master_seed, realization_index) pairs.
    # Each realization consumes from the MASTER stream: seed(1) + ngrains(1)
    # + loading(10) + ngrains theta-uniforms.
    # Orientations use a separate per-realization RNG and consume nothing here.
    for _ in range(start_index):
        rng.randint(0, 10**9)
        skip_ngrains = rng.randint(args.min_grains, args.max_grains)
        rng.uniform(args.min_strain, args.max_strain)
        rng.uniform(args.min_strain, args.max_strain)
        rng.uniform(args.min_strain, args.max_strain)
        rng.uniform(args.min_strain, args.max_strain)
        rng.uniform(args.min_strain, args.max_strain)
        rng.uniform(args.min_strain, args.max_strain)
        rng.uniform(args.min_temp, args.max_temp)
        rng.uniform(args.min_gradient, args.max_gradient)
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

        # Random loading parameters (6 strain components in Voigt order + T + 3 gradients)
        exx = rng.uniform(args.min_strain, args.max_strain)
        eyy = rng.uniform(args.min_strain, args.max_strain)
        ezz = rng.uniform(args.min_strain, args.max_strain)
        eyz = rng.uniform(args.min_strain, args.max_strain)
        exz = rng.uniform(args.min_strain, args.max_strain)
        exy = rng.uniform(args.min_strain, args.max_strain)
        T = rng.uniform(args.min_temp, args.max_temp)
        g1 = rng.uniform(args.min_gradient, args.max_gradient)
        g2 = rng.uniform(args.min_gradient, args.max_gradient)
        g3 = rng.uniform(args.min_gradient, args.max_gradient)

        print("\n" + "=" * 60)
        print(
            f"Realization {realization}: "
            f"{ngrains} grains, seed {seed}"
        )
        print("=" * 60)

        # 1. Neper tessellation (voronoi morphology, reproducible via seed)
        tess = generate_tessellation(
            args.neper, build_dir, ngrains, seed, domain_str, args.morpho
        )

        # 2. Regularize (removes small edges/faces) + export .geo
        geo = regularize_and_export_geo(
            args.neper, build_dir, tess, args.rsel, not args.no_reg
        )

        # 3. Gmsh (robust HXT + smooth + optimize; optionally best-of-N recipes)
        #    Element size: explicit --clmin/--clmax win; otherwise auto-tune from
        #    --size-factor so tets/grain stays ~constant across ngrains.
        auto_clmin, auto_clmax = auto_element_size(
            ngrains, args.domain, args.size, args.size_factor
        )
        clmax = args.clmax if args.clmax is not None else auto_clmax
        clmin = args.clmin if args.clmin is not None else clmax / CLMIN_DIVISOR
        if args.clmin is None or args.clmax is None:
            print(f"  auto element size: clmin={clmin:.3e} clmax={clmax:.3e}")

        msh = build_dir / "poly_reg.msh"
        if args.optimize:
            run_gmsh_optimized(
                args.gmsh, geo, msh, build_dir / "poly_quality_report.txt",
                rcl=args.rcl, clmin=clmin, clmax=clmax,
            )
        else:
            run_gmsh(
                args.gmsh, geo, msh,
                rcl=args.rcl, clmin=clmin, clmax=clmax,
            )

        # 3b. Convert .msh -> .yaml and validate (thermal DG + mechanics CG)
        yaml_mesh = build_dir / "poly.mesh.yaml"
        mech_mesh = convert_msh_to_yaml(
            args.mesh_converter,
            msh,
            yaml_mesh,
        )
        validate_mesh_grain_count(yaml_mesh, ngrains, realization, seed)
        validate_mesh_tets(yaml_mesh, realization)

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
        # orientations from their own stream, deterministically tied to the
        # realization (robust to batching)
        orient_rng = random.Random(seed ^ 0x5EEDC0DE)
        orient = generate_mechanical_dat(mech_dat, ngrains, rng, orient_rng)
        thetas = orient["thetas"]
        axes = orient["axes"]
        rotation_vectors = orient["rotation_vectors"]

        # Append orientations to master CSV (one row per realization, no header).
        # Each grain contributes its rotation vector rv = theta * axis (3 reals).
        with open(orientations_csv, "a") as f:
            f.write(
                ",".join(f"{c:.9f}" for rv in rotation_vectors for c in rv) + "\n"
            )

        therm_dat = build_dir / "thermal_materials.dat"
        generate_thermal_dat(therm_dat, ngrains, axes, thetas)

        # 6. Write driver_input.yaml with absolute paths
        driver_input = output_dir / "driver_input.yaml"
        write_driver_input(
            driver_input,
            str(yaml_mesh.resolve()),
            str(mech_dat.resolve()),
            str(therm_dat.resolve()),
            str((output_dir / "output").resolve()),
            mech_mesh_file=str(mech_mesh.resolve()),
        )

        # 7. Run solver (CWD = output_dir, so solver writes CSVs there directly)
        run_solver(solver, driver_input.resolve(), output_dir, exx, eyy, ezz, eyz, exz, exy, T, g1, g2, g3)

        # 8. Log metadata
        append_csv(physical_inputs_csv, [exx, eyy, ezz, eyz, exz, exy, T, g1, g2, g3])
        append_csv(realization_metadata_csv, [seed, ngrains])

        # 9. Cleanup build intermediates
        cleanup(build_dir)


if __name__ == "__main__":
    main()
