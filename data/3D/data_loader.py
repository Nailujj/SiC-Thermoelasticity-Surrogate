"""
Load training data produced by summit_driver.py.

Provides two levels of access:
  - Raw: physical units (meters, Kelvin, radians)
  - Graph-ready: dict matching psaap-ml/nn/data.py conventions

Usage:
    from data_loader import load_realization, load_mesh

    data = load_realization("training_data", index=0)
    print(data["ngrains"], data["energies"].shape)

    nodes, elems, regions = load_mesh("training_data/_build/poly.mesh.yaml")
"""

from pathlib import Path
import numpy as np
import yaml


# ------------------------------------------------------------
# CSV loading helpers
# ------------------------------------------------------------

def _read_csv_rows(path):
    """Read all data rows from a CSV file (skipping header if present)."""
    with open(path, "r") as f:
        lines = f.readlines()
    if not lines:
        return []
    # Detect header: first line contains non-numeric text
    first = lines[0].strip()
    if first:
        try:
            float(first.split(",")[0])
        except ValueError:
            lines = lines[1:]
    return [l.strip() for l in lines if l.strip()]


def _read_csv_row(path, index):
    """Read a single data row by index (0-based) from a CSV."""
    rows = _read_csv_rows(path)
    return rows[index]


# ------------------------------------------------------------
# Raw loading (physical units)
# ------------------------------------------------------------

def load_realization(training_dir, index):
    """Load all data for realization `index`.

    Parameters
    ----------
    training_dir : str or Path
        Path to the training_data directory.
    index : int
        0-based realization index.

    Returns
    -------
    dict with keys:
        exx, eyy, ezz, eyz, exz, exy : float, strain components (dimensionless,
                          Voigt order 11,22,33,23,13,12)
        T               : float, temperature offset from T0=0 (Kelvin)
        g1, g2, g3      : float, temperature gradient dθ/dx, dθ/dy, dθ/dz (K/m)
        seed            : int, Neper random seed
        ngrains         : int, number of grains
        orientations    : ndarray (N, 3), per-grain rotation vectors rv = theta*axis
                          (axis = random unit rotation axis); legacy scalar-θ rows
                          about [010] are returned as ndarray (N,)
        centroids       : ndarray (N, dim+1): measure (m² area / m³ volume),
                          cx (m), cy (m), [cz (m)]
        edges           : ndarray (E, 2): grain_i, grain_j (0-based)
        energies        : ndarray (N,), per-grain integrated energy (J)
        dissipation     : ndarray (N,), per-grain dissipation (W)
        region_to_material : ndarray (N,), material index per grain
        interface_pairs : ndarray (E, 2): grain_i, grain_j (0-based, matches edges)
        interface_dissipation : ndarray (E,), per-interface Kapitza dissipation (W)
    """
    d = Path(training_dir)

    # --- physical_inputs.csv (header: exx,eyy,ezz,eyz,exz,exy,T,g1,g2,g3) ---
    row = _read_csv_row(d / "physical_inputs.csv", index)
    vals = [float(v) for v in row.split(",")]
    exx, eyy, ezz, eyz, exz, exy, T, g1, g2, g3 = vals

    # --- realization_metadata.csv (header: seed,ngrains) ---
    row = _read_csv_row(d / "realization_metadata.csv", index)
    parts = row.split(",")
    seed = int(float(parts[0]))
    ngrains = int(float(parts[1]))

    # --- grain_orientations.csv (no header, per-grain orientation) ---
    # New schema: 3N comma-separated rotation vectors (rv = theta * axis).
    # Legacy schema (fixed rotation axis [010]): N scalar angles.
    row = _read_csv_row(d / "grain_orientations.csv", index)
    orient_flat = np.array([float(v) for v in row.split(",")])
    if orient_flat.size == 3 * ngrains:
        orientations = orient_flat.reshape(ngrains, 3)
    elif orient_flat.size == ngrains:
        orientations = orient_flat  # legacy scalar-θ (rotation about [010])
    else:
        raise ValueError(
            f"grain_orientations row has {orient_flat.size} values, "
            f"expected {3 * ngrains} (rotation vectors) or {ngrains} (legacy θ), "
            f"ngrains={ngrains}"
        )

    # --- grain_centroids.csv (no header, (dim+1)N comma-separated floats) ---
    row = _read_csv_row(d / "grain_centroids.csv", index)
    flat = np.array([float(v) for v in row.split(",")])
    centroids = flat.reshape(-1, flat.size // ngrains)

    # --- edges.csv (no header, 2E comma-separated ints) ---
    row = _read_csv_row(d / "edges.csv", index)
    flat = np.array([int(v) for v in row.split(",")])
    edges = flat.reshape(-1, 2)

    # --- mechanical_energies.csv (no header, N floats) ---
    row = _read_csv_row(d / "mechanical_energies.csv", index)
    energies = np.array([float(v) for v in row.split(",")])

    # --- thermal_dissipation.csv (no header, N floats) ---
    row = _read_csv_row(d / "thermal_dissipation.csv", index)
    dissipation = np.array([float(v) for v in row.split(",")])

    # --- interface_dissipation.csv (no header, 3E floats: L1,R1,v1,L2,R2,v2,...) ---
    row = _read_csv_row(d / "interface_dissipation.csv", index)
    flat = np.array([float(v) for v in row.split(",")])
    if flat.size > 0:
        triples = flat.reshape(-1, 3)
        interface_pairs = triples[:, :2].astype(int) - 1  # convert to 0-based
        interface_dissipation = triples[:, 2]
        assert len(interface_pairs) == len(edges), \
            f"interface_dissipation row length {len(interface_pairs)} != edges {len(edges)}"
        assert np.array_equal(interface_pairs, edges), \
            "interface_dissipation pairs do not match edges.csv order"
    else:
        interface_pairs = np.empty((0, 2), dtype=int)
        interface_dissipation = np.empty(0, dtype=float)

    # --- region_to_material.csv (no header, N ints) ---
    r2m_path = d / "region_to_material.csv"
    if r2m_path.exists():
        row = _read_csv_row(r2m_path, index)
        region_to_material = np.array([int(float(v)) for v in row.split(",")])
    else:
        region_to_material = np.array([], dtype=int)

    return {
        "exx": exx, "eyy": eyy, "ezz": ezz, "eyz": eyz, "exz": exz, "exy": exy,
        "T": T, "g1": g1, "g2": g2, "g3": g3,
        "seed": seed,
        "ngrains": ngrains,
        "orientations": orientations,
        "centroids": centroids,
        "edges": edges,
        "energies": energies,
        "dissipation": dissipation,
        "region_to_material": region_to_material,
        "interface_pairs": interface_pairs,
        "interface_dissipation": interface_dissipation,
    }


def load_all(training_dir):
    """Load all realizations.

    Returns
    -------
    list of dict, one per realization (same format as load_realization).
    """
    d = Path(training_dir)
    n = len(_read_csv_rows(d / "physical_inputs.csv"))
    return [load_realization(d, i) for i in range(n)]


# ------------------------------------------------------------
# Mesh loading
# ------------------------------------------------------------

def load_mesh(mesh_path):
    """Read a polycrystal mesh in YAML format.

    Parameters
    ----------
    mesh_path : str or Path
        Path to .yaml mesh file.

    Returns
    -------
    nodes : ndarray (num_nodes, dim)
        Node coordinates [x, y] (and z in 3D) in meters.
    elems : ndarray (num_elements, 3) or (num_elements, 4)
        Element connectivity, 0-based node IDs.
    regions : ndarray (num_elements,)
        Grain / material ID per element, 0-based.
    """
    with open(mesh_path, "r") as f:
        data = yaml.safe_load(f)["mesh"]

    dim = data["dimensions"]

    # Node coordinates
    node_lines = data["nodes"]["data"].strip().split("\n")
    nodes = np.array(
        [[float(p) for p in line.split()[1 : 1 + dim]] for line in node_lines]
    )

    # Element connectivity + grain assignment
    elems_list = []
    regions_list = []
    for group in data["element_groups"]:
        mat_id = group["material_id"] - 1  # 0-based
        for line in group["data"].strip().split("\n"):
            parts = line.split()
            # Triangle: id n1 n2 n3 ; Tetrahedron: id n1 n2 n3 n4
            elems_list.append([int(p) - 1 for p in parts[1:dim + 2]])
            regions_list.append(mat_id)

    elems = np.array(elems_list, dtype=int)
    regions = np.array(regions_list, dtype=int)

    return nodes, elems, regions


# ------------------------------------------------------------
# Graph-ready format (psaap-ml/nn/data.py conventions)
# ------------------------------------------------------------

def to_graph_dict(raw):
    """Convert raw realization dict to graph dict matching psaap-ml conventions.

    Scales positions to μm, grain measure to μm² (2D) / μm³ (3D), orientations
    to rotation-vector features, strain to a 6-component Voigt vector. Edge list
    is expanded to directed (senders/receivers) for jraph compatibility.

    Parameters
    ----------
    raw : dict
        Output of load_realization().

    Returns
    -------
    dict with keys:
        n_node       : int
        n_edge       : int
        senders      : ndarray (2E,) — 0-based, each undirected edge → 2 directed
        receivers    : ndarray (2E,)
        positions    : ndarray (N, dim) — μm
        orientations : ndarray (N, 3) — rotation vectors rv = θ·a
                       (legacy scalar-θ rows become (N, 2) (cos θ, sin θ))
        area         : ndarray (N,) — μm² (2D) or μm³ (3D)
        energies     : ndarray (N,) — raw target
        strain       : ndarray (6,) — [exx, eyy, ezz, eyz, exz, exy] (Voigt)
        edges        : ndarray (E, 2) — undirected, 0-based
    """
    N = raw["ngrains"]
    edges = raw["edges"]  # (E, 2), 0-based

    # Expand to directed edges for jraph
    senders = np.concatenate([edges[:, 0], edges[:, 1]])
    receivers = np.concatenate([edges[:, 1], edges[:, 0]])

    # Orientations:
    #   new schema (N,3): rotation-vector features rv = theta * axis (keep raw)
    #   legacy scalar-θ (N,): θ about [010] -> (cos θ, sin θ)
    orient = raw["orientations"]
    if orient.ndim == 2 and orient.shape[1] == 3:
        orientations = orient
    else:
        orientations = np.stack([np.cos(orient), np.sin(orient)], axis=1)

    # Centroids: measure, cx, cy[, cz] → positions (μm), measure (μm² or μm³)
    dim = raw["centroids"].shape[1] - 1
    positions = raw["centroids"][:, 1:1 + dim] * 1e6  # m → μm
    area = raw["centroids"][:, 0] * (1e6 ** dim)  # m²→μm² (2D) or m³→μm³ (3D)

    return {
        "n_node": N,
        "n_edge": len(edges),
        "senders": senders,
        "receivers": receivers,
        "positions": positions,
        "orientations": orientations,
        "area": area,
        "energies": raw["energies"],
        "strain": np.array([raw["exx"], raw["eyy"], raw["ezz"],
                            raw["eyz"], raw["exz"], raw["exy"]]),
        "edges": edges,
    }


# ------------------------------------------------------------
# Demo
# ------------------------------------------------------------

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python3 data_loader.py <training_dir> [index]")
        sys.exit(1)

    training_dir = sys.argv[1]
    index = int(sys.argv[2]) if len(sys.argv) > 2 else 0

    raw = load_realization(training_dir, index)
    print(f"Realization {index}: {raw['ngrains']} grains, seed {raw['seed']}")
    print(f"  Loading: exx={raw['exx']:.4e}, T={raw['T']:.2f}, g1={raw['g1']:.4f}")
    print(f"  orientations: shape={raw['orientations'].shape}")
    print(f"  centroids:    shape={raw['centroids'].shape}")
    print(f"  edges:        shape={raw['edges'].shape}")
    print(f"  energies:     shape={raw['energies'].shape}")
    print(f"  dissipation:  shape={raw['dissipation'].shape}")
    print(f"  interface_dissipation: shape={raw['interface_dissipation'].shape}")

    graph = to_graph_dict(raw)
    print(f"\nGraph dict (psaap-ml format):")
    for k, v in graph.items():
        if isinstance(v, np.ndarray):
            print(f"  {k}: shape={v.shape}, dtype={v.dtype}")
        else:
            print(f"  {k}: {v}")
