#!/usr/bin/env python3
"""
Compute grain properties and adjacency from a polycrystal mesh in YAML format.

Outputs:
  --centroids:  appends one row per realization (area/volume,cx,cy[,cz] flattened)
  --edges:      appends one row per realization (sender,receiver pairs flattened)
"""

import argparse
from pathlib import Path
import numpy as np
import yaml


# ------------------------------------------------------------
# Mesh I/O
# ------------------------------------------------------------

def read_polycrystal_mesh(filename):
    """Read a .yaml mesh file.

    Returns
    -------
    dim : int
        Spatial dimensions (2 or 3).
    nodes : ndarray, shape (N, dim)
        Node coordinates [x, y] or [x, y, z].
    elems : ndarray, shape (M, 5)
        Element connectivity [n1, n2, n3, n4, material_id] (1-based node IDs).
    n_regions : int
        Number of grain / material regions.
    """
    with open(filename, "r") as f:
        data = yaml.safe_load(f)["mesh"]

    dim = data["dimensions"]

    node_lines = data["nodes"]["data"].strip().split("\n")
    nodes = np.array(
        [[float(p) for p in line.split()[1 : 1 + dim]] for line in node_lines]
    )

    elems = []
    for group in data["element_groups"]:
        mat_id = group["material_id"]
        for line in group["data"].strip().split("\n"):
            parts = line.split()
            if dim == 3:
                # tetra: id n1 n2 n3 n4
                n1, n2, n3, n4 = (int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]))
                elems.append([n1, n2, n3, n4, mat_id])
            else:
                # triangle: id n1 n2 n3
                n1, n2, n3 = int(parts[1]), int(parts[2]), int(parts[3])
                elems.append([n1, n2, n3, mat_id])
    elems = np.array(elems, dtype=int)

    n_regions = len(data["element_groups"])

    return dim, nodes, elems, n_regions


# ------------------------------------------------------------
# Grain properties
# ------------------------------------------------------------

def triangle_area_centroid(p1, p2, p3):
    # explicit 2-D determinant: np.cross on 2-vectors was removed in NumPy 2.x;
    # 3-D points fall back to the norm of the cross product
    a, b = p2 - p1, p3 - p1
    if a.shape[-1] == 2:
        area = 0.5 * abs(a[0] * b[1] - a[1] * b[0])
    else:
        area = 0.5 * np.linalg.norm(np.cross(a, b))
    centroid = (p1 + p2 + p3) / 3.0
    return area, centroid


def tetra_volume_centroid(p1, p2, p3, p4):
    """Compute volume and centroid of a tetrahedron."""
    volume = abs(np.dot(p2 - p1, np.cross(p3 - p1, p4 - p1))) / 6.0
    centroid = (p1 + p2 + p3 + p4) / 4.0
    return volume, centroid


def compute_grain_properties(dim, nodes, elems, n_regions):
    """Compute area or volume and centroid for each grain.

    Returns
    -------
    list of (region_id, area/volume, cx, cy, cz)
    """
    grain_data = []

    for region in range(1, n_regions + 1):
        region_elems = elems[elems[:, -1] == region]
        total_measure = 0.0
        centroid_sum = np.zeros(dim)

        if dim == 3:
            for n1, n2, n3, n4, _ in region_elems:
                p1, p2, p3, p4 = nodes[[n1 - 1, n2 - 1, n3 - 1, n4 - 1]]
                measure, centroid = tetra_volume_centroid(p1, p2, p3, p4)
                total_measure += measure
                centroid_sum += centroid * measure
        else:
            for n1, n2, n3, _ in region_elems:
                p1, p2, p3 = nodes[[n1 - 1, n2 - 1, n3 - 1]]
                measure, centroid = triangle_area_centroid(p1, p2, p3)
                total_measure += measure
                centroid_sum += centroid * measure

        if total_measure > 0:
            centroid_mean = centroid_sum / total_measure
        else:
            centroid_mean = np.full(dim, np.nan)

        grain_data.append((region, total_measure, *centroid_mean))

    return grain_data


# ------------------------------------------------------------
# Adjacency from shared element faces
# ------------------------------------------------------------

def compute_adjacency(dim, elems, n_regions):
    """Find grain-grain adjacency from shared element faces.

    Two grains are neighbors if they share an element face (a pair of
    nodes in 2D, a triple of nodes in 3D).  Self-edges (a grain adjacent
    to itself) are excluded.

    Returns
    -------
    list of (sender, receiver) pairs, 0-based grain indices.
    """
    edge_to_grains = {}

    for row in elems:
        mat_id = row[-1]
        if dim == 3:
            n1, n2, n3, n4 = row[:4]
            faces = (
                frozenset((n1, n2, n3)),
                frozenset((n1, n2, n4)),
                frozenset((n1, n3, n4)),
                frozenset((n2, n3, n4)),
            )
        else:
            n1, n2, n3 = row[:3]
            faces = (
                frozenset((n1, n2)),
                frozenset((n2, n3)),
                frozenset((n1, n3)),
            )
        for face in faces:
            if face not in edge_to_grains:
                edge_to_grains[face] = set()
            edge_to_grains[face].add(mat_id)

    adjacency = set()
    for grains in edge_to_grains.values():
        if len(grains) == 2:
            g1, g2 = sorted(grains)
            adjacency.add((g1 - 1, g2 - 1))  # 0-based

    return sorted(adjacency)


# ------------------------------------------------------------
# CSV helpers
# ------------------------------------------------------------

def initialize_centroids_csv(path):
    pass


def append_centroids_csv(path, realization, grain_data):
    with open(path, "a") as f:
        values = []
        for row in grain_data:
            values.extend([f"{v}" for v in row[1:]])  # skip region id, keep measure + centroid
        f.write(",".join(values) + "\n")


def initialize_edges_csv(path):
    pass


def append_edges_csv(path, realization, edges):
    with open(path, "a") as f:
        values = []
        for s, r in edges:
            values.extend([str(s), str(r)])
        f.write(",".join(values) + "\n")


# ------------------------------------------------------------
# CLI
# ------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Compute grain properties and adjacency from a YAML mesh."
    )
    parser.add_argument("mesh", help="Path to .yaml mesh file")
    parser.add_argument(
        "--realization", type=int, required=True, help="Realization index"
    )
    parser.add_argument(
        "--centroids", required=True, help="Master centroids CSV path (append mode)"
    )
    parser.add_argument(
        "--edges", required=True, help="Master edges CSV path (append mode)"
    )

    args = parser.parse_args()

    dim, nodes, elems, n_regions = read_polycrystal_mesh(args.mesh)
    grain_data = compute_grain_properties(dim, nodes, elems, n_regions)
    edges = compute_adjacency(dim, elems, n_regions)

    initialize_centroids_csv(Path(args.centroids))
    append_centroids_csv(Path(args.centroids), args.realization, grain_data)

    initialize_edges_csv(Path(args.edges))
    append_edges_csv(Path(args.edges), args.realization, edges)

    print(
        f"Realization {args.realization}: "
        f"{n_regions} grains, {len(edges)} edges"
    )


if __name__ == "__main__":
    main()
