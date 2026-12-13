#!/usr/bin/env python3
"""
Compute grain properties and adjacency from a polycrystal mesh in YAML format.

Outputs:
  --centroids:  appends one row per realization (area,cx,cy flattened)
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
    nodes : ndarray, shape (N, 2)
        Node coordinates [x, y].
    elems : ndarray, shape (M, 4)
        Element connectivity [n1, n2, n3, material_id] (1-based node IDs).
    n_regions : int
        Number of grain / material regions.
    """
    with open(filename, "r") as f:
        data = yaml.safe_load(f)["mesh"]

    dim = data["dimensions"]

    node_lines = data["nodes"]["data"].strip().split("\n")
    nodes = np.array(
        [[float(p) for p in line.split()[1:3]] for line in node_lines]
    )

    elems = []
    for group in data["element_groups"]:
        mat_id = group["material_id"]
        for line in group["data"].strip().split("\n"):
            parts = line.split()
            n1, n2, n3 = int(parts[1]), int(parts[2]), int(parts[3])
            elems.append([n1, n2, n3, mat_id])
    elems = np.array(elems, dtype=int)

    n_regions = len(data["element_groups"])

    return dim, nodes, elems, n_regions


# ------------------------------------------------------------
# Grain properties
# ------------------------------------------------------------

def triangle_area_centroid(p1, p2, p3):
    # explicit 2-D determinant: np.cross on 2-vectors was removed in NumPy 2.x
    a, b = p2 - p1, p3 - p1
    area = 0.5 * abs(a[0] * b[1] - a[1] * b[0])
    centroid = (p1 + p2 + p3) / 3.0
    return area, centroid


def compute_grain_properties(nodes, elems, n_regions):
    """Compute area and centroid for each grain.

    Returns
    -------
    list of (region_id, area, cx, cy)
    """
    grain_data = []

    for region in range(1, n_regions + 1):
        region_elems = elems[elems[:, 3] == region]
        total_area = 0.0
        centroid_sum = np.zeros(2)

        for n1, n2, n3, _ in region_elems:
            p1, p2, p3 = nodes[[n1 - 1, n2 - 1, n3 - 1]]
            area, centroid = triangle_area_centroid(p1, p2, p3)
            total_area += area
            centroid_sum += centroid * area

        if total_area > 0:
            centroid_mean = centroid_sum / total_area
        else:
            centroid_mean = np.array([np.nan, np.nan])

        grain_data.append((region, total_area, centroid_mean[0], centroid_mean[1]))

    return grain_data


# ------------------------------------------------------------
# Adjacency from shared element edges
# ------------------------------------------------------------

def compute_adjacency(elems, n_regions):
    """Find grain-grain adjacency from shared element edges.

    Two grains are neighbors if they share an element edge (a pair of
    nodes).  Self-edges (a grain adjacent to itself) are excluded.

    Returns
    -------
    list of (sender, receiver) pairs, 0-based grain indices.
    """
    edge_to_grains = {}

    for n1, n2, n3, mat_id in elems:
        for edge in (
            frozenset((n1, n2)),
            frozenset((n2, n3)),
            frozenset((n1, n3)),
        ):
            if edge not in edge_to_grains:
                edge_to_grains[edge] = set()
            edge_to_grains[edge].add(mat_id)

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
        for region, area, cx, cy in grain_data:
            values.extend([f"{area}", f"{cx}", f"{cy}"])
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
    grain_data = compute_grain_properties(nodes, elems, n_regions)
    edges = compute_adjacency(elems, n_regions)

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
