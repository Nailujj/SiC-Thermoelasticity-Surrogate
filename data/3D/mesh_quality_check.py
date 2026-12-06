#!/usr/bin/env python3
"""
Mesh quality analysis script for Neper-generated tet meshes.

Reads a .msh file and computes:
- Element quality metrics (radius ratio, aspect ratio)
- Element volume statistics
- Inverted/degenerate element detection
- Quality distribution

Usage:
    python3 mesh_quality_check.py <mesh_file.msh> [output_report.txt]
"""

import sys
import numpy as np
from pathlib import Path

try:
    import gmsh
    HAS_GMSH = True
except ImportError:
    HAS_GMSH = False


def compute_tet_radius_ratio(nodes):
    """
    Compute radius ratio for a tetrahedron.
    Radius ratio = (inradius * 3) / (longest edge length)
    Range: 0 (degenerate) to 1 (equilateral)
    
    nodes: 4x3 array of vertex coordinates
    """
    # Edge vectors
    edges = []
    for i in range(4):
        for j in range(i+1, 4):
            edges.append(nodes[j] - nodes[i])
    edges = np.array(edges)
    
    # Edge lengths
    edge_lengths = np.linalg.norm(edges, axis=1)
    longest_edge = np.max(edge_lengths)
    
    if longest_edge < 1e-15:
        return 0.0
    
    # Volume via scalar triple product
    v0 = nodes[1] - nodes[0]
    v1 = nodes[2] - nodes[0]
    v2 = nodes[3] - nodes[0]
    volume = abs(np.dot(v0, np.cross(v1, v2))) / 6.0
    
    if volume < 1e-30:
        return 0.0
    
    # Surface areas of 4 faces
    face_areas = []
    faces = [(0,1,2), (0,1,3), (0,2,3), (1,2,3)]
    for i, j, k in faces:
        e1 = nodes[j] - nodes[i]
        e2 = nodes[k] - nodes[i]
        face_areas.append(0.5 * np.linalg.norm(np.cross(e1, e2)))
    
    total_surface = sum(face_areas)
    
    if total_surface < 1e-30:
        return 0.0
    
    # Inradius = 3 * Volume / SurfaceArea
    inradius = 3.0 * volume / total_surface
    
    # Radius ratio
    radius_ratio = (inradius * 3.0) / longest_edge
    
    return min(radius_ratio, 1.0)


def compute_tet_aspect_ratio(nodes):
    """
    Compute aspect ratio for a tetrahedron.
    Aspect ratio = longest edge / shortest edge
    Range: 1 (equilateral) to infinity (degenerate)
    """
    edges = []
    for i in range(4):
        for j in range(i+1, 4):
            edges.append(nodes[j] - nodes[i])
    edges = np.array(edges)
    
    edge_lengths = np.linalg.norm(edges, axis=1)
    shortest = np.min(edge_lengths)
    longest = np.max(edge_lengths)
    
    if shortest < 1e-15:
        return float('inf')
    
    return longest / shortest


def compute_tet_volume(nodes):
    """Compute volume of a tetrahedron."""
    v0 = nodes[1] - nodes[0]
    v1 = nodes[2] - nodes[0]
    v2 = nodes[3] - nodes[0]
    return abs(np.dot(v0, np.cross(v1, v2))) / 6.0


def read_msh_gmshapi(filename):
    """Read mesh using Gmsh Python API."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.open(filename)
    
    # Get nodes
    node_tags, coords, _ = gmsh.model.mesh.getNodes()
    nodes = np.array(coords).reshape(-1, 3)
    node_map = {tag: i for i, tag in enumerate(node_tags)}
    
    # Get elements (type 4 = first-order tetrahedra)
    elem_types, elem_tags, elem_node_tags = gmsh.model.mesh.getElements()
    
    elements = []
    for etype, etags, enodes in zip(elem_types, elem_tags, elem_node_tags):
        if etype == 4:  # Tet4
            n_nodes_per_elem = 4
            for i in range(len(etags)):
                elem_node_tags_list = enodes[i*n_nodes_per_elem:(i+1)*n_nodes_per_elem]
                # Convert to 0-based indices
                node_indices = [node_map[tag] for tag in elem_node_tags_list]
                elements.append({
                    'id': int(etags[i]),
                    'node_indices': node_indices,
                    'node_tags': [int(t) for t in elem_node_tags_list]
                })
    
    gmsh.finalize()
    return nodes, elements


def analyze_mesh(filename, output_file=None):
    """Analyze mesh quality and generate report."""
    print(f"Reading mesh: {filename}")
    nodes, elements = read_msh_gmshapi(filename)
    
    print(f"Found {len(nodes)} nodes and {len(elements)} tetrahedral elements")
    
    # Compute quality metrics
    radius_ratios = []
    aspect_ratios = []
    volumes = []
    inverted_count = 0
    degenerate_count = 0
    
    for elem in elements:
        elem_nodes = nodes[elem['node_indices']]
        
        rr = compute_tet_radius_ratio(elem_nodes)
        ar = compute_tet_aspect_ratio(elem_nodes)
        vol = compute_tet_volume(elem_nodes)
        
        radius_ratios.append(rr)
        aspect_ratios.append(ar)
        volumes.append(vol)
        
        if vol < 0:
            inverted_count += 1
        if rr < 1e-10 or vol < 1e-30:
            degenerate_count += 1
    
    radius_ratios = np.array(radius_ratios)
    aspect_ratios = np.array(aspect_ratios)
    volumes = np.array(volumes)
    
    # Generate report
    report_lines = []
    report_lines.append("=" * 50)
    report_lines.append("Mesh Quality Report")
    report_lines.append("=" * 50)
    report_lines.append(f"File: {filename}")
    report_lines.append(f"Nodes: {len(nodes)}")
    report_lines.append(f"Elements: {len(elements)}")
    report_lines.append("")
    
    # Radius ratio stats
    report_lines.append("Element Quality (Radius Ratio):")
    report_lines.append(f"  Min:  {np.min(radius_ratios):.4f}")
    report_lines.append(f"  Max:  {np.max(radius_ratios):.4f}")
    report_lines.append(f"  Mean: {np.mean(radius_ratios):.4f}")
    report_lines.append(f"  Std:  {np.std(radius_ratios):.4f}")
    report_lines.append("")
    
    # Aspect ratio stats
    report_lines.append("Aspect Ratio:")
    report_lines.append(f"  Min:  {np.min(aspect_ratios):.4f}")
    report_lines.append(f"  Max:  {np.max(aspect_ratios):.4f}")
    report_lines.append(f"  Mean: {np.mean(aspect_ratios):.4f}")
    report_lines.append("")
    
    # Volume stats
    report_lines.append("Element Volume:")
    report_lines.append(f"  Min:  {np.min(volumes):.6e}")
    report_lines.append(f"  Max:  {np.max(volumes):.6e}")
    report_lines.append(f"  Mean: {np.mean(volumes):.6e}")
    report_lines.append(f"  Total:{np.sum(volumes):.6e}")
    report_lines.append("")
    
    # Problematic elements
    report_lines.append("Problematic Elements:")
    report_lines.append(f"  Inverted (vol < 0):    {inverted_count}")
    report_lines.append(f"  Degenerate (rr ~ 0):   {degenerate_count}")
    report_lines.append("")
    
    # Quality distribution
    report_lines.append("Quality Distribution (Radius Ratio):")
    bins = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]
    hist, _ = np.histogram(radius_ratios, bins=bins)
    for i in range(len(hist)):
        pct = 100.0 * hist[i] / len(elements) if len(elements) > 0 else 0
        report_lines.append(f"  [{bins[i]:.1f}-{bins[i+1]:.1f}): {hist[i]:6d} ({pct:5.1f}%)")
    report_lines.append("")
    
    # Threshold check
    threshold = 0.1
    low_quality = np.sum(radius_ratios < threshold)
    report_lines.append(f"Elements with radius ratio < {threshold}: {low_quality} ({100.0*low_quality/len(elements):.2f}%)")
    
    if inverted_count > 0:
        report_lines.append("")
        report_lines.append("WARNING: Mesh contains inverted elements!")
        report_lines.append("Recommendation: Increase regularization (-rsel) or decrease meshqualmin")
    
    if low_quality > len(elements) * 0.01:
        report_lines.append("")
        report_lines.append(f"WARNING: More than 1% of elements have radius ratio < {threshold}")
        report_lines.append("Recommendation: Try more aggressive regularization or different mesh parameters")
    
    report = "\n".join(report_lines)
    
    # Print to stdout
    print("\n" + report)
    
    # Write to file if specified
    if output_file:
        with open(output_file, 'w') as f:
            f.write(report + "\n")
        print(f"\nReport written to: {output_file}")
    
    # Return summary for scripting
    return {
        'num_nodes': len(nodes),
        'num_elements': len(elements),
        'radius_ratio_min': float(np.min(radius_ratios)),
        'radius_ratio_mean': float(np.mean(radius_ratios)),
        'aspect_ratio_max': float(np.max(aspect_ratios)),
        'inverted_count': inverted_count,
        'degenerate_count': degenerate_count,
        'low_quality_count': int(low_quality),
    }


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 mesh_quality_check.py <mesh_file.msh> [output_report.txt]")
        sys.exit(1)
    
    mesh_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else None
    
    if not Path(mesh_file).exists():
        print(f"Error: Mesh file not found: {mesh_file}")
        sys.exit(1)
    
    if not HAS_GMSH:
        print("Error: Gmsh Python module not available")
        print("Install with: pip install gmsh")
        sys.exit(1)
    
    result = analyze_mesh(mesh_file, output_file)
    
    # Exit with non-zero if inverted elements found
    if result['inverted_count'] > 0:
        sys.exit(1)


if __name__ == '__main__':
    main()
